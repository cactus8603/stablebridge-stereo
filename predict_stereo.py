"""Predict left-reference disparity for a rectified KITTI or Sintel stereo pair."""
import argparse
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from stablebridge.backbone import (
    DEFAULT_CHECKPOINT, EXPECTED_CHECKPOINT_SHA256, CroCoStereoAdapter, sha256_file, validate_prediction,
)
from stablebridge.paths import writable_output
from stablebridge.router import StableBridgeRouter
from stablebridge.stereo_datasets import center_crop_bounds
from stablebridge.submission.predict import read_rgb
from stablebridge.treatments import normalize_uint8_rgb


@torch.inference_mode()
def predict_tiled(left, right, adapter):
    """Run the frozen matcher on a native-resolution pair using CroCo's official tiler."""
    engine = importlib.import_module("stereoflow.engine")
    prediction, _, _ = engine.tiled_pred(
        adapter.model, None, normalize_uint8_rgb(left).to(adapter.device),
        normalize_uint8_rgb(right).to(adapter.device), None,
        conf_mode=adapter.tile_conf_mode, overlap=adapter.tile_overlap,
        crop=adapter.crop, with_conf=adapter.with_confidence)
    return prediction


@torch.inference_mode()
def predict(left, right, adapter, router, mode):
    if left.shape != right.shape:
        raise ValueError("Left and right images must have identical dimensions")
    height, width = left.shape[:2]
    ch, cw = adapter.crop
    y, x = center_crop_bounds(left.shape, adapter.crop)
    if mode == "center":
        route = router.route_locations(left, right, ((y, x),))
        first, second = route.selected_pair
        prediction = adapter.model(normalize_uint8_rgb(first[y:y + ch, x:x + cw]).to(adapter.device),
                                   normalize_uint8_rgb(second[y:y + ch, x:x + cw]).to(adapter.device))
        bounds = [x, y, x + cw, y + ch]
    elif mode == "full":
        route = router.route(left, right)
        first, second = route.selected_pair
        prediction = predict_tiled(first, second, adapter)
        bounds = [0, 0, width, height]
    else:
        raise ValueError(f"Unknown prediction mode: {mode}")
    disparity = prediction[0, 0].float().cpu().numpy()
    validate_prediction(disparity)
    if disparity.shape != (bounds[3] - bounds[1], bounds[2] - bounds[0]):
        raise ValueError("Matcher output size differs from the requested image region")
    info = {
        "mode": mode, "reference": "left", "units": "native image pixels (x_left minus x_right)",
        "input_shape_hw": [height, width], "bounds_xyxy_half_open": bounds,
        "route_action": route.diagnostics["action_name"],
        "route_crop_origins_yx": route.diagnostics["tile_locations_yx"],
        "route_votes": route.diagnostics["tile_action_ids"],
    }
    return disparity, info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, type=Path)
    parser.add_argument("--right", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path, help="Target-trained model.json")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("center", "full"), default="center",
                        help="Single center crop (target evaluation) or full image with voting and tiled inference")
    parser.add_argument("--output", required=True, type=Path, help="New directory for disparity.npy and metadata.json")
    args = parser.parse_args(argv)
    output = writable_output(args.output)
    if output.exists():
        raise FileExistsError(f"Choose a new prediction directory: {output}")
    manifest = json.loads(args.bundle.read_text(encoding="utf-8"))
    if manifest.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Target selector manifest does not match the supported CroCo checkpoint")
    left, right = read_rgb(args.left), read_rgb(args.right)
    adapter = CroCoStereoAdapter(checkpoint=args.checkpoint, device=args.device, amp_dtype="none")
    router = StableBridgeRouter(adapter.model, bundle_path=args.bundle, device=adapter.device,
                                crop=adapter.crop, overlap=adapter.tile_overlap)
    disparity, info = predict(left, right, adapter, router, args.mode)
    info.update(dataset=manifest["dataset"], bundle_sha256=sha256_file(args.bundle),
                checkpoint_sha256=manifest["checkpoint_sha256"])
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as work:
        result = Path(work) / "prediction"
        result.mkdir()
        np.save(result / "disparity.npy", disparity, allow_pickle=False)
        (result / "metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        result.rename(output)
    print(output / "disparity.npy")


if __name__ == "__main__":
    main()
