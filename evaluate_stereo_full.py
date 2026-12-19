"""Compare cached center evaluations with native full images on fixed held-out pairs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import PIL
import torch

from analyze_stereo_evidence import open_npz
from predict_stereo import predict_tiled
from prepare_stereo import CONDITIONS, input_signature, seed_for
from stablebridge.backbone import DEFAULT_CHECKPOINT, EXPECTED_CHECKPOINT_SHA256, CroCoStereoAdapter, sha256_file
from stablebridge.backbone import validate_prediction, write_json
from stablebridge.corruptions import corrupt_stereo
from stablebridge.data import compute_metrics
from stablebridge.paths import writable_output
from stablebridge.router import StableBridgeRouter
from stablebridge.stereo_datasets import discover_stereo_pairs, load_stereo_pair

METRICS = ("abs_px", "over_1px_percent", "d1_percent")


def select_pairs(held, dataset, split):
    """Choose the lower middle frame of each group by sorted ID, keeping both Sintel passes."""
    source_ids = defaultdict(lambda: defaultdict(set))
    for scene, sample, condition, membership in zip(
        held["scene"], held["sample_id"], held["condition"], held["split"], strict=True
    ):
        if membership == split and condition == "clean":
            sample = str(sample)
            frame = sample.partition("/")[2] if dataset == "sintel" else sample
            source_ids[str(scene)][frame].add(sample)
    chosen_ids = []
    for _, frames in sorted(source_ids.items()):
        middle = sorted(frames)[(len(frames) - 1) // 2]
        ids = frames[middle]
        if dataset == "sintel" and {key.partition("/")[0] for key in ids} != {"clean", "final"}:
            raise ValueError(f"Expected both passes for {middle}")
        chosen_ids.extend(sorted(ids))
    if not chosen_ids:
        raise ValueError("No eligible held-out pairs")
    return chosen_ids


def measure(left, right, adapter, target, valid):
    disparity = predict_tiled(left, right, adapter)[0, 0].float().cpu().numpy()
    validate_prediction(disparity)
    return compute_metrics(disparity, target, valid)


def evaluate_pair(pair, adapter, router, cache, held_positions):
    left, right, disparity, valid = load_stereo_pair(pair)
    captured = []
    for condition in ("clean", *CONDITIONS):
        index, center_action = held_positions[(pair.sample_id, condition)]
        severity = int(cache["severity"][index])
        a, b = left, right
        if condition != "clean":
            rendered = corrupt_stereo(left, right, condition, severity=severity,
                                      seed=seed_for(pair.dataset, pair.sample_id, condition, severity))
            a, b = rendered.left, rendered.right
        raw = measure(a, b, adapter, disparity, valid)
        route = router.route(a, b)
        selected = measure(*route.selected_pair, adapter, disparity, valid) if route.action else raw
        if raw["valid_pixels"] != selected["valid_pixels"]:
            raise ValueError("The tested methods must use identical pixels")
        center = {
            "action": center_action,
            "valid_pixels": int(cache["valid_pixels"][index]),
            "croco": {key: float(cache[f"action_{key}"][index, 0]) for key in METRICS},
            "selector": {key: float(cache[f"action_{key}"][index, center_action]) for key in METRICS},
        }
        captured.append({
            "scene": pair.scene, "sample_id": pair.sample_id, "pass_name": pair.pass_name,
            "condition": condition, "severity": severity, "center": center,
            "full": {
                "action": route.action, "crop_votes": route.diagnostics["tile_actions"],
                "valid_pixels": raw["valid_pixels"],
                "croco": {key: raw[key] for key in METRICS},
                "selector": {key: selected[key] for key in METRICS},
            },
        })
    return captured


def summarize(rows, scope):
    values = [item[scope] for item in rows]
    weights = np.array([entry["valid_pixels"] for entry in values])
    metrics = {}
    for key in METRICS:
        raw = np.array([entry["croco"][key] for entry in values])
        selected = np.array([entry["selector"][key] for entry in values])
        a, b = (float(np.average(vector, weights=weights)) for vector in (raw, selected))
        metrics[key] = {"croco": a, "selector": b, "reduction": a - b}
    harmed_abs = sum(entry["selector"]["abs_px"] - entry["croco"]["abs_px"] > .001 for entry in values)
    return {"rows": len(rows), "valid_pixels": int(weights.sum()), "metrics": metrics,
            "changed": sum(entry["action"] != 0 for entry in values), "harmed_abs": int(harmed_abs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--kitti-mapping", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    run = args.run.resolve()
    destination = writable_output(run / "full_frame")
    shards = destination / "parts"
    shards.mkdir(parents=True, exist_ok=True)
    data_path = run / "features.npz"
    held_path = run / "model/heldout_predictions.npz"
    weights_path = run / "model/model.json"
    expected = json.loads((run / "model/evaluation.json").read_text())
    if expected["feature_archive_sha256"] != sha256_file(data_path):
        raise ValueError("Feature archive differs from the original evaluation")
    cache, held = open_npz(data_path), open_npz(held_path)
    for field in ("sample_id", "scene", "condition"):
        np.testing.assert_array_equal(cache[field][held["row_indices"]], held[field])
    dataset = expected["dataset"]
    ids = select_pairs(held, dataset, "test")
    lookup = {pair.sample_id: pair for pair in discover_stereo_pairs(dataset, args.root, kitti_mapping=args.kitti_mapping)}
    pairs = [lookup[sample] for sample in ids]
    if set(pair.scene for pair in pairs) != set(expected["groups"]["test"]):
        raise ValueError("The sampled groups differ from the published test split")
    test = held["split"] == "test"
    positions = {(str(sample), str(condition)): (int(index), int(action))
                 for sample, condition, index, action in zip(held["sample_id"][test], held["condition"][test],
                       held["row_indices"][test], held["action"][test], strict=True)}

    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    source_root = Path(__file__).resolve().parent
    contract = {
        "dataset": dataset, "selected_ids": ids, "input_signature": input_signature(pairs),
        "feature_archive_sha256": expected["feature_archive_sha256"], "heldout_sha256": sha256_file(held_path),
        "bundle_sha256": sha256_file(weights_path),
        "versions": {"device": device_name, "torch": torch.__version__, "opencv": cv2.__version__,
                     "numpy": np.__version__, "pillow": PIL.__version__},
        "source": {name: sha256_file(source_root / name) for name in (
            "evaluate_stereo_full.py", "predict_stereo.py", "prepare_stereo.py", "stablebridge/router.py",
            "stablebridge/corruptions.py", "stablebridge/stereo_datasets.py", "vendor/croco/stereoflow/engine.py")},
    }
    recipe = destination / "recipe.json"
    if recipe.exists() and json.loads(recipe.read_text()) != contract:
        raise ValueError("Full-frame inputs changed. Keep this output and use a fresh run path.")
    write_json(recipe, contract)

    adapter = CroCoStereoAdapter(checkpoint=args.checkpoint, device=args.device)
    router = StableBridgeRouter(adapter.model, bundle_path=weights_path, device=device,
                                crop=adapter.crop, overlap=adapter.tile_overlap)
    if router.bundle["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Selector and matcher checkpoint differ")
    observations = []
    for i, pair in enumerate(pairs, start=1):
        part = shards / f"{i:02}.json"
        if not part.exists():
            write_json(part, evaluate_pair(pair, adapter, router, cache, positions))
        observations.extend(json.loads(part.read_text()))
        print(f"{dataset} full frame {i}/{len(pairs)}: {pair.sample_id}", flush=True)

    subsets = {
        "native": [row for row in observations if row["condition"] == "clean"],
        "corrupted": [row for row in observations if row["condition"] != "clean"],
    }
    subsets.update({condition: [row for row in observations if row["condition"] == condition]
                    for condition in CONDITIONS})
    if dataset == "sintel":
        subsets.update({f"{render}/{subset}": [row for row in rows if row["pass_name"] == render]
                        for subset, rows in tuple(subsets.items()) for render in ("clean", "final")})
    write_json(destination / "results.json", {
        "dataset": dataset, "sampling": "lower middle cached test frame by ID per group; matched Sintel passes",
        "metrics": "pixel-weighted within each evaluation area; severity 2",
        "tiling": {"crop": list(adapter.crop), "overlap": adapter.tile_overlap,
                   "confidence": adapter.tile_conf_mode, "reference": "left"},
        "selected_ids": ids, "groups": sorted({pair.scene for pair in pairs}),
        "subsets": {name: {scope: summarize(rows, scope) for scope in ("center", "full")}
                    for name, rows in subsets.items()},
        "rows": observations,
    })
    print(destination / "results.json")


if __name__ == "__main__":
    main()
