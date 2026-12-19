"""Evaluate the saved stereo selectors at severities 1 and 3 on the same test pairs."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import PIL
import torch

from prepare_stereo import CONDITIONS, input_signature, save_npz, score_crop, seed_for, stack_rows
from stablebridge.backbone import (
    DEFAULT_CHECKPOINT, EXPECTED_CHECKPOINT_SHA256, CroCoStereoAdapter, sha256_file, write_json,
)
from stablebridge.corruptions import corrupt_stereo
from stablebridge.metrics import apply_threshold
from stablebridge.paths import checkpoint_path, writable_output
from stablebridge.router import StableBridgeRouter
from stablebridge.stereo_datasets import discover_stereo_pairs, load_stereo_pair
from stablebridge.training import fuse

LEVELS = (1, 3)


def test_pairs(run, root, kitti_mapping):
    score_file = run / "model/heldout_predictions.npz"
    with np.load(score_file, allow_pickle=False) as archive:
        test = archive["split"] == "test"
        expected = dict(zip(archive["sample_id"][test].tolist(), archive["scene"][test].tolist()))
    evaluation = json.loads((run / "model/evaluation.json").read_text(encoding="utf-8"))
    dataset = evaluation["dataset"]
    pairs = {p.sample_id: p for p in discover_stereo_pairs(dataset, root, kitti_mapping=kitti_mapping)}
    selected = [pairs[sample_id] for sample_id in sorted(expected)]
    if any(expected[p.sample_id] != p.scene for p in selected):
        raise ValueError("Test pair scene assignments differ from saved evaluation")
    if set(expected.values()) != set(evaluation["groups"]["test"]):
        raise ValueError("The samples and saved test groups differ")
    return dataset, selected


@torch.inference_mode()
def actions_from_features(routers, columns, device):
    scores = {}
    inputs = {
        depth: torch.as_tensor(columns[f"features{depth}"], device=device)
        for depth in (1, 8)
    }
    for name, router in routers.items():
        output = {
            depth: torch.stack([head(inputs[depth]) for head in router.heads[depth]]).mean(dim=0).cpu().numpy()
            for depth in inputs
        }
        fused = fuse(output[1], output[8])
        scores[f"action_{name}"] = apply_threshold(fused, float(router.bundle["policy"]["threshold"]))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--kitti-mapping", type=Path)
    parser.add_argument("--spring-bundle", type=Path, default=checkpoint_path("model.json"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    run = args.run.resolve()
    destination = writable_output(run / "evidence")
    destination.mkdir(parents=True, exist_ok=True)
    parts = destination / "severity.parts"
    parts.mkdir(exist_ok=True)
    dataset, pairs = test_pairs(run, args.root, args.kitti_mapping)
    bundles = {
        "target": run / "model/model.json",
        "spring": args.spring_bundle,
        "transfer": run / "transfer/model.json",
    }
    device = torch.device(args.device)
    versions = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__, "pillow": PIL.__version__,
    }
    code_root = Path(__file__).resolve().parent
    source_files = [
        Path(__file__),
        code_root / "prepare_stereo.py",
        *(code_root / f"stablebridge/{name}.py" for name in
          ("backbone", "corruptions", "data", "model", "router", "stereo_datasets", "treatments")),
    ]
    contract = {
        "dataset": dataset, "levels": list(LEVELS), "conditions": list(CONDITIONS),
        "test_predictions_sha256": sha256_file(run / "model/heldout_predictions.npz"),
        "bundles_sha256": {name: sha256_file(path) for name, path in bundles.items()},
        "pairs": len(pairs), "input_signature": input_signature(pairs), "versions": versions,
        "source_sha256": {path.name: sha256_file(path) for path in source_files},
    }
    contract_path = destination / "severity_recipe.json"
    if contract_path.exists() and json.loads(contract_path.read_text(encoding="utf-8")) != contract:
        raise ValueError("Severity evaluation inputs changed. Use a separate output location.")
    write_json(contract_path, contract)
    output_path = destination / "severity.npz"
    if output_path.exists():
        print(f"Severity archive already present: {output_path}")
        return

    adapter = CroCoStereoAdapter(checkpoint=args.checkpoint, device=args.device)
    routers = {
        name: StableBridgeRouter(adapter.model, bundle_path=path, device=device, crop=adapter.crop)
        for name, path in bundles.items()
    }
    identities = {router.bundle["evidence"]["sha256"] for router in routers.values()}
    if len(identities) != 1:
        raise ValueError("The selectors must use the same fixed evidence module")
    if any(routers[name].bundle["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256
           for name in ("target", "transfer")):
        raise ValueError("The target selectors must use the adapter's CroCo checkpoint")

    results = []
    for i, pair in enumerate(pairs, start=1):
        part = parts / f"{i:04d}.npz"
        if not part.exists():
            left, right, disparity, valid = load_stereo_pair(pair)
            rows = []
            for severity in LEVELS:
                for condition in CONDITIONS:
                    seed = seed_for(dataset, pair.sample_id, condition, severity)
                    corrupted = corrupt_stereo(left, right, condition, severity=severity, seed=seed)
                    row = score_crop(adapter.model, routers["target"].evidence, corrupted.left,
                                     corrupted.right, disparity, valid, device)
                    rows.append(dict(row, sample_id=pair.sample_id, scene=pair.scene, severity=severity,
                                     condition=condition, seed=seed))
            columns = stack_rows(rows)
            columns.update(actions_from_features(routers, columns, device))
            for depth in (1, 8):
                del columns[f"features{depth}"]
            save_npz(part, columns)
        with np.load(part, allow_pickle=False) as archive:
            results.append(dict(archive))
        if i % 5 == 0 or i == len(pairs):
            print(f"{dataset} severe/mild test: {i}/{len(pairs)}", flush=True)

    columns = {key: np.concatenate([part[key] for part in results]) for key in results[0]}
    save_npz(output_path, dict(columns, dataset=np.asarray(dataset)))
    print(f"Saved severity results: {output_path}", flush=True)


if __name__ == "__main__":
    main()
