"""Recompute per-seed test metrics and optionally audit local timing and image sizes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stablebridge.backbone import sha256_file
from stablebridge.metrics import apply_threshold
from stablebridge.model import EvidenceProbe
from stablebridge.optimization import target_arrays, train_fold_seed
from stablebridge.stereo_datasets import discover_stereo_pairs
from stablebridge.stereo_experiment import (
    DEPTHS, SEEDS, calibrate, load_archive, load_spring_heads, split_groups, summarize,
)
from stablebridge.training import fuse


def audit_seeds(base, dataset, metric):
    manifest = json.loads((base / "model/model.json").read_text())
    data = base / "features.npz"
    for recipe in ("model", "transfer"):
        evaluation = json.loads((base / recipe / "evaluation.json").read_text())
        if sha256_file(data) != evaluation["feature_archive_sha256"]:
            raise ValueError(f"Feature archive differs from the {recipe} evaluation: {data}")
    teacher, features = load_archive(data, dataset, manifest["evidence"]["sha256"])
    split = split_groups(teacher["scene"], 17)
    held = np.concatenate([split["calibration"], split["test"]])
    n_cal = len(split["calibration"])
    results = {}
    for recipe in ("model", "transfer"):
        folder = base / recipe
        outputs = []
        seeds = {}
        for seed in SEEDS:
            predictions = {}
            for depth in DEPTHS:
                path = folder / "heads" / f"depth-{depth}" / f"seed-{seed}.pt"
                saved = torch.load(path, map_location="cpu", weights_only=True)
                model = EvidenceProbe(saved["feature_dim"], saved["width"])
                model.load_state_dict(saved["model"])
                model.eval()
                with torch.inference_mode():
                    predictions[depth] = model(torch.from_numpy(features[depth][held].copy())).numpy()
            output = fuse(predictions[1], predictions[8])
            outputs.append(output)
            threshold = calibrate(teacher, split["calibration"], output[:n_cal])
            actions = apply_threshold(output[n_cal:], threshold)
            report = summarize(teacher, split["test"], actions)
            seeds[str(seed)] = {
                "threshold": threshold,
                "corrupted": report["corrupted"]["metrics"][metric]["routed"]["valid_pixel_mean"],
                "clean": report["clean"]["metrics"][metric]["routed"]["valid_pixel_mean"],
                "corrupted_action_counts": report["corrupted"]["action_counts"],
            }
        with np.load(folder / "heldout_predictions.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(held, saved["row_indices"])
            difference = float(np.max(np.abs(np.mean(outputs, axis=0) - saved["output"])))
        results[recipe] = {"seeds": seeds, "ensemble_max_output_difference": difference}
    return results, (teacher, features, split, manifest)


def audit_training(base, prepared, spring_bundle):
    teacher, features, split, manifest = prepared
    targets = target_arrays(teacher)
    held = np.concatenate([split["calibration"], split["test"]])
    initial = load_spring_heads(spring_bundle, manifest["evidence"]["sha256"], manifest["checkpoint_sha256"])
    results = {}
    for recipe, epochs, lr in (("scratch", 80, 0.001), ("fine_tune", 20, 0.0001)):
        config = SimpleNamespace(device="cpu", width=128, learning_rate=lr, weight_decay=0.001,
                                 train_batch_size=512, epochs=epochs)
        durations = {}
        started = time.perf_counter()
        for depth in DEPTHS:
            for seed in SEEDS:
                tick = time.perf_counter()
                train_fold_seed(feature=features[depth], arrays=targets, train=split["train"], test=held,
                                seed=seed + 100003 * depth, args=config,
                                initialization=initial[(depth, seed)][0] if recipe == "fine_tune" else None)
                durations[f"depth-{depth}/seed-{seed}"] = time.perf_counter() - tick
        results[recipe] = {"six_heads_seconds": time.perf_counter() - started, "head_seconds": durations}
    return results


def local_preparation(base):
    recipe = base / "features.npz.parts/recipe.json"
    archive = base / "features.npz"
    start, end = recipe.stat().st_mtime, archive.stat().st_mtime
    return {"device_recorded": json.loads(recipe.read_text())["device"],
            "recipe_mtime_utc": datetime.fromtimestamp(start, timezone.utc).isoformat(),
            "archive_mtime_utc": datetime.fromtimestamp(end, timezone.utc).isoformat(),
            "mtime_difference_seconds": end - start}


def image_sizes(root):
    pairs = discover_stereo_pairs("kitti2015", root)
    counts = Counter()
    for pair in pairs:
        with Image.open(pair.left) as image:
            counts[image.size[::-1]] += 1
    return {"pairs": len(pairs), "height_width_counts": [
        {"height": h, "width": w, "count": n} for (h, w), n in sorted(counts.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--time-training", action="store_true", help="Retrain all heads without saving them")
    parser.add_argument("--spring-bundle", type=Path, default=Path("weights/model.json"))
    parser.add_argument("--local-preparation-timestamps", action="store_true")
    parser.add_argument("--kitti-root", type=Path, help="Extracted KITTI root with devkit mapping")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    cpuinfo = Path("/proc/cpuinfo")
    cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")), None) if cpuinfo.exists() else platform.processor()
    result = {"audit_environment": {"cpu": cpu, "torch": torch.__version__,
              "torch_intraop_threads": torch.get_num_threads(),
              "thread_environment": {key: os.environ.get(key) for key in
                                     ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
              "datasets": {}}
    for dataset, folder, metric in (("kitti2015", "kitti", "d1_percent"), ("sintel", "sintel", "abs_px")):
        base = Path("runs") / folder
        seeds, prepared = audit_seeds(base, dataset, metric)
        entry = {"metric": metric, "feature_sha256": sha256_file(base / "features.npz"), "seed_audit": seeds}
        if args.time_training:
            entry["training_rerun"] = audit_training(base, prepared, args.spring_bundle)
        if args.local_preparation_timestamps:
            entry["preparation_file_timestamps"] = local_preparation(base)
        result["datasets"][dataset] = entry
    if args.kitti_root:
        result["kitti_image_sizes"] = image_sizes(args.kitti_root)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
