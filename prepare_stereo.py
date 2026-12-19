"""Build center-crop CroCo features and three treatment outcomes from labeled stereo pairs."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import PIL
import torch

from stablebridge.backbone import CroCoStereoAdapter, DEFAULT_CHECKPOINT, EXPECTED_CHECKPOINT_SHA256, sha256_file
from stablebridge.corruptions import CORRUPTION_SPECS, corrupt_stereo
from stablebridge.data import compute_metrics
from stablebridge.model import StereoEvidence
from stablebridge.paths import checkpoint_path, writable_output
from stablebridge.router import tile_features
from stablebridge.stereo_datasets import center_crop_bounds, discover_stereo_pairs, load_stereo_pair
from stablebridge.treatments import core3_candidates_uint8, normalize_uint8_rgb

CROP = (352, 704)
# Photometric corruptions preserve disparity and can be generated without labels.
CONDITIONS = ("gaussian_noise", "impulse_noise", "gaussian_blur", "jpeg_compression")
OUTCOMES = ("abs_px", "over_1px_percent", "d1_percent")


def sample_sequences(pairs, frames):
    """Take uniformly spaced frames with identical indices in the two rendering passes."""
    if frames == 0:
        return pairs
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair.scene, pair.pass_name].append(pair)
    selected = []
    for group in groups.values():
        count = min(frames, len(group))
        # One point at the middle of each equal-duration segment.
        selected.extend(group[(2 * j + 1) * len(group) // (2 * count)] for j in range(count))
    return selected


def seed_for(dataset, pair_id, condition, severity):
    # Give both Sintel rendering passes the same noise realization for a frame.
    if dataset == "sintel":
        pair_id = pair_id.split("/", 1)[1]
    key = f"{dataset}/{pair_id}/{condition}/{severity}/17".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def save_npz(path, arrays):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temp = Path(handle.name)
        try:
            np.savez_compressed(handle, **arrays)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def stack_rows(rows):
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


@torch.inference_mode()
def score_crop(model, evidence, left, right, disparity, valid, device):
    y, x = center_crop_bounds(left.shape, CROP)
    region = np.s_[y:y + CROP[0], x:x + CROP[1]]
    candidates = core3_candidates_uint8(left, right)
    target, mask = disparity[region], valid[region]
    scores = []
    for a, b in candidates:
        pred = model(normalize_uint8_rgb(a[region]).to(device), normalize_uint8_rgb(b[region]).to(device))
        value = pred[0, 0].float().cpu().numpy()
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite CroCo disparity in center crop")
        scores.append(compute_metrics(value, target, mask))
    f1, f8 = tile_features(model, evidence, candidates, ((y, x),), CROP, device)
    row = {"features1": f1[0].float().cpu().numpy(), "features8": f8[0].float().cpu().numpy(),
           "valid_pixels": scores[0]["valid_pixels"]}
    for metric in OUTCOMES:
        row[f"action_{metric}"] = np.array([s[metric] for s in scores], dtype=np.float64)
    return row


def pair_rows(pair, conditions, severities, model, evidence, device):
    left, right, disparity, valid = load_stereo_pair(pair)
    rows = []
    variants = [("clean", 0)] + [(c, s) for c in conditions for s in severities]
    for condition, severity in variants:
        a, b = left, right
        seed = seed_for(pair.dataset, pair.sample_id, condition, severity)
        family = "clean"
        if condition != "clean":
            result = corrupt_stereo(left, right, condition, severity=severity, seed=seed)
            a, b = result.left, result.right
            family = CORRUPTION_SPECS[condition].family
        row = score_crop(model, evidence, a, b, disparity, valid, device)
        rows.append(dict(row, sample_id=pair.sample_id, scene=pair.scene, condition=condition,
                         family=family, severity=severity, seed=seed))
    return stack_rows(rows)


def input_signature(pairs):
    digest = hashlib.sha256()
    for pair in pairs:
        digest.update(repr((pair.sample_id, pair.scene)).encode())
        for path in (pair.left, pair.right, pair.disparity, pair.occlusions, pair.outofframe):
            if path is not None:
                stat = path.stat()
                digest.update(repr((str(path.resolve()), stat.st_size, stat.st_mtime_ns)).encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("kitti2015", "sintel"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--evidence", type=Path, default=checkpoint_path("fixed-evidence.pt"))
    parser.add_argument("--kitti-mapping", type=Path)
    parser.add_argument("--sintel-frames", type=int, default=4, help="Frames per sequence per pass; 0 uses all")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--severities", nargs="+", type=int, choices=(1, 2, 3), default=[2])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.sintel_frames < 0 or len(set(args.conditions)) != len(args.conditions) or len(set(args.severities)) != len(args.severities):
        parser.error("Frame count must be nonnegative and conditions and severities must be unique")
    pairs = discover_stereo_pairs(args.dataset, args.root, kitti_mapping=args.kitti_mapping)
    if args.dataset == "sintel":
        pairs = sample_sequences(pairs, args.sintel_frames)
    output = writable_output(args.output)
    cache = output.parent / (output.name + ".parts")
    cache.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    evidence_hash = sha256_file(args.evidence)
    code_root = Path(__file__).resolve().parent
    recipe_files = [Path(__file__), *(code_root / "stablebridge" / (name + ".py") for name in
                    ("backbone", "corruptions", "data", "model", "router", "stereo_datasets", "treatments"))]
    contract = {"dataset": args.dataset, "input_signature": input_signature(pairs),
                "pairs": len(pairs), "conditions": args.conditions, "severities": args.severities,
                "crop": list(CROP), "evidence_sha256": evidence_hash, "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                "device": device_name, "torch": torch.__version__, "opencv": cv2.__version__,
                "numpy": np.__version__, "pillow": PIL.__version__,
                "source": {p.name: sha256_file(p) for p in recipe_files}}
    contract_file = cache / "recipe.json"
    if contract_file.exists():
        if json.loads(contract_file.read_text()) != contract:
            raise ValueError(f"Inputs or recipe changed. Use a new output path instead of {output}")
        if output.exists():
            print(f"Prepared archive already exists: {output}")
            return
    else:
        if output.exists():
            raise FileExistsError(output)
        contract_file.write_text(json.dumps(contract, indent=2))
    model = CroCoStereoAdapter(checkpoint=args.checkpoint, device=args.device).model.requires_grad_(False)
    saved = torch.load(args.evidence, map_location="cpu", weights_only=True)
    evidence = StereoEvidence(projection_dim=saved["projection_dim"])
    evidence.load_state_dict(saved["model"])
    evidence.to(device).eval().requires_grad_(False)
    parts = []
    for i, pair in enumerate(pairs):
        part = cache / f"{i:06d}.npz"
        if not part.exists():
            rows = pair_rows(pair, args.conditions, args.severities, model, evidence, device)
            save_npz(part, rows)
        parts.append(part)
        if i == 0 or (i + 1) % 10 == 0:
            print(f"{args.dataset}: {i + 1}/{len(pairs)} pairs", flush=True)
    columns = defaultdict(list)
    for part in parts:
        with np.load(part, allow_pickle=False) as rows:
            for key in rows.files:
                columns[key].append(rows[key])
    arrays = {key: np.concatenate(values) for key, values in columns.items()}
    arrays.update(dataset=args.dataset, evidence_sha256=evidence_hash, checkpoint_sha256=EXPECTED_CHECKPOINT_SHA256)
    save_npz(output, arrays)
    print(f"Saved {len(arrays['scene'])} observations: {output}", flush=True)


if __name__ == "__main__":
    main()
