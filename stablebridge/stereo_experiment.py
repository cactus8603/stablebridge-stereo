"""Group-held-out center-crop evaluation for dataset-specific stereo selectors."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from .backbone import EXPECTED_CHECKPOINT_SHA256, sha256_file
from .metrics import apply_threshold, score_config
from .model import EvidenceProbe
from .optimization import target_arrays, train_fold_seed
from .paths import writable_output
from .training import fuse


OUTCOMES = ("action_abs_px", "action_over_1px_percent", "action_d1_percent")
DEPTHS = (1, 8)
SEEDS = (17, 43, 89)


def load_archive(path, dataset, evidence_hash):
    with np.load(path, allow_pickle=False) as archive:
        if archive["dataset"].item() != dataset:
            raise ValueError("Selected dataset does not match the feature archive")
        if archive["evidence_sha256"].item() != evidence_hash:
            raise ValueError("Fixed evidence does not match the prepared feature archive")
        keys = ("sample_id", "scene", "condition", "family", "valid_pixels", "checkpoint_sha256", *OUTCOMES)
        data = {key: archive[key] for key in keys}
        for key in ("severity", "grouping"):
            if key in archive:
                data[key] = archive[key]
        features = {d: archive[f"features{d}"].astype(np.float32) for d in DEPTHS}
    n = len(data["scene"])
    checkpoint_hash = str(data["checkpoint_sha256"].item())
    if len(checkpoint_hash) != 64 or any(digit not in "0123456789abcdef" for digit in checkpoint_hash):
        raise ValueError("Missing or invalid frozen checkpoint digest")
    for key in ("scene", "sample_id", "condition", "family"):
        values = data[key]
        if values.shape != (n,) or values.dtype.kind not in "US" or np.any(values.astype(str) == ""):
            raise ValueError(f"Invalid {key} metadata")
        data[key] = values.astype(str)
    for key in OUTCOMES:
        values = data[key]
        if values.shape != (n, 3) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid three-action outcome array: {key}")
        if key.endswith("percent") and (values > 100).any():
            raise ValueError(f"Invalid percentage: {key}")
    pixels = data["valid_pixels"]
    if pixels.shape != (n,) or pixels.dtype.kind not in "iu" or (pixels <= 0).any():
        raise ValueError("Each crop must have a positive valid pixel count")
    if any(v.shape != (n, 3, 227) or not np.isfinite(v).all() for v in features.values()):
        raise ValueError("Expected finite 3 x 227 evidence at each encoder depth")
    samples = {}
    for group, sample in zip(data["scene"], data["sample_id"]):
        if samples.setdefault(sample, group) != group:
            raise ValueError(f"Sample {sample} occurs in multiple groups")
    for group in np.unique(data["scene"]):
        clean = data["condition"][data["scene"] == group] == "clean"
        if not clean.any() or clean.all():
            raise ValueError(f"Group {group} needs both clean and corrupted observations")
    data["gain_abs_px"] = data["action_abs_px"][:, :1] - data["action_abs_px"]
    return data, features


def split_groups(scene, seed):
    """Allocate entire sorted groups via a seeded shuffle, rounding holdouts to 20% each."""
    groups = np.unique(scene)
    if len(groups) < 3:
        raise ValueError("Need at least three groups for separate training, calibration and test")
    shuffled = np.random.default_rng(seed).permutation(groups)
    count = max(1, round(0.2 * len(groups)))
    subsets = {"train": shuffled[2 * count:], "calibration": shuffled[count:2 * count], "test": shuffled[:count]}
    return {key: np.flatnonzero(np.isin(scene, group)) for key, group in subsets.items()}


def calibrate(data, rows, output):
    """Evaluate actual >= thresholds on calibration groups, including indivisible score ties."""
    scores = score_config(output)["score"]
    order = np.sort(scores)[::-1]
    counts = np.unique(np.rint(np.linspace(1, len(scores), min(400, len(scores)))).astype(int))
    # 2 exceeds the entire sigmoid-difference range; this is a portable identity policy.
    threshold, best = 2.0, (0.0, 0.0, 0, 0)
    gain_matrix = data["gain_abs_px"][rows].astype(np.float64)
    base = data["action_abs_px"][rows, 0].astype(np.float64)
    clean = data["condition"][rows] == "clean"
    corrupt = ~clean

    def masks(key):
        values = data[key][rows]
        return [corrupt & (values == item) for item in np.unique(values[corrupt])]

    family, group, condition = (masks(key) for key in ("family", "scene", "condition"))
    for candidate in np.unique(order[counts - 1]):
        actions = apply_threshold(output, candidate)
        gain = gain_matrix[np.arange(len(rows)), actions]
        # Use additive inequalities to handle even a perfect, zero-error baseline.
        if gain[clean].sum() < -0.002 * base[clean].sum():
            continue
        if any(gain[m].sum() < 0 for m in family):
            continue
        if any(gain[m].sum() < -0.005 * base[m].sum() for m in group):
            continue
        relative = [gain[m].sum() / base[m].sum() for m in condition if base[m].sum() > 0]
        key = (gain[corrupt].sum(), float(np.mean(relative)) if relative else 0.0,
               -np.count_nonzero(gain[corrupt] < -0.001), -np.count_nonzero(actions))
        if key > best:
            threshold, best = float(candidate), key
    return threshold


def summarize(data, rows, actions):
    clean = data["condition"][rows] == "clean"
    report = {}
    for name, mask in (("clean", clean), ("corrupted", ~clean)):
        selected, action = rows[mask], actions[mask]
        weights = data["valid_pixels"][selected]
        changed = action != 0
        harmed = data["gain_abs_px"][selected, action] < -0.001
        metrics = {}
        for field in OUTCOMES:
            observed = data[field][selected]
            values = (observed[:, 0], observed[np.arange(len(selected)), action])
            metrics[field.removeprefix("action_")] = {
                tag: {"crop_mean": float(column.mean(dtype=np.float64)),
                      "valid_pixel_mean": float(np.average(column.astype(np.float64), weights=weights))}
                for tag, column in zip(("unchanged", "routed"), values)
            }
        abs_means = metrics["abs_px"]
        baseline = abs_means["unchanged"]["crop_mean"]
        report[name] = {
            "crops": len(selected), "valid_pixels": int(weights.sum()),
            "action_counts": np.bincount(action, minlength=3).tolist(),
            "harmful_changed": int((changed & harmed).sum()),
            "harm_percent_of_changed": float(100 * harmed[changed].mean()) if changed.any() else None,
            "crop_abs_reduction_percent": 100 * (1 - abs_means["routed"]["crop_mean"] / baseline) if baseline else None,
            "metrics": metrics,
        }
    return report


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_spring_heads(path, evidence_hash, checkpoint_hash):
    """Verify release identity and artifacts before allowing transfer initialization."""
    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("method_id") != "croco-stablebridge-final":
        raise ValueError("Expected the released Spring selector manifest")
    if manifest["evidence"]["sha256"] != evidence_hash:
        raise ValueError("Spring and target features use different evidence modules")
    if manifest.get("checkpoint_sha256", EXPECTED_CHECKPOINT_SHA256) != checkpoint_hash:
        raise ValueError("Spring and target features use different CroCo checkpoints")
    if sha256_file(path.parent / manifest["evidence"]["path"]) != evidence_hash:
        raise ValueError("Spring evidence artifact digest mismatch")
    ids = [(head["depth"], head["seed"]) for head in manifest["heads"]]
    if sorted(ids) != [(depth, seed) for depth in DEPTHS for seed in SEEDS]:
        raise ValueError("Incomplete Spring ensemble")
    loaded = {}
    for head in manifest["heads"]:
        artifact = path.parent / head["path"]
        if sha256_file(artifact) != head["sha256"]:
            raise ValueError(f"Spring head digest mismatch: {artifact}")
        saved = torch.load(artifact, map_location="cpu", weights_only=True)
        actual_seed = head["seed"] + 100003 * head["depth"]
        if head.get("actual_seed") != actual_seed or saved["seed"] != actual_seed:
            raise ValueError("Spring head depth/seed identity mismatch")
        if saved["feature_dim"] != 227 or saved["width"] != 128:
            raise ValueError("Spring head architecture mismatch")
        loaded[(head["depth"], head["seed"])] = (saved, head["sha256"])
    return loaded


def score_spring(path, evidence_hash, checkpoint_hash, features, rows, device):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("method_id") != "croco-stablebridge-final":
        raise ValueError("Expected the released Spring selector manifest")
    if manifest["evidence"]["sha256"] != evidence_hash:
        raise ValueError("Spring and target features use different evidence modules")
    if manifest.get("checkpoint_sha256", EXPECTED_CHECKPOINT_SHA256) != checkpoint_hash:
        raise ValueError("Spring and target features use different CroCo checkpoints")
    # With cached features, load the six scoring heads without a backbone or image decoder.
    heads = {depth: [] for depth in DEPTHS}
    ids = [(head["depth"], head["seed"]) for head in manifest["heads"]]
    if sorted(ids) != [(depth, seed) for depth in DEPTHS for seed in SEEDS]:
        raise ValueError("Incomplete Spring ensemble")
    for head in manifest["heads"]:
        artifact = path.parent / head["path"]
        if sha256_file(artifact) != head["sha256"]:
            raise ValueError(f"Spring head digest mismatch: {artifact}")
        saved = torch.load(artifact, map_location="cpu", weights_only=True)
        model = EvidenceProbe(saved["feature_dim"], saved["width"])
        model.load_state_dict(saved["model"])
        heads[head["depth"]].append(model.to(device).eval())
    scores = {}
    with torch.inference_mode():
        for depth in DEPTHS:
            batches = []
            for start in range(0, len(rows), 512):
                x = torch.as_tensor(features[depth][rows[start:start + 512]], device=device)
                batches.append(torch.stack([head(x) for head in heads[depth]]).mean(dim=0).cpu().numpy())
            scores[depth] = np.concatenate(batches)
    return apply_threshold(fuse(scores[1], scores[8]), manifest["policy"]["threshold"])


def render_pass_report(data, rows, actions):
    passes = np.asarray([value.split("/", 1)[0] for value in data["sample_id"][rows]])
    return {name: summarize(data, rows[passes == name], actions[passes == name])
            for name in np.unique(passes)}


def grouping_label(dataset, scene):
    if dataset == "sintel":
        return "Sintel sequence, shared across rendering passes"
    if all(name.startswith("drive:") for name in scene):
        return "KITTI raw drive"
    if all(name.startswith("pair:") for name in scene):
        return "KITTI benchmark pair; drive overlap unknown"
    raise ValueError("KITTI grouping must use one consistent drive: or pair: protocol")


def run_experiment(dataset, data, evidence, output, device="cuda", epochs=None, split_seed=17,
                   spring_bundle=None, init_spring=None):
    epochs = (20 if init_spring is not None else 80) if epochs is None else epochs
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu for head fitting")
    output = writable_output(output)
    if output.exists():
        raise FileExistsError(f"Choose a new model output directory: {output}")
    evidence_hash = sha256_file(evidence)
    teacher, features = load_archive(data, dataset, evidence_hash)
    grouping = grouping_label(dataset, teacher["scene"])
    checkpoint_hash = str(teacher["checkpoint_sha256"].item())
    split = split_groups(teacher["scene"], split_seed)
    training = split["train"]
    held = np.concatenate((split["calibration"], split["test"]))
    calibration_count = len(split["calibration"])
    targets = target_arrays(teacher)
    spring_actions = None
    if spring_bundle is not None:
        spring_actions = score_spring(spring_bundle, evidence_hash, checkpoint_hash, features, split["test"], device)
    initial_heads = load_spring_heads(init_spring, evidence_hash, checkpoint_hash) if init_spring is not None else {}
    recipe = {"initialization": "Spring release" if init_spring is not None else "random",
              "manifest_sha256": sha256_file(init_spring) if init_spring is not None else None,
              "optimizer": "AdamW", "learning_rate": 0.0001 if init_spring is not None else 0.001,
              "weight_decay": 0.001, "scheduler": "CosineAnnealingLR", "epochs": epochs,
              "batch_size": 512, "gradient_clip_norm": 5.0,
              "fit_subset": "train groups only", "threshold_subset": "calibration groups only",
              "split_seed": split_seed}
    config = SimpleNamespace(device=device, width=128, learning_rate=recipe["learning_rate"], weight_decay=0.001,
                             train_batch_size=512, epochs=epochs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as directory:
        bundle = Path(directory) / "model"
        bundle.mkdir()
        heads, predictions = [], {}
        for depth in DEPTHS:
            scores = []
            for seed in SEEDS:
                path = bundle / "heads" / f"depth-{depth}" / f"seed-{seed}.pt"
                actual_seed = seed + 100003 * depth
                value, parameters = train_fold_seed(feature=features[depth], arrays=targets,
                    train=training, test=held, seed=actual_seed, args=config, checkpoint_path=path,
                    initialization=initial_heads[(depth, seed)][0] if initial_heads else None)
                scores.append(value)
                heads.append({"depth": depth, "seed": seed, "actual_seed": actual_seed,
                              "path": str(path.relative_to(bundle)), "sha256": sha256_file(path),
                              "trainable_parameters": parameters,
                              "initialization_sha256": initial_heads[(depth, seed)][1] if initial_heads else None})
            predictions[depth] = np.mean(scores, axis=0)
        fused = fuse(predictions[1], predictions[8])
        threshold = calibrate(teacher, split["calibration"], fused[:calibration_count])
        actions = apply_threshold(fused, threshold)
        groups = {name: np.unique(teacher["scene"][ix]).tolist() for name, ix in split.items()}
        artifact = bundle / "fixed-evidence.pt"
        shutil.copyfile(evidence, artifact)
        manifest = {"schema_version": 1, "method_id": f"stablebridge-{dataset}",
                    "dataset": dataset, "status": "frozen_development_bundle", "training_rows": len(training),
                    "training_groups": len(groups["train"]), "depths": list(DEPTHS), "seeds": list(SEEDS),
                    "training_recipe": recipe, "feature_dim": 227, "width": config.width, "epochs": epochs, "heads": heads,
                    "evidence": {"path": artifact.name, "sha256": evidence_hash},
                    "policy": {"actions": ["P0", "P1", "P2"], "identity_fallback": True, "selection": "q10",
                               "score": "benefit_minus_harm", "threshold": threshold,
                               "threshold_source": "disjoint calibration groups"}}
        manifest["checkpoint_sha256"] = checkpoint_hash
        write_json(bundle / "model.json", manifest)
        report = {"dataset": dataset, "training_recipe": recipe, "evaluation_unit": "left-reference center crop",
                  "feature_archive_sha256": sha256_file(data), "split_seed": split_seed, "groups": groups,
                  "grouping": grouping,
                  "rows": {name: len(ix) for name, ix in split.items()}, "threshold": threshold,
                  "calibration": summarize(teacher, split["calibration"], actions[:calibration_count]),
                  "test": summarize(teacher, split["test"], actions[calibration_count:])}
        extra = {}
        if dataset == "sintel":
            report["test_by_render_pass"] = render_pass_report(teacher, split["test"], actions[calibration_count:])
        if spring_actions is not None:
            report["spring_zero_shot"] = {
                "manifest_sha256": sha256_file(spring_bundle),
                "test": summarize(teacher, split["test"], spring_actions),
            }
            if dataset == "sintel":
                report["spring_zero_shot"]["test_by_render_pass"] = render_pass_report(teacher, split["test"], spring_actions)
            extra.update(spring_test_row_indices=split["test"], spring_test_action=spring_actions)
        write_json(bundle / "evaluation.json", report)
        np.savez_compressed(bundle / "heldout_predictions.npz", **extra, row_indices=held, output=fused, action=actions,
                            split=np.where(np.arange(len(held)) < calibration_count, "calibration", "test"),
                            sample_id=teacher["sample_id"][held], scene=teacher["scene"][held],
                            condition=teacher["condition"][held])
        bundle.rename(output)
    print(output / "evaluation.json")
