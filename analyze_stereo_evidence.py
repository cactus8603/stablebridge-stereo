"""Reproduce gate, threshold, and severity comparisons from the course-project caches."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_stereo import bootstrap, summarize
from prepare_stereo import CONDITIONS
from stablebridge.backbone import sha256_file, write_json
from stablebridge.metrics import score_config

POLICIES = ("target", "spring", "transfer")


def open_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def scores_by_rule(output):
    config = score_config(output)
    proposal = config["selected"]
    benefit_logit = output[np.arange(len(output)), proposal, 2]
    benefit = 1 / (1 + np.exp(-np.clip(benefit_logit, -30, 30)))
    return proposal + 1, {"benefit_minus_harm": config["score"], "benefit_only": benefit}


def calibrate_threshold(data, rows, proposal, score, metric):
    """Choose a threshold on calibration groups, with the original Abs safeguards."""
    abs_values = data["action_abs_px"][rows]
    d1 = data["action_d1_percent"][rows]
    weights = data["valid_pixels"][rows]
    row = np.arange(len(rows))
    native = data["condition"][rows] == "clean"
    corrupted = ~native
    condition, family, scene = (data[key][rows] for key in ("condition", "family", "scene"))
    group_masks = [corrupted & (scene == name) for name in np.unique(scene)]
    family_masks = [corrupted & (family == name) for name in np.unique(family[corrupted])]
    type_masks = [corrupted & (condition == name) for name in np.unique(condition[corrupted])]
    abs_base = abs_values[:, 0]
    d1_gain = d1[:, 0] - d1[row, proposal]
    threshold = 2.0  # A finite value above both score ranges for the identity policy.
    incumbent = (0., 0., 0, 0)
    for candidate in np.unique(score):
        accepted = score >= candidate
        action = np.where(accepted, proposal, 0)
        gain = abs_base - abs_values[row, action]
        if gain[native].sum() < -0.002 * abs_base[native].sum():
            continue
        if any(gain[mask].sum() < 0 for mask in family_masks):
            continue
        if any(gain[mask].sum() < -0.005 * abs_base[mask].sum() for mask in group_masks):
            continue
        relative_gain = [gain[mask].sum() / abs_base[mask].sum()
                         for mask in type_masks if abs_base[mask].sum() > 0]
        objective = (np.sum(weights[corrupted] * d1_gain[corrupted] * accepted[corrupted])
                     if metric == "d1_percent" else gain[corrupted].sum())
        key = (float(objective), float(np.mean(relative_gain)) if relative_gain else 0.,
               -np.count_nonzero(gain[corrupted] < -0.001), -np.count_nonzero(accepted))
        if key > incumbent:
            threshold, incumbent = float(candidate), key
    return threshold


def at_threshold(proposal, score, threshold):
    return np.where(score >= threshold, proposal, 0)


def rank_curve(data, rows, proposals, scores, metric):
    """Compare the same proposals at each matched test intervention count."""
    order = np.argsort(-scores, kind="stable")
    chosen = proposals[order]
    ordered = rows[order]
    weights = data["valid_pixels"][ordered].astype(float)
    values = data[f"action_{metric}"][ordered]
    before = np.average(values[:, 0], weights=weights)
    delta = values[np.arange(len(rows)), chosen] - values[:, 0]
    abs_values = data["action_abs_px"][ordered]
    harm = abs_values[np.arange(len(rows)), chosen] - abs_values[:, 0] > .001
    return {
        "count": list(range(len(rows) + 1)),
        "coverage_pct": (100 * np.arange(len(rows) + 1) / len(rows)).tolist(),
        "test_error": np.r_[before, before + np.cumsum(weights * delta) / weights.sum()].tolist(),
        "harmed_count": np.r_[0, np.cumsum(harm)].tolist(),
        "harm_pct_among_changed": [None, *(100 * np.cumsum(harm) / np.arange(1, len(rows) + 1)).tolist()],
    }


def run_gate(data, heldout, original, metric):
    row_indices = heldout["row_indices"]
    calibration = heldout["split"] == "calibration"
    test = heldout["split"] == "test"
    if np.any(calibration & test) or not np.all(calibration | test):
        raise ValueError("Unexpected held-out split")
    cal_rows = row_indices[calibration]
    assert set(data["scene"][cal_rows]).isdisjoint(data["scene"][row_indices[test]])
    proposal, scores = scores_by_rule(heldout["output"])
    native = data["condition"][row_indices] == "clean"
    corrupt = test & ~native
    primary_rule = "benefit_minus_harm"
    report = {"headline_metric": metric, "fixed_policies": {}, "matched_test_coverage": {}}

    for rule, score in scores.items():
        threshold = calibrate_threshold(data, cal_rows, proposal[calibration], score[calibration], "abs_px")
        action = at_threshold(proposal, score, threshold)
        fixed = {
            "threshold": threshold,
            "calibration_native": summarize(data, row_indices[calibration & native],
                                            {rule: action[calibration & native]}),
            "calibration_corrupted": summarize(data, row_indices[calibration & ~native],
                                               {rule: action[calibration & ~native]}),
            "test_native": summarize(data, row_indices[test & native], {rule: action[test & native]}),
            "test_corrupted": summarize(data, row_indices[corrupt], {rule: action[corrupt]}),
            "corrupted_delta": bootstrap(data, row_indices[corrupt], action[corrupt], metric),
        }
        report["fixed_policies"][rule] = fixed
        report["matched_test_coverage"][rule] = rank_curve(
            data, row_indices[corrupt], proposal[corrupt], score[corrupt], metric
        )
        if rule == primary_rule:
            np.testing.assert_array_equal(action, heldout["action"])
            np.testing.assert_allclose(threshold, original["threshold"], atol=1e-7, rtol=0)

    target_count = int(np.count_nonzero(heldout["action"][corrupt]))
    report["target_test_count"] = target_count
    report["test_corrupted_rows"] = int(corrupt.sum())
    report["coverage_note"] = (
        "Test-set ranks at matched modification counts are retrospective diagnostics. "
        "Fixed operating points are calibrated on separate groups with the same Abs safeguards."
    )
    if metric == "d1_percent":
        score = scores[primary_rule]
        threshold = calibrate_threshold(data, cal_rows, proposal[calibration], score[calibration], metric)
        d1_action = at_threshold(proposal, score, threshold)
        report["d1_recalibration"] = {
            "threshold": threshold,
            "calibration_native": summarize(data, row_indices[calibration & native],
                                            {"d1_threshold": d1_action[calibration & native]}),
            "calibration_corrupted": summarize(data, row_indices[calibration & ~native],
                                               {"d1_threshold": d1_action[calibration & ~native]}),
            "test_native": summarize(data, row_indices[test & native],
                                     {"d1_threshold": d1_action[test & native]}),
            "test_corrupted": summarize(data, row_indices[corrupt],
                                        {"d1_threshold": d1_action[corrupt]}),
            "corrupted_delta": bootstrap(data, row_indices[corrupt], d1_action[corrupt], metric),
            "cropped_gt_d1_oracle": summarize(
                data, row_indices[corrupt],
                {"gt_d1_oracle": data["action_d1_percent"][row_indices[corrupt]].argmin(axis=1)},
            ),
        }
    return report


def verify_actions_at_level_two(heldout, transfer):
    target_test = heldout["split"] == "test"
    transfer_test = transfer["split"] == "test"
    for key in ("row_indices", "sample_id", "scene", "condition"):
        np.testing.assert_array_equal(heldout[key][target_test], transfer[key][transfer_test])
    np.testing.assert_array_equal(heldout["row_indices"][target_test], heldout["spring_test_row_indices"])
    return (
        target_test,
        {
            "target": heldout["action"][target_test],
            "spring": heldout["spring_test_action"],
            "transfer": transfer["action"][transfer_test],
        },
    )


def run_severity(run, data, heldout, metric):
    stress = open_npz(run / "evidence/severity.npz")
    transfer = open_npz(run / "transfer/heldout_predictions.npz")
    test, actions = verify_actions_at_level_two(heldout, transfer)
    selected = heldout["row_indices"][test]
    corrupt = data["condition"][selected] != "clean"
    rows = selected[corrupt]
    np.testing.assert_array_equal(data["severity"][rows], np.full(len(rows), 2))
    count = len(rows)

    def keys(columns, mask):
        return list(zip(*(columns[key][mask].tolist() for key in ("sample_id", "scene", "condition"))))

    reference_keys = keys(data, rows)
    expected = dict(zip(reference_keys, data["valid_pixels"][rows].tolist(), strict=True))
    assert len(expected) == count
    assert set(stress["severity"]) == {1, 3}
    for severity in (1, 3):
        mask = stress["severity"] == severity
        observed = dict(zip(keys(stress, mask), stress["valid_pixels"][mask].tolist(), strict=True))
        if observed != expected or mask.sum() != count:
            raise ValueError("Severity levels differ in pair, condition, or valid pixel count")
    if not np.array_equal(data["dataset"], stress["dataset"]):
        raise ValueError("Severity archive has a different dataset")
    fields = ["sample_id", "scene", "condition", "severity", "valid_pixels", "action_abs_px",
              "action_over_1px_percent", "action_d1_percent"]
    pooled = {name: np.concatenate([data[name][rows], stress[name]]) for name in fields}
    policies = {name: np.concatenate([actions[name][corrupt], stress[f"action_{name}"]]) for name in POLICIES}
    policies["raw"] = np.zeros(len(pooled["scene"]), dtype=np.int64)
    policies["fixed_denoise"] = np.ones(len(pooled["scene"]), dtype=np.int64)
    result = {"headline_metric": metric, "levels": {}}
    passes = np.asarray([name.partition("/")[0] for name in pooled["sample_id"]])

    for severity in (1, 2, 3):
        level = pooled["severity"] == severity
        level_rows = np.flatnonzero(level)
        subsets = {"pooled": level}
        subsets.update({name: level & (pooled["condition"] == name) for name in CONDITIONS})
        if str(data["dataset"].item()) == "sintel":
            subsets.update({f"render_{name}": level & (passes == name) for name in ("clean", "final")})
        result["levels"][str(severity)] = {
            "subsets": {name: summarize(pooled, np.flatnonzero(mask),
                                       {k: action[mask] for k, action in policies.items()})
                        for name, mask in subsets.items()},
            "paired_group_ci": {name: bootstrap(pooled, level_rows, policies[name][level], metric)
                                for name in POLICIES},
        }
    return result


def analyze(run, offline_only):
    destination = run / "evidence"
    destination.mkdir(exist_ok=True)
    data_path = run / "features.npz"
    prediction_path = run / "model/heldout_predictions.npz"
    data, heldout = open_npz(data_path), open_npz(prediction_path)
    original = json.loads((run / "model/evaluation.json").read_text(encoding="utf-8"))
    np.testing.assert_equal(original["feature_archive_sha256"], sha256_file(data_path))
    for key in ("sample_id", "scene", "condition"):
        np.testing.assert_array_equal(data[key][heldout["row_indices"]], heldout[key])
    dataset = original["dataset"]
    metric = "d1_percent" if dataset == "kitti2015" else "abs_px"
    report = run_gate(data, heldout, original, metric)
    write_json(destination / "gate.json", report)
    print(destination / "gate.json")
    if not offline_only:
        write_json(destination / "severity_summary.json", run_severity(run, data, heldout, metric))
        print(destination / "severity_summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--offline-only", action="store_true", help="Generate gate analysis without the severity cache")
    args = parser.parse_args()
    for run in args.runs:
        analyze(run, args.offline_only)
