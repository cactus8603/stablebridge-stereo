"""Compare the released Spring crop results with the target-dataset holdouts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_stereo_evidence import open_npz
from prepare_stereo import CONDITIONS
from stablebridge.backbone import write_json
from stablebridge.metrics import score_config
from stablebridge.training import load_data, load_evaluation


def headlines(teacher, output, action, folds):
    """Reproduce Spring's per-fold matching of interventions across all inputs."""
    row = np.arange(len(action))
    abs_values = teacher["action_abs_px"]
    native = teacher["condition"] == "clean"
    proposal = score_config(output)["selected"]
    benefit = output[row, proposal, 2]
    matched = np.zeros_like(action)
    for fold in np.unique(folds):
        indices = np.flatnonzero(folds == fold)
        count = np.count_nonzero(action[indices])
        chosen = indices[np.argsort(-benefit[indices], kind="stable")[:count]]
        matched[chosen] = proposal[chosen] + 1
        assert np.count_nonzero(matched[indices]) == count

    record = {}
    for label, policy in [("selector", action), ("matched_benefit_only", matched)]:
        corrupt = ~native
        harmful = abs_values[row, policy] - abs_values[:, 0] > 0.001
        record[label] = {
            "native_modified": int(np.count_nonzero(policy[native])),
            "corrupted_modified": int(np.count_nonzero(policy[corrupt])),
            "corrupted_harmed": int(np.count_nonzero(harmful[corrupt])),
        }
    record["all_conditions_and_severities"] = summarize(teacher, np.flatnonzero(~native), action[~native])
    record["native"] = summarize(teacher, np.flatnonzero(native), action[native])
    return record


def summarize(data, rows, actions):
    values = data["action_abs_px"][rows]
    before = float(values[:, 0].mean(dtype=np.float64))
    after = float(values[np.arange(len(rows)), actions].mean(dtype=np.float64))
    return {
        "crops": len(rows),
        "crop_mean_abs_raw": before,
        "crop_mean_abs_routed": after,
        "relative_reduction_pct": 100 * (before - after) / before,
    }


def common_conditions(data, rows, actions):
    conditions = data["condition"][rows]
    severity = data["severity"][rows]
    middle = severity == 2
    masks = {name: (conditions == name) & middle for name in CONDITIONS}
    masks["pooled"] = np.isin(conditions, CONDITIONS) & middle
    return {name: summarize(data, rows[mask], actions[mask]) for name, mask in masks.items()}


def target_report(run):
    data = open_npz(run / "features.npz")
    held = open_npz(run / "model/heldout_predictions.npz")
    test = held["split"] == "test"
    rows = held["row_indices"][test]
    for key in ("condition", "scene", "sample_id"):
        np.testing.assert_array_equal(data[key][rows], held[key][test])
    return common_conditions(data, rows, held["action"][test])


def plot(result, path):
    colors = ["#335cad", "#ae562d", "#087f78"]
    labels = ["Spring released (CV)", "KITTI target scratch", "Sintel target scratch"]
    x = np.arange(len(CONDITIONS))
    fig, ax = plt.subplots(figsize=(12.8, 6.1))
    fig.subplots_adjust(left=.104, right=.965, top=.735, bottom=.162)
    fig.text(.074, .944, "The strongest gains come from noise",
             fontsize=24, weight="bold", color="#132238")
    fig.text(.074, .881, "Shared subset · four distortions at severity 2 · equal weight per scored center crop",
             fontsize=12, color="#4c5f75")
    for i, (name, color, label) in enumerate(zip(("spring", "kitti", "sintel"), colors, labels, strict=True)):
        values = [result[name][condition]["relative_reduction_pct"] for condition in CONDITIONS]
        bar = ax.bar(x + (i - 1) * .23, values, .211, color=color, label=label)
        ax.bar_label(bar, [f"{v:.1f}" for v in values], padding=3, color=color, fontsize=10)
    ax.set_xticks(x, ["Gaussian noise", "Impulse noise", "Gaussian blur", "JPEG compression"])
    ax.set_ylabel("Relative reduction in mean absolute error (%)")
    ax.set_ylim(0, 56)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbc7d4")
    ax.tick_params(colors="#4c5f75")
    ax.grid(axis="y", color="#dee6ed", linewidth=.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(-.005, 1.03), frameon=False, ncols=3)
    fig.text(.104, .057, "Reference is frozen CroCo within each dataset. Spring uses six held-out folds; targets use fixed held-out groups.",
             fontsize=10.5, color="#4c5f75")
    fig.savefig(path, dpi=190, facecolor="white",
                metadata={"Description": "Source: runs/spring/target_comparison.json. Each percentage uses "
                          "crop-mean absolute disparity error and a within-dataset frozen CroCo baseline."})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--figure", type=Path, default=Path("docs/figures/stereo-spring-target-comparison.png"))
    args = ap.parse_args()
    source = Path("data/training_features.npz")
    teacher, _, folds = load_data(source)
    output, action = load_evaluation(Path("data/heldout_predictions.npz"), teacher, folds, source)
    result = {
        "description": "Within-dataset crop-mean Abs relative to frozen CroCo, restricted to four "
                       "shared synthetic corruption types at severity 2. Different held-out protocols.",
        "paper_headlines": headlines(teacher, output, action, folds),
        "spring": common_conditions(teacher, np.arange(len(action)), action),
        "kitti": target_report(args.runs / "kitti"),
        "sintel": target_report(args.runs / "sintel"),
    }
    output_path = args.runs / "spring/target_comparison.json"
    write_json(output_path, result)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    plot(result, args.figure)
    print(output_path)
    print(args.figure)


if __name__ == "__main__":
    main()
