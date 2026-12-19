"""Generate presentation figures for the local stereo experiments."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import numpy as np
from PIL import Image, ImageOps

INK = "#132238"
MUTED = "#4c5f75"
TEAL = "#087f78"
BLUE = "#345fb1"
ORANGE = "#af562d"
GRAY = "#677991"
DATASETS = ("kitti", "sintel")
NAMES = {"kitti": "KITTI 2015 Stereo", "sintel": "MPI Sintel Stereo"}
METRIC_LABELS = {"kitti": "D1 error (%)", "sintel": "Mean abs. disparity error (px)"}


def title(fig, headline, description):
    fig.text(.075, .951, headline, fontsize=24, weight="bold", color=INK)
    fig.text(.075, .905, description, fontsize=12, color=MUTED)


def setup_axis(ax, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#bbc7d4")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#dee6ed", linewidth=.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)


def export(fig, out, filename, description):
    path = out / filename
    fig.savefig(path, dpi=190, facecolor="white", metadata={"Description": description})
    plt.close(fig)
    print(path)


def stereo_intro(out):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.35))
    fig.subplots_adjust(left=.075, right=.935, top=.74, bottom=.28, wspace=.12)
    title(fig, "Stereo matching finds the same point in two views",
          "Two synchronized cameras see the same scene from slightly different horizontal positions.")
    for ax, (view, subscript, x) in zip(
        axes, (("Left image", "L", 120), ("Right image", "R", 100)), strict=True
    ):
        ax.set_xlim(60, 155)
        ax.set_ylim(0, 50)
        ax.set_aspect("equal")
        ax.set_facecolor("#eef4f8")
        ax.axhline(27, color="#8ca2b1", lw=1.5, ls=(0, (4, 4)))
        ax.vlines(x, 0, 27, color=TEAL, lw=1.8)
        ax.add_patch(Rectangle((x - 9, 14), 18, 25, facecolor="#b9dcd6", edgecolor=TEAL, linewidth=1.8))
        ax.add_patch(Circle((x, 27), 1.85, facecolor=ORANGE, edgecolor="white", linewidth=1.25))
        pos = x - 12 if x > 110 else x + 12
        ax.text(pos, 28.5, "Same point", color=INK, fontsize=11,
                ha="right" if x > 110 else "left")
        ax.set_title(view, loc="left", color=INK, fontsize=16, weight="bold", pad=10)
        ax.set_xticks([60, 80, 100, 120, 140])
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=MUTED, length=3)
        ax.set_xlabel(f"Horizontal coordinate in the {view.lower()}", color=MUTED, fontsize=10)
        for spine in ax.spines.values():
            spine.set_color("#adc0cb")
        ax.text(x, 42.2, f"$x_{{{subscript}}}={x}$ px", va="center", ha="center",
                fontsize=13, weight="bold", color=TEAL)
    fig.text(.075, .124, r"$d = x_L - x_R = 120 - 100 = 20\quad\mathrm{px}$",
             color=INK, fontsize=21, weight="bold")
    fig.text(.075, .062, "Repeat across the left image to build a disparity map.",
             color=MUTED, fontsize=12)
    export(fig, out, "stereo-disparity-intro.png",
           "Illustrative rectified stereo pair. An object point is at x=120 in the left image "
           "and at x=100 on the same scanline in the right image, yielding 20 px of positive disparity.")


def dataset_views(out, kitti_root, sintel_root):
    # Spring provenance is documented by the original project's visual-provenance.json.
    paths = [
        (Path("docs/assets/pipeline-left.webp"), "Spring", "Rendered film · source of the released selector",
         "Spring test / scene 0003, frame 0001"),
        (kitti_root / "training/image_2/000018_10.png", "KITTI 2015 Stereo",
         "Real road imagery · target with sparse disparity labels", "KITTI training archive / 000018_10"),
        (sintel_root / "training/clean_left/ambush_4/frame_0005.png", "MPI Sintel Stereo · Clean",
         "Rendered film · clean pass", "Sintel Stereo / ambush_4, frame 0005"),
        (sintel_root / "training/final_left/ambush_4/frame_0005.png", "MPI Sintel Stereo · Final",
         "Same frame and disparity · final rendering pass", "Sintel Stereo / ambush_4, frame 0005"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.3))
    fig.subplots_adjust(left=.075, right=.94, top=.815, bottom=.10, wspace=.15, hspace=.58)
    title(fig, "Three datasets, one stereo task",
          "Each example shows the left view of a rectified stereo pair. The two Sintel panels share the same frame.")
    for ax, (path, name, caption, source) in zip(axes.flat, paths, strict=True):
        with Image.open(path) as image:
            frame = ImageOps.fit(image.convert("RGB"), (920, 350), method=Image.Resampling.LANCZOS)
        ax.imshow(frame)
        ax.axis("off")
        ax.text(0, 1.06, name, transform=ax.transAxes, fontsize=16, weight="bold", color=INK)
        ax.text(0, -.13, caption, transform=ax.transAxes, fontsize=11.3, color=INK)
        ax.text(0, -.25, source, transform=ax.transAxes, fontsize=10, color=MUTED)
    export(fig, out, "stereo-datasets.png",
           "Native example frames, center-fitted for display. Spring original repo asset pipeline-left.webp "
           "(visual-provenance.json); KITTI 000018_10; Sintel stereo clean and final ambush_4/frame_0005.")


def plot_gate(out, results):
    styles = [
        ("benefit_minus_harm", "Benefit minus harm", TEAL),
        ("benefit_only", "Benefit only", BLUE),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.3), sharex="col")
    fig.subplots_adjust(left=.09, right=.96, top=.79, bottom=.123, wspace=.28, hspace=.29)
    title(fig, "Does the harm check help at the same coverage?",
          "Both rules use the same candidate treatment. Each point compares the same number of modified test crops.")
    handles = [Line2D([], [], color=color, lw=2.35, label=label) for _, label, color in styles]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.957, .873), frameon=False, ncol=2)
    for col, ds in enumerate(DATASETS):
        result = results[ds]
        top, bottom = axes[:, col]
        top.set_title(NAMES[ds], loc="left", color=INK, fontsize=15, weight="bold")
        count = result["target_test_count"]
        count_pct = 100 * count / result["test_corrupted_rows"]
        for ax, name, label in [
            (top, "test_error", METRIC_LABELS[ds]),
            (bottom, "harm_pct_among_changed", "Worsened among modified (%)"),
        ]:
            setup_axis(ax, label)
            ax.set_xlim(0, 100)
            ax.axvline(count_pct, color=GRAY, ls=":", linewidth=1.4)
            for rule, _, color in styles:
                curve = result["matched_test_coverage"][rule]
                ax.plot(curve["coverage_pct"], np.asarray(curve[name], dtype=float), color=color, linewidth=2.05)
                if count:
                    ax.scatter(count_pct, curve[name][count], facecolor="white", edgecolor=color, s=42,
                               linewidth=1.6, zorder=4)
        bottom.set_xlabel("Corrupted test crops modified (%)")
        top.text(.97, .95, f"Current selector modifies {count}/{result['test_corrupted_rows']}",
                 transform=top.transAxes, ha="right", va="top", color=MUTED, fontsize=10,
                 bbox={"facecolor": "white", "edgecolor": "none", "alpha": .87, "pad": 2.5})
    fig.text(.09, .037, "Harm means crop mean absolute error increases by more than 0.001 px. Test-count matching is retrospective.",
             color=MUTED, fontsize=10.5)
    export(fig, out, "stereo-harm-coverage.png",
           "Source: runs/{kitti,sintel}/evidence/gate.json matched_test_coverage. Dotted line marks the "
           "intervention count of the deployed target selector in each dataset. Outcome rankings are diagnostic.")


def plot_severity(out, results):
    styles = [
        ("raw", "Frozen CroCo", GRAY, "o"),
        ("spring", "Spring selector", BLUE, "s"),
        ("target", "Target scratch", TEAL, "D"),
        ("transfer", "Warm-start target", ORANGE, "^"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.6))
    fig.subplots_adjust(left=.092, right=.96, top=.73, bottom=.16, wspace=.29)
    title(fig, "Robustness across corruption severities",
          "Same held-out crops at three strengths. Training and threshold calibration used severity 2.")
    handles = [Line2D([], [], color=color, lw=2.2, marker=marker, label=label)
               for _, label, color, marker in styles]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.068, .875), frameon=False, ncol=4)
    for ax, dataset in zip(axes, DATASETS, strict=True):
        result = results[dataset]
        ax.axvspan(1.86, 2.14, color="#e8eef6")
        ax.set_title(NAMES[dataset], loc="left", color=INK, fontsize=15, weight="bold")
        setup_axis(ax, METRIC_LABELS[dataset])
        for method, _, color, marker in styles:
            values = [
                result["levels"][str(level)]["subsets"]["pooled"]["policies"][method]["metrics"][
                    result["headline_metric"]
                ]["selected"] for level in (1, 2, 3)
            ]
            ax.plot([1, 2, 3], values, linewidth=2.25, marker=marker, color=color, markersize=6)
        ax.set_xticks([1, 2, 3], ["1 · mild", "2 · training level", "3 · strong"])
        ax.set_xlim(.85, 3.15)
    fig.text(.09, .04, "Methods use identical valid pixels. Lower error is better. Severity 1 and 3 use frozen weights and thresholds.",
             fontsize=10.5, color=MUTED)
    export(fig, out, "stereo-severity.png",
           "Source: runs/{kitti,sintel}/evidence/severity_summary.json, subsets/pooled. Four corruptions, "
           "native-size center crops, valid-pixel weighted. Severity 2 was used for training and calibration.")


def plot_heatmap(out, results):
    types = [("gaussian_noise", "Gaussian noise"), ("impulse_noise", "Impulse noise"),
             ("gaussian_blur", "Gaussian blur"), ("jpeg_compression", "JPEG compression")]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2))
    fig.subplots_adjust(left=.154, right=.93, top=.76, bottom=.17, wspace=.52)
    title(fig, "Where the target-trained selector helps",
          "Positive values indicate improvement over frozen CroCo. Each panel uses its own metric and color scale.")
    for ax, dataset in zip(axes, DATASETS, strict=True):
        result = results[dataset]
        matrix = np.asarray([
            [-result["levels"][str(level)]["subsets"][name]["policies"]["target"]["metrics"][
                result["headline_metric"]
            ]["delta"] for level in (1, 2, 3)]
            for name, _ in types
        ])
        span = max(.001, float(np.max(np.abs(matrix))))
        heat = ax.imshow(matrix, cmap="BrBG", norm=TwoSlopeNorm(vmin=-span, vcenter=0, vmax=span), aspect="auto")
        for i, j in np.ndindex(matrix.shape):
            value = matrix[i, j]
            ax.text(j, i, f"{value:+.2f}" if abs(value) >= .005 else "0.00", ha="center", va="center",
                    color="white" if abs(value) / span > .64 else INK, fontsize=13, weight="bold")
        unit = "D1 percentage points" if dataset == "kitti" else "error in px"
        ax.set_title(f"{NAMES[dataset]}\nGain in {unit}", loc="left", color=INK, fontsize=13, pad=10)
        ax.set_xticks([0, 1, 2], ["1 · mild", "2 · train level", "3 · strong"])
        ax.set_yticks(range(len(types)), [label for _, label in types])
        ax.tick_params(length=0, colors=MUTED)
        ax.spines[:].set_visible(False)
        bar = fig.colorbar(heat, ax=ax, shrink=.79, pad=.032)
        bar.set_ticks([-span, 0, span], labels=[f"{-span:.1f}", "0", f"{span:.1f}"])
        bar.outline.set_visible(False)
    fig.text(.154, .05, "Original from-scratch target selectors, with their original calibration thresholds.", color=MUTED, fontsize=10.5)
    export(fig, out, "stereo-condition-severity.png",
           "Source: runs/{kitti,sintel}/evidence/severity_summary.json. Per corruption and severity. "
           "Gain equals frozen CroCo error minus target-trained error with valid-pixel weights.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    parser.add_argument("--kitti-root", type=Path, default=Path("../data/kitti2015"))
    parser.add_argument("--sintel-root", type=Path, default=Path("../data/sintel-stereo"))
    parser.add_argument("--offline-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def read(name):
        return {ds: json.loads((args.runs / ds / "evidence" / name).read_text(encoding="utf-8"))
                for ds in DATASETS}

    stereo_intro(args.output)
    dataset_views(args.output, args.kitti_root, args.sintel_root)
    plot_gate(args.output, read("gate.json"))
    if not args.offline_only:
        severity = read("severity_summary.json")
        plot_severity(args.output, severity)
        plot_heatmap(args.output, severity)


if __name__ == "__main__":
    main()
