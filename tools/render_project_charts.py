"""Render project-page charts from transcribed paper data.

Run with Python + Matplotlib (needed only to regenerate these static figures):
    python tools/render_project_charts.py
The website has no Python or plotting dependency.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
DATA = json.loads((ASSETS / "condition-gains.json").read_text())
ROWS = sorted(DATA["conditions"], key=lambda row: row["pair_vote"], reverse=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
    "svg.hashsalt": "stablebridge-conditions-v1",
    "axes.unicode_minus": True,
    "savefig.facecolor": "white",
})


def render(*, mobile: bool) -> None:
    fig, ax = plt.subplots(figsize=(4.25, 9.1) if mobile else (10.8, 6.8))
    fig.subplots_adjust(left=.425 if mobile else .205, right=.94, top=.97,
                        bottom=.085 if mobile else .135)
    label_size = 11.4 if mobile else 12.0
    values = [row["pair_vote"] for row in ROWS]
    colors = ["#087f83" if v > 0 else "#b05825" if v < 0 else "#82969e" for v in values]
    ax.barh(range(len(ROWS)), values, height=.57, color=colors, zorder=3)
    ax.set_yticks(range(len(ROWS)), [row["name"] for row in ROWS], fontsize=label_size)
    ax.invert_yaxis()
    ax.set_xlim(-1.5, 37.5 if mobile else 33)
    ax.set_xticks([0, 10, 20, 30], ["0", "10", "20", "30"], fontsize=label_size)
    ax.set_xlabel("Abs reduction (%) · higher is better", fontsize=label_size, labelpad=13)
    if mobile:
        ax.set_xlabel("Abs reduction (%)", fontsize=label_size, labelpad=13)
    ax.axvline(0, color="#879da5", linewidth=.9, zorder=2)
    ax.xaxis.grid(True, color="#e4ebee", linewidth=.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=9)
    ax.tick_params(axis="y", labelcolor="#263f48")
    for edge in ax.spines.values():
        edge.set_visible(False)
    for y, value in enumerate(values):
        # Every value is printed; small regressions remain visible without
        # distorting the common linear axis or inflating their bar lengths.
        label = f"{value:+.3f}" if value else "0.000"
        ax.text(max(value, 0) + .6, y, label, va="center", ha="left",
                fontsize=10.8 if mobile else 11.2,
                color="#a04c21" if value < 0 else "#31535b")
    name = "condition-gains-mobile.svg" if mobile else "condition-gains.svg"
    destination = ASSETS / name
    fig.savefig(destination, metadata={"Date": None,
        "Description": DATA["protocol"] + ". " + DATA["scope"]})
    plt.close(fig)
    destination.write_text("\n".join(line.rstrip() for line in
                                    destination.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    render(mobile=False)
    render(mobile=True)
