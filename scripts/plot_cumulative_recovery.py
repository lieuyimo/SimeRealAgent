"""Plot the matched tube-transfer trace reported in the v3 manuscript."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

ARMS = (
    ("stage_i_gp", "Planar click + search"),
    ("stage_i_ii_cylinder_wm", "Cylinder + WM"),
    ("stage_i_ii_vision_wm", "RGB + geometry + WM"),
    ("stage_i_ii_iii_compiled_no_impact", "Compiled, no Impact"),
    ("stage_i_ii_iii_full", "Compiled + Impact"),
)
STATES = {
    "grasp": ("G", "#f2d7cf"),
    "lift": ("L", "#f4e3bd"),
    "transport": ("T", "#d3e5f3"),
    "insert": ("I", "#e3dbef"),
    "success": ("S", "#146e5c"),
    "error": ("E", "#d2d6d9"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", type=int, default=206)
    args = parser.parse_args()
    with (args.results / "episodes.jsonl").open() as source:
        episode = next(row for row in map(json.loads, source) if row["env_seed"] == args.layout)
    click = episode["click"]
    fig, (view, grid) = plt.subplots(1, 2, figsize=(8.7, 2.7), gridspec_kw={"width_ratios": [1.15, 3.8]})
    view.imshow(plt.imread(args.results / episode["frame"]))
    view.scatter(click["u_px"], click["v_px"], s=30, c="#e95e26", edgecolors="white", linewidths=0.9)
    view.annotate("Click", (click["u_px"], click["v_px"]), xytext=(6, 10), textcoords="offset points",
                  color="white", fontsize=8, arrowprops={"arrowstyle": "-", "color": "white"})
    view.set_axis_off()
    view.set_title("(a) Rendered click", loc="left", fontsize=10, fontweight="bold")

    for y, (arm, label) in enumerate(ARMS):
        run = episode["arms"][arm]
        grid.text(0.37, y, label, ha="right", va="center", fontsize=8.5)
        for x, trial in enumerate(run["trials"], 1):
            outcome = "success" if trial["success"] else trial["failed_stage"] or "error"
            letter, color = STATES[outcome]
            impact = trial["recovery_op"].startswith("impact_refine:")
            first = x == run["first_success_trial"]
            if impact:
                grid.add_patch(FancyBboxPatch(
                    (x - 0.43, y - 0.40), 0.86, 0.80,
                    boxstyle="round,pad=0.01,rounding_size=0.08",
                    facecolor="none", edgecolor="#ad4625", linewidth=1.1,
                ))
            border = "#16314f" if first else "none"
            box = FancyBboxPatch((x - 0.36, y - 0.33), 0.72, 0.66,
                                 boxstyle="round,pad=0.01,rounding_size=0.08",
                                 facecolor=color, edgecolor=border, linewidth=1.25)
            grid.add_patch(box)
            grid.text(x, y, letter, ha="center", va="center", color="white" if outcome == "success" else "#172436",
                      fontsize=8)
    grid.set_xlim(-4.2, len(episode["arms"][ARMS[0][0]]["trials"]) + 0.52)
    grid.set_ylim(len(ARMS) - 0.5, -0.5)
    grid.set_yticks([])
    grid.set_xticks(range(1, 13))
    grid.tick_params(axis="x", length=0, labelsize=8)
    grid.set_xlabel("Trial", fontsize=9)
    grid.set_title("(b) Placement outcome or failed phase", loc="left", fontsize=10, fontweight="bold")
    for spine in grid.spines.values():
        spine.set_visible(False)
    legend = [Patch(facecolor=STATES[key][1], label=key.capitalize()) for key in STATES if key != "error"]
    legend.append(Patch(facecolor="white", edgecolor="#ad4625", label="Impact revision"))
    fig.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(args.output, bbox_inches="tight", pad_inches=0.06)


if __name__ == "__main__":
    main()
