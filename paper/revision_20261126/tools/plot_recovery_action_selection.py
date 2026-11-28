#!/usr/bin/env python3
"""Generate the crisp 2-panel vector figure for frozen-policy recovery action selection.

Reads verified results from:
  experiments/recovery_action_selection/revision_20261128_unseen12/summary.json

Outputs:
  paper/revision_20261126/figures/fig_recovery_action_selection.pdf (vector PDF)
  /tmp/fig_recovery_qa.png (QA raster, 250 DPI)

Run with:
  MPLCONFIGDIR=/tmp/mplconfig third_party/.venv_autobio/bin/python \
      paper/revision_20261126/tools/plot_recovery_action_selection.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SUMMARY = (
    REPO_ROOT
    / "experiments"
    / "recovery_action_selection"
    / "revision_20261128_unseen12"
    / "summary.json"
)
DEFAULT_OUT_PDF = (
    REPO_ROOT
    / "paper"
    / "revision_20261126"
    / "figures"
    / "fig_recovery_action_selection.pdf"
)
DEFAULT_OUT_PNG = Path("/tmp/fig_recovery_qa.png")

ARM_SPECS = [
    ("fixed_realign", "Fixed REALIGN", "#CBD5E1", "#475569"),
    ("fixed_repick", "Fixed REPICK", "#F59E0B", "#B45309"),
    ("simple_rule", "Simple Rule", "#38BDF8", "#0369A1"),
    ("full_policy", "Full Policy (Qwen3-8B)", "#0F766E", "#064E3B"),
]


def _get_test_p(summary: dict, metric: str, treatment: str, comparator: str) -> tuple[float, float]:
    for row in summary["paired_tests"]:
        if (
            row["metric"] == metric
            and row["treatment"] == treatment
            and row["comparator"] == comparator
        ):
            return float(row["exact_mcnemar_p_two_sided"]), float(
                row["exact_layout_perm_p_two_sided"]
            )
    raise KeyError(f"Missing paired test: {metric} {treatment} vs {comparator}")


def _draw_bracket(
    ax,
    x1: float,
    x2: float,
    y: float,
    h: float,
    label: str,
    *,
    color: str = "#1E293B",
    fontsize: float = 6.9,
    weight: str = "bold",
) -> None:
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        color=color,
        lw=0.85,
        clip_on=False,
        zorder=5,
    )
    ax.text(
        0.5 * (x1 + x2),
        y + h + 1.6,
        label,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=color,
        fontweight=weight,
        zorder=6,
    )


def _fmt_pct(val: float) -> str:
    if abs(val - round(val)) < 0.05:
        return f"{int(round(val))}%"
    return f"{val:.1f}%"


def make_figure(summary_path: Path, out_pdf: Path, out_png: Path) -> None:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # Sanity-check live LLM execution and zero fallback
    fp = summary["overall"]["full_policy"]
    assert fp["llm_calls"] == 36 and fp["llm_fallbacks"] == 0 and fp["llm_api_errors"] == 0
    assert summary["total_rollouts"] == 1728 and summary["total_episodes"] == 144

    # Verify key p-values directly from JSON
    p_acc_sr_mc, p_acc_sr_perm = _get_test_p(
        summary, "first_recovery_action_acc", "full_policy", "simple_rule"
    )
    _, p_acc_fr_perm = _get_test_p(
        summary, "first_recovery_action_acc", "full_policy", "fixed_realign"
    )
    _, p_acc_fp_perm = _get_test_p(
        summary, "first_recovery_action_acc", "full_policy", "fixed_repick"
    )
    p_fr_sr_mc, p_fr_sr_perm = _get_test_p(
        summary, "false_realign_episode", "full_policy", "simple_rule"
    )
    _, p_fr_fr_perm = _get_test_p(
        summary, "false_realign_episode", "full_policy", "fixed_realign"
    )
    p_comp_sr_mc, _ = _get_test_p(
        summary, "completion_rate_12", "full_policy", "simple_rule"
    )
    _, p_bz_fp_perm = _get_test_p(
        summary, "body_compliant_rate_12", "full_policy", "fixed_repick"
    )
    assert abs(p_acc_sr_mc - 0.0390625) < 1e-6 and abs(p_acc_sr_perm - 0.0390625) < 1e-6
    assert p_acc_fr_perm < 0.001 and p_acc_fp_perm < 0.001
    assert abs(p_fr_sr_mc - 0.015625) < 1e-6 and abs(p_fr_sr_perm - 0.015625) < 1e-6
    assert p_fr_fr_perm < 0.001
    assert abs(p_comp_sr_mc - 1.0) < 1e-6
    assert p_bz_fp_perm < 0.002

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.75,
        }
    )

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(9.0, 3.65),
        gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.22},
    )

    n_arms = len(ARM_SPECS)
    bar_w = 0.235
    offsets = (np.arange(n_arms) - (n_arms - 1) / 2.0) * bar_w

    # =========================================================================
    # Panel (a): First-recovery action accuracy by fault regime + Overall
    # =========================================================================
    groups_a = [
        ("true_drift", "True Drift\n(REALIGN)\n$n=12$"),
        ("wrong_click", "Wrong Click\n(REPICK)\n$n=12$"),
        ("false_alarm", "False Alarm\n(REFINE)\n$n=12$"),
        ("overall", "Overall\n(All 3 Regimes)\n$n=36$"),
    ]
    x_a = np.array([0.0, 1.12, 2.24, 3.52])

    # Subtle shaded callout behind Overall group
    ax_a.axvspan(2.90, 4.14, color="#F1F5F9", zorder=0)
    ax_a.axvline(2.85, color="#94A3B8", ls="--", lw=0.85, zorder=1)

    for idx, (arm_key, arm_label, fc, ec) in enumerate(ARM_SPECS):
        vals = []
        for g_key, _ in groups_a:
            rec = (
                summary["overall"][arm_key]
                if g_key == "overall"
                else summary["by_regime"][g_key][arm_key]
            )
            vals.append(100.0 * rec["first_recovery_action_acc"])
        xs = x_a + offsets[idx]
        bars = ax_a.bar(
            xs,
            vals,
            width=bar_w * 0.84,
            color=fc,
            edgecolor=ec,
            linewidth=0.85 if arm_key != "full_policy" else 1.15,
            label=arm_label,
            zorder=3,
        )
        for j, (bar, v) in enumerate(zip(bars, vals)):
            lbl = _fmt_pct(v) if j < 3 else f"{v:.1f}%"
            txt_color = "#064E3B" if arm_key == "full_policy" else "#334155"
            # Subtle horizontal nudge on equal-height adjacent bars for guaranteed whitespace
            nudge = 0.0
            if j == 0 and idx == 2:
                nudge = -0.022
            elif j == 0 and idx == 3:
                nudge = +0.022
            elif j == 1 and idx == 1:
                nudge = -0.022
            elif j == 1 and idx == 3:
                nudge = +0.022
            elif j == 3 and idx == 0:
                nudge = -0.024
            elif j == 3 and idx == 1:
                nudge = +0.024
            ax_a.text(
                bar.get_x() + bar.get_width() / 2.0 + nudge,
                v + 2.0,
                lbl,
                ha="center",
                va="bottom",
                fontsize=5.6 if len(lbl) >= 5 else 5.9,
                fontweight="bold" if arm_key == "full_policy" else "normal",
                color=txt_color,
                zorder=4,
            )

    # Significance brackets on Overall group (index 3)
    x_ov_fr = x_a[3] + offsets[0]
    x_ov_fp = x_a[3] + offsets[1]
    x_ov_sr = x_a[3] + offsets[2]
    x_ov_full = x_a[3] + offsets[3]

    # Simple Rule (63.9%) vs Full Policy (83.3%): p = 0.039
    _draw_bracket(ax_a, x_ov_sr, x_ov_full, 95.0, 3.2, "$p = 0.039$", color="#0F766E", fontsize=6.7)
    # Fixed baselines (both 33.3%) vs Full Policy (83.3%): p < 0.001
    x_ov_fixed_mid = 0.5 * (x_ov_fr + x_ov_fp)
    ax_a.plot([x_ov_fr, x_ov_fp], [45.0, 45.0], color="#475569", lw=0.8, zorder=5)
    _draw_bracket(
        ax_a,
        x_ov_fixed_mid,
        x_ov_full,
        112.0,
        3.2,
        "$p < 0.001$ vs. Fixed",
        color="#1E293B",
        fontsize=6.7,
    )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([g[1] for g in groups_a], fontsize=7.6, color="#0F172A")
    ax_a.set_ylabel("First-Recovery Action Accuracy (%)", fontsize=8.3, fontweight="bold", color="#0F172A")
    ax_a.set_ylim(0, 131)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xlim(-0.56, 4.18)
    ax_a.yaxis.grid(True, linestyle=":", color="#CBD5E1", lw=0.7, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.tick_params(axis="y", labelsize=7.4, colors="#334155")
    ax_a.tick_params(axis="x", length=0, pad=5)
    ax_a.set_title(
        "(a) First-Recovery Action Accuracy (L = 12 Unseen Layouts)",
        fontsize=8.7,
        fontweight="bold",
        color="#0F172A",
        loc="left",
        pad=8,
    )

    # =========================================================================
    # Panel (b): Non-drift False Realigns vs. 12-Rollout Completion & Body-Zone
    # =========================================================================
    groups_b = [
        ("false_realign", "False Realigns\n(Non-Drift, $n=24$)\n$\\downarrow$ lower better"),
        ("completion", "Task Completion\n($B=12$, $n=36$)\n$\\uparrow$ higher better"),
        ("body_zone", "Body-Zone Compl.\n($B=12$, $n=36$)\n$\\uparrow$ higher better"),
    ]
    x_b = np.array([0.0, 1.26, 2.40])

    # Subtle diagnostic shading separating error rate (left) from success rates (right)
    ax_b.axvspan(-0.58, 0.58, color="#FEF2F2", alpha=0.72, zorder=0)
    ax_b.axvline(0.63, color="#94A3B8", ls="--", lw=0.85, zorder=1)

    for idx, (arm_key, arm_label, fc, ec) in enumerate(ARM_SPECS):
        ov = summary["overall"][arm_key]
        vals = [
            100.0 * ov["false_realign_rate"],
            100.0 * ov["completion_rate_12"],
            100.0 * ov["body_compliant_rate_12"],
        ]
        xs = x_b + offsets[idx]
        bars = ax_b.bar(
            xs,
            vals,
            width=bar_w * 0.84,
            color=fc,
            edgecolor=ec,
            linewidth=0.85 if arm_key != "full_policy" else 1.15,
            zorder=3,
        )
        for j, (bar, v) in enumerate(zip(bars, vals)):
            lbl = _fmt_pct(v) if j == 0 and v in (0.0, 50.0, 100.0) else f"{v:.1f}%"
            txt_color = "#064E3B" if arm_key == "full_policy" else "#334155"
            nudge = 0.0
            if j == 1 and idx == 2:
                nudge = -0.025
            elif j == 1 and idx == 3:
                nudge = +0.025
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0 + nudge,
                v + 2.0,
                lbl,
                ha="center",
                va="bottom",
                fontsize=5.6 if len(lbl) >= 5 else 5.9,
                fontweight="bold" if arm_key == "full_policy" else "normal",
                color=txt_color,
                zorder=4,
            )

    # Significance brackets in Panel (b)
    # 1. False Realigns: Simple Rule (50%) vs Full Policy (20.8%): p = 0.016
    _draw_bracket(
        ax_b,
        x_b[0] + offsets[2],
        x_b[0] + offsets[3],
        63.0,
        3.2,
        "$p = 0.016$",
        color="#0F766E",
        fontsize=6.7,
    )
    # False Realigns: Fixed REALIGN (100%) vs Full Policy (20.8%): p < 0.001
    _draw_bracket(
        ax_b,
        x_b[0] + offsets[0],
        x_b[0] + offsets[3],
        112.0,
        3.2,
        "$p < 0.001$",
        color="#B42318",
        fontsize=6.7,
    )
    # 2. Completion B=12: Simple Rule (83.3%) vs Full Policy (83.3%): tie (p = 1.00)
    _draw_bracket(
        ax_b,
        x_b[1] + offsets[2],
        x_b[1] + offsets[3],
        95.5,
        3.0,
        "tie ($p=1.00$)",
        color="#475569",
        fontsize=6.4,
        weight="normal",
    )
    # 3. Body-Zone B=12: Fixed REPICK (19.4%) vs Full Policy (55.6%): p = 0.002
    _draw_bracket(
        ax_b,
        x_b[2] + offsets[1],
        x_b[2] + offsets[3],
        69.0,
        3.2,
        "$p = 0.002$",
        color="#0F766E",
        fontsize=6.7,
    )
    # Note for 12/12 wrong_click centered cleanly above Body-Zone group
    ax_b.text(
        x_b[2],
        89.0,
        "20/36 overall\n(12/12 wrong_click)",
        ha="center",
        va="bottom",
        fontsize=6.4,
        color="#064E3B",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", fc="#ECFDF5", ec="#0F766E", lw=0.7),
        zorder=5,
    )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([g[1] for g in groups_b], fontsize=7.6, color="#0F172A")
    ax_b.set_ylabel("Episode Rate (%)", fontsize=8.3, fontweight="bold", color="#0F172A")
    ax_b.set_ylim(0, 131)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xlim(-0.60, 3.04)
    ax_b.yaxis.grid(True, linestyle=":", color="#CBD5E1", lw=0.7, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.tick_params(axis="y", labelsize=7.4, colors="#334155")
    ax_b.tick_params(axis="x", length=0, pad=5)
    ax_b.set_title(
        "(b) Non-Drift False Realigns vs. 12-Rollout Outcomes",
        fontsize=8.7,
        fontweight="bold",
        color="#0F172A",
        loc="left",
        pad=8,
    )

    # Shared top legend
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.035),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        fontsize=7.9,
        handlelength=1.4,
        columnspacing=1.35,
    )

    fig.subplots_adjust(top=0.81, bottom=0.19, left=0.068, right=0.99)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, dpi=250, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    args = ap.parse_args()
    make_figure(args.summary, args.out_pdf, args.out_png)
    print(f"Wrote PDF: {args.out_pdf}")
    print(f"Wrote PNG: {args.out_png}")


if __name__ == "__main__":
    main()
