#!/usr/bin/env python3
"""Generate the Section 1 side-by-side "same failure, opposite recovery" figure.

All numbers are copied verbatim from Supplement Table S8
(`tab:pilot_recovery_2x2`, MuJoCo 2x2 paired recovery rollouts under
`autobio_camera_bench`, fixed tube and slot `rack2_r0_c4`) and the success core
of the Table S6 grasp-height sweep (`tab:pilot_sweep`). Nothing is simulated
here; the script only draws the diagram.

Outputs:
  paper/revision_20261126/figures/fig_intro_same_failure_contrast.pdf (vector)
  /tmp/fig_intro_contrast_qa.png (QA raster, 250 DPI)

Run with:
  MPLCONFIGDIR=/tmp/mplconfig third_party/.venv_autobio/bin/python \
      paper/revision_20261126/tools/make_intro_contrast_figure.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_PDF = REPO_ROOT / "paper" / "revision_20261126" / "figures" / "fig_intro_same_failure_contrast.pdf"
DEFAULT_OUT_PNG = Path("/tmp/fig_intro_contrast_qa.png")

# --- Verified Table S8 records (true h, system estimate h, outcome) ----------
S8 = {
    "A1": {"offset_mm": +11.5, "true_h": 122.0, "est_h": 133.5, "initial": "grasp miss (lift $-0.2$ mm)",
           "realign": (True, "0.90 mm"), "repick": (False, "grasp miss")},
    "A2": {"offset_mm": -25.0, "true_h": 85.0, "est_h": 60.0, "initial": "insert fail (8.04 mm err.)",
           "realign": (True, "0.33 mm"), "repick": (False, "transport drop")},
    "B1": {"offset_mm": 0.5, "true_h": 133.0, "est_h": 133.5, "initial": "grasp miss (lift $-0.2$ mm)",
           "realign": (False, "grasp miss"), "repick": (True, "1.03 mm"), "repick_h": 110.0},
    "B2": {"offset_mm": 0.4, "true_h": 58.0, "est_h": 58.4, "initial": "insert fail (5.43 mm err.)",
           "realign": (False, "transport drop"), "repick": (True, "0.12 mm"), "repick_h": 95.0},
}
SUCCESS_CORE_MM = (85.0, 130.0)  # Table S6 robust core


def _count(keys: tuple[str, str], action: str) -> int:
    return sum(1 for k in keys if S8[k][action][0])


# --- Palette (Okabe-Ito derived, colour-blind safe) -------------------------
C_A = "#0B6FA4"
C_A_BG = "#E8F2F9"
C_B = "#C25400"
C_B_BG = "#FCEFE3"
C_OK = "#1A7F3C"
C_OK_BG = "#E6F4EA"
C_BAD = "#B42318"
C_BAD_BG = "#FDECEA"
C_NEUTRAL = "#334155"
C_NEUTRAL_BG = "#F1F5F9"
C_GRID = "#94A3B8"


def box(ax, x, y, w, h, *, fc, ec, lw=0.9, ls="-", radius=0.012, z=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=z,
        transform=ax.transAxes, mutation_aspect=1.0,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x, y0, y1, color):
    ax.add_patch(
        FancyArrowPatch(
            (x, y0), (x, y1), transform=ax.transAxes,
            arrowstyle="-|>", mutation_scale=8, lw=0.9, color=color, zorder=3,
            shrinkA=0, shrinkB=0,
        )
    )


def txt(ax, x, y, s, *, size=7.0, color=C_NEUTRAL, weight="normal", ha="center", va="center", style="normal", z=4):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
            style=style, transform=ax.transAxes, zorder=z, linespacing=1.25)


def make_figure(out_pdf: Path, out_png: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
    })
    fig = plt.figure(figsize=(7.0, 5.45))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Column geometry.
    lab_x0, lab_w = 0.006, 0.112
    col_w = 0.4255
    xa = 0.128
    xb = xa + col_w + 0.012
    ca = xa + col_w / 2.0
    cb = xb + col_w / 2.0

    # Row geometry (bottom y, height).
    rows = {
        "r1": (0.635, 0.135),
        "r2": (0.430, 0.170),
        "r3": (0.245, 0.150),
        "r4": (0.015, 0.195),
    }
    row_labels = {
        "r1": ("1", "Observed\nfailure"),
        "r2": ("2", "Diagnostic\nevidence"),
        "r3": ("3", "Recovery\naction"),
        "r4": ("4", "MuJoCo\noutcome"),
    }

    # --- Shared header -----------------------------------------------------
    box(ax, xa, 0.910, 2 * col_w + 0.012, 0.080, fc=C_NEUTRAL_BG, ec=C_NEUTRAL, lw=1.0)
    txt(ax, xa + col_w + 0.006, 0.963,
        "Identical observable failure symptom", size=9.0, weight="bold", color="#0F172A")
    txt(ax, xa + col_w + 0.006, 0.930,
        "Same displayed click height, same failed stage (grasp or insert), two different hidden causes",
        size=7.0, color=C_NEUTRAL)

    # --- Column titles ------------------------------------------------------
    box(ax, xa, 0.800, col_w, 0.090, fc=C_A, ec=C_A, lw=0.0)
    txt(ax, ca, 0.861, "Case A: spatial registration drift", size=8.6, weight="bold", color="white")
    txt(ax, ca, 0.823, "Hidden offset $+11.5$ / $-25.0$ mm; intended target is good",
        size=6.6, color="white")
    box(ax, xb, 0.800, col_w, 0.090, fc=C_B, ec=C_B, lw=0.0)
    txt(ax, cb, 0.861, "Case B: misplaced grasp target", size=8.6, weight="bold", color="white")
    txt(ax, cb, 0.823, "Drift $\\approx$ 0 mm (0.5 / 0.4 mm); clicked target is poor",
        size=6.6, color="white")

    # --- Row labels ----------------------------------------------------------
    for key, (y, h) in rows.items():
        num, label = row_labels[key]
        box(ax, lab_x0, y, lab_w, h, fc="white", ec=C_GRID, lw=0.7, ls=(0, (2, 1.5)))
        ax.add_patch(plt.Circle((lab_x0 + 0.020, y + h - 0.024), 0.0135, transform=ax.transAxes,
                                fc=C_NEUTRAL, ec="none", zorder=4))
        txt(ax, lab_x0 + 0.020, y + h - 0.024, num, size=6.8, weight="bold", color="white", z=5)
        txt(ax, lab_x0 + lab_w / 2 + 0.006, y + h / 2 - 0.012, label, size=7.0, weight="bold", color=C_NEUTRAL)

    # --- Row 1: observed failure (identical) -------------------------------
    y, h = rows["r1"]
    for x0, key_pair, ec, bg in ((xa, ("A1", "A2"), C_A, C_A_BG), (xb, ("B1", "B2"), C_B, C_B_BG)):
        box(ax, x0, y, col_w, h, fc=bg, ec=ec, lw=0.9)
        half = col_w / 2.0
        for j, k in enumerate(key_pair):
            cx = x0 + half * (j + 0.5)
            rec = S8[k]
            txt(ax, cx, y + h - 0.026, k, size=7.6, weight="bold", color=ec)
            txt(ax, cx, y + h - 0.062, f"displayed $h$ = {rec['est_h']:.1f} mm", size=6.8)
            txt(ax, cx, y + 0.030, rec["initial"], size=6.8, color=C_BAD, weight="bold")
        ax.plot([x0 + half, x0 + half], [y + 0.015, y + h - 0.015], color=ec, lw=0.5, alpha=0.5,
                transform=ax.transAxes, zorder=3)

    # --- Row 2: diagnostic evidence -----------------------------------------
    y, h = rows["r2"]
    lo, hi = SUCCESS_CORE_MM
    box(ax, xa, y, col_w, h, fc="white", ec=C_A, lw=0.9)
    txt(ax, xa + 0.014, y + h - 0.030, "Grounding residual (independent re-grounding):", size=6.8,
        weight="bold", color=C_A, ha="left")
    txt(ax, xa + 0.014, y + h - 0.060,
        f"$|\\delta_{{\\mathrm{{click}}}}|$ = {abs(S8['A1']['offset_mm']):.1f} / {abs(S8['A2']['offset_mm']):.1f} mm  $\\rightarrow$  mapping unreliable",
        size=6.8, ha="left")
    txt(ax, xa + 0.014, y + h - 0.098, "Stage / utility evidence:", size=6.8, weight="bold", color=C_A, ha="left")
    txt(ax, xa + 0.014, y + h - 0.124,
        f"true targets {S8['A1']['true_h']:.1f} / {S8['A2']['true_h']:.1f} mm lie inside the", size=6.8, ha="left")
    txt(ax, xa + 0.014, y + h - 0.150,
        f"[{lo:.0f}, {hi:.0f}] mm success core of the Table S6 sweep", size=6.8, ha="left")
    box(ax, xb, y, col_w, h, fc="white", ec=C_B, lw=0.9)
    txt(ax, xb + 0.014, y + h - 0.030, "Grounding residual (independent re-grounding):", size=6.8,
        weight="bold", color=C_B, ha="left")
    txt(ax, xb + 0.014, y + h - 0.060,
        f"$|\\delta_{{\\mathrm{{click}}}}|$ = {S8['B1']['offset_mm']:.1f} / {S8['B2']['offset_mm']:.1f} mm  $\\rightarrow$  mapping trustworthy",
        size=6.8, ha="left")
    txt(ax, xb + 0.014, y + h - 0.098, "Stage / utility evidence:", size=6.8, weight="bold", color=C_B, ha="left")
    txt(ax, xb + 0.014, y + h - 0.124,
        f"clicked targets {S8['B1']['true_h']:.1f} / {S8['B2']['true_h']:.1f} mm lie outside the core", size=6.8, ha="left")
    txt(ax, xb + 0.014, y + h - 0.150,
        "(cap-miss grasp / rim-contact insert regimes)", size=6.8, ha="left")

    # --- Row 3: opposite recovery actions -----------------------------------
    y, h = rows["r3"]
    sub_w = (col_w - 0.012) / 2.0
    actions = (
        (xa, C_A, [("REALIGN", "clear offset,\nkeep intended target", True),
                   ("REPICK", "new click through\nthe stale mapping", False)]),
        (xb, C_B, [("REPICK", "new grasp height\n110.0 / 95.0 mm", True),
                   ("REALIGN", "re-register;\nclicked target unchanged", False)]),
    )
    for x0, ec, items in actions:
        for j, (name, desc, good) in enumerate(items):
            sx = x0 + j * (sub_w + 0.012)
            box(ax, sx, y, sub_w, h,
                fc=C_OK_BG if good else "white",
                ec=C_OK if good else C_GRID,
                lw=1.4 if good else 0.8,
                ls="-" if good else (0, (3, 2)))
            txt(ax, sx + sub_w / 2, y + h - 0.034, name, size=8.2, weight="bold",
                color=C_OK if good else "#64748B", style="normal")
            txt(ax, sx + sub_w / 2, y + 0.050, desc, size=6.7, color=C_NEUTRAL if good else "#64748B")

    # --- Row 4: verified outcomes -------------------------------------------
    y, h = rows["r4"]
    outcomes = (
        (xa, ("A1", "A2"), [("realign", "REALIGN"), ("repick", "REPICK")]),
        (xb, ("B1", "B2"), [("repick", "REPICK"), ("realign", "REALIGN")]),
    )
    for x0, keys, acts in outcomes:
        for j, (akey, aname) in enumerate(acts):
            sx = x0 + j * (sub_w + 0.012)
            n_ok = _count(keys, akey)
            good = n_ok == len(keys)
            box(ax, sx, y, sub_w, h, fc=C_OK_BG if good else C_BAD_BG, ec=C_OK if good else C_BAD, lw=1.0)
            txt(ax, sx + sub_w / 2, y + h - 0.030, aname, size=7.2, weight="bold",
                color=C_OK if good else C_BAD)
            txt(ax, sx + sub_w / 2, y + h - 0.088, f"{n_ok}/{len(keys)}", size=17, weight="bold",
                color=C_OK if good else C_BAD)
            detail = []
            for k in keys:
                ok, note = S8[k][akey]
                detail.append(f"{k}: {'pass, ' + note + ' ins. err.' if ok else note}")
            txt(ax, sx + sub_w / 2, y + 0.040, "\n".join(detail), size=6.3,
                color=C_NEUTRAL)

    # --- Flow arrows between rows -------------------------------------------
    order = ["r1", "r2", "r3", "r4"]
    for cx, color in ((ca, C_A), (cb, C_B)):
        arrow(ax, cx, 0.800, rows["r1"][0] + rows["r1"][1], color)
        for upper, lower in zip(order[:-1], order[1:]):
            y_top = rows[upper][0]
            y_bot = rows[lower][0] + rows[lower][1]
            arrow(ax, cx, y_top, y_bot, color)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_png, dpi=250, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    args = ap.parse_args()
    # Sanity checks against Table S8: 2/2 vs 0/2 and its flip.
    assert _count(("A1", "A2"), "realign") == 2 and _count(("A1", "A2"), "repick") == 0
    assert _count(("B1", "B2"), "repick") == 2 and _count(("B1", "B2"), "realign") == 0
    make_figure(args.out_pdf, args.out_png)
    print(f"Wrote PDF: {args.out_pdf}")
    print(f"Wrote PNG: {args.out_png}")


if __name__ == "__main__":
    main()
