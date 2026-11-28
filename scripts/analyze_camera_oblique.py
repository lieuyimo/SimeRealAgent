"""Analyze real physical desktop webcam camera_oblique trials exported from WebAR UI.

Computes summary stats vs. the 2.5 mm MuJoCo stability cliff, Spearman & Pearson
correlations between 2D PnP reprojection residual (px) and |delta_click_mm|,
flags false negatives (low PnP residual but high physical error), and saves scatter plot.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    REPO_ROOT / "experiments" / "route_a_validation" / "camera_oblique" / "camera_oblique_trials.jsonl"
)
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "route_a_validation" / "camera_oblique"


def _summarize_group(rows: list[dict[str, Any]], cliff_mm: float, reproj_thresh_px: float) -> dict[str, Any]:
    abs_err = np.asarray([abs(float(r["delta_click_mm"])) for r in rows], dtype=np.float64)
    signed_err = np.asarray([float(r["delta_click_mm"]) for r in rows], dtype=np.float64)
    reproj = np.asarray([float(r["pnp_reproj_err_px"]) for r in rows], dtype=np.float64)
    holdout = [float(r["holdout_marker"]["rms_px"]) for r in rows if r.get("holdout_marker")]
    return {
        "n": int(len(rows)),
        "mean_signed_delta_mm": round(float(np.mean(signed_err)), 4),
        "mean_abs_delta_mm": round(float(np.mean(abs_err)), 4),
        "median_abs_delta_mm": round(float(np.median(abs_err)), 4),
        "std_abs_delta_mm": round(float(np.std(abs_err)), 4),
        "p95_abs_delta_mm": round(float(np.percentile(abs_err, 95)), 4),
        "max_abs_delta_mm": round(float(np.max(abs_err)), 4),
        "count_over_2_5mm_cliff": int(np.sum(abs_err > cliff_mm)),
        "pct_over_2_5mm_cliff": round(100.0 * float(np.mean(abs_err > cliff_mm)), 1),
        "mean_reproj_err_px": round(float(np.mean(reproj)), 4),
        "median_reproj_err_px": round(float(np.median(reproj)), 4),
        "held_out_marker_count": len(holdout),
        "median_held_out_marker_reproj_px": round(float(np.median(holdout)), 4) if holdout else None,
        "false_negative_count": int(
            sum(
                1
                for r in rows
                if float(r["pnp_reproj_err_px"]) <= reproj_thresh_px
                and abs(float(r["delta_click_mm"])) > cliff_mm
            )
        ),
        "false_positive_count": int(
            sum(
                1
                for r in rows
                if float(r["pnp_reproj_err_px"]) > reproj_thresh_px
                and abs(float(r["delta_click_mm"])) <= cliff_mm
            )
        ),
    }


def analyze_camera_oblique(
    input_path: Path = DEFAULT_INPUT,
    out_dir: Path | None = None,
    cliff_mm: float = 2.5,
    reproj_thresh_px: float = 2.0,
    failed_path: Path | None = None,
) -> dict[str, Any]:
    default_failed_path = input_path.with_name("camera_oblique_failed_attempts.jsonl")
    failures_file = failed_path if failed_path is not None else default_failed_path
    if failed_path is not None and not failures_file.is_file():
        raise FileNotFoundError(f"Failed-attempt JSONL not found: {failures_file}")

    def read_rows(path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.is_file() else []

    rows, failed = read_rows(input_path), read_rows(failures_file)
    if not rows and not failed:
        raise ValueError(f"No camera capture records found in {input_path} or {failures_file}")
    target_dir = out_dir if out_dir is not None else input_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    out_json = target_dir / "camera_oblique_analysis.json"

    measured_by_view = Counter(str(row.get("view_tag", "unknown")) for row in rows)
    failed_by_view = Counter(row["view_tag"] for row in failed)
    report = {
        "input_jsonl": str(input_path),
        "failed_attempts_jsonl": str(failures_file) if failures_file.is_file() else None,
        "cliff_mm": cliff_mm,
        "reproj_thresh_px": reproj_thresh_px,
        "capture_counts": {
            "measured": len(rows),
            "recorded_failures": len(failed),
            "by_failure_reason": dict(sorted(Counter(row["failure_reason"] for row in failed).items())),
            "by_view_tag": {tag: {"measured": measured_by_view[tag], "recorded_failures": failed_by_view[tag]}
                            for tag in sorted(measured_by_view.keys() | failed_by_view.keys())},
        },
        "overall": None,
        "per_view_tag": {},
        "correlation": {key: None for key in ("spearman_rho", "spearman_p", "pearson_r", "pearson_p")},
        "false_negatives": [],
        "scatter_plot": None,
    }
    if not rows:
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return report

    overall = _summarize_group(rows, cliff_mm=cliff_mm, reproj_thresh_px=reproj_thresh_px)

    by_view: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_view.setdefault(str(r.get("view_tag", "unknown")), []).append(r)
    per_view_tag = {
        tag: _summarize_group(grp, cliff_mm=cliff_mm, reproj_thresh_px=reproj_thresh_px)
        for tag, grp in sorted(by_view.items())
    }

    reproj_arr = np.asarray([float(r["pnp_reproj_err_px"]) for r in rows], dtype=np.float64)
    abs_err_arr = np.asarray([abs(float(r["delta_click_mm"])) for r in rows], dtype=np.float64)

    if len(rows) >= 3 and np.std(reproj_arr) > 0 and np.std(abs_err_arr) > 0:
        sp_r, sp_p = stats.spearmanr(reproj_arr, abs_err_arr)
        pe_r, pe_p = stats.pearsonr(reproj_arr, abs_err_arr)
        corr = {
            "spearman_rho": round(float(sp_r), 4),
            "spearman_p": round(float(sp_p), 6),
            "pearson_r": round(float(pe_r), 4),
            "pearson_p": round(float(pe_p), 6),
        }
    else:
        corr = {"spearman_rho": None, "spearman_p": None, "pearson_r": None, "pearson_p": None}

    false_negatives = [
        {
            "timestamp": r.get("timestamp"),
            "view_tag": r.get("view_tag"),
            "pnp_reproj_err_px": float(r["pnp_reproj_err_px"]),
            "h_true_mm": float(r["h_true_mm"]),
            "h_sys_mm": float(r["h_sys_mm"]),
            "delta_click_mm": float(r["delta_click_mm"]),
            "marker_id_count": int(r.get("marker_id_count", 0)),
        }
        for r in rows
        if float(r["pnp_reproj_err_px"]) <= reproj_thresh_px
        and abs(float(r["delta_click_mm"])) > cliff_mm
    ]

    import matplotlib  # type: ignore[import-not-found]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    palette = ["#0284c7", "#d97706", "#059669", "#7c3aed", "#334155"]
    for idx, (tag, grp) in enumerate(sorted(by_view.items())):
        xs = [float(r["pnp_reproj_err_px"]) for r in grp]
        ys = [abs(float(r["delta_click_mm"])) for r in grp]
        ax.scatter(xs, ys, label=f"{tag} (n={len(grp)})", color=palette[idx % len(palette)], alpha=0.85)

    if false_negatives:
        ax.scatter(
            [fn["pnp_reproj_err_px"] for fn in false_negatives],
            [abs(fn["delta_click_mm"]) for fn in false_negatives],
            facecolors="none",
            edgecolors="#dc2626",
            s=110,
            linewidths=1.8,
            label=f"False Negatives (n={len(false_negatives)})",
        )

    ax.axhline(cliff_mm, color="#dc2626", linestyle="--", linewidth=1.2, label=f"MuJoCo cliff ({cliff_mm} mm)")
    ax.axvline(reproj_thresh_px, color="#64748b", linestyle=":", linewidth=1.2, label=f"PnP gate ({reproj_thresh_px} px)")
    ax.set_xlabel("2D PnP Reprojection Residual (px)")
    ax.set_ylabel("|delta_click_mm| = |h_sys - h_true| (mm)")
    sp_txt = f"Spearman rho={corr['spearman_rho']}, p={corr['spearman_p']}" if corr["spearman_rho"] is not None else "correlation unavailable"
    ax.set_title(f"Real camera_oblique PnP Residual vs. Grasp Error ({sp_txt})")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    plot_path = target_dir / "pnp_reproj_vs_delta_click.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    report.update({
        "overall": overall,
        "per_view_tag": per_view_tag,
        "correlation": corr,
        "false_negatives": false_negatives,
        "scatter_plot": str(plot_path),
    })
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze physical camera_oblique JSONL logs.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--failed-attempts", type=Path, help="Default: camera_oblique_failed_attempts.jsonl next to --input")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--cliff-mm", type=float, default=2.5)
    parser.add_argument("--reproj-thresh-px", type=float, default=2.0)
    args = parser.parse_args()
    report = analyze_camera_oblique(
        input_path=args.input,
        out_dir=args.out_dir,
        cliff_mm=args.cliff_mm,
        reproj_thresh_px=args.reproj_thresh_px,
        failed_path=args.failed_attempts,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
