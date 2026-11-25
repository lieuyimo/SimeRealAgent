"""Non-parametric statistical analysis (Mann-Whitney U, Wilcoxon, Fisher, Bootstrap 95% CIs)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROUTE_A_DIR = REPO_ROOT / "experiments" / "route_a_validation"
DEFAULT_REMOTE_V2_DIR = REPO_ROOT / "experiments" / "remote_webar4070_v2"


def bootstrap_ci(
    values: list[float],
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "ci95": None}
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 1 or float(np.std(arr)) == 0.0:
        v = round(float(arr[0]), 4)
        return {"n": int(arr.size), "mean": v, "median": v, "ci95": [v, v]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def _penalized_obj(run: dict[str, Any], fail_floor: float = -1.0) -> float:
    val = run.get("best_feasible_objective")
    return float(val) if (run.get("final_success") and val is not None) else fail_floor


def compare_groups(
    name: str,
    runs_a: list[dict[str, Any]],
    runs_b: list[dict[str, Any]],
    paired: bool = False,
) -> dict[str, Any]:
    succ_a = sum(1 for r in runs_a if r["final_success"])
    succ_b = sum(1 for r in runs_b if r["final_success"])
    n_a, n_b = len(runs_a), len(runs_b)

    _, fisher_p = stats.fisher_exact([[succ_a, n_a - succ_a], [succ_b, n_b - succ_b]])

    pen_a = [_penalized_obj(r) for r in runs_a]
    pen_b = [_penalized_obj(r) for r in runs_b]
    feas_a = [float(r["best_feasible_objective"]) for r in runs_a if r["final_success"] and r.get("best_feasible_objective") is not None]
    feas_b = [float(r["best_feasible_objective"]) for r in runs_b if r["final_success"] and r.get("best_feasible_objective") is not None]

    _, mwu_pen_p = stats.mannwhitneyu(pen_a, pen_b, alternative="two-sided") if (n_a and n_b) else (0.0, 1.0)
    mwu_feas_p: float | None = None
    if feas_a and feas_b:
        _, mwu_feas_p = stats.mannwhitneyu(feas_a, feas_b, alternative="two-sided")

    wilcoxon_pen_p: float | None = None
    if paired and n_a == n_b and n_a > 0:
        diffs = np.asarray(pen_a) - np.asarray(pen_b)
        if np.allclose(diffs, 0.0):
            wilcoxon_pen_p = 1.0
        else:
            _, wilcoxon_pen_p = stats.wilcoxon(pen_a, pen_b, zero_method="wilcox")

    q_a = [float(r.get("human_queries_used", 0)) for r in runs_a]
    q_b = [float(r.get("human_queries_used", 0)) for r in runs_b]
    _, mwu_q_p = stats.mannwhitneyu(q_a, q_b, alternative="two-sided") if (n_a and n_b) else (0.0, 1.0)

    return {
        "comparison": name,
        "paired": paired,
        "a_success": f"{succ_a}/{n_a} ({100.0 * succ_a / max(1, n_a):.1f}%)",
        "b_success": f"{succ_b}/{n_b} ({100.0 * succ_b / max(1, n_b):.1f}%)",
        "fisher_exact_p": round(float(fisher_p), 6),
        "a_penalized_obj": bootstrap_ci(pen_a),
        "b_penalized_obj": bootstrap_ci(pen_b),
        "mannwhitney_penalized_obj_p": round(float(mwu_pen_p), 6),
        "wilcoxon_penalized_obj_p": round(float(wilcoxon_pen_p), 6) if wilcoxon_pen_p is not None else None,
        "a_feasible_obj": bootstrap_ci(feas_a),
        "b_feasible_obj": bootstrap_ci(feas_b),
        "mannwhitney_feasible_obj_p": round(float(mwu_feas_p), 6) if mwu_feas_p is not None else None,
        "a_queries": bootstrap_ci(q_a),
        "b_queries": bootstrap_ci(q_b),
        "mannwhitney_queries_p": round(float(mwu_q_p), 6),
    }


def analyze_all(route_a_dir: Path = DEFAULT_ROUTE_A_DIR, remote_v2_dir: Path = DEFAULT_REMOTE_V2_DIR) -> dict[str, Any]:
    results: dict[str, Any] = {"sections": {}}
    md_lines: list[str] = ["# Route A Statistical Summary (Non-Parametric Tests & 95% Bootstrap CIs)\n"]

    # 1. 10-Seed Cluttered Wet 7D
    cw_path = route_a_dir / "expanded_10seed" / "cluttered_wet_10seed_summary.json"
    if cw_path.is_file():
        cw = json.loads(cw_path.read_text(encoding="utf-8"))
        runs = cw["per_run_summaries"]
        by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in runs:
            by_key.setdefault((r["label"], r["regime"]), []).append(r)

        descs = {
            f"{lbl}__{reg}": {
                "runs": len(grp),
                "succ_ci": bootstrap_ci([1.0 if r["final_success"] else 0.0 for r in grp]),
                "feas_obj_ci": bootstrap_ci(
                    [float(r["best_feasible_objective"]) for r in grp if r["final_success"]]
                ),
                "pen_obj_ci": bootstrap_ci([_penalized_obj(r) for r in grp]),
                "queries_ci": bootstrap_ci([float(r["human_queries_used"]) for r in grp]),
                "human_sec_ci": bootstrap_ci([float(r["total_human_sec"]) for r in grp]),
            }
            for (lbl, reg), grp in sorted(by_key.items())
        }
        comps = []
        pairs = [
            ("FULL_noisy vs B1_cold", ("FULL_AGENTIC_WEBAR_BBO", "noisy_oblique"), ("B1_STANDARD_CBO", "cold_start"), True),
            ("FULL_noisy vs B4_noisy", ("FULL_AGENTIC_WEBAR_BBO", "noisy_oblique"), ("B4_INTERACTIVE_BO", "noisy_oblique"), True),
            ("FULL_noisy vs B2_noisy", ("FULL_AGENTIC_WEBAR_BBO", "noisy_oblique"), ("B2_STATIC_PRIOR_BO", "noisy_oblique"), True),
            ("FULL_misleading vs B2_misleading", ("FULL_AGENTIC_WEBAR_BBO", "misleading"), ("B2_STATIC_PRIOR_BO", "misleading"), True),
            ("FULL_misleading vs -PriorRevision", ("FULL_AGENTIC_WEBAR_BBO", "misleading"), ("ABLATION_NO_PRIOR_REV", "misleading"), True),
            ("FULL_misleading vs -StageCredit", ("FULL_AGENTIC_WEBAR_BBO", "misleading"), ("ABLATION_NO_STAGE_CREDIT", "misleading"), True),
        ]
        for cname, ka, kb, paired in pairs:
            if ka in by_key and kb in by_key:
                ga = sorted(by_key[ka], key=lambda r: r["seed"])
                gb = sorted(by_key[kb], key=lambda r: r["seed"])
                comps.append(compare_groups(cname, ga, gb, paired=paired))
        results["sections"]["cluttered_wet_10seed"] = {"descriptives": descs, "comparisons": comps}
        md_lines.append("## 1. Cluttered-Wet 7D (10 Seeds)\n")
        for c in comps:
            md_lines.append(
                f"- **{c['comparison']}**: {c['a_success']} vs. {c['b_success']} "
                f"(Fisher p={c['fisher_exact_p']}, MWU pen-obj p={c['mannwhitney_penalized_obj_p']}, "
                f"Wilcoxon p={c['wilcoxon_penalized_obj_p']}, queries MWU p={c['mannwhitney_queries_p']})"
            )
        md_lines.append("")

    # 2. 10-Seed Selective Transfer (H=0)
    xf_path = route_a_dir / "expanded_10seed" / "transfer_10seed_summary.json"
    if xf_path.is_file():
        xf = json.loads(xf_path.read_text(encoding="utf-8"))
        runs = xf["per_run_summaries"]
        by_lbl: dict[str, list[dict[str, Any]]] = {}
        for r in runs:
            by_lbl.setdefault(r["label"], []).append(r)
        comps = []
        for base_lbl in ("TRANSFER_COLD_START", "TRANSFER_NAIVE_STATIC", "TRANSFER_NAIVE_WITH_REV"):
            if "TRANSFER_SELECTIVE_SCOPE" in by_lbl and base_lbl in by_lbl:
                ga = sorted(by_lbl["TRANSFER_SELECTIVE_SCOPE"], key=lambda r: r["seed"])
                gb = sorted(by_lbl[base_lbl], key=lambda r: r["seed"])
                comps.append(compare_groups(f"SELECTIVE_SCOPE vs {base_lbl}", ga, gb, paired=True))
        results["sections"]["transfer_10seed"] = {
            "descriptives": {
                lbl: {
                    "runs": len(grp),
                    "succ_ci": bootstrap_ci([1.0 if r["final_success"] else 0.0 for r in grp]),
                    "feas_obj_ci": bootstrap_ci(
                        [float(r["best_feasible_objective"]) for r in grp if r["final_success"]]
                    ),
                }
                for lbl, grp in sorted(by_lbl.items())
            },
            "comparisons": comps,
        }
        md_lines.append("## 2. Selective Transfer H=0 (10 Seeds)\n")
        for c in comps:
            md_lines.append(
                f"- **{c['comparison']}**: {c['a_success']} vs. {c['b_success']} "
                f"(Fisher p={c['fisher_exact_p']}, Wilcoxon p={c['wilcoxon_penalized_obj_p']})"
            )
        md_lines.append("")

    # 3. Overlapping E_ground Residual Stress Test (0%, 10%, 20%, 30%)
    ov_path = route_a_dir / "overlapping_residual" / "overlapping_residual_summary.json"
    if ov_path.is_file():
        ov = json.loads(ov_path.read_text(encoding="utf-8"))
        runs = ov["per_run_summaries"]
        static_runs = sorted(
            [r for r in runs if r["overlap_regime"] == "shared_baseline" and r["method"] == "STATIC_PRIOR_BO"],
            key=lambda r: (r["setting_id"], r["condition_id"]),
        )
        fixed_runs = sorted(
            [r for r in runs if r["overlap_regime"] == "shared_baseline" and r["method"] == "FIXED_ORDER_RECOVERY"],
            key=lambda r: (r["setting_id"], r["condition_id"]),
        )
        ov_comps = []
        for reg_name in ("overlap_0pct", "overlap_10pct", "overlap_20pct", "overlap_30pct"):
            dual = sorted(
                [r for r in runs if r["overlap_regime"] == reg_name and r["method"] == "DUAL_EVIDENCE_SCHEDULER"],
                key=lambda r: (r["setting_id"], r["condition_id"]),
            )
            if dual and fixed_runs:
                ov_comps.append(compare_groups(f"{reg_name}: DUAL vs FIXED", dual, fixed_runs, paired=True))
            if dual and static_runs:
                ov_comps.append(compare_groups(f"{reg_name}: DUAL vs STATIC", dual, static_runs, paired=True))
        results["sections"]["overlapping_residual"] = {"comparisons": ov_comps}
        md_lines.append("## 3. Overlapping E_ground Residuals (0% / 10% / 20% / 30% FP/FN)\n")
        for c in ov_comps:
            md_lines.append(
                f"- **{c['comparison']}**: {c['a_success']} vs. {c['b_success']} "
                f"(Fisher p={c['fisher_exact_p']}, Wilcoxon p={c['wilcoxon_penalized_obj_p']}, "
                f"queries MWU p={c['mannwhitney_queries_p']})"
            )
        md_lines.append("")

    # 4. Existing 3-Method Paired Recovery (12 runs/method on remote_webar4070_v2)
    pr_path = remote_v2_dir / "paired_recovery_3method_summary.json"
    if pr_path.is_file():
        pr = json.loads(pr_path.read_text(encoding="utf-8"))
        runs = pr["per_run_summaries"]
        by_m: dict[str, list[dict[str, Any]]] = {}
        for r in runs:
            by_m.setdefault(r["method"], []).append(r)
        pr_comps = []
        for bm in ("FIXED_ORDER_RECOVERY", "STATIC_PRIOR_BO"):
            if "DUAL_EVIDENCE_SCHEDULER" in by_m and bm in by_m:
                ga = sorted(by_m["DUAL_EVIDENCE_SCHEDULER"], key=lambda r: (r["setting_id"], r["condition_id"]))
                gb = sorted(by_m[bm], key=lambda r: (r["setting_id"], r["condition_id"]))
                pr_comps.append(compare_groups(f"3method_paired: DUAL vs {bm}", ga, gb, paired=True))
        results["sections"]["paired_recovery_3method"] = {"comparisons": pr_comps}

    out_json = route_a_dir / "statistical_summary.json"
    out_md = route_a_dir / "statistical_summary.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Route A statistical power & CIs.")
    parser.add_argument("--route-a-dir", type=Path, default=DEFAULT_ROUTE_A_DIR)
    parser.add_argument("--remote-v2-dir", type=Path, default=DEFAULT_REMOTE_V2_DIR)
    args = parser.parse_args()
    analyze_all(args.route_a_dir, args.remote_v2_dir)


if __name__ == "__main__":
    main()
