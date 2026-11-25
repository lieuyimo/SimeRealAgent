"""Overlapping / noisy E_ground residual benchmark around the 2.5 mm recovery decision boundary.

Compares STATIC_PRIOR_BO, FIXED_ORDER_RECOVERY ([REPICK, REALIGN]), and
DUAL_EVIDENCE_SCHEDULER across 0%, 10%, 20%, and 30% controlled FP/FN overlap rates
in [1.5, 4.5] mm across 5 MuJoCo settings x 4 crossed conditions (120 jobs, 1,440 rollouts).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import run_paired_recovery_3method as pr3  # noqa: E402
from webar_bbo import (  # noqa: E402
    AUTOBIO_7D_TASK_CONTEXT,
    AUTOBIO_HARD_7D_TASK_CONTEXT,
    BENCHMARK_TASKS,
    PhysicsSkillSimulator,
)


DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "route_a_validation" / "overlapping_residual"

OVERLAP_SETTINGS: tuple[dict[str, Any], ...] = (
    {"setting_id": "setting1_nominal_s0", "variant": "nominal", "env_seed": 0, "opt_seed": 0},
    {"setting_id": "setting2_nominal_s1", "variant": "nominal", "env_seed": 0, "opt_seed": 1},
    {"setting_id": "setting3_cluttered_wet_s0", "variant": "cluttered_wet", "env_seed": 0, "opt_seed": 0},
    {"setting_id": "setting4_cluttered_wet_s1", "variant": "cluttered_wet", "env_seed": 0, "opt_seed": 1},
    {"setting_id": "setting5_cluttered_wet_s2", "variant": "cluttered_wet", "env_seed": 0, "opt_seed": 2},
)

OVERLAP_REGIMES: tuple[tuple[str, float], ...] = (
    ("overlap_0pct", 0.0),
    ("overlap_10pct", 0.10),
    ("overlap_20pct", 0.20),
    ("overlap_30pct", 0.30),
)


def _sample_clipped_gauss(rng: random.Random, mu: float, sigma: float, lo: float, hi: float) -> float:
    return round(max(lo, min(hi, rng.gauss(mu, sigma))), 3)


def build_stratified_residuals(
    error_rate: float,
    seed: int = 2026,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Assign stratified exact FP/FN residuals around 2.5 mm over the 10 acc + 10 drift episodes."""
    acc_pairs = [
        (st["setting_id"], cid)
        for st in OVERLAP_SETTINGS
        for cid, is_drifted, _ in pr3.CONDITIONS
        if not is_drifted
    ]
    drift_pairs = [
        (st["setting_id"], cid)
        for st in OVERLAP_SETTINGS
        for cid, is_drifted, _ in pr3.CONDITIONS
        if is_drifted
    ]
    n_err = int(round(error_rate * len(acc_pairs)))
    rng = random.Random(seed + int(round(error_rate * 1000)))
    acc_shuffled = list(acc_pairs)
    drift_shuffled = list(drift_pairs)
    rng.shuffle(acc_shuffled)
    rng.shuffle(drift_shuffled)
    fp_set = set(acc_shuffled[:n_err])
    fn_set = set(drift_shuffled[:n_err])

    assignment: dict[tuple[str, str], dict[str, Any]] = {}
    for pair in acc_pairs:
        is_fp = pair in fp_set
        if error_rate == 0.0:
            res_mm = round(rng.uniform(1.1, 1.9), 3)
        elif is_fp:
            res_mm = _sample_clipped_gauss(rng, 3.35, 0.45, 2.60, 4.35)
        else:
            res_mm = _sample_clipped_gauss(rng, 1.95, 0.30, 1.50, 2.42)
        assignment[pair] = {
            "initial_residual_mm": res_mm,
            "is_false_positive": is_fp,
            "is_false_negative": False,
        }

    for pair in drift_pairs:
        is_fn = pair in fn_set
        if error_rate == 0.0:
            res_mm = round(rng.uniform(8.0, 11.2), 3)
        elif is_fn:
            res_mm = _sample_clipped_gauss(rng, 2.00, 0.25, 1.50, 2.42)
        else:
            res_mm = _sample_clipped_gauss(rng, 3.55, 0.50, 2.65, 4.50)
        assignment[pair] = {
            "initial_residual_mm": res_mm,
            "is_false_positive": False,
            "is_false_negative": is_fn,
        }
    return assignment


def _patched_run_episode(
    evaluator: Any,
    ctx: Any,
    setting: dict[str, Any],
    condition_id: str,
    is_drifted: bool,
    is_good_suggestion: bool,
    method: pr3.RecoveryMethodId,
    regime_name: str,
    residual_spec: dict[str, Any],
    budget: int = 12,
    human_budget: int = 2,
    recovery_policy: Callable[[dict[str, Any]], str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one matched paired-recovery episode with controlled overlapping initial E_ground."""
    orig_cls = pr3.MappedWebARRecoveryOracle
    init_res_mm = float(residual_spec["initial_residual_mm"])

    class OverlappingOracle(orig_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._grounding_residual_mm = init_res_mm

    pr3.MappedWebARRecoveryOracle = OverlappingOracle  # type: ignore[misc]
    try:
        logs, summary = pr3.run_single_paired_recovery_episode(
            evaluator=evaluator,
            ctx=ctx,
            variant=setting["variant"],
            condition_id=condition_id,
            is_drifted=is_drifted,
            is_good_suggestion=is_good_suggestion,
            method=method,
            opt_seed=int(setting["opt_seed"]),
            budget=budget,
            human_budget=human_budget,
            setting_id=setting["setting_id"],
            recovery_policy=recovery_policy,
        )
    finally:
        pr3.MappedWebARRecoveryOracle = orig_cls  # type: ignore[misc]

    summary["overlap_regime"] = regime_name
    summary["initial_grounding_residual_mm"] = init_res_mm
    summary["is_false_positive"] = bool(residual_spec["is_false_positive"])
    summary["is_false_negative"] = bool(residual_spec["is_false_negative"])
    for rec in logs:
        rec["overlap_regime"] = regime_name
        rec["initial_grounding_residual_mm"] = init_res_mm
    return logs, summary


def _run_worker_job(job: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    use_surrogate = bool(job.get("use_surrogate", False))
    variant = job["variant"]
    if use_surrogate:
        ctx = BENCHMARK_TASKS["cluttered_transport" if variant == "cluttered_wet" else "standard_transfer"]
        ev = PhysicsSkillSimulator(seed=int(job["opt_seed"]))
    else:
        ev = pr3._get_autobio_evaluator(variant, int(job["env_seed"]))
        ctx = AUTOBIO_HARD_7D_TASK_CONTEXT if variant == "cluttered_wet" else AUTOBIO_7D_TASK_CONTEXT

    logs, rsum = _patched_run_episode(
        evaluator=ev,
        ctx=ctx,
        setting=job,
        condition_id=job["condition_id"],
        is_drifted=job["is_drifted"],
        is_good_suggestion=job["is_good_suggestion"],
        method=pr3.RecoveryMethodId(job["method"]),
        regime_name=job["overlap_regime"],
        residual_spec=job["residual_spec"],
        budget=int(job["budget"]),
        human_budget=int(job["human_budget"]),
    )
    rsum["wall_sec"] = round(time.perf_counter() - t0, 2)
    return logs, rsum


def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    succ = [r for r in runs if r["final_success"]]
    return {
        "runs": len(runs),
        "success_count": len(succ),
        "success_rate_pct": round(100.0 * len(succ) / max(1, len(runs)), 1),
        "mean_best_feasible_obj": (
            round(statistics.mean(float(r["best_feasible_objective"]) for r in succ), 4) if succ else None
        ),
        "mean_first_success_trial": (
            round(statistics.mean(float(r["first_success_trial"]) for r in succ), 2) if succ else None
        ),
        "verified_rate_pct": round(
            100.0 * sum(1 for r in runs if r["verified_best"]) / max(1, len(runs)), 1
        ),
        "mean_human_queries": round(statistics.mean(r["human_queries_used"] for r in runs), 2),
        "mean_realign_calls": round(statistics.mean(r["realign_calls"] for r in runs), 2),
        "mean_repick_calls": round(statistics.mean(r["repick_calls"] for r in runs), 2),
        "mean_simulated_human_sec": round(statistics.mean(r["simulated_human_sec"] for r in runs), 2),
        "fp_count": sum(1 for r in runs if r.get("is_false_positive")),
        "fn_count": sum(1 for r in runs if r.get("is_false_negative")),
        "runtime_errors": sum(r.get("runtime_error_count", 0) for r in runs),
    }


def run_benchmark(
    *,
    workers: int,
    out_dir: Path,
    budget: int = 12,
    human_budget: int = 2,
    resume: bool = False,
    use_surrogate: bool = False,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_path = out_dir / "overlapping_residual_trials.jsonl"
    summary_path = out_dir / "overlapping_residual_summary.json"
    runs_ckpt_path = out_dir / "overlapping_residual_runs_ckpt.jsonl"

    residual_maps = {name: build_stratified_residuals(rate) for name, rate in OVERLAP_REGIMES}

    # Build deterministic job matrix: baselines once (independent of E_ground) + DUAL across 4 overlap regimes
    jobs: list[dict[str, Any]] = []
    for st in OVERLAP_SETTINGS:
        for cid, is_drifted, is_good in pr3.CONDITIONS:
            base_spec = residual_maps["overlap_0pct"][(st["setting_id"], cid)]
            for m in (
                pr3.RecoveryMethodId.STATIC_PRIOR_BO,
                pr3.RecoveryMethodId.FIXED_ORDER_RECOVERY,
            ):
                jobs.append(
                    {
                        **st,
                        "condition_id": cid,
                        "is_drifted": is_drifted,
                        "is_good_suggestion": is_good,
                        "method": m.value,
                        "overlap_regime": "shared_baseline",
                        "residual_spec": base_spec,
                        "budget": budget,
                        "human_budget": human_budget,
                        "use_surrogate": use_surrogate,
                    }
                )
            for reg_name, _ in OVERLAP_REGIMES:
                spec = residual_maps[reg_name][(st["setting_id"], cid)]
                jobs.append(
                    {
                        **st,
                        "condition_id": cid,
                        "is_drifted": is_drifted,
                        "is_good_suggestion": is_good,
                        "method": pr3.RecoveryMethodId.DUAL_EVIDENCE_SCHEDULER.value,
                        "overlap_regime": reg_name,
                        "residual_spec": spec,
                        "budget": budget,
                        "human_budget": human_budget,
                        "use_surrogate": use_surrogate,
                    }
                )

    def _job_key(d: dict[str, Any]) -> tuple[str, str, str, str]:
        return (d["overlap_regime"], d["setting_id"], d["condition_id"], d["method"])

    completed_runs: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    completed_logs: list[dict[str, Any]] = []
    if resume and runs_ckpt_path.is_file() and trials_path.is_file():
        for ln in runs_ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                completed_runs[_job_key(r)] = r
        for ln in trials_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if _job_key(r) in completed_runs:
                    completed_logs.append(r)

    pending = [j for j in jobs if _job_key(j) not in completed_runs]
    print(
        f"Overlapping E_ground benchmark: {len(jobs)} total jobs, "
        f"{len(completed_runs)} resumed, {len(pending)} pending (workers={workers}, surrogate={use_surrogate})"
    )

    if pending:
        ctx_mp = multiprocessing.get_context("spawn")
        mode = "a" if resume else "w"
        with trials_path.open(mode, encoding="utf-8") as f_tr, runs_ckpt_path.open(
            mode, encoding="utf-8"
        ) as f_rn:
            if not resume:
                completed_logs.clear()
                completed_runs.clear()
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx_mp) as pool:
                futs = [pool.submit(_run_worker_job, j) for j in pending]
                for idx, fut in enumerate(as_completed(futs), start=1):
                    logs, rsum = fut.result()
                    completed_runs[_job_key(rsum)] = rsum
                    completed_logs.extend(logs)
                    for row in logs:
                        f_tr.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f_tr.flush()
                    f_rn.write(json.dumps(rsum, ensure_ascii=False) + "\n")
                    f_rn.flush()
                    print(
                        f"  [{len(completed_runs)}/{len(jobs)}] {rsum['overlap_regime']} | "
                        f"{rsum['setting_id']} | {rsum['condition_id']} | {rsum['method']} -> "
                        f"succ={rsum['final_success']} obj={rsum['best_feasible_objective']} "
                        f"E_g={rsum['initial_grounding_residual_mm']}mm"
                    )

    all_runs = sorted(
        completed_runs.values(),
        key=lambda r: (r["overlap_regime"], r["setting_id"], r["condition_id"], r["method"]),
    )

    # Build clean matched comparison rows for every (overlap_regime, method) & (overlap_regime, condition, method)
    baseline_by_m = {
        m.value: [r for r in all_runs if r["overlap_regime"] == "shared_baseline" and r["method"] == m.value]
        for m in (pr3.RecoveryMethodId.STATIC_PRIOR_BO, pr3.RecoveryMethodId.FIXED_ORDER_RECOVERY)
    }

    matched_overall: list[dict[str, Any]] = []
    matched_by_condition: list[dict[str, Any]] = []
    residual_distributions: dict[str, Any] = {}
    for reg_name, rate in OVERLAP_REGIMES:
        dual_runs = [
            r
            for r in all_runs
            if r["overlap_regime"] == reg_name
            and r["method"] == pr3.RecoveryMethodId.DUAL_EVIDENCE_SCHEDULER.value
        ]
        acc_vals = [r["initial_grounding_residual_mm"] for r in dual_runs if not r["is_drifted"]]
        dr_vals = [r["initial_grounding_residual_mm"] for r in dual_runs if r["is_drifted"]]
        residual_distributions[reg_name] = {
            "target_error_rate": rate,
            "acc_residual_mm_min_max": [min(acc_vals), max(acc_vals)] if acc_vals else [],
            "acc_false_positives_gt_2_5mm": sum(1 for v in acc_vals if v > 2.5),
            "drift_residual_mm_min_max": [min(dr_vals), max(dr_vals)] if dr_vals else [],
            "drift_false_negatives_le_2_5mm": sum(1 for v in dr_vals if v <= 2.5),
        }

        for m_name, grp in (
            (pr3.RecoveryMethodId.STATIC_PRIOR_BO.value, baseline_by_m[pr3.RecoveryMethodId.STATIC_PRIOR_BO.value]),
            (pr3.RecoveryMethodId.FIXED_ORDER_RECOVERY.value, baseline_by_m[pr3.RecoveryMethodId.FIXED_ORDER_RECOVERY.value]),
            (pr3.RecoveryMethodId.DUAL_EVIDENCE_SCHEDULER.value, dual_runs),
        ):
            matched_overall.append({"overlap_regime": reg_name, "method": m_name, **_summarize_runs(grp)})
            for cid, _, _ in pr3.CONDITIONS:
                sub = [r for r in grp if r["condition_id"] == cid]
                matched_by_condition.append(
                    {"overlap_regime": reg_name, "condition_id": cid, "method": m_name, **_summarize_runs(sub)}
                )

    summary = {
        "benchmark": "overlapping_grounding_residual_3method",
        "backend": "python_surrogate_smoke" if use_surrogate else "autobio_mujoco_3_3_0",
        "decision_threshold_mm": 2.5,
        "budget": budget,
        "human_budget": human_budget,
        "total_jobs": len(jobs),
        "completed_jobs": len(all_runs),
        "total_rollouts": sum(r["total_rollouts"] for r in all_runs),
        "total_runtime_errors": sum(r["runtime_error_count"] for r in all_runs),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "residual_distributions": residual_distributions,
        "matched_overall": matched_overall,
        "matched_by_condition": matched_by_condition,
        "per_run_summaries": all_runs,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {summary_path} ({summary['total_rollouts']} total rollouts)")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run overlapping E_ground residual benchmark.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--human-budget", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-surrogate", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir
    if args.smoke_surrogate and out_dir == DEFAULT_OUT_DIR:
        out_dir = Path("/tmp/route_a_overlap_smoke")
    run_benchmark(
        workers=args.workers,
        out_dir=out_dir,
        budget=args.budget,
        human_budget=args.human_budget,
        resume=args.resume,
        use_surrogate=args.smoke_surrogate,
    )


if __name__ == "__main__":
    main()
