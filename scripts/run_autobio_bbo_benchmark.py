"""Run real-physics 7D black-box optimization comparison inside AutoBio MuJoCo 3.3.0.

Executes paired multi-seed evaluations for B1 (Standard cBO), B2 (Static Prior BO),
B4 (Interactive BO), Full Agentic WebAR BBO, and Ablation (-PriorRevision) over real
MuJoCo rollouts (no mock LLM claims; no future-stage leakage).

Run using isolated AutoBio Python:
    PYTHONPATH=src third_party/.venv_autobio/bin/python scripts/run_autobio_bbo_benchmark.py --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import statistics
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webar_bbo import (  # noqa: E402
    AUTOBIO_7D_TASK_CONTEXT,
    AUTOBIO_HARD_7D_TASK_CONTEXT,
    AutoBioMuJoCoEvaluator,
    AutoBioWebARHumanOracle,
    BBOAblationConfig,
    FullAgenticWebARBBOOptimizer,
    JsonlTrialLogger,
    MethodId,
    SkillParams,
    StageName,
    TaskContext,
    create_optimizer,
)

AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"

_WORKER_EVALUATORS: dict[str, AutoBioMuJoCoEvaluator] = {}


def _get_worker_evaluator(variant: str = "nominal") -> AutoBioMuJoCoEvaluator:
    if variant not in _WORKER_EVALUATORS:
        _WORKER_EVALUATORS[variant] = AutoBioMuJoCoEvaluator(AUTOBIO_DIR, env_seed=0, variant=variant)
    return _WORKER_EVALUATORS[variant]


def run_sanity_check(variant: str = "nominal") -> dict:
    """Verify nominal or cluttered_wet reference success and physical stage failures in real MuJoCo."""
    ev = _get_worker_evaluator(variant)
    if variant == "cluttered_wet":
        ctx = AUTOBIO_HARD_7D_TASK_CONTEXT
        good = SkillParams(
            grasp_height=0.112,
            approach_offset=0.055,
            grip_width=0.015,
            lift_speed=0.14,
            pre_place_height=0.185,
            insert_speed=0.12,
            release_height=0.005,
        )
        bad_grasp = SkillParams(
            grasp_height=0.085,
            approach_offset=0.055,
            grip_width=0.015,
            lift_speed=0.14,
            pre_place_height=0.185,
            insert_speed=0.12,
            release_height=0.005,
        )
        bad_transport = SkillParams(
            grasp_height=0.112,
            approach_offset=0.055,
            grip_width=0.015,
            lift_speed=0.14,
            pre_place_height=0.115,
            insert_speed=0.12,
            release_height=0.005,
        )
        res_good = ev.evaluate(ctx, good)
        res_bad_g = ev.evaluate(ctx, bad_grasp)
        res_bad_t = ev.evaluate(ctx, bad_transport)
        if not res_good.success:
            raise RuntimeError(f"Hard sanity check failed: good ref failed at {res_good.failed_stage}")
        if res_bad_g.success or res_bad_g.failed_stage != StageName.GRASP:
            raise RuntimeError(
                f"Hard sanity check failed: bad grasp gave success={res_bad_g.success}, stage={res_bad_g.failed_stage}"
            )
        if res_bad_t.success or res_bad_t.failed_stage != StageName.TRANSPORT:
            raise RuntimeError(
                f"Hard sanity check failed: bad transport gave success={res_bad_t.success}, stage={res_bad_t.failed_stage}"
            )
        return {
            "variant": variant,
            "good_success": res_good.success,
            "good_obj": round(res_good.objective_score, 4),
            "good_horiz_mm": round(res_good.pos_error_m * 1000.0, 3),
            "bad_grasp_stage": res_bad_g.failed_stage.value if res_bad_g.failed_stage else None,
            "bad_grasp_margins": {k.value: round(v, 3) for k, v in res_bad_g.stage_margins.items()},
            "bad_transport_stage": res_bad_t.failed_stage.value if res_bad_t.failed_stage else None,
            "bad_transport_margins": {k.value: round(v, 3) for k, v in res_bad_t.stage_margins.items()},
        }

    good = SkillParams(
        grasp_height=0.105,
        approach_offset=0.065,
        grip_width=0.020,
        lift_speed=0.25,
        pre_place_height=0.110,
        insert_speed=0.20,
        release_height=0.004,
    )
    bad_grasp = SkillParams(
        grasp_height=0.135,
        approach_offset=0.040,
        grip_width=0.044,
        lift_speed=0.25,
        pre_place_height=0.110,
        insert_speed=0.20,
        release_height=0.004,
    )
    res_good = ev.evaluate(AUTOBIO_7D_TASK_CONTEXT, good)
    res_bad = ev.evaluate(AUTOBIO_7D_TASK_CONTEXT, bad_grasp)
    if not res_good.success:
        raise RuntimeError(f"Sanity check failed: nominal 7D params failed at {res_good.failed_stage}")
    if res_bad.success or res_bad.failed_stage != StageName.GRASP:
        raise RuntimeError(
            f"Sanity check failed: bad grasp params gave success={res_bad.success}, stage={res_bad.failed_stage}"
        )
    return {
        "variant": variant,
        "good_success": res_good.success,
        "good_obj": round(res_good.objective_score, 4),
        "good_horiz_mm": round(res_good.pos_error_m * 1000.0, 3),
        "bad_success": res_bad.success,
        "bad_stage": res_bad.failed_stage.value if res_bad.failed_stage else None,
        "bad_margins": {k.value: round(v, 3) for k, v in res_bad.stage_margins.items()},
    }


def _run_single_job(job: dict) -> dict:
    variant = str(job.get("variant", "nominal"))
    label = str(job["label"])
    method_str = str(job["method_id"])
    regime = str(job["regime"])
    seed = int(job["seed"])
    budget = int(job["budget"])
    human_budget = int(job["human_budget"])
    ablation_dict = job.get("ablation")

    ev = _get_worker_evaluator(variant)
    ctx = AUTOBIO_HARD_7D_TASK_CONTEXT if variant == "cluttered_wet" else AUTOBIO_7D_TASK_CONTEXT

    ablation = BBOAblationConfig(**ablation_dict) if ablation_dict else None
    if label in ("ABLATION_NO_PRIOR_REV", "ABLATION_NO_STAGE_CREDIT"):
        opt = FullAgenticWebARBBOOptimizer(ablation=ablation)
    else:
        opt = create_optimizer(MethodId(method_str), ablation=ablation)

    oracle: AutoBioWebARHumanOracle | None = None
    initial_hints = None
    if regime in ("noisy_oblique", "misleading"):
        oracle = AutoBioWebARHumanOracle(regime=regime, seed=100 + seed, variant=variant)
        if label != "B4_INTERACTIVE_BO":
            initial_hints, _, _ = oracle.initial_hints(ctx)

    t0 = time.perf_counter()
    records, summary = opt.optimize(
        ev,
        ctx,
        budget=budget,
        human_budget=human_budget,
        oracle=(
            oracle
            if label
            in (
                "B4_INTERACTIVE_BO",
                "FULL_AGENTIC_WEBAR_BBO",
                "ABLATION_NO_PRIOR_REV",
                "ABLATION_NO_STAGE_CREDIT",
            )
            else None
        ),
        initial_hints=initial_hints,
        seed=seed,
        prior_regime=regime,
    )
    wall_sec = round(time.perf_counter() - t0, 3)

    return {
        "variant": variant,
        "label": label,
        "regime": regime,
        "seed": seed,
        "wall_sec": wall_sec,
        "summary": summary.to_dict(),
        "records": [
            {
                **r.to_dict(),
                "benchmark_variant": variant,
                "benchmark_label": label,
                "benchmark_regime": regime,
                "benchmark_seed": seed,
            }
            for r in records
        ],
    }


def _write_outputs(
    out_dir: Path,
    *,
    variant: str,
    ctx: TaskContext,
    budget: int,
    human_budget: int,
    seeds: list[int],
    total_jobs: int,
    t_start: float,
    sanity: dict,
    job_outputs: list[dict],
) -> tuple[Path, Path, dict]:
    sorted_outputs = sorted(job_outputs, key=lambda r: (r["label"], r["regime"], r["seed"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "autobio_hard_7d_bbo" if variant == "cluttered_wet" else "autobio_7d_bbo"
    trials_path = out_dir / f"{stem}_trials.jsonl"
    trials_tmp = out_dir / f"{stem}_trials.jsonl.tmp"
    with trials_tmp.open("w", encoding="utf-8") as fh:
        for res in sorted_outputs:
            for rec in res["records"]:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    trials_tmp.replace(trials_path)

    # Aggregate summary rows preserving honest per-method / per-regime averages
    grouped: dict[tuple[str, str], list[dict]] = {}
    for res in sorted_outputs:
        grouped.setdefault((res["label"], res["regime"]), []).append(res)

    table_rows: list[dict] = []
    for (label, regime), items in grouped.items():
        n = len(items)
        succs = [r for r in items if r["summary"]["final_success"]]
        objs = [float(r["summary"]["best_feasible_objective"]) for r in succs]
        firsts = [int(r["summary"]["first_success_trial"]) for r in succs]
        queries = [int(r["summary"]["human_queries_used"]) for r in items]
        hsecs = [float(r["summary"]["total_human_sec"]) for r in items]
        verifs = [1 if r["summary"]["verified_best"] else 0 for r in items]
        walls = [float(r["wall_sec"]) for r in items]
        table_rows.append({
            "label": label,
            "regime": regime,
            "runs": n,
            "success_count": len(succs),
            "success_rate_pct": round(100.0 * len(succs) / n, 1),
            "mean_best_feasible_obj": round(statistics.mean(objs), 4) if objs else None,
            "mean_first_success_trial": round(statistics.mean(firsts), 2) if firsts else None,
            "mean_human_queries": round(statistics.mean(queries), 2),
            "mean_human_sec": round(statistics.mean(hsecs), 2),
            "verified_rate_pct": round(100.0 * sum(verifs) / n, 1),
            "mean_wall_sec": round(statistics.mean(walls), 2),
        })

    summary_doc = {
        "task_id": ctx.task_id,
        "variant": variant,
        "budget": budget,
        "human_budget": human_budget,
        "seeds": seeds,
        "completed_jobs": len(sorted_outputs),
        "total_jobs": total_jobs,
        "total_mujoco_rollouts": sum(len(r["records"]) for r in sorted_outputs),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "sanity_check": sanity,
        "rows": table_rows,
        "per_run_summaries": [
            {
                "label": r["label"],
                "regime": r["regime"],
                "seed": r["seed"],
                "wall_sec": r["wall_sec"],
                **r["summary"],
            }
            for r in sorted_outputs
        ],
    }
    summary_path = out_dir / f"{stem}_summary.json"
    summary_tmp = out_dir / f"{stem}_summary.json.tmp"
    summary_tmp.write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    summary_tmp.replace(summary_path)
    return trials_path, summary_path, summary_doc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run real AutoBio MuJoCo 7D BBO comparative benchmark."
    )
    parser.add_argument("--variant", choices=["nominal", "cluttered_wet"], default="nominal")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=int, default=10)
    parser.add_argument("--human-budget", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "pilot_1130",
    )
    parser.add_argument("--sanity-only", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.sanity_only:
        sanity = run_sanity_check(args.variant)
        print("Sanity Check:", json.dumps(sanity, indent=2), flush=True)
        return 0

    ctx = AUTOBIO_HARD_7D_TASK_CONTEXT if args.variant == "cluttered_wet" else AUTOBIO_7D_TASK_CONTEXT
    specs = [
        ("B1_STANDARD_CBO", MethodId.B1_STANDARD_CBO.value, "cold_start", None, 0),
        ("B2_STATIC_PRIOR_BO", MethodId.B2_STATIC_PRIOR_BO.value, "noisy_oblique", None, 0),
        ("B2_STATIC_PRIOR_BO", MethodId.B2_STATIC_PRIOR_BO.value, "misleading", None, 0),
        ("B4_INTERACTIVE_BO", MethodId.B4_INTERACTIVE_BO.value, "noisy_oblique", None, args.human_budget),
        ("FULL_AGENTIC_WEBAR_BBO", MethodId.FULL_AGENTIC_WEBAR_BBO.value, "noisy_oblique", None, args.human_budget),
        ("FULL_AGENTIC_WEBAR_BBO", MethodId.FULL_AGENTIC_WEBAR_BBO.value, "misleading", None, args.human_budget),
        (
            "ABLATION_NO_PRIOR_REV",
            MethodId.FULL_AGENTIC_WEBAR_BBO.value,
            "misleading",
            {"use_stage_credit": True, "use_prior_revision": False, "use_voi_ask_gate": True, "use_selective_transfer": True},
            args.human_budget,
        ),
    ]
    if args.variant == "cluttered_wet":
        specs.append((
            "ABLATION_NO_STAGE_CREDIT",
            MethodId.FULL_AGENTIC_WEBAR_BBO.value,
            "misleading",
            {"use_stage_credit": False, "use_prior_revision": True, "use_voi_ask_gate": True, "use_selective_transfer": True},
            args.human_budget,
        ))

    jobs: list[dict] = []
    for label, mid, regime, abl, hb in specs:
        for s in args.seeds:
            jobs.append({
                "variant": args.variant,
                "label": label,
                "method_id": mid,
                "regime": regime,
                "seed": s,
                "budget": args.budget,
                "human_budget": hb,
                "ablation": abl,
            })

    job_outputs: list[dict] = []
    total_jobs = len(jobs)
    stem = "autobio_hard_7d_bbo" if args.variant == "cluttered_wet" else "autobio_7d_bbo"
    summary_path = args.out_dir / f"{stem}_summary.json"
    summary_doc: dict = {"total_mujoco_rollouts": 0, "rows": []}

    if args.workers <= 1:
        sanity = run_sanity_check(args.variant)
        print("Sanity Check:", json.dumps(sanity, indent=2), flush=True)
        for idx, j in enumerate(jobs, start=1):
            res = _run_single_job(j)
            job_outputs.append(res)
            print(
                f"[{idx}/{total_jobs}] Done {res['label']} [{res['regime']}] seed={res['seed']} -> "
                f"succ={res['summary']['final_success']} obj={res['summary']['best_feasible_objective']} "
                f"q={res['summary']['human_queries_used']} wall={res['wall_sec']}s",
                flush=True,
            )
            _, summary_path, summary_doc = _write_outputs(
                args.out_dir,
                variant=args.variant,
                ctx=ctx,
                budget=args.budget,
                human_budget=args.human_budget,
                seeds=args.seeds,
                total_jobs=total_jobs,
                t_start=t_start,
                sanity=sanity,
                job_outputs=job_outputs,
            )
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as pool:
            sanity = pool.submit(run_sanity_check, args.variant).result()
            print("Sanity Check:", json.dumps(sanity, indent=2), flush=True)
            futs = [pool.submit(_run_single_job, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), start=1):
                res = fut.result()
                job_outputs.append(res)
                print(
                    f"[{idx}/{total_jobs}] Done {res['label']} [{res['regime']}] seed={res['seed']} -> "
                    f"succ={res['summary']['final_success']} obj={res['summary']['best_feasible_objective']} "
                    f"q={res['summary']['human_queries_used']} wall={res['wall_sec']}s",
                    flush=True,
                )
                _, summary_path, summary_doc = _write_outputs(
                    args.out_dir,
                    variant=args.variant,
                    ctx=ctx,
                    budget=args.budget,
                    human_budget=args.human_budget,
                    seeds=args.seeds,
                    total_jobs=total_jobs,
                    t_start=t_start,
                    sanity=sanity,
                    job_outputs=job_outputs,
                )

    print(f"\nSaved {summary_doc['total_mujoco_rollouts']} real rollouts to {summary_path}")
    print(json.dumps(summary_doc["rows"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
