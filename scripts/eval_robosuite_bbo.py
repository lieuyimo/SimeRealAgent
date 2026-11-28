"""Run matched 7D BBO trials in the robosuite Panda NutAssemblyRound simulator."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import json
from importlib.metadata import version
from math import comb
from pathlib import Path
import statistics
import time
from typing import Any

from webar_bbo.optimizers import (
    BBOAblationConfig,
    FullAgenticWebARBBOOptimizer,
    InteractiveBOOptimizer,
    SkillOptimizer,
    StandardCBOOptimizer,
    StaticPriorBOOptimizer,
)
from webar_bbo.protocol import BlackBoxEvaluator, MethodId, SkillParams, StageName
from webar_bbo.robosuite_evaluator import (
    ROBOSUITE_ROUND_CTX,
    ROBOSUITE_ROUND_REF_PARAMS,
    RobosuiteNutAssemblyEvaluator,
    RobosuiteWebAROracle,
)

METHOD_SPECS: list[tuple[str, str, int, dict[str, bool] | None]] = [
    ("B1_STANDARD_CBO", MethodId.B1_STANDARD_CBO.value, 0, None),
    ("B2_STATIC_PRIOR_BO", MethodId.B2_STATIC_PRIOR_BO.value, 0, None),
    ("B4_INTERACTIVE_BO", MethodId.B4_INTERACTIVE_BO.value, 2, None),
    (
        "FULL_NO_STAGE_CREDIT",
        MethodId.FULL_AGENTIC_WEBAR_BBO.value,
        2,
        {"use_stage_credit": False, "use_prior_revision": True, "use_voi_ask_gate": True, "use_selective_transfer": True},
    ),
    (
        "FULL_NO_PRIOR_REV",
        MethodId.FULL_AGENTIC_WEBAR_BBO.value,
        2,
        {"use_stage_credit": True, "use_prior_revision": False, "use_voi_ask_gate": True, "use_selective_transfer": True},
    ),
    (
        "FULL_AGENTIC_WEBAR_BBO",
        MethodId.FULL_AGENTIC_WEBAR_BBO.value,
        2,
        {"use_stage_credit": True, "use_prior_revision": True, "use_voi_ask_gate": True, "use_selective_transfer": True},
    ),
]

_WORKER_EV: BlackBoxEvaluator | None = None


def _get_worker_evaluator(env_seed: int, autobio_dir: Path | None) -> BlackBoxEvaluator:
    global _WORKER_EV
    if autobio_dir is not None:
        from webar_bbo.autobio_lid_evaluator import AutoBioLidEvaluator

        if _WORKER_EV is None:
            _WORKER_EV = AutoBioLidEvaluator(autobio_dir, env_seed)
        else:
            _WORKER_EV.seed = env_seed
    elif _WORKER_EV is None:
        _WORKER_EV = RobosuiteNutAssemblyEvaluator(env_seed=env_seed)
    else:
        _WORKER_EV.env_seed = env_seed
    return _WORKER_EV


def _exact_mcnemar_two_sided(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    counts = Counter(pairs)
    a_only = counts[True, False]
    b_only = counts[False, True]
    discordant = a_only + b_only
    if discordant == 0:
        pval = 1.0
    else:
        tail = sum(comb(discordant, i) for i in range(min(a_only, b_only) + 1)) / (2**discordant)
        pval = min(1.0, 2.0 * tail)
    return {
        "n": len(pairs),
        "both_succeeded": counts[True, True],
        "full_only": a_only,
        "comparator_only": b_only,
        "both_failed": counts[False, False],
        "mcnemar_exact_two_sided": pval,
    }


def _build_optimizer(method_id: str, ablation_dict: dict[str, bool] | None) -> SkillOptimizer:
    if method_id == MethodId.B1_STANDARD_CBO.value:
        return StandardCBOOptimizer()
    if method_id == MethodId.B2_STATIC_PRIOR_BO.value:
        return StaticPriorBOOptimizer()
    if method_id == MethodId.B4_INTERACTIVE_BO.value:
        return InteractiveBOOptimizer()
    ablation = BBOAblationConfig(**ablation_dict) if ablation_dict else BBOAblationConfig()
    return FullAgenticWebARBBOOptimizer(ablation=ablation)


def _run_smoke(seeds: list[int]) -> dict[str, Any]:
    ev = RobosuiteNutAssemblyEvaluator(env_seed=1)
    try:
        ref = ROBOSUITE_ROUND_REF_PARAMS
        high_grasp = SkillParams(**{**ref.to_dict(), "grasp_height": 0.088})
        wide_grip = SkillParams(**{**ref.to_dict(), "grip_width": 0.044})
        low_clear = SkillParams(**{**ref.to_dict(), "pre_place_height": 0.060})

        res_ref = ev.evaluate(ROBOSUITE_ROUND_CTX, ref)
        res_high = ev.evaluate(ROBOSUITE_ROUND_CTX, high_grasp)
        res_wide = ev.evaluate(ROBOSUITE_ROUND_CTX, wide_grip)
        res_low = ev.evaluate(ROBOSUITE_ROUND_CTX, low_clear)

        assert res_ref.success, f"Reference failed at {res_ref.failed_stage}: {res_ref.stage_margins}"
        assert (not res_high.success) and res_high.failed_stage == StageName.GRASP, (
            f"High grasp gave success={res_high.success}, stage={res_high.failed_stage}"
        )
        assert (not res_wide.success) and res_wide.failed_stage in (StageName.GRASP, StageName.LIFT), (
            f"Wide grip gave success={res_wide.success}, stage={res_wide.failed_stage}"
        )
        assert (not res_low.success) and res_low.failed_stage in (StageName.LIFT, StageName.TRANSPORT), (
            f"Low clearance gave success={res_low.success}, stage={res_low.failed_stage}"
        )

        ref_by_seed: list[dict[str, Any]] = []
        for s in seeds:
            ev.env_seed = int(s)
            r = ev.evaluate(ROBOSUITE_ROUND_CTX, ref)
            ref_by_seed.append(
                {
                    "seed": int(s),
                    "success": r.success,
                    "failed_stage": r.failed_stage.value if r.failed_stage else None,
                    "objective_score": round(r.objective_score, 4),
                    "pos_error_mm": round(r.pos_error_m * 1000.0, 2),
                }
            )
        return {
            "ok": True,
            "env_seed1_checks": {
                "ref_success": res_ref.success,
                "ref_obj": round(res_ref.objective_score, 4),
                "high_grasp_stage": res_high.failed_stage.value if res_high.failed_stage else None,
                "wide_grip_stage": res_wide.failed_stage.value if res_wide.failed_stage else None,
                "low_clear_stage": res_low.failed_stage.value if res_low.failed_stage else None,
            },
            "ref_seed_passes": sum(1 for row in ref_by_seed if row["success"]),
            "ref_seed_total": len(ref_by_seed),
            "ref_by_seed": ref_by_seed,
        }
    finally:
        ev.close()


def _run_job(job: dict[str, Any], autobio_dir: Path | None) -> dict[str, Any]:
    label = str(job["label"])
    method_id = str(job["method_id"])
    regime = str(job["regime"])
    seed = int(job["seed"])
    budget = int(job["budget"])
    human_budget = int(job["human_budget"])
    ablation_dict = job.get("ablation")

    ev = _get_worker_evaluator(seed, autobio_dir)
    opt = _build_optimizer(method_id, ablation_dict)
    if autobio_dir is None:
        ctx = ROBOSUITE_ROUND_CTX
        oracle = RobosuiteWebAROracle(regime=regime, seed=100 + seed)
    else:
        from webar_bbo.autobio_lid_evaluator import AutoBioLidOracle, LID_CONTEXT

        ctx = LID_CONTEXT
        oracle = AutoBioLidOracle(regime=regime, seed=100 + seed)
    initial_hints = None
    if label in ("B2_STATIC_PRIOR_BO", "FULL_NO_STAGE_CREDIT", "FULL_NO_PRIOR_REV", "FULL_AGENTIC_WEBAR_BBO"):
        initial_hints, _, _ = oracle.initial_hints(ctx)

    use_oracle = oracle if label in (
        "B4_INTERACTIVE_BO",
        "FULL_NO_STAGE_CREDIT",
        "FULL_NO_PRIOR_REV",
        "FULL_AGENTIC_WEBAR_BBO",
    ) else None

    t0 = time.perf_counter()
    records, summary = opt.optimize(
        ev,
        ctx,
        budget=budget,
        human_budget=human_budget,
        oracle=use_oracle,
        initial_hints=initial_hints,
        seed=seed,
        prior_regime=regime,
    )
    wall_sec = round(time.perf_counter() - t0, 3)
    if len(records) != budget or summary.human_queries_used > human_budget:
        raise RuntimeError(f"Budget mismatch for {label}, {regime}, seed {seed}")
    return {
        "label": label,
        "method_id": method_id,
        "regime": regime,
        "seed": seed,
        "wall_sec": wall_sec,
        "summary": summary.to_dict(),
        "records": [
            {
                **rec.to_dict(),
                "benchmark_label": label,
                "benchmark_regime": regime,
                "benchmark_seed": seed,
            }
            for rec in records
        ],
    }


def _aggregate_and_write(
    out_dir: Path,
    *,
    budget: int,
    human_budget: int,
    seeds: list[int],
    job_outputs: list[dict[str, Any]],
    t_start: float,
    autobio_dir: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sorted_runs = sorted(job_outputs, key=lambda r: (r["regime"], r["label"], r["seed"]))

    prefix = "robosuite_bbo" if autobio_dir is None else "autobio_lid_bbo"
    trials_path = out_dir / f"{prefix}_trials.jsonl"
    trials_tmp = trials_path.with_suffix(".jsonl.tmp")
    with trials_tmp.open("w", encoding="utf-8") as fh:
        for run in sorted_runs:
            for rec in run["records"]:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    trials_tmp.replace(trials_path)

    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    by_label_regime_seed: dict[tuple[str, str, int], bool] = {}
    for run in sorted_runs:
        by_key.setdefault((run["regime"], run["label"]), []).append(run)
        by_label_regime_seed[(run["label"], run["regime"], int(run["seed"]))] = bool(run["summary"]["final_success"])

    rows: list[dict[str, Any]] = []
    for regime in ("noisy", "misleading"):
        for label, method_id, _, _ in METHOD_SPECS:
            items = by_key.get((regime, label), [])
            n = len(items)
            succs = [r for r in items if r["summary"]["final_success"]]
            objs = [float(r["summary"]["best_feasible_objective"]) for r in succs]
            firsts = [int(r["summary"]["first_success_trial"]) for r in succs]
            queries = [int(r["summary"]["human_queries_used"]) for r in items]
            hsecs = [float(r["summary"]["total_human_sec"]) for r in items]
            verifs = [1 if r["summary"]["verified_best"] else 0 for r in items]
            rt_errs = sum(
                1 for r in items for rec in r["records"] if rec["eval_result"]["runtime_error"] is not None
            )
            rows.append(
                {
                    "regime": regime,
                    "label": label,
                    "method_id": method_id,
                    "runs": n,
                    "success_count": len(succs),
                    "success_rate_pct": round(100.0 * len(succs) / max(1, n), 1),
                    "mean_best_feasible_obj": round(statistics.mean(objs), 4) if objs else None,
                    "mean_first_success_trial": round(statistics.mean(firsts), 2) if firsts else None,
                    "mean_human_queries": round(statistics.mean(queries), 2),
                    "mean_human_sec": round(statistics.mean(hsecs), 2),
                    "verified_rate_pct": round(100.0 * sum(verifs) / max(1, n), 1),
                    "runtime_errors": rt_errs,
                }
            )

    paired_vs_full: dict[str, Any] = {"by_regime": {}, "pooled_descriptive": {}}
    comparators = [spec[0] for spec in METHOD_SPECS if spec[0] != "FULL_AGENTIC_WEBAR_BBO"]
    for regime in ("noisy", "misleading"):
        paired_vs_full["by_regime"][regime] = {}
        for comp in comparators:
            pairs = [
                (
                    by_label_regime_seed[("FULL_AGENTIC_WEBAR_BBO", regime, int(s))],
                    by_label_regime_seed[(comp, regime, int(s))],
                )
                for s in seeds
            ]
            paired_vs_full["by_regime"][regime][comp] = _exact_mcnemar_two_sided(pairs)

    for comp in comparators:
        pooled_pairs = [
            (
                by_label_regime_seed[("FULL_AGENTIC_WEBAR_BBO", regime, int(s))],
                by_label_regime_seed[(comp, regime, int(s))],
            )
            for regime in ("noisy", "misleading")
            for s in seeds
        ]
        # The two hint regimes share the same placement seed. Only counts are pooled.
        counts = _exact_mcnemar_two_sided(pooled_pairs)
        del counts["mcnemar_exact_two_sided"]
        paired_vs_full["pooled_descriptive"][comp] = counts

    if autobio_dir is None:
        task_id = ROBOSUITE_ROUND_CTX.task_id
        task = "robosuite NutAssemblyRound (Panda)"
        engines = ("robosuite", "mujoco", "numpy", "scipy")
        control = "simulator-state waypoints, headless OSC_POSE"
    else:
        from webar_bbo.autobio_lid_evaluator import LID_CONTEXT

        task_id = LID_CONTEXT.task_id
        task = "AutoBio thermal-cycler lid closure (UR5e, Robotiq 2F-85)"
        engines = ("mujoco", "numpy", "toppra")
        control = "simulator-state waypoints and TOPPRA, bilateral lever contact, closed lid and knob turn"
    summary_doc = {
        "task_id": task_id,
        "benchmark": task,
        "engine_versions": {package: version(package) for package in engines},
        "human_guidance": "scripted noisy and misleading hints with simulated costs",
        "scene_control": control,
        "budget": budget,
        "human_budget": human_budget,
        "seeds": seeds,
        "completed_jobs": len(sorted_runs),
        "total_rollouts": sum(len(r["records"]) for r in sorted_runs),
        "runtime_error_count": sum(row["runtime_errors"] for row in rows),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "rows": rows,
        "paired_vs_full": paired_vs_full,
        "per_run_summaries": [
            {
                "label": r["label"],
                "regime": r["regime"],
                "seed": r["seed"],
                "wall_sec": r["wall_sec"],
                **r["summary"],
            }
            for r in sorted_runs
        ],
    }

    summary_path = out_dir / f"{prefix}_summary.json"
    summary_tmp = summary_path.with_suffix(".json.tmp")
    summary_tmp.write_text(json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8")
    summary_tmp.replace(summary_path)

    md_lines = [
        f"# {task} 7D BBO Summary",
        "",
        f"- Budget: `B={budget}`, `H={human_budget}`, seeds `{seeds}`, total rollouts `{summary_doc['total_rollouts']}`, runtime errors `{summary_doc['runtime_error_count']}`",
        "",
        "| Regime | Method | Success | Mean Obj | First Succ Trial | Mean Queries | Simulated Hint Sec |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in rows:
        obj_s = f"{row['mean_best_feasible_obj']:.4f}" if row["mean_best_feasible_obj"] is not None else "--"
        fs_s = f"{row['mean_first_success_trial']:.2f}" if row["mean_first_success_trial"] is not None else "--"
        md_lines.append(
            f"| {row['regime']} | {row['label']} | {row['success_count']}/{row['runs']} ({row['success_rate_pct']}%) | "
            f"{obj_s} | {fs_s} | {row['mean_human_queries']:.2f} | {row['mean_human_sec']:.1f} |"
        )
    md_lines.extend([
        "", "## Descriptive Counts Across Both Hint Regimes", "",
        "The two regimes reuse environment seeds. McNemar tests are reported by regime in the JSON.", "",
    ])
    for comp, stats in paired_vs_full["pooled_descriptive"].items():
        md_lines.append(
            f"- vs `{comp}`: Full `{stats['both_succeeded'] + stats['full_only']}/{stats['n']}` vs "
            f"`{stats['both_succeeded'] + stats['comparator_only']}/{stats['n']}` "
            f"(Full-only `{stats['full_only']}`, Comp-only `{stats['comparator_only']}`)"
        )
    (out_dir / f"{prefix}_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_doc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--autobio-dir", type=Path, help="Run AutoBio thermal-cycler lid closure instead")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--human-budget", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/external_robosuite"),
    )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("Seeds must be distinct unsigned 32-bit integers")
    if min(args.budget, args.workers) < 1 or args.human_budget < 0:
        parser.error("Budget and worker count must be positive, and human budget must be nonnegative")

    autobio_dir = args.autobio_dir.resolve() if args.autobio_dir is not None else None
    if autobio_dir is not None and not autobio_dir.is_dir():
        parser.error("AutoBio directory does not exist")
    if autobio_dir is not None and args.out_dir == Path("experiments/external_robosuite"):
        parser.error("Use a separate --out-dir for AutoBio")

    if args.smoke:
        if autobio_dir is None:
            smoke = _run_smoke(args.seeds)
        else:
            from dataclasses import replace
            from webar_bbo.autobio_lid_evaluator import LID_CONTEXT, LID_REFERENCE

            rows = []
            for seed in args.seeds:
                evaluator = _get_worker_evaluator(seed, autobio_dir)
                for label, params in (
                    ("reference", LID_REFERENCE),
                    ("high_grasp", replace(LID_REFERENCE, grasp_height=0.14)),
                    ("wide_grip", replace(LID_REFERENCE, grip_width=0.055)),
                ):
                    result = evaluator.evaluate(LID_CONTEXT, params)
                    expected_success = label == "reference"
                    if result.runtime_error or result.success != expected_success or (
                        not expected_success and result.failed_stage != StageName.GRASP
                    ):
                        raise RuntimeError(f"Lid closure smoke case {label}, seed {seed}: {result.to_dict()}")
                    rows.append({"seed": seed, "case": label, "result": result.to_dict(),
                                 "measurements": evaluator.last_measurements.copy()})
            smoke = {"ok": True, "cases": rows}
        print(json.dumps(smoke, indent=2), flush=True)
        return 0

    t_start = time.perf_counter()
    jobs: list[dict[str, Any]] = []
    for regime in ("noisy", "misleading"):
        for label, method_id, default_hb, ablation in METHOD_SPECS:
            hb = min(int(args.human_budget), default_hb) if default_hb > 0 else 0
            for seed in args.seeds:
                jobs.append(
                    {
                        "label": label,
                        "method_id": method_id,
                        "regime": regime,
                        "seed": int(seed),
                        "budget": int(args.budget),
                        "human_budget": hb,
                        "ablation": ablation,
                    }
                )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[dict[str, Any]] = []
    run_job = partial(_run_job, autobio_dir=autobio_dir)
    with (args.out_dir / "completed_jobs.jsonl").open("x", encoding="utf-8") as checkpoint:
        def collect(results: Any) -> None:
            for idx, result in enumerate(results, 1):
                outputs.append(result)
                checkpoint.write(json.dumps(result) + "\n")
                checkpoint.flush()
                summary = result["summary"]
                print(
                    f"[{idx}/{len(jobs)}] {result['regime']} {result['label']} s={result['seed']} "
                    f"succ={summary['final_success']} fs={summary['first_success_trial']} "
                    f"q={summary['human_queries_used']} wall={result['wall_sec']}s",
                    flush=True,
                )

        if args.workers == 1:
            try:
                collect(map(run_job, jobs))
            finally:
                if isinstance(_WORKER_EV, RobosuiteNutAssemblyEvaluator):
                    _WORKER_EV.close()
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run_job, job) for job in jobs]
                collect(future.result() for future in as_completed(futures))

    summary_doc = _aggregate_and_write(
        args.out_dir,
        budget=int(args.budget),
        human_budget=int(args.human_budget),
        seeds=[int(s) for s in args.seeds],
        job_outputs=outputs,
        t_start=t_start,
        autobio_dir=autobio_dir,
    )
    print(json.dumps({k: v for k, v in summary_doc.items() if k != "per_run_summaries"}, indent=2), flush=True)
    return int(summary_doc["runtime_error_count"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
