"""Run Experiment A in real AutoBio MuJoCo 3.3.0: -VoIAskGate, Selective Transfer, and Multi-Layout."""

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
    HintKind,
    MethodId,
    SkillParams,
    StageName,
    TransferScope,
    WebARSpatialHint,
    create_optimizer,
)

AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"

_WORKER_EVALUATORS: dict[tuple[str, int], AutoBioMuJoCoEvaluator] = {}


def _get_worker_evaluator(variant: str, env_seed: int) -> AutoBioMuJoCoEvaluator:
    key = (variant, int(env_seed))
    if key not in _WORKER_EVALUATORS:
        _WORKER_EVALUATORS[key] = AutoBioMuJoCoEvaluator(
            AUTOBIO_DIR, env_seed=int(env_seed), variant=variant
        )
    return _WORKER_EVALUATORS[key]


def _source_nominal_hints() -> list[WebARSpatialHint]:
    """Calibrated source priors learned on nominal autobio_insert_7d for cross-task transfer."""
    return [
        WebARSpatialHint(
            hint_id="hint_grasp_point",
            hint_kind=HintKind.GRASP_POINT_MARKER,
            target_stage=StageName.GRASP,
            target_params=["grasp_height", "grip_width", "approach_offset"],
            prior_center={"grasp_height": 0.112, "grip_width": 0.017, "approach_offset": 0.055},
            prior_std={"grasp_height": 0.012, "grip_width": 0.005, "approach_offset": 0.018},
            hard_bounds={"grasp_height": (0.098, 0.126), "grip_width": (0.012, 0.025)},
            confidence=0.85,
            transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
            source_utterance="Calibrated barrel grasp height on nominal 50ml tube",
        ),
        WebARSpatialHint(
            hint_id="hint_transport_clear",
            hint_kind=HintKind.AVOID_VOLUME_BOX,
            target_stage=StageName.TRANSPORT,
            target_params=["pre_place_height"],
            prior_center={"pre_place_height": 0.110},
            prior_std={"pre_place_height": 0.018},
            hard_bounds={"pre_place_height": (0.075, 0.145)},
            confidence=0.85,
            transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
            source_utterance="Nominal rack divider clearance height (+110mm)",
        ),
        WebARSpatialHint(
            hint_id="hint_insert_axis",
            hint_kind=HintKind.INSERTION_AXIS_GUIDE,
            target_stage=StageName.INSERT,
            target_params=["insert_speed", "release_height"],
            prior_center={"insert_speed": 0.14, "release_height": 0.005},
            prior_std={"insert_speed": 0.07, "release_height": 0.005},
            hard_bounds={"release_height": (0.002, 0.014)},
            confidence=0.85,
            transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
            source_utterance="Axial vertical insertion and low release inside slot",
        ),
    ]


def run_sanity_check(
    check_heldout: bool = True, record_heldout_reference_failures: bool = False,
) -> dict:
    """Check execution and record reference outcomes for the fixed held-out layouts."""
    ctx = AUTOBIO_HARD_7D_TASK_CONTEXT
    ev0 = _get_worker_evaluator("cluttered_wet", 0)
    good_ref = SkillParams(0.112, 0.055, 0.015, 0.14, 0.185, 0.12, 0.005)
    r0 = ev0.evaluate(ctx, good_ref)
    if not r0.success:
        raise RuntimeError(f"Sanity check failed on env_seed=0: stage={r0.failed_stage}")

    layout_checks: dict[str, dict] = {}
    if check_heldout:
        hard_slow_ref = SkillParams(0.112, 0.055, 0.012, 0.08, 0.185, 0.10, 0.004)
        bad_wall = SkillParams(0.112, 0.055, 0.012, 0.08, 0.115, 0.10, 0.004)
        for es in (1, 4, 11):
            ev = _get_worker_evaluator("cluttered_wet", es)
            rg = ev.evaluate(ctx, hard_slow_ref)
            rb = ev.evaluate(ctx, bad_wall)
            if rg.runtime_error is not None or rb.runtime_error is not None:
                raise RuntimeError(
                    f"Evaluator error on env_seed={es}: good={rg.runtime_error}, wall={rb.runtime_error}"
                )
            if not rg.success and not record_heldout_reference_failures:
                raise RuntimeError(f"Sanity check failed on env_seed={es}: stage={rg.failed_stage}")
            if rb.success or rb.failed_stage != StageName.TRANSPORT:
                raise RuntimeError(
                    f"Sanity check failed on bad_wall env_seed={es}: succ={rb.success}, stage={rb.failed_stage}"
                )
            layout_checks[str(es)] = {
                "reference_success": rg.success,
                "reference_failed_stage": rg.failed_stage.value if rg.failed_stage else None,
                "good_obj": round(rg.objective_score, 4),
                "good_horiz_mm": round(rg.pos_error_m * 1000.0, 3),
                "bad_wall_stage": rb.failed_stage.value if rb.failed_stage else None,
            }

    return {
        "env_seed_0_obj": round(r0.objective_score, 4),
        "env_seed_0_horiz_mm": round(r0.pos_error_m * 1000.0, 3),
        "heldout_layouts": layout_checks,
    }


def _load_existing_jobs_for_merge(out_dir: Path, exclude_label: str) -> tuple[list[dict], dict | None]:
    """Load untouched jobs and prior sanity_check from existing Experiment A files for atomic merge."""
    summary_path = out_dir / "autobio_exp_a_summary.json"
    trials_path = out_dir / "autobio_exp_a_trials.jsonl"
    if not summary_path.is_file() or not trials_path.is_file():
        raise FileNotFoundError(f"Cannot --merge-existing: missing {summary_path} or {trials_path}")

    existing_sum = json.loads(summary_path.read_text(encoding="utf-8"))
    grouped_records: dict[tuple[str, str, str, int, int], list[dict]] = {}
    for ln in trials_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        key = (
            str(rec["benchmark_block"]),
            str(rec["benchmark_label"]),
            str(rec["benchmark_regime"]),
            int(rec["benchmark_env_seed"]),
            int(rec["benchmark_seed"]),
        )
        grouped_records.setdefault(key, []).append(rec)

    kept_outputs: list[dict] = []
    meta_keys = {"block", "label", "regime", "env_seed", "seed", "wall_sec"}
    for run_sum in existing_sum["per_run_summaries"]:
        if run_sum["label"] == exclude_label:
            continue
        key = (
            str(run_sum["block"]),
            str(run_sum["label"]),
            str(run_sum["regime"]),
            int(run_sum["env_seed"]),
            int(run_sum["seed"]),
        )
        kept_outputs.append({
            "block": key[0],
            "label": key[1],
            "regime": key[2],
            "env_seed": key[3],
            "seed": key[4],
            "wall_sec": run_sum["wall_sec"],
            "summary": {k: v for k, v in run_sum.items() if k not in meta_keys},
            "records": grouped_records[key],
        })
    return kept_outputs, existing_sum.get("sanity_check")


def _run_single_job(job: dict) -> dict:
    block = str(job["block"])
    label = str(job["label"])
    method_str = str(job["method_id"])
    regime = str(job["regime"])
    env_seed = int(job["env_seed"])
    seed = int(job["seed"])
    budget = int(job["budget"])
    human_budget = int(job["human_budget"])
    ablation_dict = job.get("ablation")
    use_source_transfer = bool(job.get("use_source_transfer", False))

    ev = _get_worker_evaluator("cluttered_wet", env_seed)
    ctx = AUTOBIO_HARD_7D_TASK_CONTEXT
    ablation = BBOAblationConfig(**ablation_dict) if ablation_dict else None

    if method_str == MethodId.FULL_AGENTIC_WEBAR_BBO.value:
        opt = FullAgenticWebARBBOOptimizer(ablation=ablation)
    else:
        opt = create_optimizer(MethodId(method_str), ablation=ablation)

    oracle: AutoBioWebARHumanOracle | None = None
    initial_hints: list[WebARSpatialHint] | None = None

    if block == "selective_transfer":
        if use_source_transfer:
            assert isinstance(opt, FullAgenticWebARBBOOptimizer)
            initial_hints = opt.prepare_transferred_hints(
                AUTOBIO_7D_TASK_CONTEXT, ctx, _source_nominal_hints()
            )
    elif regime in ("noisy_oblique", "misleading"):
        oracle = AutoBioWebARHumanOracle(regime=regime, seed=100 + seed, variant="cluttered_wet")
        initial_hints, _, _ = oracle.initial_hints(ctx)

    pass_oracle = (
        oracle
        if block != "selective_transfer"
        and label
        in (
            "ABLATION_NO_VOI_GATE",
            "MULTI_FULL_AGENTIC_WEBAR_BBO",
        )
        else None
    )

    t0 = time.perf_counter()
    records, summary = opt.optimize(
        ev,
        ctx,
        budget=budget,
        human_budget=human_budget,
        oracle=pass_oracle,
        initial_hints=initial_hints,
        seed=seed,
        prior_regime=regime,
    )
    wall_sec = round(time.perf_counter() - t0, 3)

    return {
        "block": block,
        "label": label,
        "regime": regime,
        "env_seed": env_seed,
        "seed": seed,
        "wall_sec": wall_sec,
        "summary": summary.to_dict(),
        "records": [
            {
                **r.to_dict(),
                "benchmark_block": block,
                "benchmark_label": label,
                "benchmark_regime": regime,
                "benchmark_env_seed": env_seed,
                "benchmark_seed": seed,
            }
            for r in records
        ],
    }


def _write_outputs(
    out_dir: Path,
    *,
    budget: int,
    human_budget: int,
    total_jobs: int,
    t_start: float,
    sanity: dict,
    job_outputs: list[dict],
) -> tuple[Path, Path, dict]:
    sorted_outputs = sorted(
        job_outputs,
        key=lambda r: (r["block"], r["label"], r["regime"], r["env_seed"], r["seed"]),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    trials_path = out_dir / "autobio_exp_a_trials.jsonl"
    trials_tmp = out_dir / "autobio_exp_a_trials.jsonl.tmp"
    with trials_tmp.open("w", encoding="utf-8") as fh:
        for res in sorted_outputs:
            for rec in res["records"]:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    trials_tmp.replace(trials_path)

    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for res in sorted_outputs:
        grouped.setdefault((res["block"], res["label"], res["regime"]), []).append(res)

    table_rows: list[dict] = []
    for (block, label, regime), items in grouped.items():
        n = len(items)
        succs = [r for r in items if r["summary"]["final_success"]]
        objs = [float(r["summary"]["best_feasible_objective"]) for r in succs]
        firsts = [int(r["summary"]["first_success_trial"]) for r in succs]
        queries = [int(r["summary"]["human_queries_used"]) for r in items]
        hsecs = [float(r["summary"]["total_human_sec"]) for r in items]
        verifs = [1 if r["summary"]["verified_best"] else 0 for r in items]
        walls = [float(r["wall_sec"]) for r in items]
        table_rows.append({
            "block": block,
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
        "task_id": AUTOBIO_HARD_7D_TASK_CONTEXT.task_id,
        "experiment": "exp_a_voi_transfer_multilayout",
        "budget": budget,
        "human_budget": human_budget,
        "completed_jobs": len(sorted_outputs),
        "total_jobs": total_jobs,
        "total_mujoco_rollouts": sum(len(r["records"]) for r in sorted_outputs),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "sanity_check": sanity,
        "rows": table_rows,
        "per_run_summaries": [
            {
                "block": r["block"],
                "label": r["label"],
                "regime": r["regime"],
                "env_seed": r["env_seed"],
                "seed": r["seed"],
                "wall_sec": r["wall_sec"],
                **r["summary"],
            }
            for r in sorted_outputs
        ],
    }
    summary_path = out_dir / "autobio_exp_a_summary.json"
    summary_tmp = out_dir / "autobio_exp_a_summary.json.tmp"
    summary_tmp.write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    summary_tmp.replace(summary_path)
    return trials_path, summary_path, summary_doc


def _build_jobs(budget: int, human_budget: int) -> list[dict]:
    jobs: list[dict] = []

    # Block A1: -VoIAskGate ablation under noisy_oblique on cluttered_wet (env_seed=0, seeds 0..4)
    for s in range(5):
        jobs.append({
            "block": "voi_ablation",
            "label": "ABLATION_NO_VOI_GATE",
            "method_id": MethodId.FULL_AGENTIC_WEBAR_BBO.value,
            "regime": "noisy_oblique",
            "env_seed": 0,
            "seed": s,
            "budget": budget,
            "human_budget": human_budget,
            "ablation": {
                "use_stage_credit": True,
                "use_prior_revision": True,
                "use_voi_ask_gate": False,
                "use_selective_transfer": True,
            },
            "use_source_transfer": False,
        })

    # Block A2: Zero-query cross-task transfer nominal -> cluttered_wet (H=0, env_seed=0, seeds 0..4)
    transfer_specs = [
        ("TRANSFER_COLD_START", "transfer_cold", None, False),
        (
            "TRANSFER_NAIVE_STATIC",
            "transfer_naive_static",
            {
                "use_stage_credit": True,
                "use_prior_revision": False,
                "use_voi_ask_gate": True,
                "use_selective_transfer": False,
            },
            True,
        ),
        (
            "TRANSFER_NAIVE_WITH_REV",
            "transfer_naive_rev",
            {
                "use_stage_credit": True,
                "use_prior_revision": True,
                "use_voi_ask_gate": True,
                "use_selective_transfer": False,
            },
            True,
        ),
        (
            "TRANSFER_SELECTIVE_SCOPE",
            "transfer_selective",
            {
                "use_stage_credit": True,
                "use_prior_revision": True,
                "use_voi_ask_gate": True,
                "use_selective_transfer": True,
            },
            True,
        ),
    ]
    for label, regime, abl, use_src in transfer_specs:
        for s in range(5):
            jobs.append({
                "block": "selective_transfer",
                "label": label,
                "method_id": MethodId.FULL_AGENTIC_WEBAR_BBO.value,
                "regime": regime,
                "env_seed": 0,
                "seed": s,
                "budget": budget,
                "human_budget": 0,
                "ablation": abl,
                "use_source_transfer": use_src,
            })

    # Block A3: Held-out multi-layout generalization across env_seed in {1, 4, 11}
    multi_specs = [
        ("MULTI_B1_STANDARD_CBO", MethodId.B1_STANDARD_CBO.value, "cold_start", 0),
        ("MULTI_B2_STATIC_PRIOR_BO", MethodId.B2_STATIC_PRIOR_BO.value, "misleading", 0),
        ("MULTI_FULL_AGENTIC_WEBAR_BBO", MethodId.FULL_AGENTIC_WEBAR_BBO.value, "noisy_oblique", human_budget),
        ("MULTI_FULL_AGENTIC_WEBAR_BBO", MethodId.FULL_AGENTIC_WEBAR_BBO.value, "misleading", human_budget),
    ]
    for es in (1, 4, 11):
        for label, mid, regime, hb in multi_specs:
            jobs.append({
                "block": "multi_layout",
                "label": label,
                "method_id": mid,
                "regime": regime,
                "env_seed": es,
                "seed": es,
                "budget": budget,
                "human_budget": hb,
                "ablation": None,
                "use_source_transfer": False,
            })

    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run real AutoBio MuJoCo Experiment A (-VoIAskGate, Transfer, Multi-Layout)."
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--human-budget", type=int, default=2)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "pilot_1130",
    )
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--only-label", type=str, default=None)
    parser.add_argument("--merge-existing", action="store_true")
    parser.add_argument(
        "--record-heldout-reference-failures", action="store_true",
        help="Keep the fixed held-out layouts and log physical failures of their reference vector.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.sanity_only:
        sanity = run_sanity_check(record_heldout_reference_failures=args.record_heldout_reference_failures)
        print("Sanity Check:", json.dumps(sanity, indent=2), flush=True)
        return 0

    all_jobs = _build_jobs(args.budget, args.human_budget)
    jobs = [j for j in all_jobs if j["label"] == args.only_label] if args.only_label else all_jobs
    if not jobs:
        raise ValueError(f"No jobs matched --only-label={args.only_label!r}")

    job_outputs: list[dict] = []
    prior_sanity: dict | None = None
    if args.merge_existing:
        if not args.only_label:
            raise ValueError("--merge-existing requires --only-label")
        job_outputs, prior_sanity = _load_existing_jobs_for_merge(args.out_dir, args.only_label)
        print(
            f"Loaded {len(job_outputs)} existing untouched jobs; running {len(jobs)} jobs for {args.only_label}.",
            flush=True,
        )

    total_jobs = len(job_outputs) + len(jobs)
    run_count = len(jobs)
    check_heldout = any(int(j["env_seed"]) != 0 for j in jobs)
    summary_path = args.out_dir / "autobio_exp_a_summary.json"
    summary_doc: dict = {"total_mujoco_rollouts": 0, "rows": []}

    if args.workers <= 1:
        sanity = run_sanity_check(check_heldout, args.record_heldout_reference_failures)
        if prior_sanity and not sanity["heldout_layouts"]:
            sanity = prior_sanity
        print("Sanity Check:", json.dumps(sanity, indent=2), flush=True)
        for idx, j in enumerate(jobs, start=1):
            res = _run_single_job(j)
            job_outputs.append(res)
            print(
                f"[{idx}/{run_count}] Done {res['block']} | {res['label']} [{res['regime']}] "
                f"env={res['env_seed']} seed={res['seed']} -> succ={res['summary']['final_success']} "
                f"obj={res['summary']['best_feasible_objective']} q={res['summary']['human_queries_used']} wall={res['wall_sec']}s",
                flush=True,
            )
            _, summary_path, summary_doc = _write_outputs(
                args.out_dir,
                budget=args.budget,
                human_budget=args.human_budget,
                total_jobs=total_jobs,
                t_start=t_start,
                sanity=sanity,
                job_outputs=job_outputs,
            )
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as pool:
            sanity = pool.submit(
                run_sanity_check, check_heldout, args.record_heldout_reference_failures,
            ).result()
            if prior_sanity and not sanity["heldout_layouts"]:
                sanity = prior_sanity
            print("Sanity Check:", json.dumps(sanity, indent=2), flush=True)
            futs = [pool.submit(_run_single_job, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), start=1):
                res = fut.result()
                job_outputs.append(res)
                print(
                    f"[{idx}/{run_count}] Done {res['block']} | {res['label']} [{res['regime']}] "
                    f"env={res['env_seed']} seed={res['seed']} -> succ={res['summary']['final_success']} "
                    f"obj={res['summary']['best_feasible_objective']} q={res['summary']['human_queries_used']} wall={res['wall_sec']}s",
                    flush=True,
                )
                _, summary_path, summary_doc = _write_outputs(
                    args.out_dir,
                    budget=args.budget,
                    human_budget=args.human_budget,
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
