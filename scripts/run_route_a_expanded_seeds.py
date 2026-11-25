"""Resumable runner expanding post-fix cluttered_wet 7D & TransferScope to 10 seeds (0..9).

Executes seeds 5..9 in AutoBio MuJoCo 3.3.0 and merges cleanly with post-fix seeds 0..4
from experiments/remote_webar4070_v2/ into experiments/route_a_validation/expanded_10seed/.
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

import run_autobio_bbo_benchmark as bench_mod  # noqa: E402
import run_autobio_experiment_a as exp_a_mod  # noqa: E402
from webar_bbo import AUTOBIO_HARD_7D_TASK_CONTEXT, MethodId  # noqa: E402


DEFAULT_REMOTE_V2_DIR = REPO_ROOT / "experiments" / "remote_webar4070_v2"
DEFAULT_OUT_DIR = REPO_ROOT / "experiments" / "route_a_validation" / "expanded_10seed"


def _cluttered_specs(human_budget: int) -> list[tuple[str, str, str, dict | None, int]]:
    return [
        ("B1_STANDARD_CBO", MethodId.B1_STANDARD_CBO.value, "cold_start", None, 0),
        ("B2_STATIC_PRIOR_BO", MethodId.B2_STATIC_PRIOR_BO.value, "noisy_oblique", None, 0),
        ("B2_STATIC_PRIOR_BO", MethodId.B2_STATIC_PRIOR_BO.value, "misleading", None, 0),
        ("B4_INTERACTIVE_BO", MethodId.B4_INTERACTIVE_BO.value, "noisy_oblique", None, human_budget),
        ("FULL_AGENTIC_WEBAR_BBO", MethodId.FULL_AGENTIC_WEBAR_BBO.value, "noisy_oblique", None, human_budget),
        ("FULL_AGENTIC_WEBAR_BBO", MethodId.FULL_AGENTIC_WEBAR_BBO.value, "misleading", None, human_budget),
        (
            "ABLATION_NO_PRIOR_REV",
            MethodId.FULL_AGENTIC_WEBAR_BBO.value,
            "misleading",
            {
                "use_stage_credit": True,
                "use_prior_revision": False,
                "use_voi_ask_gate": True,
                "use_selective_transfer": True,
            },
            human_budget,
        ),
        (
            "ABLATION_NO_STAGE_CREDIT",
            MethodId.FULL_AGENTIC_WEBAR_BBO.value,
            "misleading",
            {
                "use_stage_credit": False,
                "use_prior_revision": True,
                "use_voi_ask_gate": True,
                "use_selective_transfer": True,
            },
            human_budget,
        ),
    ]


def _transfer_specs() -> list[tuple[str, str, dict | None, bool]]:
    return [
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


def _aggregate_rows(runs: list[dict[str, Any]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in runs:
        grouped.setdefault(tuple(r[k] for k in key_fields), []).append(r)
    rows: list[dict[str, Any]] = []
    for k in sorted(grouped):
        grp = grouped[k]
        succ = [r for r in grp if r["final_success"]]
        objs = [float(r["best_feasible_objective"]) for r in succ]
        firsts = [int(r["first_success_trial"]) for r in succ]
        row = {f: v for f, v in zip(key_fields, k)}
        row.update(
            {
                "runs": len(grp),
                "success_count": len(succ),
                "success_rate_pct": round(100.0 * len(succ) / len(grp), 1),
                "mean_best_feasible_obj": round(statistics.mean(objs), 4) if objs else None,
                "mean_first_success_trial": round(statistics.mean(firsts), 2) if firsts else None,
                "mean_human_queries": round(statistics.mean(r["human_queries_used"] for r in grp), 2),
                "mean_human_sec": round(statistics.mean(r["total_human_sec"] for r in grp), 2),
                "verified_rate_pct": round(
                    100.0 * sum(1 for r in grp if r["verified_best"]) / len(grp), 1
                ),
                "mean_wall_sec": round(statistics.mean(r["wall_sec"] for r in grp), 2),
            }
        )
        rows.append(row)
    return rows


def _run_jobs_with_resume(
    jobs: list[dict[str, Any]],
    worker_fn: Any,
    ckpt_path: Path,
    trials_new_path: Path,
    key_fn: Any,
    workers: int,
    resume: bool,
) -> list[dict[str, Any]]:
    done_map: dict[tuple[Any, ...], dict[str, Any]] = {}
    if resume and ckpt_path.is_file():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_map[key_fn(r)] = r

    pending = [j for j in jobs if key_fn(j) not in done_map]
    print(f"Batch {ckpt_path.name}: total={len(jobs)}, resumed={len(done_map)}, pending={len(pending)}")
    if not pending:
        return list(done_map.values())

    ctx_mp = multiprocessing.get_context("spawn")
    mode = "a" if resume else "w"
    if not resume:
        done_map.clear()
    with ckpt_path.open(mode, encoding="utf-8") as f_ck, trials_new_path.open(
        mode, encoding="utf-8"
    ) as f_tr:
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx_mp) as pool:
            futs = [pool.submit(worker_fn, j) for j in pending]
            for fut in as_completed(futs):
                res = fut.result()
                run_row = {
                    k: v
                    for k, v in res.items()
                    if k not in ("records", "summary")
                }
                run_row.update(res["summary"])
                done_map[key_fn(run_row)] = run_row
                f_ck.write(json.dumps(run_row, ensure_ascii=False) + "\n")
                f_ck.flush()
                for rec in res["records"]:
                    f_tr.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f_tr.flush()
                print(
                    f"  [{len(done_map)}/{len(jobs)}] {run_row['label']} [{run_row['regime']}] "
                    f"seed={run_row['seed']} -> succ={run_row['final_success']} "
                    f"obj={run_row['best_feasible_objective']} wall={run_row['wall_sec']}s"
                )
    return list(done_map.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand cluttered_wet and TransferScope to 10 seeds.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--human-budget", type=int, default=2)
    parser.add_argument("--new-seeds", type=int, nargs="+", default=[5, 6, 7, 8, 9])
    parser.add_argument("--remote-v2-dir", type=Path, default=DEFAULT_REMOTE_V2_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Cluttered wet seeds 5..9
    cw_jobs = [
        {
            "variant": "cluttered_wet",
            "label": label,
            "method_id": mid,
            "regime": regime,
            "seed": s,
            "budget": args.budget,
            "human_budget": hb,
            "ablation": abl,
        }
        for label, mid, regime, abl, hb in _cluttered_specs(args.human_budget)
        for s in args.new_seeds
    ]
    cw_new_runs = _run_jobs_with_resume(
        cw_jobs,
        bench_mod._run_single_job,
        args.out_dir / "ckpt_cluttered_wet_s5_9.jsonl",
        args.out_dir / "trials_cluttered_wet_s5_9.jsonl",
        lambda r: (r["label"], r["regime"], int(r["seed"])),
        args.workers,
        args.resume,
    )

    # Merge with post-fix cluttered_wet seeds 0..4
    old_cw = json.loads((args.remote_v2_dir / "autobio_hard_7d_bbo_summary.json").read_text(encoding="utf-8"))
    cw_merged_map = {
        (r["label"], r["regime"], int(r["seed"])): r
        for r in old_cw["per_run_summaries"] + cw_new_runs
    }
    cw_all = sorted(cw_merged_map.values(), key=lambda r: (r["label"], r["regime"], int(r["seed"])))
    cw_sum = {
        "task_id": AUTOBIO_HARD_7D_TASK_CONTEXT.task_id,
        "variant": "cluttered_wet",
        "budget": args.budget,
        "human_budget": args.human_budget,
        "seeds": sorted({int(r["seed"]) for r in cw_all}),
        "completed_jobs": len(cw_all),
        "total_mujoco_rollouts": sum(int(r["total_trials"]) for r in cw_all),
        "rows": _aggregate_rows(cw_all, ("label", "regime")),
        "per_run_summaries": cw_all,
    }
    (args.out_dir / "cluttered_wet_10seed_summary.json").write_text(
        json.dumps(cw_sum, indent=2) + "\n", encoding="utf-8"
    )

    # Combine JSONL trials cleanly
    with (args.out_dir / "cluttered_wet_10seed_trials.jsonl").open("w", encoding="utf-8") as out_f:
        for src_p in (
            args.remote_v2_dir / "autobio_hard_7d_bbo_trials.jsonl",
            args.out_dir / "trials_cluttered_wet_s5_9.jsonl",
        ):
            if src_p.is_file():
                out_f.write(src_p.read_text(encoding="utf-8"))

    # 2. Selective Transfer H=0 seeds 5..9
    xf_jobs = [
        {
            "block": "selective_transfer",
            "label": label,
            "method_id": MethodId.FULL_AGENTIC_WEBAR_BBO.value,
            "regime": regime,
            "env_seed": 0,
            "seed": s,
            "budget": args.budget,
            "human_budget": 0,
            "ablation": abl,
            "use_source_transfer": use_src,
        }
        for label, regime, abl, use_src in _transfer_specs()
        for s in args.new_seeds
    ]
    xf_new_runs = _run_jobs_with_resume(
        xf_jobs,
        exp_a_mod._run_single_job,
        args.out_dir / "ckpt_transfer_s5_9.jsonl",
        args.out_dir / "trials_transfer_s5_9.jsonl",
        lambda r: (r["label"], r["regime"], int(r["seed"])),
        args.workers,
        args.resume,
    )

    old_exa = json.loads((args.remote_v2_dir / "autobio_exp_a_summary.json").read_text(encoding="utf-8"))
    old_xf = [r for r in old_exa["per_run_summaries"] if r.get("block") == "selective_transfer"]
    xf_merged_map = {
        (r["label"], r["regime"], int(r["seed"])): r for r in old_xf + xf_new_runs
    }
    xf_all = sorted(xf_merged_map.values(), key=lambda r: (r["label"], r["regime"], int(r["seed"])))
    xf_sum = {
        "task_id": AUTOBIO_HARD_7D_TASK_CONTEXT.task_id,
        "block": "selective_transfer",
        "budget": args.budget,
        "human_budget": 0,
        "seeds": sorted({int(r["seed"]) for r in xf_all}),
        "completed_jobs": len(xf_all),
        "total_mujoco_rollouts": sum(int(r["total_trials"]) for r in xf_all),
        "rows": _aggregate_rows(xf_all, ("label", "regime")),
        "per_run_summaries": xf_all,
    }
    (args.out_dir / "transfer_10seed_summary.json").write_text(
        json.dumps(xf_sum, indent=2) + "\n", encoding="utf-8"
    )

    with (args.out_dir / "transfer_10seed_trials.jsonl").open("w", encoding="utf-8") as out_f:
        for src_p in (
            args.remote_v2_dir / "autobio_exp_a_trials.jsonl",
            args.out_dir / "trials_transfer_s5_9.jsonl",
        ):
            if not src_p.is_file():
                continue
            for ln in src_p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                if rec.get("benchmark_block") == "selective_transfer":
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"Expanded 10-seed merge done in {round(time.perf_counter() - t0, 2)}s: "
        f"cluttered_wet={cw_sum['total_mujoco_rollouts']} rollouts, transfer={xf_sum['total_mujoco_rollouts']} rollouts"
    )


if __name__ == "__main__":
    main()
