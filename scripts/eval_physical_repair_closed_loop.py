#!/usr/bin/env python3
"""Test collision-triggered clearance and release repairs in the Stage B loop."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import eval_transport_clearance as clearance
from webar_bbo.protocol import PARAM_BOUNDS, StageName


BENCHMARK = clearance.BENCHMARK
REPLAY = clearance.replay
ARCHIVED_SEEDS = clearance.SEEDS
FRESH_SEEDS = tuple(range(360, 368))
BUDGET = 12


def propose_repair(result, telemetry, required_lift, used):
    if result.runtime_error or result.success:
        return None
    params = result.params
    if (
        result.failed_stage == StageName.TRANSPORT
        and "clearance" not in used
        and telemetry["stage_peaks"]["transport"]["peak_barrier_contact_N"] > 0.5
        and params.pre_place_height < required_lift <= PARAM_BOUNDS["pre_place_height"][1]
    ):
        return "clearance", replace(params, pre_place_height=required_lift)
    minimum_release = PARAM_BOUNDS["release_height"][0]
    if (
        result.failed_stage == StageName.INSERT
        and "release" not in used
        and telemetry["scalars"]["max_drop_vz"] >= 0.30
        and params.release_height > minimum_release
    ):
        return "release", replace(params, release_height=minimum_release)
    return None


def run_repair(config, baseline):
    original_factory = BENCHMARK.AutoBioMuJoCoEvaluator
    original_rank = BENCHMARK._rank_candidates_trust_weighted
    finished = 0
    pending = None
    injected = None
    success_found = False
    used = set()
    interventions = []
    required_lift = None

    def instrument(**kwargs):
        nonlocal required_lift
        evaluator = original_factory(**kwargs)
        expert = evaluator._expert
        expert.reset(seed=config["env_seed"])
        model = expert.model
        wall_id = model.geom("bench_barrier_wall").id
        _, wall_hi = clearance.hull_bounds(evaluator, wall_id)
        bottom = min(
            float(clearance.hull_bounds(evaluator, i)[0][2])
            for i in expert._tube_geom_ids if model.geom_contype[i] or model.geom_conaffinity[i]
        )
        required_lift = float(wall_hi[2]) - bottom + clearance.MARGIN_M
        evaluate = evaluator.evaluate

        def observe(ctx, params, is_verification=False):
            nonlocal finished, injected, pending, success_found
            finished += 1
            result = evaluate(ctx, params, is_verification)
            if injected is not None:
                kind, origin, parent, proposal = injected
                if any(abs(a - b) > 1e-12 for a, b in zip(params.to_vector(), proposal.to_vector(), strict=True)):
                    raise ValueError("Executed candidate differs from the proposed physical intervention")
                interventions.append({
                    "kind": kind, "trigger_trial": origin, "trial": finished,
                    "parent_params": parent, "params": params.to_dict(), "success": result.success,
                    "failed_stage": result.failed_stage.value if result.failed_stage else None,
                })
                injected = None
            success_found = success_found or result.success
            if success_found:
                pending = None
            elif pending is None:
                proposal = propose_repair(result, evaluator.last_telemetry, required_lift, used)
                if proposal is not None:
                    kind, repaired = proposal
                    pending = kind, finished, params.to_dict(), repaired
            return result

        evaluator.evaluate = observe
        return evaluator

    def rank(wm, scene_feat, cands, valid_hints, wm_stage_trust, **kwargs):
        nonlocal pending, injected
        if pending is not None and finished >= 2:
            injected, pending = pending, None
            kind, _, _, repaired = injected
            used.add(kind)
            cands = [repaired.to_unit()]
        return original_rank(wm, scene_feat, cands, valid_hints, wm_stage_trust, **kwargs)

    BENCHMARK.AutoBioMuJoCoEvaluator = instrument
    BENCHMARK._rank_candidates_trust_weighted = rank
    try:
        results, = BENCHMARK._run_slot_worker(config)
    finally:
        BENCHMARK.AutoBioMuJoCoEvaluator = original_factory
        BENCHMARK._rank_candidates_trust_weighted = original_rank
    matched = interventions[0]["trial"] - 1 if interventions else BUDGET
    if results["trials"][:matched] != baseline["trials"][:matched]:
        raise ValueError(f"Pre-intervention simulator trace differs at seed {config['env_seed']}")
    if results["runtime_error_count"] or baseline["runtime_error_count"]:
        raise ValueError(f"Runtime failure at seed {config['env_seed']}")
    return results, required_lift, interventions


def run_case(job):
    config, baseline = job
    archived = baseline is not None
    if not archived:
        baseline, = BENCHMARK._run_slot_worker(config)
    repair, floor, interventions = run_repair(config, baseline)
    return {
        "env_seed": config["env_seed"], "cohort": "archived" if archived else "fresh",
        "required_lift_m": floor, "interventions": interventions, "baseline": baseline, "repair": repair,
    }


def summarize(rows):
    return {
        cohort: {
            "scenarios": len(items),
            "physical_trials_newly_executed": len(items) * BUDGET * (1 if cohort == "archived" else 2),
            "completed": {arm: sum(row[arm]["final_success"] for row in items) for arm in ("baseline", "repair")},
            "body_zone_completed": {arm: sum(row[arm]["body_compliant_success_12"] for row in items)
                                    for arm in ("baseline", "repair")},
            "mean_first_success_failure_as_13": {
                arm: mean(row[arm]["first_success_trial"] or BUDGET + 1 for row in items)
                for arm in ("baseline", "repair")
            },
            "gains": [row["env_seed"] for row in items if row["repair"]["final_success"]
                      and not row["baseline"]["final_success"]],
            "losses": [row["env_seed"] for row in items if row["baseline"]["final_success"]
                       and not row["repair"]["final_success"]],
            "interventions": dict(Counter(event["kind"] for row in items for event in row["interventions"])),
        }
        for cohort in ("archived", "fresh")
        if (items := [row for row in rows if row["cohort"] == cohort])
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("archived", "fresh"), required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", default=6, type=int)
    args = parser.parse_args()
    seeds = ARCHIVED_SEEDS if args.cohort == "archived" else FRESH_SEEDS
    if args.workers < 1 or any(BENCHMARK.check_seed_overlap(seeds).values()):
        parser.error("use positive workers and seeds outside original training corpora")
    archive = REPLAY.read_ledger(args.archive, REPLAY.slot_key)
    config = {
        "autobio_dir": str(BENCHMARK.DEFAULT_AUTOBIO_DIR), "stage_wm": str(BENCHMARK.DEFAULT_STAGE_WM),
        "vision_npz": str(BENCHMARK.DEFAULT_VISION_NPZ), "llm_base_url": BENCHMARK.DEFAULT_LLM_BASE_URL,
        "llm_model": BENCHMARK.DEFAULT_LLM_MODEL, "arms": ["stage_gated_rule"], "regime": "false_alarm",
        "budget": BUDGET, "human_budget": 1,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "manifest.json"
    design = json.dumps({
        "seeds": seeds, "budget": BUDGET, "cohort": args.cohort,
        "sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in
                   (Path(__file__), Path(clearance.__file__), Path(BENCHMARK.__file__), args.archive)},
        "policy": "after warm-up, at most one probe per physical mechanism; stops after first success",
    }, indent=2) + "\n"
    if manifest.exists() and manifest.read_text() != design:
        raise ValueError("Study inputs changed; use a fresh output directory")
    manifest.write_text(design)
    ledger = args.out_dir / "closed_loop_runs.jsonl"
    get_key = lambda row: row["env_seed"]
    done = REPLAY.read_ledger(ledger, get_key)
    if done.keys() - set(seeds):
        raise ValueError("Unexpected scenarios in an existing ledger")
    jobs = [
        ({**config, "env_seed": seed},
         archive[seed, "false_alarm"]["unique_episodes"][0] if args.cohort == "archived" else None)
        for seed in seeds if seed not in done
    ]
    REPLAY.write_jobs(run_case, jobs, args.workers, ledger)
    done = REPLAY.read_ledger(ledger, get_key)
    if done.keys() != set(seeds):
        raise ValueError("Incomplete study")
    text = json.dumps(summarize([done[seed] for seed in seeds]), indent=2) + "\n"
    (args.out_dir / "summary.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
