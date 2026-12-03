#!/usr/bin/env python3
"""Evaluate a tube-state release gate on archived and fresh MuJoCo scenarios."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import eval_physical_repair_closed_loop as loop
import eval_transport_release as release
from webar_bbo import autobio_evaluator
from webar_bbo.protocol import SkillParams


BENCHMARK = loop.BENCHMARK
REPLAY = loop.REPLAY
FRESH_SEEDS = tuple(range(380, 388))
NOMINAL_SEAT_M = 0.830
SPEED_LIMIT_MPS = 0.27
DESCENT_STEP_M = 0.004
MAX_DESCENT_STEPS = 10
MAX_LATERAL_ERROR_M = 0.005


def release_speed_bound(gap_m, speed_mps, gravity_mps2):
    return math.sqrt(speed_mps**2 + 2 * gravity_mps2 * max(0.0, gap_m))


def release_gate(expert):
    """Keep the grip closed while bounded vertical corrections are measured."""
    evaluator = expert._outer
    np = evaluator._np
    model = expert.model
    grip_geom_ids = [
        i for i in expert._tube_geom_ids if model.geom_contype[i] or model.geom_conaffinity[i]
    ]
    gravity = abs(float(model.opt.gravity[2]))
    correction_peak = 0.0
    trajectory = []
    planner = None
    allowed = False
    for step in range(MAX_DESCENT_STEPS + 1):
        bottom = min(float(release.clearance.hull_bounds(evaluator, i)[0][2]) for i in grip_geom_ids)
        gap = bottom - NOMINAL_SEAT_M
        speed = float(expert.data.qvel[expert._tube_z_dof])
        body = expert.object.get_body_pose(expert.data)
        lateral = float(np.linalg.norm(body.pos[:2] - expert.tube_end_pos[:2]))
        bound = release_speed_bound(gap, speed, gravity)
        trajectory.append({
            "gap_mm": gap * 1000, "speed_mps": speed, "lateral_error_mm": lateral * 1000,
            "predicted_speed_mps": bound,
        })
        if lateral > MAX_LATERAL_ERROR_M:
            break
        if bound <= SPEED_LIMIT_MPS:
            allowed = True
            break
        if step == MAX_DESCENT_STEPS:
            break
        if gap <= 0.002:
            for _ in range(round(0.10 / expert.dt)):
                expert.step_and_log({})
                correction_peak = max(correction_peak, abs(float(expert.data.qvel[expert._tube_z_dof])))
            continue
        if planner is None:
            planner = evaluator._Topp(
                dof=expert.arm.dof, qc_vel=0.25, qc_acc=0.20, ik=expert.arm.ik.solve,
            )
        start = expert.arm.get_site_pose(expert.data)
        downward = min(DESCENT_STEP_M, gap - 0.001)
        end = evaluator._Pose(pos=start.pos - np.array([0.0, 0.0, downward]), quat=start.quat)
        speed_peak = expert._follow_with_planner(planner, expert.interpolate(start, end, 8), track_vz=True)
        correction_peak = max(correction_peak, speed_peak)
    expert._tele_scalars["release_gate_trace"] = trajectory
    return allowed, correction_peak


def diagnostic(args):
    rows = REPLAY.read_ledger(args.input, lambda row: row["env_seed"])
    row = rows[363]
    event = next(item for item in row["interventions"] if item["kind"] == "release")
    params = SkillParams.from_dict(event["params"])
    results = {}
    for arm, gate in (("fixed_release", None), ("state_gate", release_gate)):
        evaluator = release.AutoBioMuJoCoEvaluator(
            autobio_dir=BENCHMARK.DEFAULT_AUTOBIO_DIR, env_seed=363,
            variant="cluttered_wet", collect_telemetry=True,
            scene_spec=row["repair"]["physical_scene"], release_gate=gate,
        )
        try:
            expert = evaluator._expert
            expert.reset(seed=363)
            model = expert.model
            wall_id = model.geom("bench_barrier_wall").id
            bounds = release.clearance.hull_bounds(evaluator, wall_id)
            live = {i for i in range(model.ngeom) if model.geom_contype[i] or model.geom_conaffinity[i]}
            groups = {
                "tube": sorted(live & expert._tube_geom_ids),
                "gripper": [i for i in sorted(live) if expert._geom_kinds[i] == "gripper"],
            }
            results[arm] = release.observe_release(evaluator, params, wall_id, bounds, groups)
        finally:
            evaluator.close()
    if results["fixed_release"]["failed_stage"] != event["failed_stage"]:
        raise ValueError("Archived release outcome did not reproduce")
    return {"seed": 363, "trial": event["trial"], "outcomes": results}


def run_fresh(config):
    baseline, = BENCHMARK._run_slot_worker(config)
    fixed, _, fixed_events = loop.run_repair(config, baseline)
    trigger = next((event for event in fixed_events if event["kind"] == "release"), None)
    if trigger is None:
        return {"env_seed": config["env_seed"], "fixed_release": fixed, "state_gate": fixed,
                "trigger": None, "gate_used": None}
    original_factory = BENCHMARK.AutoBioMuJoCoEvaluator
    gate_used = None

    def factory(**kwargs):
        evaluator = original_factory(**kwargs)
        original_evaluate = evaluator.evaluate
        trial = 0

        def evaluate(ctx, params, is_verification=False):
            nonlocal trial, gate_used
            trial += 1
            evaluator.release_gate = release_gate if trial == trigger["trial"] else None
            if evaluator.release_gate is not None and any(
                abs(value - trigger["params"][key]) > 1e-12 for key, value in params.to_dict().items()
            ):
                raise ValueError("State-gated repair does not match the fixed-release candidate")
            result = original_evaluate(ctx, params, is_verification)
            if evaluator.release_gate is not None:
                gate_used = evaluator.last_telemetry["scalars"]
            return result

        evaluator.evaluate = evaluate
        return evaluator

    BENCHMARK.AutoBioMuJoCoEvaluator = factory
    try:
        gated, _, _ = loop.run_repair(config, baseline)
    finally:
        BENCHMARK.AutoBioMuJoCoEvaluator = original_factory
    earlier = trigger["trial"] - 1
    if gate_used is None or fixed["trials"][:earlier] != gated["trials"][:earlier]:
        raise ValueError("Unmatched pre-gate execution")
    return {"env_seed": config["env_seed"], "fixed_release": fixed, "state_gate": gated,
            "trigger": trigger, "gate_used": gate_used}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("diagnostic", "fresh"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), Path(loop.__file__), Path(release.__file__),
             Path(BENCHMARK.__file__), Path(autobio_evaluator.__file__)]
    design = {
        "cohort": args.cohort, "seeds": [363] if args.cohort == "diagnostic" else FRESH_SEEDS,
        "sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths},
        "speed_limit_mps": SPEED_LIMIT_MPS, "max_descent_steps": MAX_DESCENT_STEPS,
        "descent_step_m": DESCENT_STEP_M,
    }
    if args.cohort == "diagnostic":
        if args.input is None:
            parser.error("diagnostic requires the archived closed-loop ledger")
        design["input_sha256"] = sha256(args.input.read_bytes()).hexdigest()
    manifest = args.out_dir / "manifest.json"
    text = json.dumps(design, indent=2) + "\n"
    if manifest.exists() and manifest.read_text() != text:
        raise ValueError("Study inputs changed; use a fresh output directory")
    manifest.write_text(text)
    if args.cohort == "diagnostic":
        summary = diagnostic(args)
    else:
        if args.workers < 1 or any(BENCHMARK.check_seed_overlap(FRESH_SEEDS).values()):
            parser.error("use positive workers and seeds outside original training corpora")
        ledger = args.out_dir / "runs.jsonl"
        key = lambda row: row["env_seed"]
        done = REPLAY.read_ledger(ledger, key)
        config = {
            "autobio_dir": str(BENCHMARK.DEFAULT_AUTOBIO_DIR), "stage_wm": str(BENCHMARK.DEFAULT_STAGE_WM),
            "vision_npz": str(BENCHMARK.DEFAULT_VISION_NPZ), "llm_base_url": BENCHMARK.DEFAULT_LLM_BASE_URL,
            "llm_model": BENCHMARK.DEFAULT_LLM_MODEL, "arms": ["stage_gated_rule"], "regime": "false_alarm",
            "budget": loop.BUDGET, "human_budget": 1,
        }
        REPLAY.write_jobs(run_fresh, [{**config, "env_seed": seed} for seed in FRESH_SEEDS if seed not in done],
                          args.workers, ledger)
        done = REPLAY.read_ledger(ledger, key)
        if done.keys() != set(FRESH_SEEDS):
            raise ValueError("Incomplete study")
        rows = [done[seed] for seed in FRESH_SEEDS]
        arms = ("fixed_release", "state_gate")
        summary = {
            "scenarios": len(rows),
            "gate_triggered": [key(row) for row in rows if row["trigger"] is not None],
            "blocked": [key(row) for row in rows if row["gate_used"] and row["gate_used"]["release_gate_blocked"]],
            "completed": {arm: sum(row[arm]["final_success"] for row in rows) for arm in arms},
            "body_zone": {arm: sum(row[arm]["body_compliant_success_12"] for row in rows) for arm in arms},
            "first_success": {arm: [row[arm]["first_success_trial"] for row in rows] for arm in arms},
        }
    text = json.dumps(summary, indent=2) + "\n"
    (args.out_dir / "summary.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
