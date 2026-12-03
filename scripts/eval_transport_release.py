#!/usr/bin/env python3
"""Test an isolated release-height intervention after divider clearance."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path

import eval_transport_clearance as clearance
from webar_bbo.autobio_evaluator import AutoBioMuJoCoEvaluator
from webar_bbo.protocol import PARAM_BOUNDS, SkillParams


BENCHMARK = clearance.BENCHMARK
ARMS = ("original_release", "release_2mm")


def observe_release(evaluator, params, wall_id, wall_bounds, groups):
    expert = evaluator._expert
    original_step = expert.step_and_log
    release = {}

    def step(info):
        if not release and expert._tele_stage == "insert" and expert.data.ctrl[expert.arm.gripper_id] == 0.0:
            body = expert.object.get_body_pose(expert.data)
            vertical_speed = float(expert.data.qvel[expert._tube_z_dof])
            bottom = min(float(clearance.hull_bounds(evaluator, i)[0][2]) for i in groups["tube"])
            release.update({
                "tube_body_z_mm": float(body.pos[2]) * 1000,
                "tube_bottom_mm": bottom * 1000,
                "tube_vertical_speed_mps": vertical_speed,
                "ideal_freefall_speed_to_nominal_seat_mps": math.sqrt(
                    vertical_speed**2 + 2 * abs(float(expert.model.opt.gravity[2])) * max(0.0, bottom - 0.830)
                ),
            })
        return original_step(info)

    expert.step_and_log = step
    try:
        trial = clearance.observe_trial(evaluator, params, wall_id, wall_bounds, groups)
    finally:
        expert.step_and_log = original_step
    return {**trial, "at_release": release or None}


def run_case(job):
    source, collision = job
    seed = source["env_seed"]
    expected = source["arms"]["floor_plus_15mm"]
    original = SkillParams.from_dict(expected["params"])
    low_release = replace(original, release_height=PARAM_BOUNDS["release_height"][0])
    evaluator = AutoBioMuJoCoEvaluator(
        autobio_dir=BENCHMARK.DEFAULT_AUTOBIO_DIR, env_seed=seed, variant="cluttered_wet",
        collect_telemetry=True, scene_spec=collision["unique_episodes"][0]["physical_scene"],
    )
    try:
        expert = evaluator._expert
        expert.reset(seed=seed)
        model = expert.model
        wall_id = model.geom("bench_barrier_wall").id
        bounds = clearance.hull_bounds(evaluator, wall_id)
        live_ids = {i for i in range(model.ngeom) if model.geom_contype[i] or model.geom_conaffinity[i]}
        groups = {
            "tube": sorted(live_ids & expert._tube_geom_ids),
            "gripper": [i for i in sorted(live_ids) if expert._geom_kinds[i] == "gripper"],
        }
        results = {
            arm: observe_release(evaluator, params, wall_id, bounds, groups)
            for arm, params in zip(ARMS, (original, low_release), strict=True)
        }
        baseline = results["original_release"]
        for field in ("success", "failed_stage", "wall_contact_samples", "scalars"):
            if baseline[field] != expected[field]:
                raise ValueError(f"205 mm replay differs from the archived trial at {clearance.case_key(source)}: {field}")
        if any(result["at_release"] is None for result in results.values()):
            raise ValueError(f"Release event not observed at {clearance.case_key(source)}")
        return {"env_seed": seed, "trial": source["trial"], "arms": results}
    finally:
        evaluator.close()


def summarize(rows):
    return {
        "pairs": len(rows),
        "simulator_trials": len(rows) * len(ARMS),
        "by_arm": {
            arm: {
                "completed": sum(row["arms"][arm]["success"] for row in rows),
                "drop_speed_above_limit": sum(row["arms"][arm]["scalars"]["max_drop_vz"] >= 0.30 for row in rows),
                "failed_stages": dict(Counter(
                    row["arms"][arm]["failed_stage"] for row in rows if not row["arms"][arm]["success"]
                )),
            }
            for arm in ARMS
        },
        "improved": [clearance.case_key(row) for row in rows
                     if not row["arms"]["original_release"]["success"] and row["arms"]["release_2mm"]["success"]],
        "regressed": [clearance.case_key(row) for row in rows
                      if row["arms"]["original_release"]["success"] and not row["arms"]["release_2mm"]["success"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clearance", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--workers", default=6, type=int)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    collision = clearance.replay.read_ledger(args.archive, clearance.replay.slot_key)
    source = clearance.replay.read_ledger(args.clearance, clearance.case_key)
    jobs = {key: (row, collision[key[0], "false_alarm"]) for key, row in source.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "manifest.json"
    inputs = (Path(__file__), Path(clearance.__file__), args.clearance, args.archive)
    design = json.dumps({
        "sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs},
        "keys": sorted(jobs), "arms": ARMS,
    }, indent=2) + "\n"
    if manifest.exists() and manifest.read_text() != design:
        raise ValueError("Study inputs changed; use a fresh output directory")
    manifest.write_text(design)
    ledger = args.out_dir / "release_runs.jsonl"
    done = clearance.replay.read_ledger(ledger, clearance.case_key)
    if not done.keys() <= jobs.keys():
        raise ValueError("Unexpected scenarios in an existing ledger")
    clearance.replay.write_jobs(run_case, [jobs[key] for key in sorted(jobs.keys() - done.keys())], args.workers, ledger)
    done = clearance.replay.read_ledger(ledger, clearance.case_key)
    if done.keys() != jobs.keys():
        raise ValueError("Incomplete study")
    text = json.dumps(summarize([done[key] for key in sorted(done)]), indent=2) + "\n"
    (args.out_dir / "summary.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
