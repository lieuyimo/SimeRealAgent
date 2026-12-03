#!/usr/bin/env python3
"""Replay tube transfers with controlled height and divider interventions."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import eval_recovery_prompt_evidence as replay
from webar_bbo.autobio_evaluator import AUTOBIO_HARD_7D_TASK_CONTEXT, AutoBioMuJoCoEvaluator
from webar_bbo.protocol import PARAM_BOUNDS, SkillParams


BENCHMARK = replay.benchmark
SEEDS = (344, 345, 347, 349)
ARMS = ("original", "geometric_floor", "floor_plus_15mm", "divider_absent")
MARGIN_M = 0.015


def hull_bounds(evaluator, geom_id):
    """Bounds of the collision geometry in the current MuJoCo world frame."""
    expert = evaluator._expert
    model, data, np = expert.model, expert.data, evaluator._np
    shape = model.geom_type[geom_id]
    types = evaluator._mujoco.mjtGeom
    center = data.geom_xpos[geom_id]
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    size = model.geom_size[geom_id]
    if shape == types.mjGEOM_MESH:
        mesh_id = model.geom_dataid[geom_id]
        start = model.mesh_vertadr[mesh_id]
        stop = start + model.mesh_vertnum[mesh_id]
        vertices = model.mesh_vert[start:stop] @ rotation.T + center
        return vertices.min(axis=0), vertices.max(axis=0)
    if shape == types.mjGEOM_BOX:
        radius = np.abs(rotation) @ size
    elif shape == types.mjGEOM_SPHERE:
        radius = np.full(3, size[0])
    elif shape == types.mjGEOM_CAPSULE:
        radius = abs(rotation[:, 2]) * size[1] + size[0]
    elif shape == types.mjGEOM_CYLINDER:
        radius = abs(rotation[:, 2]) * size[1] + np.linalg.norm(rotation[:, :2], axis=1) * size[0]
    elif shape == types.mjGEOM_ELLIPSOID:
        radius = np.linalg.norm(rotation * size, axis=1)
    else:
        raise ValueError(f"Unsupported collision geometry {geom_id}: {shape}")
    return center - radius, center + radius


def observe_trial(evaluator, params, wall_id, wall_bounds, groups):
    """Measure signed vertical clearance at 50 Hz and direct wall contact."""
    expert = evaluator._expert
    base_sample = expert._sample_telemetry_step
    wall_lo, wall_hi = wall_bounds
    minima = {name: None for name in groups}
    overlaps = Counter()
    contacts = Counter()
    max_force = {}
    force = evaluator._np.zeros(6)
    geom_group = {geom_id: name for name, ids in groups.items() for geom_id in ids}

    def sample():
        base_sample()
        if expert._tele_stage != "transport":
            return
        for geom_id, name in geom_group.items():
            lo, hi = hull_bounds(evaluator, geom_id)
            if hi[0] < wall_lo[0] or lo[0] > wall_hi[0] or hi[1] < wall_lo[1] or lo[1] > wall_hi[1]:
                continue
            gap = float(lo[2] - wall_hi[2])
            if minima[name] is None or gap < minima[name]:
                minima[name] = gap
            overlaps[name] += 1
        for index in range(expert.data.ncon):
            contact = expert.data.contact[index]
            a, b = int(contact.geom1), int(contact.geom2)
            if wall_id not in (a, b):
                continue
            name = geom_group.get(b if a == wall_id else a, "other")
            evaluator._mujoco.mj_contactForce(expert.model, expert.data, index, force)
            push = float(evaluator._np.linalg.norm(force[:3]))
            if push > 0:
                contacts[name] += 1
                max_force[name] = max(push, max_force.get(name, 0.0))

    expert._sample_telemetry_step = sample
    try:
        result = evaluator.evaluate(AUTOBIO_HARD_7D_TASK_CONTEXT, params)
    finally:
        expert._sample_telemetry_step = base_sample
    telemetry = evaluator.last_telemetry
    if result.runtime_error:
        raise ValueError(result.runtime_error)
    return {
        "params": params.to_dict(),
        "success": result.success,
        "failed_stage": result.failed_stage.value if result.failed_stage else None,
        "executed_stages": [stage.value for stage in result.executed_stages],
        "signed_aabb_gap_mm": {name: gap * 1000 if gap is not None else None for name, gap in minima.items()},
        "footprint_overlap_samples": dict(overlaps),
        "wall_contact_samples": dict(contacts),
        "peak_single_contact_force_N": max_force,
        "scalars": telemetry["scalars"],
        "transport_peaks": telemetry["stage_peaks"]["transport"],
    }


def run_case(job):
    row, trial = job
    seed = row["env_seed"]
    original = SkillParams.from_dict(trial["params"])
    simulator = AutoBioMuJoCoEvaluator(
        autobio_dir=BENCHMARK.DEFAULT_AUTOBIO_DIR, env_seed=seed, variant="cluttered_wet",
        collect_telemetry=True, scene_spec=row["unique_episodes"][0]["physical_scene"],
    )
    try:
        expert = simulator._expert
        expert.reset(seed=seed)
        model = expert.model
        wall_id = model.geom("bench_barrier_wall").id
        bounds = hull_bounds(simulator, wall_id)
        live_ids = {
            i for i in range(model.ngeom) if model.geom_contype[i] or model.geom_conaffinity[i]
        }
        groups = {
            "tube": sorted(live_ids & expert._tube_geom_ids),
            "gripper": [i for i in sorted(live_ids) if expert._geom_kinds[i] == "gripper"],
        }
        if not all(groups.values()):
            raise ValueError(f"Missing collision geometry groups at seed {seed}")
        bottom = min(float(hull_bounds(simulator, i)[0][2]) for i in groups["tube"])
        geometric_floor = float(bounds[1][2]) - bottom
        cap = PARAM_BOUNDS["pre_place_height"][1]
        design = {
            "original": original,
            "geometric_floor": replace(original, pre_place_height=min(cap, geometric_floor)),
            "floor_plus_15mm": replace(original, pre_place_height=min(cap, geometric_floor + MARGIN_M)),
            "divider_absent": original,
        }
        results = {}
        for arm, params in design.items():
            if arm == "divider_absent":
                wall_body = model.geom_bodyid[wall_id]
                initial = expert.data.xpos[wall_body]
                if simulator.set_mocap_pose_in_place(
                    "bench_barrier_body", [float(initial[0]), 10.0, float(initial[2])]
                ) < 0:
                    raise ValueError("Unable to move the divider out of the workspace")
            results[arm] = observe_trial(simulator, params, wall_id, bounds, groups)
        return {
            "env_seed": seed, "trial": trial["trial_index"], "archived_trial": trial,
            "wall_top_mm": float(bounds[1][2]) * 1000, "tube_bottom_at_reset_mm": bottom * 1000,
            "geometric_floor_mm": geometric_floor * 1000, "arms": results,
        }
    finally:
        simulator.close()


def case_key(row):
    return row["env_seed"], row["trial"]


def summarize(rows):
    matched = []
    mismatched = []
    for row in rows:
        original = row["arms"]["original"]
        valid = original["failed_stage"] == "transport" and original["wall_contact_samples"].get("tube", 0) > 0
        (matched if valid else mismatched).append(row)
    summary = {}
    for arm in ARMS:
        observed = [row["arms"][arm] for row in matched]
        summary[arm] = {
            "completed": sum(trial["success"] for trial in observed),
            "cleared_transport": sum(
                "insert" in trial["executed_stages"] for trial in observed
            ),
            "tube_hit_divider": sum(bool(trial["wall_contact_samples"].get("tube")) for trial in observed),
            "failed_stages": dict(Counter(trial["failed_stage"] for trial in observed if not trial["success"])),
        }
    return {
        "candidate_pairs": len(rows), "matched_original_collisions": len(matched),
        "original_mismatch_keys": [case_key(row) for row in mismatched],
        "simulator_trials": len(rows) * len(ARMS), "by_arm": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--workers", default=6, type=int)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    slots = replay.read_ledger(args.archive, replay.slot_key)
    jobs = {}
    for seed in SEEDS:
        row = slots[seed, "false_alarm"]
        trials = [
            trial for trial in row["unique_episodes"][0]["trials"]
            if trial["failed_stage"] == "transport"
            and any("BARRIER_COLLISION" in cue for cue in trial["physical_cues"])
        ]
        if len(trials) < 2:
            raise ValueError(f"Seed {seed} has fewer than two archived divider collisions")
        for trial in trials[:2]:
            jobs[seed, trial["trial_index"]] = row, trial
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "manifest.json"
    design = json.dumps({
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "archive_sha256": sha256(args.archive.read_bytes()).hexdigest(),
        "keys": sorted(jobs), "arms": ARMS, "margin_m": MARGIN_M,
    }, indent=2) + "\n"
    if manifest.exists() and manifest.read_text() != design:
        raise ValueError("Study inputs changed; use a fresh output directory")
    manifest.write_text(design)
    ledger = args.out_dir / "transport_clearance_runs.jsonl"
    done = replay.read_ledger(ledger, case_key)
    if not done.keys() <= jobs.keys():
        raise ValueError("Unexpected scenarios in an existing ledger")
    replay.write_jobs(run_case, [jobs[key] for key in sorted(jobs.keys() - done.keys())], args.workers, ledger)
    done = replay.read_ledger(ledger, case_key)
    if done.keys() != jobs.keys():
        raise ValueError("Incomplete study")
    text = json.dumps(summarize([done[key] for key in sorted(done)]), indent=2) + "\n"
    (args.out_dir / "summary.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
