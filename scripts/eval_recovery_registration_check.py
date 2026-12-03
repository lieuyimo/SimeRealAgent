#!/usr/bin/env python3
"""Paired Stage B comparison with a simulated independent registration check."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import file_digest
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import time

import eval_recovery_evidence_hybrid as hybrid
import eval_recovery_prompt_evidence as replay
from webar_bbo import stage_iii_agent
from webar_bbo.virtual_space import (
    intersect_ray_with_vertical_plane,
    pixel_to_world_ray,
    project_world_to_pixel,
)


BENCHMARK = replay.benchmark
BUDGET = 12
PILOT_SEEDS = (300, 305)
HELD_OUT_SEEDS = tuple(range(340, 352))
PIXEL_NOISE_SD = 0.75
TOLERANCE_MM = 6.0
MAX_SPREAD_MM = 12.0
REFERENCE_MARKERS = ((-0.025, 0.040), (0.0, 0.085), (0.025, 0.130))
PROBE_PROMPT = """Choose the first recovery action in a failed robot tube transfer.
Use only the supplied observations and allowed actions. A missed grasp can be caused by
a registration error or a poor grasp target. Operator speculation, residual magnitude,
and repeated misses are each insufficient on their own.

`registration_reference_check`, when available, gives a fresh independent measurement
from fixed reference marks. `vertical_offset_mm` is the median signed discrepancy between
the current mapping and the known heights. Compare its absolute value with `tolerance_mm`.
An offset above tolerance supports REALIGN. A valid offset within tolerance supports
keeping the mapping and addressing the physical failure. An unavailable or omitted check
is missing evidence. The world-model history flag means at least one positive check over
the last two attempts. Use the actual measured motion and contact to choose the stage.

Choose REALIGN with target_stage="none" for supported registration error.
Choose APPLY_SPOKEN_REFINEMENT with target_stage="grasp" for a revised grasp target.
Choose OVERRIDE_WITH_PHYSICAL_REFINEMENT with the observed lift, transport or insert stage
for a downstream physical problem. Return a concise rationale and empty bound_adjustments
and wm_stage_trust_updates. The executor is shared. Return strict JSON matching the schema.
"""


def measure_reference(scene):
    """Simulate fresh noisy pixel observations of a surveyed vertical fixture."""
    start = time.perf_counter()
    camera = scene.camera
    sx, sy, sz = scene.source_pos_m
    anchor = (sx + 0.075, sy + 0.045, sz)
    dx, dy = camera.pos_m[0] - anchor[0], camera.pos_m[1] - anchor[1]
    distance = math.hypot(dx, dy)
    tangent = -dy / distance, dx / distance
    offset = scene.grounding.drift_offset_mm / 1000.0
    current_mapping = replace(
        camera,
        pos_m=(*camera.pos_m[:2], camera.pos_m[2] + offset),
        lookat_m=(*camera.lookat_m[:2], camera.lookat_m[2] + offset),
    )
    rng = random.Random(91003 + scene.env_seed)
    errors = []
    observations = []
    for lateral, height in REFERENCE_MARKERS:
        point = (anchor[0] + lateral * tangent[0], anchor[1] + lateral * tangent[1], sz + height)
        jitter_u, jitter_v = (rng.gauss(0, PIXEL_NOISE_SD) for _ in range(2))
        projected = project_world_to_pixel(point, camera)
        if projected is None:
            continue
        u, v = projected[0] + jitter_u, projected[1] + jitter_v
        if not (0 <= u < camera.width_px and 0 <= v < camera.height_px):
            continue
        ray = pixel_to_world_ray(u, v, current_mapping)
        reconstructed = intersect_ray_with_vertical_plane(*ray, anchor)
        if reconstructed is None:
            continue
        error = (reconstructed[2] - point[2]) * 1000.0
        errors.append(error)
        observations.append({"pixel": [u, v], "reference_height_mm": height * 1000, "error_mm": error})

    spread = max(errors) - min(errors) if errors else None
    available = len(errors) >= 2 and spread <= MAX_SPREAD_MM
    return {
        "evidence": {
            "available": available,
            "vertical_offset_mm": round(median(errors), 3) if available else None,
            "visible_marks": len(errors),
            "spread_mm": round(spread, 3) if spread is not None else None,
            "tolerance_mm": TOLERANCE_MM,
        },
        "observations": observations,
        "simulation_compute_ms": (time.perf_counter() - start) * 1000,
    }


def action_key(decision):
    action = decision["canonical_action"]
    return action, decision["target_stage"] if action == "PHYSICAL_REFINE" else None


def action_for_check(baseline, state, check):
    if check is None or not check["available"]:
        return baseline
    if abs(check["vertical_offset_mm"]) > check["tolerance_mm"]:
        return {"canonical_action": "REALIGN", "action": "REALIGN", "target_stage": "none",
                "rationale": "Independent reference offset exceeds tolerance."}
    if baseline["canonical_action"] != "REALIGN":
        return baseline
    stage = state["bottleneck_stage"]
    if stage == "grasp":
        return {"canonical_action": "REPICK", "action": "APPLY_SPOKEN_REFINEMENT",
                "target_stage": stage, "rationale": "Reference is in tolerance; revise the grasp."}
    return {"canonical_action": "PHYSICAL_REFINE", "action": "OVERRIDE_WITH_PHYSICAL_REFINEMENT",
            "target_stage": stage, "rationale": "Reference is in tolerance; address the downstream failure."}


def score(episode, decision=None):
    return {
        "completed": episode["final_success"],
        "first_success_trial": episode["first_success_trial"],
        "body_zone_completed": episode["body_compliant_success_12"],
        "false_realign": episode["false_realign_episode"],
        "first_recovery_action": episode["first_recovery_action"],
        "action_key": action_key(decision) if decision is not None else None,
    }


def evaluate_rules(job):
    """Run the frozen baseline, collecting the reference at the shared decision point."""
    slot = {"env_seed": job["env_seed"], "regime": job["regime"]}
    make_scene = BENCHMARK._make_scene_pair
    decide = BENCHMARK._decide_recovery_for_arm
    scene = None
    record = None
    probe = None

    def record_scene(*args, **kwargs):
        nonlocal scene
        scene, world_model = make_scene(*args, **kwargs)
        return scene, world_model

    def record_decision(**kwargs):
        nonlocal record, probe
        state = kwargs["state"]
        baseline = decide(**kwargs)
        if record is not None or state["trial_index"] != 3:
            raise ValueError(f"Unexpected recovery timing at {slot}")
        record = {
            **slot,
            "original_input": json.loads(json.dumps(state, allow_nan=False)),
            "stage_gate": baseline,
            "decision_evidence": {
                "world_model_drift_in_last_two": kwargs["wm_drift"],
                "latest_world_model_bad_suggestion": kwargs["wm_bad"],
            },
        }
        if state["bottleneck_stage"] == "grasp" or baseline["canonical_action"] == "REALIGN":
            probe = measure_reference(scene)
        return baseline

    BENCHMARK._make_scene_pair = record_scene
    BENCHMARK._decide_recovery_for_arm = record_decision
    try:
        baseline_episode, = BENCHMARK._run_slot_worker(job)
    finally:
        BENCHMARK._make_scene_pair = make_scene
        BENCHMARK._decide_recovery_for_arm = decide
    if baseline_episode["runtime_error_count"]:
        raise ValueError(f"Runtime errors at {slot}")
    baseline = record["stage_gate"] if record is not None else None
    decision = baseline
    probe_episode = baseline_episode
    unique_episodes = [baseline_episode]
    if probe is not None:
        decision = action_for_check(baseline, record["original_input"], probe["evidence"])
        if action_key(decision) != action_key(baseline):
            probe_episode = hybrid.execute_decision(record, job, decision)
            unique_episodes.append(probe_episode)
    return {
        **slot, "decision_state": record, "reference_check": probe,
        "outcomes": {"stage_gate": score(baseline_episode, baseline), "rule_check": score(probe_episode, decision)},
        "unique_episodes": unique_episodes,
    }


def evaluate_qwen(job):
    row, config = job
    record = row["decision_state"]
    slot = {"env_seed": row["env_seed"], "regime": row["regime"]}
    if record is None:
        return {**slot, "outcome": row["outcomes"]["stage_gate"], "online": None, "new_episode": None}
    state = hybrid.observable_input(record["original_input"])
    state["decision_evidence"] = record["decision_evidence"]
    if row["reference_check"] is not None:
        state["registration_reference_check"] = row["reference_check"]["evidence"]
    BENCHMARK.assert_no_oracle_leak(state)
    verifier = stage_iii_agent.SpokenConflictVerifier(
        base_urls=(config["llm_base_url"],), model=config["llm_model"],
        api_key=BENCHMARK._load_api_key(config["llm_api_key_file"]),
        seed=831 + BENCHMARK.REGIMES.index(row["regime"]) * 100 + row["env_seed"],
        timeout_sec=config["llm_timeout_sec"],
    )
    original_prompt = stage_iii_agent.SPOKEN_VERIFY_SYSTEM_PROMPT
    stage_iii_agent.SPOKEN_VERIFY_SYSTEM_PROMPT = PROBE_PROMPT
    start = time.perf_counter()
    try:
        decision = verifier.verify_and_act(state)
    finally:
        stage_iii_agent.SPOKEN_VERIFY_SYSTEM_PROMPT = original_prompt
    online = {"input": state, "decision": decision, "llm": verifier.client.stats(),
              "wall_ms": (time.perf_counter() - start) * 1000}
    decision["canonical_action"] = BENCHMARK.classify_canonical_recovery_action(
        action=decision["action"], target_stage=decision["target_stage"],
        bound_adjustments=decision["bound_adjustments"],
    )
    for outcome in row["outcomes"].values():
        if tuple(outcome["action_key"]) == action_key(decision):
            return {**slot, "outcome": outcome, "online": online, "new_episode": None}
    episode = hybrid.execute_decision(record, config, decision)
    return {**slot, "outcome": score(episode, decision), "online": online, "new_episode": episode}


def summarize(rule_rows, qwen_rows):
    results = {
        "stage_gate": {key: row["outcomes"]["stage_gate"] for key, row in rule_rows.items()},
        "rule_check": {key: row["outcomes"]["rule_check"] for key, row in rule_rows.items()},
    }
    if qwen_rows:
        results["qwen_check"] = {key: row["outcome"] for key, row in qwen_rows.items()}
    scenarios = tuple(rule_rows)
    probes = [row["reference_check"] for row in rule_rows.values() if row["reference_check"] is not None]
    online = [row["online"] for row in qwen_rows.values() if row["online"] is not None]
    arm_metrics = {}
    for arm, outcomes in results.items():
        arm_metrics[arm] = {
            "completed": sum(outcome["completed"] for outcome in outcomes.values()),
            "body_zone_completed": sum(outcome["body_zone_completed"] for outcome in outcomes.values()),
            "false_realign": sum(outcome["false_realign"] for outcome in outcomes.values()),
            "mean_first_success_trial_failure_capped_at_13": mean(
                outcome["first_success_trial"] or BUDGET + 1 for outcome in outcomes.values()
            ),
            "completion_by_regime": {
                regime: sum(outcomes[key]["completed"] for key in scenarios if key[1] == regime)
                for regime in BENCHMARK.REGIMES
            },
            "decisions": dict(Counter(outcome["first_recovery_action"] for outcome in outcomes.values())),
        }
    comparisons = {}
    for treatment, baseline in (("rule_check", "stage_gate"), ("qwen_check", "rule_check")):
        if treatment not in results:
            continue
        deltas = Counter()
        gains, losses, earlier, later = [], [], [], []
        for key in scenarios:
            a, b = results[treatment][key], results[baseline][key]
            delta = int(a["completed"]) - int(b["completed"])
            deltas[key[0]] += delta
            if delta:
                (gains if delta > 0 else losses).append(key)
            if a["completed"] and b["completed"] and a["first_success_trial"] != b["first_success_trial"]:
                (earlier if a["first_success_trial"] < b["first_success_trial"] else later).append(key)
        comparisons[f"{treatment}_vs_{baseline}"] = {
            "gains": gains, "losses": losses, "earlier_success": earlier, "later_success": later,
            "completion_layout_sign_flip_p": BENCHMARK.exact_sign_flip_permutation_p(list(deltas.values())),
        }
    return {
        "scenarios": len(scenarios), "arms": arm_metrics, "paired_comparisons": comparisons,
        "reference_check": {
            "requested": len(probes), "usable": sum(probe["evidence"]["available"] for probe in probes),
            "median_simulation_compute_ms": median(probe["simulation_compute_ms"] for probe in probes) if probes else None,
        },
        "llm": {name: sum(entry["llm"][name] for entry in online) for name in
                ("calls", "fallback_count", "api_error_count", "downgrade_count")},
        "median_model_wall_ms": median(entry["wall_ms"] for entry in online) if online else None,
        "unique_mujoco_rollouts": sum(ep["n_trials"] for row in rule_rows.values() for ep in row["unique_episodes"])
        + sum(row["new_episode"]["n_trials"] for row in qwen_rows.values() if row["new_episode"] is not None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("pilot", "heldout"))
    parser.add_argument("phase", choices=("rule", "qwen"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    seeds = PILOT_SEEDS if args.cohort == "pilot" else HELD_OUT_SEEDS
    overlap = BENCHMARK.check_seed_overlap(seeds)
    if any(overlap.values()):
        parser.error(f"seeds overlap an existing corpus: {overlap}")
    expected = {(seed, regime) for seed in seeds for regime in BENCHMARK.REGIMES}
    config = {
        "autobio_dir": str(BENCHMARK.DEFAULT_AUTOBIO_DIR), "stage_wm": str(BENCHMARK.DEFAULT_STAGE_WM),
        "vision_npz": str(BENCHMARK.DEFAULT_VISION_NPZ), "llm_base_url": BENCHMARK.DEFAULT_LLM_BASE_URL,
        "llm_model": BENCHMARK.DEFAULT_LLM_MODEL, "llm_api_key_file": str(BENCHMARK.DEFAULT_LLM_KEY_FILE),
        "llm_timeout_sec": BENCHMARK.DEFAULT_LLM_TIMEOUT_SEC,
    }
    sources = [Path(__file__), Path(hybrid.__file__), Path(replay.__file__), Path(BENCHMARK.__file__),
               Path(config["stage_wm"]), Path(config["vision_npz"])]
    checksums = {}
    for source in sources:
        with source.open("rb") as stream:
            checksums[source.name] = file_digest(stream, "sha256").hexdigest()
    manifest = {
        "cohort": args.cohort, "seeds": seeds, "seed_overlap": overlap, "budget": BUDGET,
        "regimes": BENCHMARK.REGIMES, "model_alias": config["llm_model"], "source_sha256": checksums,
        "pixel_noise_sd": PIXEL_NOISE_SD, "tolerance_mm": TOLERANCE_MM, "max_spread_mm": MAX_SPREAD_MM,
        "primary": "completion by 12 attempts; compare rule with and without independent reference",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    text = json.dumps(manifest, indent=2) + "\n"
    if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != text:
        parser.error("run design changed; pick a fresh output directory")
    manifest_path.write_text(text, encoding="utf-8")
    rule_path = args.out_dir / "rule_episodes.jsonl"
    qwen_path = args.out_dir / "qwen_episodes.jsonl"
    rule_rows = replay.read_ledger(rule_path, replay.slot_key)
    qwen_rows = replay.read_ledger(qwen_path, replay.slot_key)
    if set(rule_rows) - expected or set(qwen_rows) - expected:
        parser.error("the output directory contains a different case set")
    if args.phase == "rule":
        jobs = [
            {**config, "env_seed": seed, "regime": regime, "arms": ["stage_gated_rule"],
             "budget": BUDGET, "human_budget": 1}
            for seed, regime in sorted(expected - rule_rows.keys())
        ]
        replay.write_jobs(evaluate_rules, jobs, args.workers, rule_path)
        rule_rows = replay.read_ledger(rule_path, replay.slot_key)
    if set(rule_rows) != expected:
        raise ValueError("rule phase must finish before the Qwen comparison")
    if args.phase == "qwen":
        jobs = [(rule_rows[key], config) for key in sorted(expected - qwen_rows.keys())]
        replay.write_jobs(evaluate_qwen, jobs, args.workers, qwen_path)
        qwen_rows = replay.read_ledger(qwen_path, replay.slot_key)
    if (args.phase == "qwen" or qwen_rows) and set(qwen_rows) != expected:
        raise ValueError("Qwen phase is incomplete")
    summary = json.dumps(summarize(
        dict(sorted(rule_rows.items())), dict(sorted(qwen_rows.items()))
    ), indent=2) + "\n"
    (args.out_dir / "summary.json").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
