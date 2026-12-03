#!/usr/bin/env python3
"""Compare rules and Qwen on physical recovery from matched observations."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import random
from statistics import median
from unittest.mock import patch

import eval_recovery_evidence_hybrid as hybrid
import eval_recovery_prompt_evidence as replay
import eval_recovery_registration_check as registration
from webar_bbo import stage_iii_agent
from webar_bbo.protocol import PARAM_BOUNDS
from webar_bbo.virtual_space import (
    intersect_ray_with_vertical_plane,
    pixel_to_world_ray,
    project_world_to_pixel,
)


BENCHMARK = replay.benchmark
BUDGET = 12
GRASP_RADIUS_M = 0.002
PILOT_SEEDS = tuple(range(400, 406))
HELD_OUT_SEEDS = (
    422, 424, 426, 430, 431, 432, 433, 434, 436, 437, 438, 441,
    443, 447, 451, 453, 456, 458, 459, 460, 463, 466, 468, 469,
)
STRATA = ("nominal", "near_tolerance", "occluded")
ACTIONS = ("REALIGN", "REPICK")
VISIBLE_ACTIONS = ("REALIGN", "APPLY_SPOKEN_REFINEMENT")
ARMS = ("rule_no_check", "rule_check", "qwen_no_check", "qwen_check")
REALIGN_COMMAND = {"action": "REALIGN", "target_stage": "none", "canonical_action": "REALIGN"}
REPICK_COMMAND = {
    "action": "APPLY_SPOKEN_REFINEMENT", "target_stage": "grasp", "canonical_action": "REPICK",
}
PROMPT = """Choose one recovery action for a failed tube grasp. A biased camera mapping and a
poor click can produce the same failed motion. A missed grasp, operator suspicion or reported
residual alone does not identify the cause. Use the measured motion and both world-model checks.

If a registration_reference_check is supplied, use its availability, signed offset, tolerance,
and spread. A usable offset above tolerance supports REALIGN. A usable offset within tolerance
supports revising the click. An absent or unavailable check supplies no offset evidence.

REALIGN keeps the indicated point and estimates the mapping again. APPLY_SPOKEN_REFINEMENT
chooses a new tube grasp point and retains the current mapping. Choose one of these two actions.
Set target_stage to "none" for REALIGN and "grasp" for APPLY_SPOKEN_REFINEMENT.
Return a concise evidence-based rationale, empty bound_adjustments and wm_stage_trust_updates,
and strict JSON in the required schema. Use only the observations supplied for this decision."""


@dataclass(frozen=True)
class Pointing:
    click_mm: float
    mapping_offset_mm: float

    @property
    def mapped_mm(self):
        return self.click_mm + self.mapping_offset_mm


def reason_pairs(seed, stratum):
    # The two latent scenarios induce the same initial world-frame grasp anchor.
    intended_mm = (105.0, 108.0, 111.0)[seed % 3]
    projected_mm = (136.0, 137.0)[seed % 2]
    cases = {
        "true_drift": Pointing(intended_mm, projected_mm - intended_mm),
        "wrong_click": Pointing(projected_mm, 0.0),
    }
    return {"env_seed": seed, "stratum": stratum, "intended_mm": intended_mm, "cases": cases}


def measure_registration(scene, pointing, stratum, *, actuation=False):
    """Reconstruct measured reference offsets from camera rays, including missing marks."""
    camera = scene.camera
    sx, sy, sz = scene.source_pos_m
    anchor = (sx + 0.075, sy + 0.045, sz)
    dx, dy = camera.pos_m[0] - anchor[0], camera.pos_m[1] - anchor[1]
    distance = math.hypot(dx, dy)
    tangent = -dy / distance, dx / distance
    offset = pointing.mapping_offset_mm / 1000
    mapped_camera = replace(
        camera,
        pos_m=(*camera.pos_m[:2], camera.pos_m[2] + offset),
        lookat_m=(*camera.lookat_m[:2], camera.lookat_m[2] + offset),
    )
    rng = random.Random((30917 if actuation else 91003) + scene.env_seed)
    survey_offset_mm = (5.0 if scene.env_seed % 2 == 0 else -5.0) if stratum == "near_tolerance" and not actuation else 0.0
    noise_sd = 0.2 if actuation else registration.PIXEL_NOISE_SD
    marks = registration.REFERENCE_MARKERS
    if stratum == "occluded" and not actuation:
        marks = marks[1:2]
    observations = []
    for lateral, height in marks:
        point = (anchor[0] + lateral * tangent[0], anchor[1] + lateral * tangent[1], sz + height)
        pixel = project_world_to_pixel(point, camera)
        if pixel is None:
            continue
        u, v = (coordinate + rng.gauss(0, noise_sd) for coordinate in pixel[:2])
        if not (0 <= u < camera.width_px and 0 <= v < camera.height_px):
            continue
        reconstructed = intersect_ray_with_vertical_plane(*pixel_to_world_ray(u, v, mapped_camera), anchor)
        if reconstructed is not None:
            reference_z = point[2] - survey_offset_mm / 1000
            observations.append({
                "pixel": [u, v], "reference_height_mm": 1000 * (reference_z - sz),
                "error_mm": 1000 * (reconstructed[2] - reference_z),
            })
    errors = [entry["error_mm"] for entry in observations]
    spread = max(errors) - min(errors) if errors else None
    available = len(errors) >= 2 and spread <= registration.MAX_SPREAD_MM
    return {
        "evidence": {
            "available": available,
            "vertical_offset_mm": round(median(errors), 3) if available else None,
            "visible_marks": len(errors),
            "spread_mm": round(spread, 3) if spread is not None else None,
            "tolerance_mm": registration.TOLERANCE_MM,
        },
        "observations": observations,
        "survey_offset_mm": survey_offset_mm,
    }


def corrected_height(action, pointing, intended_mm, estimate):
    if action == "REPICK":
        return intended_mm + pointing.mapping_offset_mm
    if action != "REALIGN":
        raise ValueError(f"Unsupported recovery: {action}")
    if not estimate["available"]:
        return pointing.mapped_mm
    return pointing.mapped_mm - estimate["vertical_offset_mm"]


def grasp_window(height_mm):
    center = height_mm / 1000
    lo, hi = PARAM_BOUNDS["grasp_height"]
    if not lo <= center <= hi:
        raise ValueError(f"Projected grasp height out of range: {height_mm} mm")
    return max(lo, center - GRASP_RADIUS_M), min(hi, center + GRASP_RADIUS_M)


def move_grasp_prior(hints, height_mm):
    marker = hints[0]
    return [
        replace(
            marker,
            prior_center={**marker.prior_center, "grasp_height": height_mm / 1000},
            prior_std={**marker.prior_std, "grasp_height": GRASP_RADIUS_M},
            hard_bounds={**marker.hard_bounds, "grasp_height": grasp_window(height_mm)},
        ),
        *hints[1:],
    ]


def encode(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def run_action(evaluator, wm_spec, wm, seed, regime, action, initial_height, action_height):
    captured = None
    warmup_frames = sha256()
    decisions_compiled = False
    base_bounds = BENCHMARK._compose_effective_bounds
    decision = REALIGN_COMMAND if action == "REALIGN" else REPICK_COMMAND

    def sample_frame(data):
        warmup_frames.update(data.qpos.tobytes())
        warmup_frames.update(data.qvel.tobytes())
        warmup_frames.update(data.ctrl.tobytes())

    def capture(**kwargs):
        nonlocal captured
        evaluator.replay_frame_callback = None
        state = kwargs["state"]
        if captured is not None or state["trial_index"] != 3:
            raise ValueError(f"Expected exactly one decision after two attempts at seed {seed}")
        recent = state["recent_rollouts"]
        if state["bottleneck_stage"] != "grasp" or any(trial["failed_stage"] != "grasp" for trial in recent):
            raise ValueError(f"Expected two grasp failures at seed {seed}")
        captured = hybrid.observable_input(state)
        captured["allowed_actions"] = list(VISIBLE_ACTIONS)
        captured["decision_evidence"] = {
            "world_model_drift_in_last_two": kwargs["wm_drift"],
            "latest_world_model_bad_suggestion": kwargs["wm_bad"],
        }
        BENCHMARK.assert_no_oracle_leak(captured)
        return dict(decision)

    def update_prior(**kwargs):
        nonlocal decisions_compiled
        if kwargs["canonical_op"] != action:
            raise ValueError("Executor did not receive the selected action")
        decisions_compiled = True
        return (
            move_grasp_prior(kwargs["active_hints"], action_height),
            kwargs["agent_bound_overrides"],
            kwargs["cur_residual_mm"],
            "realign" if action == "REALIGN" else "repick:grasp",
            {},
            {},
        )

    def action_bounds(compiled, overrides):
        bounds = base_bounds(compiled, overrides)
        bounds["grasp_height"] = grasp_window(action_height if decisions_compiled else initial_height)
        return bounds

    condition = BENCHMARK.shared_condition_for_seed(seed)
    initial_hints = move_grasp_prior(BENCHMARK._make_initial_hints("wrong_click"), initial_height)
    evaluator.replay_frame_callback = sample_frame
    try:
        with (
            patch.object(BENCHMARK, "_decide_recovery_for_arm", capture),
            patch.object(BENCHMARK, "_apply_equalized_post_recovery", update_prior),
            patch.object(BENCHMARK, "_compose_effective_bounds", action_bounds),
        ):
            outcome = BENCHMARK.run_recovery_episode(
                arm=action.lower(), regime=regime, evaluator=evaluator,
                ctx=BENCHMARK.AUTOBIO_HARD_7D_TASK_CONTEXT, wm_spec=wm_spec, wm=wm,
                initial_hints=initial_hints, initial_residual_mm=condition["initial_residual_mm"],
                spoken_text=condition["spoken_feedback"], realign_fn=None, budget=BUDGET, seed=81000 + seed,
            )
    finally:
        evaluator.replay_frame_callback = None
    if captured is None or outcome["runtime_error_count"] or outcome["n_trials"] != BUDGET:
        raise ValueError(f"Invalid physical continuation at seed {seed}: {regime}, {action}")
    if outcome["first_recovery_action"] != action:
        raise ValueError(f"Wrong physical action at seed {seed}")
    for trial in outcome["trials"]:
        lo, hi = grasp_window(initial_height if trial["trial_index"] <= 2 else action_height)
        if not lo - 0.0000051 <= trial["params"]["grasp_height"] <= hi + 0.0000051:
            raise ValueError(f"Grasp candidate escaped the intervention window at seed {seed}")
    return captured, outcome, warmup_frames.hexdigest()


def simulate_pair(job):
    seed, stratum, config = job
    pair = reason_pairs(seed, stratum)
    scene, wm_scene = BENCHMARK._make_scene_pair(seed, barrier_h=0.164, mass_scale=6.0, friction=0.14)
    wm = BENCHMARK.PortableStageWorldModel.from_json_file(config["stage_wm"])
    evaluator = BENCHMARK.AutoBioMuJoCoEvaluator(
        autobio_dir=config["autobio_dir"], env_seed=seed, variant="cluttered_wet",
        collect_telemetry=True, scene_spec=scene.to_dict(),
    )
    shared_payload = None
    shared_warmup = None
    episodes = {}
    try:
        BENCHMARK._sync_slot_coords(evaluator, [scene, wm_scene])
        BENCHMARK._aim_oblique_camera(scene, seed)
        for regime, pointing in pair["cases"].items():
            diagnostic = measure_registration(scene, pointing, stratum)
            calibration = measure_registration(scene, pointing, stratum, actuation=True)
            if not calibration["evidence"]["available"]:
                raise ValueError(f"Execution calibration could not observe the fixture at seed {seed}")
            continuations = {}
            for action in ACTIONS:
                height = corrected_height(action, pointing, pair["intended_mm"], calibration["evidence"])
                payload, trace, frame_hash = run_action(
                    evaluator, wm_scene, wm, seed, regime, action, pointing.mapped_mm, height,
                )
                warmup = trace["trials"][:2], frame_hash
                if shared_payload is None:
                    shared_payload = payload
                    shared_warmup = warmup
                if encode(payload) != encode(shared_payload) or warmup != shared_warmup:
                    raise ValueError(f"Pre-decision input or trajectories differ at seed {seed}")
                continuations[action] = {"action_anchor_mm": height, "trace": trace}
            episodes[regime] = {
                "pointing": {"click_mm": pointing.click_mm, "mapping_offset_mm": pointing.mapping_offset_mm},
                "diagnostic": diagnostic, "execution_calibration": calibration, "continuations": continuations,
            }
    finally:
        evaluator.close()
    return {
        "env_seed": seed, "stratum": stratum, "intended_mm": pair["intended_mm"],
        "source_pos_m": scene.source_pos_m, "target_pos_m": scene.target_pos_m,
        "physical_scene": scene.to_dict(),
        "decision_input": shared_payload, "decision_input_sha256": sha256(encode(shared_payload).encode()).hexdigest(),
        "warmup_sampled_trajectory_sha256": shared_warmup[1],
        "paired_warmup_verified": True, "episodes": episodes,
    }


def rule_action(payload):
    decision_evidence = payload["decision_evidence"]
    result = BENCHMARK._decide_recovery_for_arm(
        arm="stage_gated_rule", state=payload, cur_residual_mm=payload["grounding_residual_mm"],
        wm_drift=decision_evidence["world_model_drift_in_last_two"],
        wm_bad=decision_evidence["latest_world_model_bad_suggestion"], realign_calls=0,
        bottleneck=BENCHMARK.StageName(payload["bottleneck_stage"]), spoken_verifier=None,
    )
    probe = payload.get("registration_reference_check")
    return registration.action_for_check(result, payload, probe)["canonical_action"]


def evaluate_policies(job):
    row, config = job
    payload = row["decision_input"]
    if not row["paired_warmup_verified"] or sha256(encode(payload).encode()).hexdigest() != row["decision_input_sha256"]:
        raise ValueError(f"Decision input changed at seed {row['env_seed']}")
    responses = {}

    def ask(state):
        key = sha256(encode(state).encode()).hexdigest()
        if key not in responses:
            client = stage_iii_agent.SpokenConflictVerifier(
                base_urls=(config["llm_base_url"],), model=config["llm_model"],
                api_key=BENCHMARK._load_api_key(config["llm_api_key_file"]),
                seed=71200 + row["env_seed"], timeout_sec=BENCHMARK.DEFAULT_LLM_TIMEOUT_SEC,
            )
            with patch.object(stage_iii_agent, "SPOKEN_VERIFY_SYSTEM_PROMPT", PROMPT):
                response = client.verify_and_act(state)
            stats = client.client.stats()
            action = "REALIGN" if response["action"] == "REALIGN" else "REPICK"
            responses[key] = {"action": action, "response": response, "llm": stats}
        return responses[key]["action"], key

    results = {}
    for regime, episode in row["episodes"].items():
        augmented = {**payload, "registration_reference_check": episode["diagnostic"]["evidence"]}
        no_probe_action, no_probe_key = ask(payload)
        probe_action, probe_key = ask(augmented)
        choices = {
            "rule_no_check": (rule_action(payload), None),
            "rule_check": (rule_action(augmented), None),
            "qwen_no_check": (no_probe_action, no_probe_key),
            "qwen_check": (probe_action, probe_key),
        }
        results[regime] = {}
        for arm, (action, request) in choices.items():
            trace = episode["continuations"][action]["trace"]
            results[regime][arm] = {
                "action": action, "model_request": request,
                "correct": action == BENCHMARK.ORACLE_ACTION_BY_REGIME[regime],
                "completed": trace["final_success"], "body_zone_completed": trace["body_compliant_success_12"],
                "first_success_trial": trace["first_success_trial"],
            }
    return {"env_seed": row["env_seed"], "stratum": row["stratum"], "results": results, "responses": responses}


def sign_flip_p(deltas):
    """Enumerate sign-flip multiplicities by sum, including zero deltas."""
    totals = Counter({0: 1})
    for delta in deltas:
        updated = Counter()
        for total, count in totals.items():
            updated[total + delta] += count
            updated[total - delta] += count
        totals = updated
    bound = abs(sum(deltas))
    return sum(count for value, count in totals.items() if abs(value) >= bound) / (2 ** len(deltas))


def summarize(physical, decisions):
    rows = list(physical.values())
    counts = Counter()
    for row in rows:
        for regime, episode in row["episodes"].items():
            correct = BENCHMARK.ORACLE_ACTION_BY_REGIME[regime]
            other = next(action for action in ACTIONS if action != correct)
            matched = episode["continuations"][correct]["trace"]["final_success"]
            mismatched = episode["continuations"][other]["trace"]["final_success"]
            counts[f"prescribed_success={int(matched)},alternate_success={int(mismatched)}"] += 1
    result = {
        "pairs": len(rows), "worlds": 2 * len(rows), "paired_warmups_verified": len(rows),
        "distinct_slot_pairs": len({(tuple(row["source_pos_m"]), tuple(row["target_pos_m"])) for row in rows}),
        "physical_rollouts": 4 * BUDGET * len(rows), "forced_action_outcomes": dict(counts),
        "probe_strata": dict(Counter(row["stratum"] for row in rows)),
    }
    scored = list(decisions.values())
    if not scored:
        return result
    nested = [episode for row in scored for episode in row["results"].values()]
    fields = ("correct", "completed", "body_zone_completed")
    result["by_arm"] = {
        arm: {
            **{name: sum(outcome[arm][name] for outcome in nested) for name in fields},
            "false_realign": sum(row["results"]["wrong_click"][arm]["action"] == "REALIGN" for row in scored),
        }
        for arm in ARMS
    }
    comparisons = (
        ("qwen_check", "rule_check"), ("qwen_no_check", "rule_no_check"),
        ("rule_check", "rule_no_check"), ("qwen_check", "qwen_no_check"),
    )
    result["paired"] = {}
    for new, old in comparisons:
        contrast = {}
        for metric in fields:
            deltas = [
                sum(int(w[new][metric]) - int(w[old][metric]) for w in row["results"].values())
                for row in scored
            ]
            gains = sum(w[new][metric] and not w[old][metric] for w in nested)
            losses = sum(w[old][metric] and not w[new][metric] for w in nested)
            contrast[metric] = {"gains": gains, "losses": losses, "layout_sign_flip_p": sign_flip_p(deltas)}
        result["paired"][f"{new}_vs_{old}"] = contrast
    result["llm"] = {
        name: sum(item["llm"][name] for row in scored for item in row["responses"].values())
        for name in ("calls", "fallback_count", "api_error_count", "downgrade_count")
    }
    result["scored_worlds"] = len(nested)
    return result


def read_rows(path):
    return replay.read_ledger(path, lambda row: row["env_seed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("pilot", "heldout"), required=True)
    parser.add_argument("--phase", choices=("physics", "score", "all"), default="all")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    seeds = PILOT_SEEDS if args.cohort == "pilot" else HELD_OUT_SEEDS
    if args.workers < 1 or any(BENCHMARK.check_seed_overlap(seeds).values()):
        parser.error("use positive workers and seeds outside original corpora and benchmarks")
    config = {
        "autobio_dir": str(BENCHMARK.DEFAULT_AUTOBIO_DIR), "stage_wm": str(BENCHMARK.DEFAULT_STAGE_WM),
        "llm_base_url": BENCHMARK.DEFAULT_LLM_BASE_URL, "llm_model": BENCHMARK.DEFAULT_LLM_MODEL,
        "llm_api_key_file": str(BENCHMARK.DEFAULT_LLM_KEY_FILE),
    }
    inputs = [Path(file) for file in (__file__, BENCHMARK.__file__, hybrid.__file__, registration.__file__, config["stage_wm"])]
    checksums = {}
    for path in inputs:
        with path.open("rb") as handle:
            checksums[path.name] = file_digest(handle, "sha256").hexdigest()
    strata = list(STRATA) * (len(seeds) // len(STRATA))
    random.Random(230711).shuffle(strata)
    stratum_by_seed = dict(zip(seeds, strata, strict=True))
    design = {
        "cohort": args.cohort, "seeds": seeds, "strata": stratum_by_seed,
        "budget": BUDGET, "primary_contrast": "qwen_check vs rule_check, completion by trial 12",
        "model": config["llm_model"], "sources_sha256": checksums,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "manifest.json"
    content = json.dumps(design, indent=2) + "\n"
    if manifest.exists() and content != manifest.read_text():
        parser.error("frozen inputs changed; use a new output directory")
    manifest.write_text(content)
    physical_path = args.out_dir / "physical_pairs.jsonl"
    decision_path = args.out_dir / "policy_outcomes.jsonl"
    physics = read_rows(physical_path)
    decisions = read_rows(decision_path)
    if set(physics) - set(seeds) or set(decisions) - set(physics):
        parser.error("output records do not match the requested cohort")
    if args.phase in ("physics", "all"):
        jobs = [(seed, stratum_by_seed[seed], config) for seed in seeds if seed not in physics]
        replay.write_jobs(simulate_pair, jobs, args.workers, physical_path)
        physics = read_rows(physical_path)
    if args.phase in ("score", "all"):
        if set(physics) != set(seeds):
            parser.error("complete all paired physical continuations before evaluating policies")
        jobs = [(physics[seed], config) for seed in seeds if seed not in decisions]
        replay.write_jobs(evaluate_policies, jobs, min(args.workers, 3), decision_path)
        decisions = read_rows(decision_path)
    report = json.dumps(summarize(physics, decisions), indent=2) + "\n"
    (args.out_dir / "summary.json").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
