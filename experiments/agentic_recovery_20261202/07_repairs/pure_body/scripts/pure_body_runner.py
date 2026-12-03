#!/usr/bin/env python3
"""Prototype stage-conditional bound repair for matched-observation physical failures.

This file is a modified copy of ``/tmp/webar_repair/repair_action.py``, which is
itself a modified copy of ``scripts/eval_observation_matched_recovery.py``.
The baseline ``run_action`` is preserved unchanged.  ``run_action_repair`` adds a
closed-loop repair policy that reads the last failed MuJoCo stage and telemetry
from a wrapped evaluator and narrows the 7-D search bounds after the recovery
trial, without resetting the 12-attempt episode or changing the selected action.

The 2026-12-02 follow-up adds two deterministic policies:
  * ``repair_c_slip_body``: policy B plus a pre-place clearance floor on
    transport slip and a persistent grasp-height ceiling below the tube cap lip
    (within the REALIGN action window) to target body-zone completion.
  * ``repair_d_slip_clearance``: the same slip/clearance repairs without the
    body-zone ceiling.

The runner can execute either latent regime and either prescribed action, so it
also covers the seed-430 wrong-click / REPICK condition.  The policy itself
never reads the hidden regime, fault label, or oracle.

Artifacts and the prototype report are written under
/tmp/webar_repair/slip_430/.  The repository is not modified.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import file_digest, sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median
import sys
import time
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


# ---------------------------------------------------------------------------
# Prototype repair policy: stage-conditional 7-D bound narrowing
# ---------------------------------------------------------------------------

REPAIR_POLICIES = (
    "baseline",
    "repair_a_stage",
    "repair_b_stage_slip",
    "repair_c_slip_body",
    "repair_d_slip_clearance",
)
SLIP_POLICIES = ("repair_b_stage_slip", "repair_c_slip_body", "repair_d_slip_clearance")
CLEARANCE_POLICIES = ("repair_c_slip_body", "repair_d_slip_clearance")
SLIP_GRIP_BOUNDS = (0.012, 0.016)
SLIP_LIFT_BOUNDS = (0.05, 0.11)
SLIP_CLEARANCE_FLOOR_M = 0.190
# AutoBio 50 mL tube cap lower lip is at 0.10725 m.  Command one quarter of a
# millimetre below it so the commanded grasp height is unambiguously body-zone
# while remaining inside the REALIGN action window (anchor +/- 2 mm).
BODY_ZONE_CEILING_M = 0.10700
# Relaxed-window experiment defaults: the strict body band from the project's
# cap/body audit.  This band is NOT inside the standard REALIGN/REPICK action
# window; it is only used when a relaxed experiment is explicitly requested.
RELAXED_BODY_WINDOW_M = (0.068, 0.082)
RELAXED_BODY_CENTER_M = 0.075
RELAXED_BODY_PRIOR_STD_M = 0.005


def _validate_post_window(post_window):
    """Validate an explicit post-recovery grasp window in metres."""
    low, high = (float(post_window[0]), float(post_window[1]))
    glo, ghi = PARAM_BOUNDS["grasp_height"]
    if not (glo <= low < high <= ghi):
        raise ValueError(f"Invalid relaxed grasp window: {low}..{high}")
    return low, high


def _clip_interval(name, low, high):
    """Clip a physical interval to the global parameter bounds."""
    glo, ghi = PARAM_BOUNDS[name]
    low = max(glo, float(low))
    high = min(ghi, float(high))
    if low >= high:
        raise ValueError(f"Empty repair interval for {name}: {low} >= {high}")
    return low, high


def _tighten(bounds, name, low, high):
    """Narrow ``bounds[name]`` to the intersection with [low, high]; never widen."""
    low, high = _clip_interval(name, low, high)
    current_low, current_high = bounds.get(name, PARAM_BOUNDS[name])
    new_low = max(float(current_low), low)
    new_high = min(float(current_high), high)
    if new_low >= new_high:
        # Requested band is disjoint from the compiled hint band; prefer the
        # repair band so the failure-driven correction is not silently dropped.
        new_low, new_high = low, high
    bounds[name] = (new_low, new_high)
    return bounds[name]


def _telemetry_flags(telemetry):
    """Extract non-oracle physical flags from AutoBio telemetry."""
    if not isinstance(telemetry, dict):
        return {"barrier_contact": False, "transport_slip": False, "drop_bounce": False}
    scalars = telemetry.get("scalars") or {}
    peaks = telemetry.get("stage_peaks") or {}
    trans_peaks = peaks.get("transport") or {}
    lift_peaks = peaks.get("lift") or {}
    ins_peaks = peaks.get("insert") or {}

    def _num(mapping, key, default=0.0):
        value = mapping.get(key, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    barrier_contact = (
        _num(trans_peaks, "peak_barrier_contact_N") >= 0.5
        or _num(ins_peaks, "peak_barrier_contact_N") >= 0.5
    )
    transport_slip = (
        _num(scalars, "trans_end_slip_mm") >= 6.0
        or _num(scalars, "trans_horiz_err_mm") >= 5.0
        or _num(trans_peaks, "peak_gripper_tangent_N") >= 55.0
        or _num(scalars, "lift_in_hand_slip_mm") >= 4.0
        or _num(lift_peaks, "max_slip_mm") >= 4.0
    )
    drop_bounce = _num(scalars, "max_drop_vz") >= 0.25
    return {
        "barrier_contact": barrier_contact,
        "transport_slip": transport_slip,
        "drop_bounce": drop_bounce,
        "trans_end_slip_mm": _num(scalars, "trans_end_slip_mm"),
        "trans_horiz_err_mm": _num(scalars, "trans_horiz_err_mm"),
        "max_drop_vz": _num(scalars, "max_drop_vz"),
        "max_ins_vz": _num(scalars, "max_ins_vz"),
    }


def _apply_slip_repairs(bounds, flags, events, stage, *, raise_clearance):
    """Tighten grip/lift after measured transport shear slip; optionally raise clearance."""
    if not flags.get("transport_slip"):
        return
    bounds["grip_width"] = _tighten(bounds, "grip_width", *SLIP_GRIP_BOUNDS)
    bounds["lift_speed"] = _tighten(bounds, "lift_speed", *SLIP_LIFT_BOUNDS)
    event = {
        "stage": stage,
        "rule": "slip_grip_lift" + ("_raise_pre_place" if raise_clearance else ""),
        "grip_width": list(bounds["grip_width"]),
        "lift_speed": list(bounds["lift_speed"]),
        "flags": flags,
    }
    if raise_clearance:
        current = bounds.get("pre_place_height", PARAM_BOUNDS["pre_place_height"])
        if current[0] < SLIP_CLEARANCE_FLOOR_M < current[1]:
            bounds["pre_place_height"] = _tighten(
                bounds, "pre_place_height", SLIP_CLEARANCE_FLOOR_M, current[1],
            )
        event["pre_place_height"] = list(
            bounds.get("pre_place_height", PARAM_BOUNDS["pre_place_height"])
        )
    events.append(event)


def _apply_body_ceiling(bounds, events, stage):
    """Cap commanded grasp height just below the cap lip, inside the action window."""
    current_low, current_high = bounds.get("grasp_height", PARAM_BOUNDS["grasp_height"])
    if current_low >= BODY_ZONE_CEILING_M or current_high <= current_low:
        return
    bounds["grasp_height"] = _tighten(
        bounds, "grasp_height", current_low, min(float(current_high), BODY_ZONE_CEILING_M),
    )
    events.append({
        "stage": stage,
        "rule": "grasp_body_zone_ceiling",
        "grasp_height": list(bounds["grasp_height"]),
        "cap_lower_lip_m": 0.10725,
        "ceiling_m": BODY_ZONE_CEILING_M,
    })


def apply_repair_bounds(policy, bounds, *, failed_stage, telemetry, action_height):
    """Return (repaired_bounds, events) for the last observed failure stage.

    Called only after the recovery trial (trial >= 3) and only on failure.
    The policy is deterministic and does not read the hidden fault regime.
    """
    bounds = dict(bounds)
    events = []
    if policy == "baseline" or failed_stage is None:
        return bounds, events

    flags = _telemetry_flags(telemetry)
    stage = str(failed_stage)
    slip_policy = policy in SLIP_POLICIES
    raise_clearance = policy in CLEARANCE_POLICIES

    if stage == "insert":
        # Primary insert repair: slower axial descent and a lower release point.
        bounds["insert_speed"] = _tighten(bounds, "insert_speed", 0.02, 0.12)
        bounds["release_height"] = _tighten(bounds, "release_height", 0.002, 0.010)
        events.append({"stage": stage, "rule": "insert_slow_low_release",
                       "insert_speed": list(bounds["insert_speed"]),
                       "release_height": list(bounds["release_height"])})
        if flags["barrier_contact"]:
            lo = max(bounds.get("pre_place_height", PARAM_BOUNDS["pre_place_height"])[0], 0.185)
            hi = bounds.get("pre_place_height", PARAM_BOUNDS["pre_place_height"])[1]
            bounds["pre_place_height"] = _tighten(bounds, "pre_place_height", lo, hi)
            events.append({"stage": stage, "rule": "insert_barrier_raise_pre_place",
                           "pre_place_height": list(bounds["pre_place_height"])})
        if slip_policy:
            # Slip occurred before insertion: treat it as a lift/transport grip
            # failure and, for the clearance policies, carry the tube higher.
            _apply_slip_repairs(bounds, flags, events, stage, raise_clearance=raise_clearance)
    elif stage == "transport":
        floor = SLIP_CLEARANCE_FLOOR_M if raise_clearance else 0.185
        current = bounds.get("pre_place_height", PARAM_BOUNDS["pre_place_height"])
        bounds["pre_place_height"] = _tighten(bounds, "pre_place_height",
                                              max(current[0], floor), current[1])
        events.append({"stage": stage, "rule": "transport_raise_pre_place",
                       "pre_place_height": list(bounds["pre_place_height"]),
                       "flags": flags})
        if slip_policy:
            _apply_slip_repairs(bounds, flags, events, stage, raise_clearance=raise_clearance)
    elif stage == "lift":
        bounds["grip_width"] = _tighten(bounds, "grip_width", 0.012, 0.016)
        bounds["lift_speed"] = _tighten(bounds, "lift_speed", 0.05, 0.12)
        events.append({"stage": stage, "rule": "lift_slip_grip_lift",
                       "grip_width": list(bounds["grip_width"]),
                       "lift_speed": list(bounds["lift_speed"]),
                       "flags": flags})
        if slip_policy and raise_clearance:
            current = bounds.get("pre_place_height", PARAM_BOUNDS["pre_place_height"])
            if current[0] < SLIP_CLEARANCE_FLOOR_M < current[1]:
                bounds["pre_place_height"] = _tighten(
                    bounds, "pre_place_height", SLIP_CLEARANCE_FLOOR_M, current[1],
                )
                events.append({"stage": stage, "rule": "lift_raise_pre_place",
                               "pre_place_height": list(bounds["pre_place_height"])})
    elif stage == "grasp":
        # Stay inside the action window: half-width 1.5 mm instead of 2 mm.
        center = float(action_height) / 1000.0
        low, high = grasp_window(float(action_height))
        bounds["grasp_height"] = _tighten(bounds, "grasp_height",
                                         max(low, center - 0.0015),
                                         min(high, center + 0.0015))
        bounds["approach_offset"] = _tighten(bounds, "approach_offset", 0.040, 0.090)
        events.append({"stage": stage, "rule": "grasp_window_narrow",
                       "grasp_height": list(bounds["grasp_height"]),
                       "approach_offset": list(bounds["approach_offset"])})
    if policy == "repair_c_slip_body":
        _apply_body_ceiling(bounds, events, stage)
    return bounds, events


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


def move_grasp_prior_window(hints, center_m, window, std_m):
    """Move the grasp-point hint to an explicit (relaxed) post-recovery window."""
    marker = hints[0]
    return [
        replace(
            marker,
            prior_center={**marker.prior_center, "grasp_height": float(center_m)},
            prior_std={**marker.prior_std, "grasp_height": float(std_m)},
            hard_bounds={**marker.hard_bounds, "grasp_height": tuple(window)},
        ),
        *hints[1:],
    ]


def encode(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def run_action(
    evaluator,
    wm_spec,
    wm,
    seed,
    regime,
    action,
    initial_height,
    action_height,
    *,
    post_window=None,
    post_center_mm=None,
    post_std_m=None,
):
    captured = None
    warmup_frames = sha256()
    decisions_compiled = False
    base_bounds = BENCHMARK._compose_effective_bounds
    decision = REALIGN_COMMAND if action == "REALIGN" else REPICK_COMMAND
    post = _validate_post_window(post_window) if post_window is not None else None
    post_center = (
        float(post_center_mm) / 1000.0 if post_center_mm is not None
        else 0.5 * (post[0] + post[1]) if post is not None else None
    )
    post_std = float(post_std_m) if post_std_m is not None else RELAXED_BODY_PRIOR_STD_M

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
        hints = (
            move_grasp_prior_window(kwargs["active_hints"], post_center, post, post_std)
            if post is not None
            else move_grasp_prior(kwargs["active_hints"], action_height)
        )
        return (
            hints,
            kwargs["agent_bound_overrides"],
            kwargs["cur_residual_mm"],
            "realign" if action == "REALIGN" else "repick:grasp",
            {},
            {},
        )

    def action_bounds(compiled, overrides):
        bounds = base_bounds(compiled, overrides)
        if decisions_compiled and post is not None:
            bounds["grasp_height"] = post
        else:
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
        if trial["trial_index"] <= 2:
            lo, hi = grasp_window(initial_height)
        elif post is not None:
            lo, hi = post
        else:
            lo, hi = grasp_window(action_height)
        if not lo - 0.0000051 <= trial["params"]["grasp_height"] <= hi + 0.0000051:
            raise ValueError(f"Grasp candidate escaped the intervention window at seed {seed}")
    return captured, outcome, warmup_frames.hexdigest()


def run_action_repair(
    evaluator,
    wm_spec,
    wm,
    seed,
    regime,
    action,
    initial_height,
    action_height,
    *,
    policy,
    repair_log=None,
    post_window=None,
    post_center_mm=None,
    post_std_m=None,
    telemetry_log=None,
):
    """One 12-attempt episode plus stage-conditional bound repair.

    The evaluator is wrapped in-place so the bounds callback can read the last
    MuJoCo ``failed_stage`` and telemetry.  The episode is not reset and the
    selected recovery action is fixed to the action argument.  When
    ``post_window`` is supplied, the post-recovery grasp bounds use that
    explicit (relaxed) window instead of the standard action window; this is
    recorded as a relaxed-window experiment by the caller.
    """
    if policy not in REPAIR_POLICIES or policy == "baseline":
        raise ValueError(f"Unsupported repair policy: {policy}")
    if repair_log is None:
        repair_log = []

    captured = None
    warmup_frames = sha256()
    decisions_compiled = False
    base_bounds = BENCHMARK._compose_effective_bounds
    decision = REALIGN_COMMAND if action == "REALIGN" else REPICK_COMMAND
    post = _validate_post_window(post_window) if post_window is not None else None
    post_center = (
        float(post_center_mm) / 1000.0 if post_center_mm is not None
        else 0.5 * (post[0] + post[1]) if post is not None else None
    )
    post_std = float(post_std_m) if post_std_m is not None else RELAXED_BODY_PRIOR_STD_M
    repair_anchor_mm = post_center * 1000.0 if post is not None else action_height

    original_evaluate = evaluator.evaluate
    eval_state = {"count": 0, "last_result": None, "last_params": None, "last_telemetry": None}

    def tracked_evaluate(ctx, params, is_verification=False):
        result = original_evaluate(ctx, params, is_verification=is_verification)
        eval_state["count"] += 1
        eval_state["last_result"] = result
        eval_state["last_params"] = params
        eval_state["last_telemetry"] = getattr(evaluator, "last_telemetry", None)
        if telemetry_log is not None:
            tele = eval_state["last_telemetry"] or {}
            telemetry_log.append({
                "trial_index": eval_state["count"],
                "success": bool(result.success),
                "failed_stage": result.failed_stage.value if result.failed_stage else None,
                "runtime_error": result.runtime_error,
                "scalars": tele.get("scalars"),
                "stage_peaks": tele.get("stage_peaks"),
                "contact_summary": tele.get("contact_summary"),
            })
        return result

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
        hints = (
            move_grasp_prior_window(kwargs["active_hints"], post_center, post, post_std)
            if post is not None
            else move_grasp_prior(kwargs["active_hints"], action_height)
        )
        return (
            hints,
            kwargs["agent_bound_overrides"],
            kwargs["cur_residual_mm"],
            "realign" if action == "REALIGN" else "repick:grasp",
            {},
            {},
        )

    persistent_repairs: dict[str, tuple[float, float]] = {}

    def action_bounds(compiled, overrides):
        bounds = dict(base_bounds(compiled, overrides))
        if decisions_compiled and post is not None:
            bounds["grasp_height"] = post
        else:
            bounds["grasp_height"] = grasp_window(action_height if decisions_compiled else initial_height)
        # Re-apply earlier failure-driven repairs so the adjustment persists
        # across a success and across hint-bound recompilation.
        for name, (low, high) in persistent_repairs.items():
            _tighten(bounds, name, low, high)
        # ``count`` is the number of completed evaluate() calls, i.e. the trial
        # that just finished.  Repair starts after the recovery trial (>= 3).
        trial_index = eval_state["count"]
        result = eval_state["last_result"]
        if trial_index >= 3 and result is not None and not result.success and result.failed_stage is not None:
            before = dict(bounds)
            repaired, events = apply_repair_bounds(
                policy,
                bounds,
                failed_stage=result.failed_stage.value,
                telemetry=eval_state["last_telemetry"],
                action_height=repair_anchor_mm,
            )
            if events:
                for name, interval in repaired.items():
                    if before.get(name) != interval:
                        persistent_repairs[name] = interval
                repair_log.append({
                    "trial_after_evaluate": trial_index,
                    "failed_stage": result.failed_stage.value,
                    "runtime_error": result.runtime_error,
                    "telemetry_flags": _telemetry_flags(eval_state["last_telemetry"]),
                    "events": events,
                    "bounds_after": {name: [round(lo, 6), round(hi, 6)]
                                     for name, (lo, hi) in repaired.items()},
                    "persistent_bounds": {name: [round(lo, 6), round(hi, 6)]
                                          for name, (lo, hi) in persistent_repairs.items()},
                })
                bounds = repaired
        return bounds

    condition = BENCHMARK.shared_condition_for_seed(seed)
    initial_hints = move_grasp_prior(BENCHMARK._make_initial_hints("wrong_click"), initial_height)
    evaluator.replay_frame_callback = sample_frame
    evaluator.evaluate = tracked_evaluate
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
        evaluator.evaluate = original_evaluate
        evaluator.replay_frame_callback = None
    if captured is None or outcome["runtime_error_count"] or outcome["n_trials"] != BUDGET:
        raise ValueError(f"Invalid physical continuation at seed {seed}: {regime}, {action}")
    if outcome["first_recovery_action"] != action:
        raise ValueError(f"Wrong physical action at seed {seed}")
    for trial in outcome["trials"]:
        if trial["trial_index"] <= 2:
            lo, hi = grasp_window(initial_height)
        elif post is not None:
            lo, hi = post
        else:
            lo, hi = grasp_window(action_height)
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


STRATUM_BY_SEED = {424: "near_tolerance", 430: "nominal", 463: "nominal"}
REPO_ROOT = Path(os.environ.get("WEBAR_REPO_ROOT", "/home/yimo/Proj/My/VR-webAR"))
HELDOUT_DIR = Path(os.environ.get(
    "WEBAR_HELDOUT_DIR",
    str(REPO_ROOT / "experiments" / "recovery_action_selection" /
        "revision_20261130_observation_matched" / "heldout"),
))
PROVENANCE_FILES = (
    "scripts/eval_observation_matched_recovery.py",
    "paper/revision_20261126/tools/eval_recovery_v2_overlapping.py",
    "scripts/eval_recovery_evidence_hybrid.py",
    "scripts/eval_recovery_prompt_evidence.py",
    "scripts/eval_recovery_registration_check.py",
    "src/webar_bbo/autobio_evaluator.py",
    "src/webar_bbo/gp_bo.py",
    "src/webar_bbo/protocol.py",
    "src/webar_bbo/spatial_guidance.py",
    "src/webar_bbo/stage_iii_agent.py",
)


def _sha256_file(path):
    try:
        with Path(path).open("rb") as handle:
            return file_digest(handle, "sha256").hexdigest()
    except OSError:
        return None


def _versions():
    def _pkg(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    commit = None
    try:
        import subprocess

        commit = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip() or None
    except Exception:
        pass
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "mujoco": _pkg("mujoco"),
        "numpy": _pkg("numpy"),
        "scipy": _pkg("scipy"),
        "repo_git_commit": commit,
        "repo_dirty_at_start": None,  # intentionally not asserted; repo must stay untouched
    }


def _compact_trials(outcome):
    keys = (
        "trial_index", "success", "body_compliant_success", "failed_stage",
        "executed_stages", "grasp_height_zone", "commanded_grasp_height_zone",
        "realized_contact_mode", "pad_body_hits", "pad_cap_hits",
        "objective_score", "params", "physical_cues", "wm_mismatch_cues",
    )
    return [{key: trial.get(key) for key in keys} for trial in outcome["trials"]]


def run_single_case(
    seed,
    stratum,
    regime,
    action,
    policy,
    out_path,
    raw_out_path=None,
    *,
    post_window=None,
    post_center_mm=None,
    post_std_m=None,
    experiment_label=None,
):
    """Run one live baseline or repaired episode for the requested regime/action.

    ``post_window`` switches to an explicit relaxed post-recovery grasp window.
    It is not the standard action window and is recorded as such.
    """
    if stratum is None:
        stratum = STRATUM_BY_SEED[int(seed)]
    if regime not in ("true_drift", "wrong_click"):
        raise ValueError(f"Unsupported regime: {regime}")
    if action not in ACTIONS:
        raise ValueError(f"Unsupported action: {action}")
    pair = reason_pairs(seed, stratum)
    pointing = pair["cases"][regime]
    config = {
        "autobio_dir": str(BENCHMARK.DEFAULT_AUTOBIO_DIR),
        "stage_wm": str(BENCHMARK.DEFAULT_STAGE_WM),
    }
    row = None
    dataset_path = HELDOUT_DIR / "physical_pairs.jsonl"
    for candidate in read_rows(dataset_path).values() if dataset_path.exists() else []:
        if candidate["env_seed"] == seed:
            row = candidate
            break
    scene, wm_scene = BENCHMARK._make_scene_pair(seed, barrier_h=0.164, mass_scale=6.0, friction=0.14)
    wm = BENCHMARK.PortableStageWorldModel.from_json_file(config["stage_wm"])
    evaluator = BENCHMARK.AutoBioMuJoCoEvaluator(
        autobio_dir=config["autobio_dir"], env_seed=seed, variant="cluttered_wet",
        collect_telemetry=True, scene_spec=scene.to_dict(),
    )
    repair_log = []
    telemetry_log = []
    wall_start = time.perf_counter()
    try:
        BENCHMARK._sync_slot_coords(evaluator, [scene, wm_scene])
        BENCHMARK._aim_oblique_camera(scene, seed)
        diagnostic = measure_registration(scene, pointing, stratum)
        calibration = measure_registration(scene, pointing, stratum, actuation=True)
        if not calibration["evidence"]["available"]:
            raise ValueError(f"Execution calibration could not observe the fixture at seed {seed}")
        action_height = corrected_height(action, pointing, pair["intended_mm"], calibration["evidence"])
        if policy == "baseline":
            payload, outcome, frame_hash = run_action(
                evaluator, wm_scene, wm, seed, regime, action,
                pointing.mapped_mm, action_height,
                post_window=post_window, post_center_mm=post_center_mm, post_std_m=post_std_m,
            )
        else:
            payload, outcome, frame_hash = run_action_repair(
                evaluator, wm_scene, wm, seed, regime, action,
                pointing.mapped_mm, action_height,
                policy=policy, repair_log=repair_log,
                post_window=post_window, post_center_mm=post_center_mm, post_std_m=post_std_m,
                telemetry_log=telemetry_log,
            )
    finally:
        evaluator.close()
    wall_sec = time.perf_counter() - wall_start

    recorded = None
    if row is not None:
        trace = row["episodes"][regime]["continuations"][action]["trace"]
        recorded = {
            "final_success": trace.get("final_success"),
            "body_zone_completed": trace.get("body_compliant_success_12"),
            "first_success_trial": trace.get("first_success_trial"),
            "n_success_trials": trace.get("n_success_trials"),
            "failed_stages": dict(Counter(
                trial["failed_stage"] for trial in trace["trials"] if trial["failed_stage"]
            )),
            "trial_params_grasp_height": [
                trial["params"]["grasp_height"] for trial in trace["trials"]
            ],
        }

    record = {
        "prototype": True,
        "live_mujoco": True,
        "host": platform.node(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env_seed": seed,
        "stratum": stratum,
        "regime": regime,
        "policy": policy,
        "action": action,
        "action_label": (
            f"{action}_RELAXED_GRASP_WINDOW" if post_window is not None else action
        ),
        "experiment": (
            experiment_label
            or ("relaxed_window" if post_window is not None else "standard_action_window")
        ),
        "relaxed_window_experiment": post_window is not None,
        "standard_action_window": post_window is None,
        "budget": BUDGET,
        "intended_mm": pair["intended_mm"],
        "pointing": {
            "click_mm": pointing.click_mm,
            "mapping_offset_mm": pointing.mapping_offset_mm,
            "mapped_mm": pointing.mapped_mm,
        },
        "action_anchor_mm": action_height,
        "post_recovery_grasp_window_m": (
            list(post_window) if post_window is not None else None
        ),
        "post_recovery_grasp_center_m": (
            (float(post_center_mm) / 1000.0) if post_center_mm is not None
            else (0.5 * (float(post_window[0]) + float(post_window[1]))
                  if post_window is not None else None)
        ),
        "initial_height_mm": pointing.mapped_mm,
        "diagnostic": diagnostic,
        "execution_calibration": calibration,
        "physical_scene": scene.to_dict(),
        "decision_input_sha256": sha256(encode(payload).encode()).hexdigest(),
        "warmup_sampled_trajectory_sha256": frame_hash,
        "repair_log": repair_log,
        "telemetry_log": telemetry_log,
        "wall_sec": round(wall_sec, 2),
        "outcome": outcome,
        "trials_compact": _compact_trials(outcome),
        "recorded_counterfactual": recorded,
        "provenance": {
            "versions": _versions(),
            "config": config,
            "stage_wm_sha256": _sha256_file(config["stage_wm"]),
            "dataset": str(dataset_path),
            "dataset_sha256": _sha256_file(dataset_path),
            "code_sha256": {
                str(REPO_ROOT / rel): _sha256_file(REPO_ROOT / rel) for rel in PROVENANCE_FILES
            },
            "imported_module_sha256": {
                name: _sha256_file(module.__file__)
                for name, module in (
                    ("eval_observation_matched_recovery", sys.modules.get("eval_observation_matched_recovery")),
                    ("eval_recovery_evidence_hybrid", hybrid),
                    ("eval_recovery_prompt_evidence", replay),
                    ("eval_recovery_registration_check", registration),
                    ("benchmark", BENCHMARK),
                )
                if module is not None and getattr(module, "__file__", None)
            },
            "repair_runner_sha256": _sha256_file(__file__),
            "reference_prototype_sha256": _sha256_file("/tmp/webar_repair/repair_action.py"),
            "baseline_action_orig_sha256": _sha256_file("/tmp/webar_repair/baseline_action_orig.py"),
        },
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n")
    if raw_out_path is not None:
        raw_path = Path(raw_out_path)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(json.dumps(outcome, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stratum", default=None)
    parser.add_argument("--regime", choices=("true_drift", "wrong_click"), required=True)
    parser.add_argument("--action", choices=ACTIONS, required=True)
    parser.add_argument("--policy", choices=REPAIR_POLICIES, default="baseline")
    parser.add_argument("--relaxed-low", type=float, default=None,
                        help="Explicit post-recovery grasp window lower bound in metres")
    parser.add_argument("--relaxed-high", type=float, default=None,
                        help="Explicit post-recovery grasp window upper bound in metres")
    parser.add_argument("--relaxed-std", type=float, default=RELAXED_BODY_PRIOR_STD_M)
    parser.add_argument("--experiment-label", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-out", type=Path, default=None)
    args = parser.parse_args()
    if (args.relaxed_low is None) != (args.relaxed_high is None):
        parser.error("--relaxed-low and --relaxed-high must be supplied together")
    post_window = (
        (args.relaxed_low, args.relaxed_high)
        if args.relaxed_low is not None else None
    )
    post_center_mm = (
        500.0 * (args.relaxed_low + args.relaxed_high)
        if post_window is not None else None
    )
    record = run_single_case(
        args.seed, args.stratum, args.regime, args.action, args.policy,
        args.out, raw_out_path=args.raw_out,
        post_window=post_window, post_center_mm=post_center_mm,
        post_std_m=args.relaxed_std, experiment_label=args.experiment_label,
    )
    outcome = record["outcome"]
    print(json.dumps({
        "seed": record["env_seed"],
        "regime": record["regime"],
        "action": record["action"],
        "action_label": record["action_label"],
        "policy": record["policy"],
        "experiment": record["experiment"],
        "post_recovery_grasp_window_m": record["post_recovery_grasp_window_m"],
        "final_success": outcome["final_success"],
        "body_compliant_success_12": outcome["body_compliant_success_12"],
        "first_success_trial": outcome["first_success_trial"],
        "first_body_success_trial": outcome["first_body_success_trial"],
        "n_trials": outcome["n_trials"],
        "n_success_trials": outcome["n_success_trials"],
        "wall_sec": record["wall_sec"],
        "out": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
