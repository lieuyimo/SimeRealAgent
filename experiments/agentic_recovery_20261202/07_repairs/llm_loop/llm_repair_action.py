#!/usr/bin/env python3
"""LLM-in-the-loop repair prototype for matched-observation physical failures.

The deterministic episode and bound-repair mechanics are reused from
/tmp/webar_repair/repair_action.py.  After the REALIGN recovery trial, on every
failed attempt, Qwen3.8-27B (served as ``qwen38``) sees an oracle-free structured
state and chooses one repair tool.  Deterministic code applies the chosen tool.
Invalid/API-failed responses fall back to the deterministic policy A tool for the
observed failure stage.

This is a prototype: one live episode per condition, no statistical claim.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from hashlib import sha256
from pathlib import Path
from typing import Any

# Import the verified deterministic repair module.
sys.path.insert(0, "/tmp/webar_repair")
import repair_action as ra  # noqa: E402

from webar_bbo.stage_iii_agent import _QwenJsonClient  # noqa: E402


BUDGET = ra.BUDGET
TOOLS = (
    "repair_insert",
    "repair_transport",
    "repair_lift",
    "repair_grasp",
    "restore_best",
    "stop",
)
DIAGNOSES = (
    "INSERT_RELEASE_OR_SPEED",
    "TRANSPORT_CLEARANCE_OR_SLIP",
    "LIFT_GRIP_OR_SPEED",
    "GRASP_MISALIGN",
    "RESTORE_BEST",
    "STOP_NO_REPAIR",
)
TOOL_MENU = {
    "repair_insert": (
        "set insert_speed [0.02, 0.12] and release_height [0.002, 0.010]; "
        "also raise pre_place_height lower bound to >= 0.185 only if barrier contact was measured"
    ),
    "repair_transport": (
        "raise pre_place_height lower bound to at least 0.185 "
        "(>= 0.185 is the barrier-clearance repair)"
    ),
    "repair_lift": "set grip_width [0.012, 0.016] and lift_speed [0.05, 0.12]",
    "repair_grasp": (
        "narrow grasp_height to +/-1.5 mm around the REALIGN anchor and "
        "set approach_offset [0.040, 0.090]"
    ),
    "restore_best": "revert to a bounded box around the best-known successful parameters",
    "stop": "terminate the episode early; choose only if no repair can plausibly help",
}
SYSTEM_PROMPT = """You are the execution-repair diagnostician for a robot tube-transfer task.
A REALIGN recovery has already been applied to the grasp frame. You receive only the
last failed attempt, selected physical telemetry, the failed parameters, the realign
anchor, the remaining attempts, the active search bounds, and the best-known successful
parameters if one exists. You do not receive hidden fault labels or oracle outcomes.

Choose exactly one deterministic repair tool from the menu:
- repair_insert: slower axial insertion and a lower release point. Use for insert-stage
  failures with drop/bounce, high insertion speed, or release/seating problems.
- repair_transport: raise the pre-place clearance lower bound. Use for transport-stage
  barrier or clearance failures.
- repair_lift: tighter grip and slower lift. Use for lift slip, shear, or excessive lift speed.
- repair_grasp: narrower grasp window around the REALIGN anchor. Use for post-recovery
  grasp or approach failures.
- restore_best: revert to the best-known successful parameter set.
- stop: terminate early only if no listed repair can plausibly help.

Prefer the tool that matches the observed stage and physical cues. Do not invent
measurements. Return strict JSON only with keys diagnosis, tool, rationale."""
REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["diagnosis", "tool", "rationale"],
    "properties": {
        "diagnosis": {"type": "string", "enum": list(DIAGNOSES)},
        "tool": {"type": "string", "enum": list(TOOLS)},
        "rationale": {"type": "string"},
    },
}

SENSOR_KEYS = (
    "grasp_height_zone", "app_z_err_mm", "app_disp_mm", "app_tilt_deg",
    "lift_rise_mm", "lift_tilt_deg", "max_lift_vz", "lift_in_hand_slip_mm",
    "trans_horiz_err_mm", "trans_z_drop_mm", "trans_tilt_deg",
    "trans_end_slip_mm", "trans_end_z_sag_mm", "final_horiz_err_mm",
    "final_z_dev_mm", "final_tilt_deg", "max_ins_vz", "max_drop_vz",
    "realized_contact_mode",
)
PEAK_KEYS = (
    "samples", "peak_gripper_normal_N", "peak_gripper_tangent_N",
    "peak_barrier_contact_N", "peak_rack_contact_N", "peak_tilt_deg",
    "max_slip_mm", "max_z_sag_mm",
)
CONTACT_KEYS = (
    "realized_contact_mode", "pad_body_hits", "pad_cap_hits",
    "pad_body_peak_N", "pad_cap_peak_N", "nonpad_cap_hits",
)


class StopEpisode(Exception):
    """Raised inside the evaluator when the LLM requests early termination."""


def _sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _deterministic_tool(stage: str | None) -> str:
    """Policy A stage mapping used as the invalid-response fallback."""
    return {
        "insert": "repair_insert",
        "transport": "repair_transport",
        "lift": "repair_lift",
        "grasp": "repair_grasp",
    }.get(str(stage), "repair_insert")


def _selected_telemetry(telemetry: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(telemetry, dict):
        return {}
    scalars = telemetry.get("scalars") or {}
    peaks = telemetry.get("stage_peaks") or {}
    contact = telemetry.get("contact_summary") or {}
    return {
        "scalars": {k: scalars.get(k) for k in SENSOR_KEYS if k in scalars},
        "stage_peaks": {
            st: {k: vals.get(k) for k in PEAK_KEYS if k in vals}
            for st, vals in peaks.items()
        },
        "contact_summary": {k: contact.get(k) for k in CONTACT_KEYS if k in contact},
    }


def _build_llm_state(
    *,
    trial_index: int,
    failed_stage: str,
    physical_cues: list[str],
    telemetry: dict[str, Any] | None,
    failed_params: dict[str, float],
    best_known: dict[str, Any] | None,
    anchor_mm: float,
    active_bounds: dict[str, tuple[float, float]],
    previous_tools: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build an oracle-free state for the LLM (no regime/fault/oracle keys)."""
    return {
        "trial_index": trial_index,
        "attempts_remaining": BUDGET - trial_index,
        "failed_stage": failed_stage,
        "physical_cues": list(physical_cues),
        "telemetry": _selected_telemetry(telemetry),
        "failed_params": {k: round(float(v), 6) for k, v in failed_params.items()},
        "best_known_success_params": (
            None if best_known is None else {
                "trial": best_known["trial"],
                "params": {k: round(float(v), 6) for k, v in best_known["params"].items()},
                "objective_score": round(float(best_known["score"]), 6),
            }
        ),
        "realign_anchor_mm": round(float(anchor_mm), 6),
        "active_bounds": {
            k: [round(float(lo), 6), round(float(hi), 6)]
            for k, (lo, hi) in active_bounds.items()
        },
        "available_tools": TOOL_MENU,
        "previous_tools": previous_tools[-6:],
    }


def _normalize_llm(raw: dict[str, Any], expected_tool: str) -> dict[str, Any]:
    del expected_tool  # validation happens in the caller
    diagnosis = str(raw.get("diagnosis", ""))
    tool = str(raw.get("tool", ""))
    if diagnosis not in DIAGNOSES:
        diagnosis = "UNRECOGNIZED"
    return {
        "diagnosis": diagnosis,
        "tool": tool,
        "rationale": str(raw.get("rationale", ""))[:240],
        "_used_fallback": False,
        "_downgraded": False,
    }


def _fallback_llm(reason: str, expected_tool: str) -> dict[str, Any]:
    return {
        "diagnosis": "DETERMINISTIC_FALLBACK",
        "tool": expected_tool,
        "rationale": f"deterministic policy A fallback: {str(reason)[:160]}",
        "_used_fallback": True,
        "_fallback_reason": str(reason)[:200],
        "_downgraded": False,
    }


def _call_llm(
    client: _QwenJsonClient,
    state: dict[str, Any],
    expected_tool: str,
) -> tuple[str, dict[str, Any], float, dict[str, Any] | None]:
    started = time.perf_counter()
    trace_before = len(client.trace)
    norm = client.call_schema(
        schema_name="tube_repair_tool",
        schema=REPAIR_SCHEMA,
        system_prompt=SYSTEM_PROMPT,
        user_payload=state,
        normalize_fn=lambda raw: _normalize_llm(raw, expected_tool),
        fallback_fn=lambda reason: _fallback_llm(reason, expected_tool),
    )
    wall_ms = round(1000.0 * (time.perf_counter() - started), 2)
    trace_entry = dict(client.trace[-1]) if len(client.trace) > trace_before else None
    return str(norm.get("tool", "")), norm, wall_ms, trace_entry


def _persist_tighten(
    bounds: dict[str, tuple[float, float]],
    persistent: dict[str, tuple[float, float]],
    name: str,
    low: float,
    high: float,
) -> tuple[float, float]:
    interval = ra._tighten(bounds, name, low, high)
    persistent[name] = interval
    return interval


def _apply_tool(
    tool: str,
    bounds: dict[str, tuple[float, float]],
    persistent: dict[str, tuple[float, float]],
    *,
    anchor_mm: float,
    flags: dict[str, Any],
) -> tuple[dict[str, tuple[float, float]], dict[str, list[float]]]:
    """Apply one deterministic repair tool; returns bounds and applied intervals."""
    applied: dict[str, list[float]] = {}
    if tool == "repair_insert":
        lo, hi = _persist_tighten(bounds, persistent, "insert_speed", 0.02, 0.12)
        applied["insert_speed"] = [lo, hi]
        lo, hi = _persist_tighten(bounds, persistent, "release_height", 0.002, 0.010)
        applied["release_height"] = [lo, hi]
        if flags.get("barrier_contact"):
            current = bounds.get("pre_place_height", ra.PARAM_BOUNDS["pre_place_height"])
            if current[1] > max(current[0], 0.185):
                lo, hi = _persist_tighten(
                    bounds, persistent, "pre_place_height", max(current[0], 0.185), current[1],
                )
                applied["pre_place_height"] = [lo, hi]
    elif tool == "repair_transport":
        current = bounds.get("pre_place_height", ra.PARAM_BOUNDS["pre_place_height"])
        if current[1] > max(current[0], 0.185):
            lo, hi = _persist_tighten(
                bounds, persistent, "pre_place_height", max(current[0], 0.185), current[1],
            )
            applied["pre_place_height"] = [lo, hi]
    elif tool == "repair_lift":
        lo, hi = _persist_tighten(bounds, persistent, "grip_width", 0.012, 0.016)
        applied["grip_width"] = [lo, hi]
        lo, hi = _persist_tighten(bounds, persistent, "lift_speed", 0.05, 0.12)
        applied["lift_speed"] = [lo, hi]
    elif tool == "repair_grasp":
        center = float(anchor_mm) / 1000.0
        window_lo, window_hi = ra.grasp_window(float(anchor_mm))
        lo, hi = _persist_tighten(
            bounds, persistent, "grasp_height",
            max(window_lo, center - 0.0015), min(window_hi, center + 0.0015),
        )
        applied["grasp_height"] = [lo, hi]
        lo, hi = _persist_tighten(bounds, persistent, "approach_offset", 0.040, 0.090)
        applied["approach_offset"] = [lo, hi]
    else:
        raise ValueError(f"Unsupported deterministic tool: {tool}")
    return bounds, applied


def _apply_restore_best(
    fresh: dict[str, tuple[float, float]],
    persistent: dict[str, tuple[float, float]],
    best: dict[str, Any],
    anchor_mm: float,
) -> tuple[dict[str, tuple[float, float]], dict[str, list[float]]]:
    """Clear prior repairs and build a bounded box around the best successful params."""
    persistent.clear()
    params = best["params"]
    window_lo, window_hi = ra.grasp_window(float(anchor_mm))
    specs = {
        "grasp_height": (max(window_lo, params["grasp_height"] - 0.002),
                         min(window_hi, params["grasp_height"] + 0.002)),
        "grip_width": (params["grip_width"] - 0.003, params["grip_width"] + 0.003),
        "approach_offset": (params["approach_offset"] - 0.005, params["approach_offset"] + 0.005),
        "lift_speed": (params["lift_speed"] - 0.02, params["lift_speed"] + 0.02),
        "pre_place_height": (params["pre_place_height"] - 0.01, params["pre_place_height"] + 0.01),
        "insert_speed": (params["insert_speed"] - 0.03, params["insert_speed"] + 0.03),
        "release_height": (params["release_height"] - 0.003, params["release_height"] + 0.003),
    }
    applied: dict[str, list[float]] = {}
    for name, (low, high) in specs.items():
        glo, ghi = ra.PARAM_BOUNDS[name]
        low, high = max(glo, float(low)), min(ghi, float(high))
        if high <= low:
            continue
        try:
            lo, hi = ra._tighten(fresh, name, low, high)
        except ValueError:
            continue
        persistent[name] = (lo, hi)
        applied[name] = [lo, hi]
    return fresh, applied


def run_action_llm_repair(
    evaluator,
    wm_spec,
    wm,
    seed,
    regime,
    action,
    initial_height,
    action_height,
    *,
    client: _QwenJsonClient,
    artifact: dict[str, Any],
):
    """REALIGN episode with one Qwen repair-tool decision per post-recovery failure."""
    if action != "REALIGN":
        raise ValueError("The LLM repair prototype is defined for REALIGN only")
    captured = None
    warmup_frames = sha256()
    decisions_compiled = False
    base_bounds = ra.BENCHMARK._compose_effective_bounds
    decision = ra.REALIGN_COMMAND
    original_evaluate = evaluator.evaluate

    eval_state: dict[str, Any] = {
        "count": 0, "last_result": None, "last_params": None,
        "last_telemetry": None, "last_cues": [],
    }
    trial_records: list[dict[str, Any]] = []
    best_success: dict[str, Any] | None = None
    persistent: dict[str, tuple[float, float]] = {}
    llm_decisions: list[dict[str, Any]] = []
    previous_tools: list[dict[str, Any]] = []
    last_llm_trial: int | None = None
    stop_requested = {"flag": False, "trial": None, "tool": None}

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
        captured = ra.hybrid.observable_input(state)
        captured["allowed_actions"] = list(ra.VISIBLE_ACTIONS)
        captured["decision_evidence"] = {
            "world_model_drift_in_last_two": kwargs["wm_drift"],
            "latest_world_model_bad_suggestion": kwargs["wm_bad"],
        }
        ra.BENCHMARK.assert_no_oracle_leak(captured)
        return dict(decision)

    def update_prior(**kwargs):
        nonlocal decisions_compiled
        if kwargs["canonical_op"] != action:
            raise ValueError("Executor did not receive the selected action")
        decisions_compiled = True
        return (
            ra.move_grasp_prior(kwargs["active_hints"], action_height),
            kwargs["agent_bound_overrides"],
            kwargs["cur_residual_mm"],
            "realign",
            {},
            {},
        )

    def tracked_evaluate(ctx, params, is_verification=False):
        nonlocal best_success
        if stop_requested["flag"]:
            raise StopEpisode()
        result = original_evaluate(ctx, params, is_verification=is_verification)
        eval_state["count"] += 1
        trial_index = eval_state["count"]
        telemetry = getattr(evaluator, "last_telemetry", None)
        eval_state["last_result"] = result
        eval_state["last_params"] = params
        eval_state["last_telemetry"] = telemetry
        agent_rec = ra.BENCHMARK.summarize_trial_for_agent(
            trial_index=trial_index,
            action_taken="EXPLORE",
            recovery_op="none",
            params=params,
            res=result,
            telemetry=telemetry,
        )
        cues = list(agent_rec.get("physical_cues") or [])
        eval_state["last_cues"] = cues
        scalars = (telemetry or {}).get("scalars") or {}
        contact = (telemetry or {}).get("contact_summary") or {}
        cmd_zone = ra.BENCHMARK.classify_grasp_height_zone(float(params.grasp_height))
        realized_zone = str(scalars.get("grasp_height_zone") or cmd_zone)
        body_ok = bool(result.success and realized_zone == "body_zone" and cmd_zone == "body_zone")
        trial_records.append({
            "trial_index": trial_index,
            "action_taken": "EXPLORE",
            "recovery_op": "none",
            "recovery_action_canonical": "NONE",
            "success": bool(result.success),
            "body_compliant_success": body_ok,
            "failed_stage": result.failed_stage.value if result.failed_stage else None,
            "executed_stages": [st.value for st in result.executed_stages],
            "runtime_error": result.runtime_error,
            "objective_score": round(float(result.objective_score), 4),
            "params": {k: round(float(v), 5) for k, v in params.to_dict().items()},
            "grasp_height_zone": realized_zone,
            "commanded_grasp_height_zone": cmd_zone,
            "realized_contact_mode": str(contact.get("realized_contact_mode", "none")),
            "pad_body_hits": int(contact.get("pad_body_hits", 0)),
            "pad_cap_hits": int(contact.get("pad_cap_hits", 0)),
            "physical_cues": cues,
            "telemetry": _selected_telemetry(telemetry),
        })
        if result.runtime_error is None and result.success:
            score = float(result.objective_score)
            if best_success is None or score > best_success["score"]:
                best_success = {
                    "score": score,
                    "params": params.to_dict(),
                    "trial": trial_index,
                    "success": True,
                }
        return result

    def action_bounds(compiled, overrides):
        nonlocal last_llm_trial
        bounds = dict(base_bounds(compiled, overrides))
        bounds["grasp_height"] = ra.grasp_window(
            action_height if decisions_compiled else initial_height
        )
        for name, (low, high) in persistent.items():
            ra._tighten(bounds, name, low, high)

        trial_index = eval_state["count"]
        result = eval_state["last_result"]
        if (
            trial_index >= 3
            and result is not None
            and not result.success
            and result.failed_stage is not None
            and last_llm_trial != trial_index
        ):
            last_llm_trial = trial_index
            stage = result.failed_stage.value
            flags = ra._telemetry_flags(eval_state["last_telemetry"])
            expected_tool = _deterministic_tool(stage)
            state = _build_llm_state(
                trial_index=trial_index,
                failed_stage=stage,
                physical_cues=eval_state["last_cues"],
                telemetry=eval_state["last_telemetry"],
                failed_params=eval_state["last_params"].to_dict(),
                best_known=best_success,
                anchor_mm=action_height,
                active_bounds=bounds,
                previous_tools=previous_tools,
            )
            fallback_kind: str | None = None
            fallback_reason: str | None = None
            try:
                tool, norm, wall_ms, trace_entry = _call_llm(client, state, expected_tool)
            except Exception as exc:  # defensive: never lose the live episode
                tool = expected_tool
                norm = _fallback_llm(f"{type(exc).__name__}: {exc}", expected_tool)
                wall_ms = 0.0
                trace_entry = None
                fallback_kind = "exception"
                fallback_reason = f"{type(exc).__name__}: {exc}"

            if norm.get("_used_fallback"):
                fallback_kind = "api_or_json_error"
                fallback_reason = str(norm.get("_fallback_reason", "client_fallback"))
            if tool not in TOOLS:
                fallback_kind = "invalid_tool"
                fallback_reason = f"invalid tool {tool!r}"
                tool = expected_tool
                norm = {**norm, "tool": tool}
            if tool == "restore_best" and best_success is None:
                fallback_kind = "restore_best_without_success"
                fallback_reason = "no successful parameter set observed yet"
                tool = expected_tool
                norm = {**norm, "tool": tool}

            applied: dict[str, list[float]] = {}
            bounds_used = bounds
            if tool == "stop":
                stop_requested.update(flag=True, trial=trial_index, tool=tool)
            elif tool == "restore_best":
                fresh = dict(base_bounds(compiled, overrides))
                fresh["grasp_height"] = ra.grasp_window(
                    action_height if decisions_compiled else initial_height
                )
                bounds_used, applied = _apply_restore_best(
                    fresh, persistent, best_success, action_height
                )
                if not applied:
                    fallback_kind = "restore_best_empty_box"
                    fallback_reason = "best-success box was empty"
                    tool = expected_tool
                    norm = {**norm, "tool": tool}
                    bounds_used = dict(bounds)
                    bounds_used, applied = _apply_tool(
                        tool, bounds_used, persistent,
                        anchor_mm=action_height, flags=flags,
                    )
            else:
                bounds_used, applied = _apply_tool(
                    tool, bounds, persistent,
                    anchor_mm=action_height, flags=flags,
                )

            try:
                state_sha256 = _sha256_text(ra.encode(state))
                state_hash_error = None
            except Exception as exc:
                state_sha256 = None
                state_hash_error = f"{type(exc).__name__}: {exc}"
            decision_record = {
                "trial_index": trial_index,
                "attempts_remaining": BUDGET - trial_index,
                "failed_stage": stage,
                "physical_cues": list(eval_state["last_cues"]),
                "telemetry_flags": flags,
                "expected_deterministic_tool": expected_tool,
                "tool": tool,
                "matches_deterministic_A": tool == expected_tool,
                "same_insert_repair_as_deterministic_A": (
                    tool == "repair_insert"
                    and applied.get("insert_speed") == [0.02, 0.12]
                    and applied.get("release_height") == [0.002, 0.010]
                ),
                "diagnosis": norm.get("diagnosis"),
                "rationale": norm.get("rationale"),
                "fallback": fallback_kind is not None,
                "fallback_kind": fallback_kind,
                "fallback_reason": fallback_reason,
                "state_sha256": state_sha256,
                "state_hash_error": state_hash_error,
                "state": state,
                "response": norm,
                "applied_bounds": applied,
                "persistent_bounds": {
                    k: [round(float(lo), 6), round(float(hi), 6)]
                    for k, (lo, hi) in persistent.items()
                },
                "wall_ms": wall_ms,
                "llm_trace": trace_entry,
            }
            llm_decisions.append(decision_record)
            previous_tools.append({
                "trial_index": trial_index,
                "tool": tool,
                "failed_stage": stage,
            })
            return bounds_used
        return bounds

    condition = ra.BENCHMARK.shared_condition_for_seed(seed)
    initial_hints = ra.move_grasp_prior(
        ra.BENCHMARK._make_initial_hints("wrong_click"), initial_height
    )
    evaluator.replay_frame_callback = sample_frame
    evaluator.evaluate = tracked_evaluate
    stopped = False
    try:
        with (
            ra.patch.object(ra.BENCHMARK, "_decide_recovery_for_arm", capture),
            ra.patch.object(ra.BENCHMARK, "_apply_equalized_post_recovery", update_prior),
            ra.patch.object(ra.BENCHMARK, "_compose_effective_bounds", action_bounds),
        ):
            outcome = ra.BENCHMARK.run_recovery_episode(
                arm="realign", regime=regime, evaluator=evaluator,
                ctx=ra.BENCHMARK.AUTOBIO_HARD_7D_TASK_CONTEXT,
                wm_spec=wm_spec, wm=wm,
                initial_hints=initial_hints,
                initial_residual_mm=condition["initial_residual_mm"],
                spoken_text=condition["spoken_feedback"],
                realign_fn=None, budget=BUDGET, seed=81000 + seed,
            )
    except StopEpisode:
        stopped = True
        outcome = {
            "benchmark_version": "v2_overlapping_shared_utterance+llm_repair_prototype",
            "env_seed": seed,
            "regime": regime,
            "arm": "llm_repair",
            "oracle_action": "REALIGN",
            "budget": BUDGET,
            "n_trials": len(trial_records),
            "final_success": any(t["success"] for t in trial_records),
            "body_compliant_success_12": any(t["body_compliant_success"] for t in trial_records),
            "first_success_trial": next(
                (t["trial_index"] for t in trial_records if t["success"]), None
            ),
            "first_body_success_trial": next(
                (t["trial_index"] for t in trial_records if t["body_compliant_success"]), None
            ),
            "n_success_trials": sum(1 for t in trial_records if t["success"]),
            "n_body_success_trials": sum(1 for t in trial_records if t["body_compliant_success"]),
            "runtime_error_count": sum(1 for t in trial_records if t["runtime_error"] is not None),
            "first_recovery_action": "REALIGN",
            "first_recovery_trial": 3,
            "recovery_events": [{
                "trial_index": 3,
                "canonical_action": "REALIGN",
                "oracle_action": "REALIGN",
                "correct": True,
                "raw_action": "REALIGN",
                "target_stage": "none",
                "post_recovery_mechanics": "equalized_canonical",
            }],
            "trials": trial_records,
            "terminated_early": True,
            "termination_reason": "llm_stop",
        }
    finally:
        evaluator.evaluate = original_evaluate
        evaluator.replay_frame_callback = None

    if captured is None:
        raise ValueError(f"No REALIGN decision captured at seed {seed}")
    if stopped:
        if outcome["n_trials"] < 3:
            raise ValueError(f"Stopped before the recovery trial at seed {seed}")
    else:
        if outcome.get("runtime_error_count") or outcome.get("n_trials") != BUDGET:
            raise ValueError(f"Invalid physical continuation at seed {seed}")
        if outcome.get("first_recovery_action") != "REALIGN":
            raise ValueError(f"Wrong physical action at seed {seed}")
        for trial in outcome["trials"]:
            lo, hi = ra.grasp_window(
                initial_height if trial["trial_index"] <= 2 else action_height
            )
            if not lo - 0.0000051 <= trial["params"]["grasp_height"] <= hi + 0.0000051:
                raise ValueError(f"Grasp candidate escaped the intervention window at seed {seed}")

    artifact["llm_decisions"] = llm_decisions
    artifact["llm_stats"] = client.stats()
    artifact["terminated_early"] = bool(outcome.get("terminated_early", False))
    artifact["termination_reason"] = outcome.get("termination_reason")
    artifact["tool_sequence"] = [d["tool"] for d in llm_decisions]
    artifact["fallback_count_invalid_or_api"] = sum(1 for d in llm_decisions if d["fallback"])
    artifact["fallback_breakdown"] = {
        kind: sum(1 for d in llm_decisions if d["fallback_kind"] == kind)
        for kind in sorted({d["fallback_kind"] for d in llm_decisions if d["fallback_kind"]})
    }
    artifact["decisions_matching_deterministic_A"] = sum(
        1 for d in llm_decisions if d["matches_deterministic_A"]
    )
    artifact["insert_failures"] = sum(1 for d in llm_decisions if d["failed_stage"] == "insert")
    artifact["insert_decisions_using_repair_insert"] = sum(
        1 for d in llm_decisions if d["failed_stage"] == "insert" and d["tool"] == "repair_insert"
    )
    artifact["decision_input_sha256"] = _sha256_text(ra.encode(captured))
    artifact["warmup_sampled_trajectory_sha256"] = warmup_frames.hexdigest()
    return captured, outcome


def _load_api_key() -> tuple[str, Path]:
    key_path = Path(
        os.environ.get(
            "WEBAR_LLM_KEY_FILE",
            str(Path.home() / ".config" / "webar-bbo" / "qwen38.key"),
        )
    )
    key = ra.BENCHMARK._load_api_key(str(key_path))
    if not key:
        raise RuntimeError(f"Qwen API key is missing at {key_path}")
    return key, key_path


def _versions() -> dict[str, Any]:
    import importlib.metadata

    def _pkg(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "mujoco": _pkg("mujoco"),
        "numpy": _pkg("numpy"),
        "scipy": _pkg("scipy"),
    }


def run_single_case(seed: int, stratum: str | None, out_path: Path, raw_out_path: Path | None):
    if stratum is None:
        stratum = ra.STRATUM_BY_SEED[int(seed)]
    pair = ra.reason_pairs(seed, stratum)
    pointing = pair["cases"]["true_drift"]
    config = {
        "autobio_dir": str(ra.BENCHMARK.DEFAULT_AUTOBIO_DIR),
        "stage_wm": str(ra.BENCHMARK.DEFAULT_STAGE_WM),
    }
    scene, wm_scene = ra.BENCHMARK._make_scene_pair(
        seed, barrier_h=0.164, mass_scale=6.0, friction=0.14
    )
    wm = ra.BENCHMARK.PortableStageWorldModel.from_json_file(config["stage_wm"])
    evaluator = ra.BENCHMARK.AutoBioMuJoCoEvaluator(
        autobio_dir=config["autobio_dir"], env_seed=seed, variant="cluttered_wet",
        collect_telemetry=True, scene_spec=scene.to_dict(),
    )
    api_key, key_path = _load_api_key()
    client = _QwenJsonClient(
        base_urls=(ra.BENCHMARK.DEFAULT_LLM_BASE_URL,),
        model=ra.BENCHMARK.DEFAULT_LLM_MODEL,
        api_key=api_key,
        seed=81000 + seed,
        temperature=0.0,
        max_tokens=512,
        timeout_sec=120.0,
        disable_thinking=True,
    )
    artifact: dict[str, Any] = {}
    started = time.perf_counter()
    try:
        ra.BENCHMARK._sync_slot_coords(evaluator, [scene, wm_scene])
        ra.BENCHMARK._aim_oblique_camera(scene, seed)
        diagnostic = ra.measure_registration(scene, pointing, stratum)
        calibration = ra.measure_registration(scene, pointing, stratum, actuation=True)
        if not calibration["evidence"]["available"]:
            raise ValueError(f"Execution calibration could not observe the fixture at seed {seed}")
        action_height = ra.corrected_height(
            "REALIGN", pointing, pair["intended_mm"], calibration["evidence"]
        )
        captured, outcome = run_action_llm_repair(
            evaluator, wm_scene, wm, seed, "true_drift", "REALIGN",
            pointing.mapped_mm, action_height,
            client=client, artifact=artifact,
        )
    finally:
        evaluator.close()
    wall_sec = time.perf_counter() - started

    record = {
        "prototype": True,
        "live_mujoco": True,
        "llm_in_the_loop": True,
        "host": platform.node(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env_seed": seed,
        "stratum": stratum,
        "regime": "true_drift",
        "action": "REALIGN",
        "budget": BUDGET,
        "intended_mm": pair["intended_mm"],
        "pointing": {
            "click_mm": pointing.click_mm,
            "mapping_offset_mm": pointing.mapping_offset_mm,
            "mapped_mm": pointing.mapped_mm,
        },
        "action_anchor_mm": action_height,
        "initial_height_mm": pointing.mapped_mm,
        "diagnostic": diagnostic,
        "execution_calibration": calibration,
        "physical_scene": scene.to_dict(),
        "llm": {
            "model": ra.BENCHMARK.DEFAULT_LLM_MODEL,
            "base_url": ra.BENCHMARK.DEFAULT_LLM_BASE_URL,
            "key_path": str(key_path),
            "system_prompt": SYSTEM_PROMPT,
            "system_prompt_sha256": _sha256_text(SYSTEM_PROMPT),
            "schema": REPAIR_SCHEMA,
            "schema_sha256": _sha256_text(json.dumps(REPAIR_SCHEMA, sort_keys=True)),
            "tools": TOOL_MENU,
            "decisions": artifact.get("llm_decisions", []),
            "stats": artifact.get("llm_stats", {}),
            "tool_sequence": artifact.get("tool_sequence", []),
            "fallback_count_invalid_or_api": artifact.get("fallback_count_invalid_or_api", 0),
            "fallback_breakdown": artifact.get("fallback_breakdown", {}),
            "decisions_matching_deterministic_A": artifact.get("decisions_matching_deterministic_A", 0),
            "insert_failures": artifact.get("insert_failures", 0),
            "insert_decisions_using_repair_insert": artifact.get("insert_decisions_using_repair_insert", 0),
        },
        "outcome": outcome,
        "trials_compact": outcome["trials"],
        "terminated_early": artifact.get("terminated_early", False),
        "termination_reason": artifact.get("termination_reason"),
        "decision_input_sha256": artifact.get("decision_input_sha256"),
        "warmup_sampled_trajectory_sha256": artifact.get("warmup_sampled_trajectory_sha256"),
        "wall_sec": round(wall_sec, 2),
        "provenance": {
            "versions": _versions(),
            "config": config,
            "stage_wm_sha256": ra._sha256_file(config["stage_wm"]),
            "dataset": str(ra.HELDOUT_DIR / "physical_pairs.jsonl"),
            "dataset_sha256": ra._sha256_file(ra.HELDOUT_DIR / "physical_pairs.jsonl"),
            "code_sha256": {
                str(ra.REPO_ROOT / rel): ra._sha256_file(ra.REPO_ROOT / rel)
                for rel in ra.PROVENANCE_FILES
            },
            "llm_loop_script_sha256": ra._sha256_file(Path(__file__)),
            "repair_action_sha256": ra._sha256_file("/tmp/webar_repair/repair_action.py"),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n")
    if raw_out_path is not None:
        raw_out_path.parent.mkdir(parents=True, exist_ok=True)
        raw_out_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stratum", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-out", type=Path, default=None)
    args = parser.parse_args()
    # Resolve before the evaluator can change the process working directory.
    out_path = args.out.resolve()
    raw_out_path = args.raw_out.resolve() if args.raw_out is not None else None
    record = run_single_case(args.seed, args.stratum, out_path, raw_out_path)
    outcome = record["outcome"]
    print(json.dumps({
        "seed": record["env_seed"],
        "completed": outcome["final_success"],
        "body": outcome["body_compliant_success_12"],
        "first_success": outcome["first_success_trial"],
        "n_trials": outcome["n_trials"],
        "tools": record["llm"]["tool_sequence"],
        "llm_calls": record["llm"]["stats"].get("calls"),
        "prompt_tokens": record["llm"]["stats"].get("prompt_tokens"),
        "completion_tokens": record["llm"]["stats"].get("completion_tokens"),
        "fallbacks": record["llm"]["fallback_count_invalid_or_api"],
        "wall_sec": record["wall_sec"],
        "out": str(out_path),
    }, indent=2))


if __name__ == "__main__":
    main()
