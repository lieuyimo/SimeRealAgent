#!/usr/bin/env python3
"""Stepwise live REALIGN episode server for the PydanticAI tool agent.

The unchanged benchmark ``run_recovery_episode`` loop runs in a worker thread.
Trial 1, trial 2, and the REALIGN recovery trial 3 run automatically.  Before
each later trial the worker pauses inside ``sample_candidates``; a JSON command
over 127.0.0.1:PORT lets the agent inspect state, set deterministic repair
bounds, and run exactly one trial.  The episode is never reset and the
benchmark RNG/optimizer state is preserved across calls.

Commands (one JSON line in, one JSON line out):
  state, trace, diagnose, impact_refine, set_bounds, run_trial,
  restore_best, stop, dump, shutdown, ping

The state/trace/diagnose responses contain observed telemetry only: no regime,
cause, oracle, world-model decision flags, or hidden recovery decisions.  The
``dump`` response is for the local artifact only and is never exposed as an
agent tool.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import socket
import sys
import threading
import time
import traceback
from hashlib import sha256
from pathlib import Path
from typing import Any

sys.path.insert(0, "/tmp/webar_repair")
import repair_action as ra  # noqa: E402

BENCHMARK = ra.BENCHMARK
BUDGET = ra.BUDGET
PARAM_BOUNDS = ra.PARAM_BOUNDS
TOOLS = (
    "get_episode_state",
    "get_objective_state",
    "get_execution_trace",
    "diagnose_failure",
    "impact_refine",
    "set_stage_bounds",
    "run_trial",
    "restore_best",
    "stop",
)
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
    """Raised in the worker when the agent requests early termination."""


def _sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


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


def _safe_float(value: Any) -> float | None:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


class EpisodeState:
    def __init__(self, seed: int, stratum: str) -> None:
        self.seed = seed
        self.stratum = stratum
        self.cond = threading.Condition()
        self.eval_count = 0
        self.last_result = None
        self.last_params = None
        self.last_telemetry = None
        self.last_cues: list[str] = []
        self.last_trial: dict[str, Any] | None = None
        self.trial_records: list[dict[str, Any]] = []
        self.best_success: dict[str, Any] | None = None
        self.best_body_success: dict[str, Any] | None = None
        self.persistent: dict[str, tuple[float, float]] = {}
        self.current_bounds: dict[str, tuple[float, float]] = {}
        self.paused = False
        self.pause_trial_index: int | None = None
        self.pause_generation = 0
        self.resume = False
        self.abort = False
        self.finished = False
        self.stopped = False
        self.thread_error: str | None = None
        self.final_outcome: dict[str, Any] | None = None
        self.decision_input: dict[str, Any] | None = None
        self.decision_input_sha256: str | None = None
        self.warmup_hash: str | None = None
        self.recovery_action: str | None = None
        self.recovery_trial: int | None = None
        self.command_log: list[dict[str, Any]] = []
        self.shutdown_requested = False
        self.ready = threading.Event()
        self.worker_started = False
        self.worker_finished = False

    def snapshot(self) -> dict[str, Any]:
        first_success = next(
            (t["trial_index"] for t in self.trial_records if t["success"]), None
        )
        first_body = next(
            (t["trial_index"] for t in self.trial_records
             if t["body_compliant_success"]), None
        )
        body_compliant = any(
            t["body_compliant_success"] for t in self.trial_records
        )
        placement_completed = any(t["success"] for t in self.trial_records)
        budget_exhausted = self.eval_count >= BUDGET
        unrecoverable = self.thread_error is not None
        return {
            "trial_index": self.eval_count,
            "attempts_remaining": max(0, BUDGET - self.eval_count),
            "last_trial": self.last_trial,
            "current_bounds": {
                k: [round(float(lo), 6), round(float(hi), 6)]
                for k, (lo, hi) in self.current_bounds.items()
            },
            "persistent_bounds": {
                k: [round(float(lo), 6), round(float(hi), 6)]
                for k, (lo, hi) in self.persistent.items()
            },
            "best_known_success_params": (
                None if self.best_success is None else {
                    "trial": self.best_success["trial"],
                    "params": {k: round(float(v), 6)
                               for k, v in self.best_success["params"].items()},
                    "objective_score": round(float(self.best_success["score"]), 6),
                }
            ),
            "best_body_success_params": (
                None if self.best_body_success is None else {
                    "trial": self.best_body_success["trial"],
                    "params": {k: round(float(v), 6)
                               for k, v in self.best_body_success["params"].items()},
                    "objective_score": round(float(self.best_body_success["score"]), 6),
                }
            ),
            "finished": self.finished,
            "stopped": self.stopped,
            "n_trials": self.eval_count,
            "completed": placement_completed,
            "placement_completed": placement_completed,
            "body_compliant": body_compliant,
            "body_compliant_completed": body_compliant,
            "current_trial_body_compliant": bool(
                self.last_trial and self.last_trial.get("body_compliant_success")
            ),
            "first_success_trial": first_success,
            "first_body_success_trial": first_body,
            "objective": "body_zone_completion",
            "budget": BUDGET,
            "budget_exhausted": budget_exhausted,
            "can_stop": bool(body_compliant or budget_exhausted or unrecoverable),
            "should_continue": bool(
                (not body_compliant) and (not budget_exhausted) and (not unrecoverable)
            ),
            "allowed_tools": list(TOOLS),
        }

    def objective_view(self) -> dict[str, Any]:
        success = [t for t in self.trial_records if t["success"]]
        body = [t for t in self.trial_records if t["body_compliant_success"]]
        body_compliant = bool(body)
        budget_exhausted = self.eval_count >= BUDGET
        unrecoverable = self.thread_error is not None
        return {
            "objective": "body_zone_completion",
            "body_compliant": body_compliant,
            "placement_completed": bool(success),
            "first_placement_success_trial": (
                success[0]["trial_index"] if success else None
            ),
            "first_body_success_trial": body[0]["trial_index"] if body else None,
            "last_trial_body_compliant": bool(
                self.last_trial and self.last_trial.get("body_compliant_success")
            ),
            "best_placement_success": (
                None if self.best_success is None else {
                    "trial": self.best_success["trial"],
                    "params": {k: round(float(v), 6)
                               for k, v in self.best_success["params"].items()},
                }
            ),
            "best_body_success": (
                None if self.best_body_success is None else {
                    "trial": self.best_body_success["trial"],
                    "params": {k: round(float(v), 6)
                               for k, v in self.best_body_success["params"].items()},
                }
            ),
            "attempts_used": self.eval_count,
            "attempts_remaining": max(0, BUDGET - self.eval_count),
            "budget": BUDGET,
            "budget_exhausted": budget_exhausted,
            "can_stop": bool(body_compliant or budget_exhausted or unrecoverable),
            "should_continue": bool(
                (not body_compliant) and (not budget_exhausted) and (not unrecoverable)
            ),
            "guidance": (
                "Continue run_trial until body_compliant is true or the 12-attempt "
                "budget is exhausted. stop is rejected before that; a placement-only "
                "success is not the body-zone objective. restore_best is rejected until "
                "a body-zone success exists; do not lock the search into a cap-zone "
                "placement-only success."
            ),
        }

    def outcome_summary(self) -> dict[str, Any]:
        success = [t for t in self.trial_records if t["success"]]
        body = [t for t in self.trial_records if t["body_compliant_success"]]
        return {
            "n_trials": len(self.trial_records),
            "completed": bool(success),
            "body_compliant_completed": bool(body),
            "first_success_trial": success[0]["trial_index"] if success else None,
            "first_body_success_trial": body[0]["trial_index"] if body else None,
            "n_success_trials": len(success),
            "n_body_success_trials": len(body),
            "stopped": self.stopped,
            "finished": self.finished,
        }


class StepwiseEpisode:
    def __init__(self, seed: int, stratum: str, out_path: Path, ready_path: Path) -> None:
        self.seed = seed
        self.stratum = stratum
        self.out_path = out_path
        self.ready_path = ready_path
        self.state = EpisodeState(seed, stratum)
        self.pair = ra.reason_pairs(seed, stratum)
        self.pointing = self.pair["cases"]["true_drift"]
        self.evaluator = None
        self.scene = None
        self.wm_scene = None
        self.wm = None
        self.action_height = None
        self.diagnostic = None
        self.calibration = None
        self.initial_height = self.pointing.mapped_mm
        self.setup_started = time.time()

    def _setup_evaluator(self) -> None:
        config = {
            "autobio_dir": str(BENCHMARK.DEFAULT_AUTOBIO_DIR),
            "stage_wm": str(BENCHMARK.DEFAULT_STAGE_WM),
        }
        self.scene, self.wm_scene = BENCHMARK._make_scene_pair(
            self.seed, barrier_h=0.164, mass_scale=6.0, friction=0.14
        )
        self.wm = BENCHMARK.PortableStageWorldModel.from_json_file(config["stage_wm"])
        self.evaluator = BENCHMARK.AutoBioMuJoCoEvaluator(
            autobio_dir=config["autobio_dir"], env_seed=self.seed,
            variant="cluttered_wet", collect_telemetry=True,
            scene_spec=self.scene.to_dict(),
        )
        BENCHMARK._sync_slot_coords(self.evaluator, [self.scene, self.wm_scene])
        BENCHMARK._aim_oblique_camera(self.scene, self.seed)
        self.diagnostic = ra.measure_registration(self.scene, self.pointing, self.stratum)
        self.calibration = ra.measure_registration(
            self.scene, self.pointing, self.stratum, actuation=True
        )
        if not self.calibration["evidence"]["available"]:
            raise ValueError(f"Execution calibration unavailable at seed {self.seed}")
        self.action_height = ra.corrected_height(
            "REALIGN", self.pointing, self.pair["intended_mm"],
            self.calibration["evidence"],
        )

    def _apply_persistent(self, bounds: dict[str, tuple[float, float]]) -> None:
        for name, (low, high) in self.state.persistent.items():
            if name in bounds:
                try:
                    ra._tighten(bounds, name, low, high)
                except ValueError:
                    pass

    def _build_trial_record(self, trial_index: int, params, result, telemetry) -> dict[str, Any]:
        agent_rec = BENCHMARK.summarize_trial_for_agent(
            trial_index=trial_index, action_taken="EXPLORE", recovery_op="none",
            params=params, res=result, telemetry=telemetry,
        )
        cues = list(agent_rec.get("physical_cues") or [])
        scalars = (telemetry or {}).get("scalars") or {}
        contact = (telemetry or {}).get("contact_summary") or {}
        cmd_zone = BENCHMARK.classify_grasp_height_zone(float(params.grasp_height))
        realized_zone = str(scalars.get("grasp_height_zone") or cmd_zone)
        body_ok = bool(
            result.success and realized_zone == "body_zone" and cmd_zone == "body_zone"
        )
        return {
            "trial_index": trial_index,
            "action_taken": "EXPLORE",
            "success": bool(result.success),
            "body_compliant_success": body_ok,
            "failed_stage": result.failed_stage.value if result.failed_stage else None,
            "executed_stages": [st.value for st in result.executed_stages],
            "runtime_error": result.runtime_error,
            "objective_score": round(float(result.objective_score), 4),
            "params": {k: round(float(v), 6) for k, v in params.to_dict().items()},
            "grasp_height_zone": realized_zone,
            "commanded_grasp_height_zone": cmd_zone,
            "realized_contact_mode": str(contact.get("realized_contact_mode", "none")),
            "pad_body_hits": int(contact.get("pad_body_hits", 0)),
            "pad_cap_hits": int(contact.get("pad_cap_hits", 0)),
            "physical_cues": cues,
            "telemetry": _selected_telemetry(telemetry),
        }

    def _worker(self) -> None:
        state = self.state
        original_compose = BENCHMARK._compose_effective_bounds
        original_sample = BENCHMARK.sample_candidates
        original_evaluate = None
        captured = None
        decisions_compiled = False
        warmup_frames = sha256()

        def sample_frame(data):
            warmup_frames.update(data.qpos.tobytes())
            warmup_frames.update(data.qvel.tobytes())
            warmup_frames.update(data.ctrl.tobytes())

        def capture(**kwargs):
            nonlocal captured
            self.evaluator.replay_frame_callback = None
            benchmark_state = kwargs["state"]
            if captured is not None or benchmark_state["trial_index"] != 3:
                raise ValueError(f"Expected exactly one decision at seed {self.seed}")
            recent = benchmark_state["recent_rollouts"]
            if benchmark_state["bottleneck_stage"] != "grasp" or any(
                trial["failed_stage"] != "grasp" for trial in recent
            ):
                raise ValueError(f"Expected two grasp failures at seed {self.seed}")
            captured = ra.hybrid.observable_input(benchmark_state)
            captured["allowed_actions"] = list(ra.VISIBLE_ACTIONS)
            captured["decision_evidence"] = {
                "world_model_drift_in_last_two": kwargs["wm_drift"],
                "latest_world_model_bad_suggestion": kwargs["wm_bad"],
            }
            BENCHMARK.assert_no_oracle_leak(captured)
            with state.cond:
                state.decision_input = captured
                state.decision_input_sha256 = _sha256_text(ra.encode(captured))
                state.warmup_hash = warmup_frames.hexdigest()
            return dict(ra.REALIGN_COMMAND)

        def update_prior(**kwargs):
            nonlocal decisions_compiled
            if kwargs["canonical_op"] != "REALIGN":
                raise ValueError("Executor did not receive REALIGN")
            decisions_compiled = True
            with state.cond:
                state.recovery_action = "REALIGN"
                state.recovery_trial = kwargs["trial_index"]
            return (
                ra.move_grasp_prior(kwargs["active_hints"], self.action_height),
                kwargs["agent_bound_overrides"],
                kwargs["cur_residual_mm"],
                "realign",
                {},
                {},
            )

        def compose(compiled, overrides):
            bounds = dict(original_compose(compiled, overrides))
            bounds["grasp_height"] = ra.grasp_window(
                self.action_height if decisions_compiled else self.initial_height
            )
            self._apply_persistent(bounds)
            state.current_bounds = dict(bounds)
            return bounds

        def sample_gate(n, dim, rng, bounds_dict=None, local_centers=None,
                        subspace_indices=None):
            if state.eval_count >= 3 and not state.finished:
                with state.cond:
                    if bounds_dict is not None:
                        self._apply_persistent(bounds_dict)
                        state.current_bounds = dict(bounds_dict)
                    state.paused = True
                    state.pause_trial_index = state.eval_count + 1
                    state.pause_generation += 1
                    state.cond.notify_all()
                    while not state.resume and not state.abort:
                        state.cond.wait(timeout=1.0)
                    state.resume = False
                    state.paused = False
                    if state.abort:
                        raise StopEpisode()
                    if bounds_dict is not None:
                        self._apply_persistent(bounds_dict)
                        state.current_bounds = dict(bounds_dict)
            return original_sample(
                n, dim, rng, bounds_dict=bounds_dict,
                local_centers=local_centers, subspace_indices=subspace_indices,
            )

        def tracked_evaluate(ctx, params, is_verification=False):
            if state.abort:
                raise StopEpisode()
            result = original_evaluate(ctx, params, is_verification=is_verification)
            telemetry = getattr(self.evaluator, "last_telemetry", None)
            with state.cond:
                state.eval_count += 1
                trial_index = state.eval_count
                record = self._build_trial_record(
                    trial_index, params, result, telemetry
                )
                state.trial_records.append(record)
                state.last_trial = record
                state.last_result = result
                state.last_params = params
                state.last_telemetry = telemetry
                state.last_cues = list(record["physical_cues"])
                if result.runtime_error is None and result.success:
                    score = float(result.objective_score)
                    if state.best_success is None or score > state.best_success["score"]:
                        state.best_success = {
                            "score": score,
                            "params": params.to_dict(),
                            "trial": trial_index,
                            "success": True,
                        }
                    if record["body_compliant_success"] and (
                        state.best_body_success is None
                        or score > state.best_body_success["score"]
                    ):
                        state.best_body_success = {
                            "score": score,
                            "params": params.to_dict(),
                            "trial": trial_index,
                            "success": True,
                            "body_compliant": True,
                        }
                state.cond.notify_all()
            return result

        try:
            self._setup_evaluator()
            original_evaluate = self.evaluator.evaluate
            self.evaluator.evaluate = tracked_evaluate
            self.evaluator.replay_frame_callback = sample_frame
            condition = BENCHMARK.shared_condition_for_seed(self.seed)
            initial_hints = ra.move_grasp_prior(
                BENCHMARK._make_initial_hints("wrong_click"), self.initial_height
            )
            with (
                ra.patch.object(BENCHMARK, "_decide_recovery_for_arm", capture),
                ra.patch.object(BENCHMARK, "_apply_equalized_post_recovery", update_prior),
                ra.patch.object(BENCHMARK, "_compose_effective_bounds", compose),
                ra.patch.object(BENCHMARK, "sample_candidates", sample_gate),
            ):
                outcome = BENCHMARK.run_recovery_episode(
                    arm="realign", regime="true_drift", evaluator=self.evaluator,
                    ctx=BENCHMARK.AUTOBIO_HARD_7D_TASK_CONTEXT,
                    wm_spec=self.wm_scene, wm=self.wm,
                    initial_hints=initial_hints,
                    initial_residual_mm=condition["initial_residual_mm"],
                    spoken_text=condition["spoken_feedback"],
                    realign_fn=None, budget=BUDGET, seed=81000 + self.seed,
                )
            with state.cond:
                state.final_outcome = outcome
                state.finished = True
                state.worker_finished = True
                state.cond.notify_all()
        except StopEpisode:
            with state.cond:
                state.stopped = True
                state.finished = True
                state.worker_finished = True
                state.final_outcome = {
                    "benchmark_version": "stepwise_tool_agent",
                    "env_seed": self.seed,
                    "regime": "true_drift",
                    "arm": "tool_agent_realign",
                    "budget": BUDGET,
                    "n_trials": len(state.trial_records),
                    "final_success": any(t["success"] for t in state.trial_records),
                    "body_compliant_success_12": any(
                        t["body_compliant_success"] for t in state.trial_records
                    ),
                    "first_success_trial": next(
                        (t["trial_index"] for t in state.trial_records if t["success"]), None
                    ),
                    "first_body_success_trial": next(
                        (t["trial_index"] for t in state.trial_records
                         if t["body_compliant_success"]), None
                    ),
                    "n_success_trials": sum(
                        1 for t in state.trial_records if t["success"]
                    ),
                    "n_body_success_trials": sum(
                        1 for t in state.trial_records
                        if t["body_compliant_success"]
                    ),
                    "runtime_error_count": sum(
                        1 for t in state.trial_records
                        if t["runtime_error"] is not None
                    ),
                    "first_recovery_action": "REALIGN",
                    "first_recovery_trial": 3,
                    "trials": state.trial_records,
                    "terminated_early": True,
                    "termination_reason": "agent_stop",
                }
                state.cond.notify_all()
        except Exception as exc:  # noqa: BLE001
            with state.cond:
                state.thread_error = (
                    f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                )
                state.finished = True
                state.worker_finished = True
                state.cond.notify_all()
        finally:
            if self.evaluator is not None:
                try:
                    self.evaluator.evaluate = original_evaluate
                    self.evaluator.replay_frame_callback = None
                    self.evaluator.close()
                except Exception:
                    pass

    def _wait_first_pause(self, timeout: float = 600.0) -> None:
        state = self.state
        deadline = time.time() + timeout
        with state.cond:
            while not state.paused and not state.finished and state.thread_error is None:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError(f"Episode did not reach trial 4 pause at seed {self.seed}")
                state.cond.wait(timeout=min(1.0, remaining))
            if state.thread_error:
                raise RuntimeError(state.thread_error)
            if state.finished:
                raise RuntimeError(f"Episode finished before the first pause at seed {self.seed}")

    def write_ready(self) -> None:
        state = self.state
        with state.cond:
            ready = {
                "port": None,  # filled by the caller
                "seed": self.seed,
                "stratum": self.stratum,
                "pid": __import__("os").getpid(),
                "trial_index": state.eval_count,
                "last_trial": state.last_trial,
                "current_bounds": {
                    k: [round(float(lo), 6), round(float(hi), 6)]
                    for k, (lo, hi) in state.current_bounds.items()
                },
                "first_trials": state.trial_records[:3],
                "decision_input_sha256": state.decision_input_sha256,
                "warmup_sampled_trajectory_sha256": state.warmup_hash,
                "best_known_success_params": state.snapshot()["best_known_success_params"],
                "action_anchor_mm": self.action_height,
                "initial_height_mm": self.initial_height,
                "diagnostic": self.diagnostic,
                "execution_calibration": self.calibration,
                "physical_scene": self.scene.to_dict() if self.scene is not None else None,
            }
        self.ready_path.write_text(json.dumps(ready, indent=2) + "\n")
        state.ready.set()

    def _apply_command_bounds(
        self, requested: dict[str, list[float]]
    ) -> tuple[dict[str, list[float]], list[str]]:
        """Narrow current bounds; deterministic clamping. Returns applied and errors."""
        state = self.state
        applied: dict[str, list[float]] = {}
        errors: list[str] = []
        current = dict(state.current_bounds)
        for name, pair in requested.items():
            if name not in PARAM_BOUNDS:
                errors.append(f"unknown parameter {name}")
                continue
            try:
                low, high = float(pair[0]), float(pair[1])
            except (TypeError, ValueError, IndexError):
                errors.append(f"invalid interval for {name}")
                continue
            if not (math.isfinite(low) and math.isfinite(high)):
                errors.append(f"non-finite interval for {name}")
                continue
            if low > high:
                low, high = high, low
            glo, ghi = PARAM_BOUNDS[name]
            low = max(glo, min(ghi, low))
            high = max(glo, min(ghi, high))
            if high - low < 1e-4:
                errors.append(f"interval for {name} is too narrow")
                continue
            cur_low, cur_high = current.get(name, (glo, ghi))
            new_low, new_high = max(cur_low, low), min(cur_high, high)
            if new_low >= new_high:
                errors.append(f"interval for {name} is disjoint from current bounds")
                continue
            state.persistent[name] = (new_low, new_high)
            current[name] = (new_low, new_high)
            applied[name] = [round(new_low, 6), round(new_high, 6)]
        state.current_bounds = dict(current)
        return applied, errors

    def _impact_refine(self) -> dict[str, Any]:
        state = self.state
        if state.last_trial is None or state.last_trial["success"]:
            return {"error": "no failed trial to refine"}
        stage = state.last_trial["failed_stage"]
        if stage is None:
            return {"error": "last trial has no failed stage"}
        bounds = dict(state.current_bounds)
        repaired, events = ra.apply_repair_bounds(
            "repair_a_stage", bounds,
            failed_stage=stage,
            telemetry=state.last_telemetry,
            action_height=self.action_height,
        )
        changed = {
            name: [round(float(lo), 6), round(float(hi), 6)]
            for name, (lo, hi) in repaired.items()
            if (lo, hi) != bounds.get(name)
        }
        for name, (lo, hi) in repaired.items():
            if (lo, hi) != bounds.get(name):
                state.persistent[name] = (lo, hi)
        state.current_bounds = dict(repaired)
        return {
            "failed_stage": stage,
            "events": events,
            "applied_bounds": changed,
            "current_bounds": {
                k: [round(float(lo), 6), round(float(hi), 6)]
                for k, (lo, hi) in repaired.items()
            },
        }

    def _restore_best(self) -> dict[str, Any]:
        state = self.state
        best = state.best_body_success
        if best is None:
            return {
                "restore_rejected": True,
                "reason": (
                    "no body-zone success yet; restoring a placement-only cap-zone "
                    "success would lock out the body-zone objective; continue with "
                    "run_trial"
                ),
                "objective_state": state.objective_view(),
                "state": state.snapshot(),
            }
        state.persistent.clear()
        params = best["params"]
        window_lo, window_hi = ra.grasp_window(self.action_height)
        specs = {
            "grasp_height": (max(window_lo, params["grasp_height"] - 0.002),
                             min(window_hi, params["grasp_height"] + 0.002)),
            "grip_width": (params["grip_width"] - 0.003, params["grip_width"] + 0.003),
            "approach_offset": (params["approach_offset"] - 0.005,
                                params["approach_offset"] + 0.005),
            "lift_speed": (params["lift_speed"] - 0.02, params["lift_speed"] + 0.02),
            "pre_place_height": (params["pre_place_height"] - 0.01,
                                 params["pre_place_height"] + 0.01),
            "insert_speed": (params["insert_speed"] - 0.03,
                             params["insert_speed"] + 0.03),
            "release_height": (params["release_height"] - 0.003,
                               params["release_height"] + 0.003),
        }
        applied: dict[str, list[float]] = {}
        current = dict(state.current_bounds)
        for name, (low, high) in specs.items():
            glo, ghi = PARAM_BOUNDS[name]
            low, high = max(glo, float(low)), min(ghi, float(high))
            if high <= low:
                continue
            try:
                lo, hi = ra._tighten(current, name, low, high)
            except ValueError:
                continue
            state.persistent[name] = (lo, hi)
            applied[name] = [round(lo, 6), round(hi, 6)]
        state.current_bounds = current
        return {
            "source_trial": best["trial"],
            "restore_rejected": False,
            "body_compliant_source": True,
            "applied_bounds": applied,
            "current_bounds": {
                k: [round(float(lo), 6), round(float(hi), 6)]
                for k, (lo, hi) in current.items()
            },
        }

    def _diagnose(self) -> dict[str, Any]:
        state = self.state
        last = state.last_trial
        if last is None or last["success"]:
            return {"error": "no failed trial to diagnose"}
        flags = ra._telemetry_flags(state.last_telemetry)
        cues = list(last.get("physical_cues") or [])
        return {
            "failed_stage": last["failed_stage"],
            "physical_cues": cues,
            "telemetry": last.get("telemetry"),
            "flags": flags,
            "summary": (
                f"observed {last['failed_stage']} failure; "
                f"{'; '.join(cues) if cues else 'no physical cue'}"
            ),
        }

    def _run_trial(self) -> dict[str, Any]:
        state = self.state
        with state.cond:
            if state.thread_error:
                return {"error": state.thread_error, "finished": True,
                        "state": state.snapshot()}
            if state.finished:
                return {"finished": True, "trial": None, "state": state.snapshot(),
                        "outcome_summary": state.outcome_summary()}
            if not state.paused:
                state.cond.wait_for(
                    lambda: state.paused or state.finished or state.thread_error,
                    timeout=10.0,
                )
            if state.thread_error:
                return {"error": state.thread_error, "finished": True,
                        "state": state.snapshot()}
            if state.finished:
                return {"finished": True, "trial": None, "state": state.snapshot(),
                        "outcome_summary": state.outcome_summary()}
            if not state.paused:
                return {"error": "episode runner is not paused", "state": state.snapshot()}
            generation = state.pause_generation
            previous = state.eval_count
            state.resume = True
            state.cond.notify_all()
            while (
                state.pause_generation == generation
                and not state.finished
                and state.thread_error is None
            ):
                state.cond.wait(timeout=1.0)
            if state.thread_error:
                return {"error": state.thread_error, "finished": True,
                        "state": state.snapshot()}
            trial = state.last_trial if state.eval_count > previous else None
            return {
                "finished": state.finished,
                "trial": trial,
                "state": state.snapshot(),
                "outcome_summary": state.outcome_summary(),
            }

    def _stop(self) -> dict[str, Any]:
        state = self.state
        with state.cond:
            if state.finished:
                return {"stopped": state.stopped, "finished": True,
                        "state": state.snapshot(),
                        "outcome_summary": state.outcome_summary()}
            objective = state.objective_view()
            if not objective["can_stop"]:
                return {
                    "stopped": False,
                    "finished": False,
                    "stop_rejected": True,
                    "reason": (
                        "body-zone objective not met and attempts remain; continue "
                        "run_trial until body_compliant is true or the 12-attempt "
                        "budget is exhausted"
                    ),
                    "objective_state": objective,
                    "state": state.snapshot(),
                    "outcome_summary": state.outcome_summary(),
                }
            state.abort = True
            state.cond.notify_all()
            while not state.finished and state.thread_error is None:
                state.cond.wait(timeout=1.0)
            if state.thread_error:
                return {"error": state.thread_error, "finished": True,
                        "state": state.snapshot()}
            return {
                "stopped": state.stopped, "finished": True,
                "state": state.snapshot(),
                "outcome_summary": state.outcome_summary(),
            }

    def dump(self) -> dict[str, Any]:
        state = self.state
        with state.cond:
            return {
                "prototype": True,
                "live_mujoco": True,
                "stepwise_runner": True,
                "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "host": platform.node(),
                "env_seed": self.seed,
                "stratum": self.stratum,
                "regime": "true_drift",
                "action": "REALIGN",
                "budget": BUDGET,
                "intended_mm": self.pair["intended_mm"],
                "pointing": {
                    "click_mm": self.pointing.click_mm,
                    "mapping_offset_mm": self.pointing.mapping_offset_mm,
                    "mapped_mm": self.pointing.mapped_mm,
                },
                "action_anchor_mm": self.action_height,
                "initial_height_mm": self.initial_height,
                "diagnostic": self.diagnostic,
                "execution_calibration": self.calibration,
                "physical_scene": self.scene.to_dict() if self.scene is not None else None,
                "decision_input_sha256": state.decision_input_sha256,
                "warmup_sampled_trajectory_sha256": state.warmup_hash,
                "recovery_action": state.recovery_action,
                "recovery_trial": state.recovery_trial,
                "trials": state.trial_records,
                "best_success": state.best_success,
                "best_body_success": state.best_body_success,
                "persistent_bounds": {
                    k: [round(float(lo), 6), round(float(hi), 6)]
                    for k, (lo, hi) in state.persistent.items()
                },
                "outcome": state.final_outcome,
                "outcome_summary": state.outcome_summary(),
                "objective_state": state.objective_view(),
                "commands": state.command_log,
                "runner_error": state.thread_error,
                "finished": state.finished,
                "stopped": state.stopped,
            }

    def handle(self, command: dict[str, Any]) -> dict[str, Any]:
        state = self.state
        cmd = str(command.get("cmd", ""))
        started = time.perf_counter()
        error = None
        try:
            if cmd == "ping":
                response = {"ok": True}
            elif cmd == "state":
                with state.cond:
                    response = state.snapshot()
            elif cmd == "trace":
                with state.cond:
                    body_trials = [
                        t for t in state.trial_records if t["body_compliant_success"]
                    ]
                    placement_trials = [
                        t for t in state.trial_records if t["success"]
                    ]
                    response = {
                        "trials": state.trial_records,
                        "n_trials": len(state.trial_records),
                        "body_compliant": bool(body_trials),
                        "body_compliant_success_trial": (
                            body_trials[0]["trial_index"] if body_trials else None
                        ),
                        "placement_completed": bool(placement_trials),
                        "placement_success_trial": (
                            placement_trials[0]["trial_index"]
                            if placement_trials else None
                        ),
                        "objective_state": state.objective_view(),
                    }
            elif cmd in ("objective", "get_objective_state"):
                with state.cond:
                    response = state.objective_view()
            elif cmd == "diagnose":
                with state.cond:
                    response = self._diagnose()
            elif cmd == "impact_refine":
                with state.cond:
                    response = self._impact_refine()
            elif cmd == "set_bounds":
                with state.cond:
                    applied, errors = self._apply_command_bounds(
                        dict(command.get("params") or {})
                    )
                    response = {
                        "applied_bounds": applied,
                        "errors": errors,
                        "current_bounds": {
                            k: [round(float(lo), 6), round(float(hi), 6)]
                            for k, (lo, hi) in state.current_bounds.items()
                        },
                    }
            elif cmd == "run_trial":
                response = self._run_trial()
            elif cmd == "restore_best":
                with state.cond:
                    response = self._restore_best()
            elif cmd == "stop":
                response = self._stop()
            elif cmd == "dump":
                response = self.dump()
            elif cmd == "shutdown":
                with state.cond:
                    state.shutdown_requested = True
                    if not state.finished:
                        state.abort = True
                    state.cond.notify_all()
                response = {"ok": True, "shutdown": True}
            else:
                response = {"error": f"unknown command {cmd!r}"}
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            response = {"error": error, "traceback": traceback.format_exc()}
        elapsed = round(1000.0 * (time.perf_counter() - started), 2)
        state.command_log.append({
            "cmd": cmd,
            "args": {k: v for k, v in command.items() if k != "cmd"},
            "elapsed_ms": elapsed,
            "error": error,
            "response_keys": sorted(response),
        })
        return response


def _serve(episode: StepwiseEpisode, port: int) -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port))
    server.listen(8)
    server.settimeout(1.0)
    episode.state.command_log.append({"cmd": "server_ready", "port": port})
    try:
        while not episode.state.shutdown_requested:
            try:
                conn, _ = server.accept()
            except socket.timeout:
                if episode.state.shutdown_requested:
                    break
                continue
            with conn:
                conn.settimeout(600.0)
                data = b""
                while not data.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                    if len(data) > 4 * 1024 * 1024:
                        break
                if not data.strip():
                    continue
                try:
                    command = json.loads(data.decode("utf-8").strip())
                    response = episode.handle(command)
                except Exception as exc:  # noqa: BLE001
                    response = {"error": f"{type(exc).__name__}: {exc}"}
                payload = (json.dumps(response, default=str) + "\n").encode("utf-8")
                conn.sendall(payload)
    finally:
        server.close()
        try:
            episode.out_path.write_text(json.dumps(episode.dump(), indent=2) + "\n")
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stratum", default=None)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    args = parser.parse_args()
    stratum = args.stratum or ra.STRATUM_BY_SEED[int(args.seed)]
    args.out = args.out.resolve()
    args.ready = args.ready.resolve()
    episode = StepwiseEpisode(args.seed, stratum, args.out, args.ready)
    worker = threading.Thread(target=episode._worker, name="episode-worker", daemon=True)
    episode.state.worker_started = True
    worker.start()
    episode._wait_first_pause()
    ready = json.loads(args.ready.read_text()) if args.ready.exists() else {}
    # write_ready needs the port; write it here once.
    with episode.state.cond:
        ready = {
            "port": args.port,
            "seed": args.seed,
            "stratum": stratum,
            "pid": __import__("os").getpid(),
            "trial_index": episode.state.eval_count,
            "last_trial": episode.state.last_trial,
            "current_bounds": {
                k: [round(float(lo), 6), round(float(hi), 6)]
                for k, (lo, hi) in episode.state.current_bounds.items()
            },
            "first_trials": episode.state.trial_records[:3],
            "decision_input_sha256": episode.state.decision_input_sha256,
            "warmup_sampled_trajectory_sha256": episode.state.warmup_hash,
            "best_known_success_params": episode.state.snapshot()["best_known_success_params"],
            "action_anchor_mm": episode.action_height,
            "initial_height_mm": episode.initial_height,
            "diagnostic": episode.diagnostic,
            "execution_calibration": episode.calibration,
            "physical_scene": episode.scene.to_dict() if episode.scene is not None else None,
        }
    args.ready.write_text(json.dumps(ready, indent=2) + "\n")
    episode.state.ready.set()
    print(f"READY seed={args.seed} port={args.port} trial={episode.state.eval_count}", flush=True)
    _serve(episode, args.port)


if __name__ == "__main__":
    main()
