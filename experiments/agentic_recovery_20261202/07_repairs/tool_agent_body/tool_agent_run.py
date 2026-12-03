#!/usr/bin/env python3
"""Local PydanticAI tool-calling agent for the live stepwise episode runner.

The agent's tools call the remote server via SSH.  The agent sees only observed
state: no fault labels, cause/regime, oracle, or world-model decision flags.
Every tool call, response, usage record, and latency is saved in the artifact.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from remote_episode import (
    HOST, REMOTE_DIR, RemoteEpisode, kill_remote_pid, start_server,
)

KEY_PATH = Path("/tmp/webar_repair/tool_agent_body/qwen38.key")
BASE_URL = "http://100.64.0.64:8001/v1"
MODEL_NAME = "qwen38"
MAX_TURNS = 30
TOOL_NAMES = (
    "get_episode_state", "get_objective_state", "get_execution_trace",
    "diagnose_failure", "impact_refine", "set_stage_bounds", "run_trial",
    "restore_best", "stop",
)
SYSTEM_PROMPT = """You are controlling a live robot tube-transfer repair episode after a REALIGN recovery.
The objective is a BODY-ZONE-COMPLIANT completion, not merely a placement success.
You receive only observed state: trial parameters, failure stage, physical cues,
selected telemetry, current bounds, best-known successful parameters, and the
body-zone objective status. You do not receive hidden fault labels, oracle outcomes,
or hidden recovery decisions.

Use the tools:
- get_episode_state: current trial index, attempts remaining, last trial, bounds,
  best-known successful parameters, body_compliant, and should_continue.
- get_objective_state: the body-zone objective status, first body success, whether
  stopping is allowed, and the guidance string.
- get_execution_trace: all completed trials with observed telemetry and body status.
- diagnose_failure: observed failed stage, physical cues, and telemetry flags.
- impact_refine: apply the deterministic stage-appropriate repair bands.
- set_stage_bounds: narrow one parameter's low/high bounds within the current bounds.
- run_trial: execute exactly one live MuJoCo trial with the current bounds.
- restore_best: restore a bounded box around the best BODY-ZONE success; it is
  rejected until a body-zone success exists.
- stop: terminate the episode; the runner deterministically rejects an early stop.

Rules:
- Call run_trial one trial at a time and inspect the returned state before the next
  repair decision.
- After a successful trial, call get_objective_state or get_episode_state and check
  body_compliant. A placement success with body_compliant=false is not the objective.
- If body_compliant is false and attempts remain, DO NOT call stop. Continue with
  run_trial (repairing failures as needed) until body_compliant is true or the
  12-attempt budget is exhausted.
- stop is allowed only when body_compliant is true, the budget is exhausted, or the
  runner reports an unrecoverable error. The runner rejects an early stop.
- Do not call restore_best on a placement-only cap-zone success. It is rejected
  until a body-zone success exists, because restoring a cap-zone placement locks
  out body-zone exploration.
- Use only observed state; never ask for hidden labels, causes, or oracle outcomes.
- Prefer evidence-based tool calls. After a failure, inspect diagnose_failure or the
  returned cues before choosing a repair.
- Do not repeat get_episode_state without taking an action.
"""


def _summarize_response(name: str, resp: dict[str, Any]) -> dict[str, Any]:
    if "error" in resp:
        return {"error": str(resp.get("error"))[:300]}
    if name == "run_trial":
        trial = resp.get("trial") or {}
        return {
            "trial_index": trial.get("trial_index"),
            "success": trial.get("success"),
            "body_compliant_success": trial.get("body_compliant_success"),
            "failed_stage": trial.get("failed_stage"),
            "finished": resp.get("finished"),
            "outcome_summary": resp.get("outcome_summary"),
        }
    if name == "state":
        return {
            "trial_index": resp.get("trial_index"),
            "attempts_remaining": resp.get("attempts_remaining"),
            "last_failed_stage": (resp.get("last_trial") or {}).get("failed_stage"),
            "best_known_success_params": resp.get("best_known_success_params"),
            "placement_completed": resp.get("placement_completed"),
            "body_compliant": resp.get("body_compliant"),
            "current_trial_body_compliant": resp.get("current_trial_body_compliant"),
            "first_body_success_trial": resp.get("first_body_success_trial"),
            "can_stop": resp.get("can_stop"),
            "should_continue": resp.get("should_continue"),
            "finished": resp.get("finished"),
        }
    if name in ("objective", "get_objective_state"):
        return {
            k: resp.get(k) for k in (
                "objective", "body_compliant", "placement_completed",
                "first_placement_success_trial", "first_body_success_trial",
                "attempts_used", "attempts_remaining", "budget_exhausted",
                "can_stop", "should_continue", "guidance",
            )
        }
    if name == "trace":
        return {
            "n_trials": resp.get("n_trials"),
            "body_compliant": resp.get("body_compliant"),
            "body_compliant_success_trial": resp.get("body_compliant_success_trial"),
            "placement_completed": resp.get("placement_completed"),
            "placement_success_trial": resp.get("placement_success_trial"),
        }
    if name == "diagnose":
        return {
            "failed_stage": resp.get("failed_stage"),
            "physical_cues": resp.get("physical_cues"),
            "flags": resp.get("flags"),
        }
    if name in ("impact_refine", "set_bounds"):
        return {
            "applied_bounds": resp.get("applied_bounds") or resp.get("applied"),
            "current_bounds": resp.get("current_bounds"),
            "events": resp.get("events"),
            "errors": resp.get("errors"),
        }
    if name == "restore_best":
        return {
            "restore_rejected": resp.get("restore_rejected"),
            "reason": resp.get("reason"),
            "applied_bounds": resp.get("applied_bounds"),
            "current_bounds": resp.get("current_bounds"),
            "objective_state": resp.get("objective_state"),
        }
    if name == "stop":
        return {
            "stopped": resp.get("stopped"),
            "finished": resp.get("finished"),
            "stop_rejected": resp.get("stop_rejected"),
            "reason": resp.get("reason"),
            "objective_state": resp.get("objective_state"),
            "outcome_summary": resp.get("outcome_summary"),
        }
    return {k: resp.get(k) for k in ("ok", "finished", "stopped")}


class ToolSession:
    def __init__(self, client: RemoteEpisode, seed: int, port: int) -> None:
        self.client = client
        self.seed = seed
        self.port = port
        self.log: list[dict[str, Any]] = []
        self.control_log: list[dict[str, Any]] = []

    def call_tool(self, name: str, args: dict[str, Any] | None = None,
                  timeout: float = 600.0) -> dict[str, Any]:
        started = time.perf_counter()
        resp = self.client.call(name, timeout=timeout, **(args or {}))
        elapsed = round(time.perf_counter() - started, 3)
        self.log.append({
            "tool": name,
            "args": args or {},
            "latency_s": elapsed,
            "response_summary": _summarize_response(name, resp),
            "response": resp,
        })
        return resp

    def control(self, name: str, timeout: float = 60.0) -> dict[str, Any]:
        started = time.perf_counter()
        resp = self.client.call(name, timeout=timeout)
        elapsed = round(time.perf_counter() - started, 3)
        self.control_log.append({
            "cmd": name, "latency_s": elapsed,
            "summary": _summarize_response(name, resp),
        })
        return resp


def make_agent(model, session: ToolSession) -> Agent:
    agent = Agent(model, system_prompt=SYSTEM_PROMPT)

    @agent.tool_plain(sequential=True)
    def get_episode_state() -> str:
        """Return the current episode state: trial index, attempts remaining, last trial, bounds, body-zone status, best success."""
        return json.dumps(session.call_tool("state", timeout=60), default=str)

    @agent.tool_plain(sequential=True)
    def get_objective_state() -> str:
        """Return the body-zone objective status: body_compliant, placement, attempts remaining, can_stop and should_continue."""
        return json.dumps(session.call_tool("get_objective_state", timeout=60), default=str)

    @agent.tool_plain(sequential=True)
    def get_execution_trace() -> str:
        """Return all completed trials with observed telemetry and body-zone status."""
        return json.dumps(session.call_tool("trace", timeout=60), default=str)

    @agent.tool_plain(sequential=True)
    def diagnose_failure() -> str:
        """Return the observed failed stage, physical cues, and telemetry flags for the last trial."""
        return json.dumps(session.call_tool("diagnose", timeout=60), default=str)

    @agent.tool_plain(sequential=True)
    def impact_refine() -> str:
        """Apply the deterministic stage-appropriate repair bands to the current episode."""
        return json.dumps(session.call_tool("impact_refine", timeout=60), default=str)

    @agent.tool_plain(sequential=True)
    def set_stage_bounds(param: str, low: float, high: float) -> str:
        """Narrow one parameter's bounds within the current bounds.

        param is one of: grasp_height, approach_offset, grip_width, lift_speed,
        pre_place_height, insert_speed, release_height. The remote runner clamps
        and intersects with the current allowed interval.
        """
        return json.dumps(
            session.call_tool(
                "set_bounds", {"params": {param: [low, high]}}, timeout=60
            ),
            default=str,
        )

    @agent.tool_plain(sequential=True)
    def run_trial() -> str:
        """Execute exactly one live MuJoCo trial with the current bounds and return its result and new state."""
        return json.dumps(session.call_tool("run_trial", timeout=900), default=str)

    @agent.tool_plain(sequential=True)
    def restore_best() -> str:
        """Restore a bounded box around the best body-zone success; rejected before any body-zone success."""
        return json.dumps(session.call_tool("restore_best", timeout=60), default=str)

    @agent.tool_plain(sequential=True)
    def stop() -> str:
        """Terminate the episode early and return the final outcome summary."""
        return json.dumps(session.call_tool("stop", timeout=180), default=str)

    return agent


def compare_first_trials(baseline: dict, ready: dict) -> list[dict[str, Any]]:
    diffs = []
    base_trials = baseline["outcome"]["trials"][:3]
    step_trials = ready.get("first_trials") or []
    for base, step in zip(base_trials, step_trials):
        for field in ("success", "failed_stage", "body_compliant_success",
                      "executed_stages", "physical_cues"):
            if base.get(field) != step.get(field):
                diffs.append({
                    "trial": base.get("trial_index"), "field": field,
                    "baseline": base.get(field), "stepwise": step.get(field),
                })
        for name, value in (base.get("params") or {}).items():
            step_value = (step.get("params") or {}).get(name)
            if step_value is None or abs(float(value) - round(float(step_value), 5)) > 2e-5:
                diffs.append({
                    "trial": base.get("trial_index"), "field": f"param:{name}",
                    "baseline": value, "stepwise": step_value,
                })
    if len(base_trials) != len(step_trials):
        diffs.append({"trial": None, "field": "n_first_trials",
                      "baseline": len(base_trials), "stepwise": len(step_trials)})
    return diffs


def run_seed(seed: int, port: int, out_path: Path, key: str) -> dict[str, Any]:
    baseline = json.loads(Path(f"/tmp/webar_repair/baseline_{seed}.json").read_text())
    stratum = "near_tolerance" if seed == 424 else "nominal"
    ready_path = f"{REMOTE_DIR}/agent_ready_{port}.json"
    remote_out = f"{REMOTE_DIR}/agent_{seed}_dump.json"
    log_path = f"{REMOTE_DIR}/agent_{seed}_server.log"
    pid = start_server(seed, stratum, port, remote_out, ready_path, log_path)
    client = RemoteEpisode(port)
    started = time.time()
    try:
        client.wait_ready(ready_path, timeout=300)
        ready = client.read_remote_json(ready_path)
        pre_diffs = compare_first_trials(baseline, ready)
        if pre_diffs:
            raise RuntimeError(
                "Stepwise runner did not reproduce the baseline pre-decision trials: "
                f"{pre_diffs[:5]}"
            )
        if ready.get("decision_input_sha256") != baseline.get("decision_input_sha256"):
            raise RuntimeError("Decision-input SHA-256 differs from the recorded baseline")
        if ready.get("warmup_sampled_trajectory_sha256") != baseline.get(
            "warmup_sampled_trajectory_sha256"
        ):
            raise RuntimeError("Warmup trajectory SHA-256 differs from the recorded baseline")
        initial_state = client.call("state", timeout=60)
        model = OpenAIChatModel(
            MODEL_NAME,
            provider=OpenAIProvider(base_url=BASE_URL, api_key=key),
        )
        session = ToolSession(client, seed, port)
        agent = make_agent(model, session)
        settings = ModelSettings(
            temperature=0.0,
            max_tokens=4096,
            parallel_tool_calls=False,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        history = None
        turns: list[dict[str, Any]] = []
        usage_totals = {"input_tokens": 0, "output_tokens": 0, "requests": 0}
        message_count = 0
        prompt = (
            f"The episode is paused after the recovery trial with "
            f"{initial_state.get('attempts_remaining')} attempts remaining. "
            "The objective is a BODY-ZONE-COMPLIANT completion, not merely a placement "
            "success. Call get_episode_state or get_objective_state first, diagnose and "
            "repair failures, and continue run_trial until body_compliant is true or the "
            "12-attempt budget is exhausted. Do not stop on a placement-only success."
        )
        max_turns_exceeded = False
        agent_errors: list[str] = []
        for turn_index in range(1, MAX_TURNS + 1):
            turn_started = time.perf_counter()
            try:
                result = agent.run_sync(
                    prompt, message_history=history, model_settings=settings
                )
            except Exception as exc:  # noqa: BLE001
                agent_errors.append(f"turn {turn_index}: {type(exc).__name__}: {exc}")
                turns.append({
                    "turn": turn_index,
                    "prompt": prompt,
                    "error": agent_errors[-1],
                    "latency_s": round(time.perf_counter() - turn_started, 2),
                })
                print(json.dumps({"seed": seed, "turn": turn_index,
                                  "error": agent_errors[-1]}))
                break
            turn_elapsed = round(time.perf_counter() - turn_started, 2)
            history = result.all_messages()
            usage = result.usage
            turn_usage = {
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "requests": getattr(usage, "requests", None),
            }
            for key_name in usage_totals:
                value = turn_usage.get(key_name)
                if isinstance(value, (int, float)):
                    usage_totals[key_name] += value
            all_messages = result.all_messages()
            new_messages = all_messages[message_count:]
            message_count = len(all_messages)
            model_tool_calls = []
            for message in new_messages:
                for part in getattr(message, "parts", []):
                    if isinstance(part, ToolCallPart):
                        model_tool_calls.append({
                            "tool": part.tool_name,
                            "args": part.args,
                        })
            state = session.control("state", timeout=60)
            turns.append({
                "turn": turn_index,
                "prompt": prompt,
                "output": str(result.output) if result.output is not None else "",
                "usage": turn_usage,
                "latency_s": turn_elapsed,
                "model_tool_calls": model_tool_calls,
                "state_after": {
                    "trial_index": state.get("trial_index"),
                    "attempts_remaining": state.get("attempts_remaining"),
                    "finished": state.get("finished"),
                    "stopped": state.get("stopped"),
                    "completed": state.get("completed"),
                    "body_compliant_completed": state.get("body_compliant_completed"),
                    "first_success_trial": state.get("first_success_trial"),
                },
            })
            print(json.dumps({
                "seed": seed,
                "turn": turn_index,
                "tool_calls": [c["tool"] for c in model_tool_calls],
                "trial_index": state.get("trial_index"),
                "finished": state.get("finished"),
                "completed": state.get("completed"),
                "usage": turn_usage,
                "latency_s": turn_elapsed,
            }), flush=True)
            if state.get("finished") or state.get("stopped"):
                break
            if turn_index == MAX_TURNS:
                max_turns_exceeded = True
                break
            prompt = (
                f"The episode is not finished; body_compliant={state.get('body_compliant')}, "
                f"{state.get('attempts_remaining')} attempts remain. Continue with the next "
                "tool call. Do not stop until body_compliant is true or the 12-attempt "
                "budget is exhausted. Call run_trial one trial at a time."
            )
        final_state = session.control("state", timeout=60)
        forced_stop = False
        if not final_state.get("finished"):
            session.control("stop", timeout=180)
            forced_stop = True
            final_state = session.control("state", timeout=60)
        dump = session.control("dump", timeout=60)
        session.control("shutdown", timeout=30)
    finally:
        kill_remote_pid(pid)
    elapsed = round(time.time() - started, 2)
    record = {
        "prototype": True,
        "live_mujoco": True,
        "pydantic_ai_tool_agent": True,
        "host": HOST,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env_seed": seed,
        "stratum": stratum,
        "regime": "true_drift",
        "action": "REALIGN",
        "budget": 12,
        "ready": ready,
        "initial_state": initial_state,
        "final_state": final_state,
        "dump": dump,
        "agent": {
            "framework": "pydantic-ai",
            "model": MODEL_NAME,
            "base_url": BASE_URL,
            "key_path": str(KEY_PATH),
            "key_contents_recorded": False,
            "system_prompt": SYSTEM_PROMPT,
            "tools": list(TOOL_NAMES),
            "turns": turns,
            "tool_calls": session.log,
            "control_calls": session.control_log,
            "usage": usage_totals,
            "max_turns_exceeded": max_turns_exceeded,
            "forced_stop": forced_stop,
            "stop_rejections": sum(
                1 for entry in session.log
                if entry["tool"] == "stop"
                and (entry.get("response_summary") or {}).get("stop_rejected")
            ),
            "restore_rejections": sum(
                1 for entry in session.log
                if entry["tool"] == "restore_best"
                and (entry.get("response_summary") or {}).get("restore_rejected")
            ),
            "errors": agent_errors,
            "agent_finished": bool(final_state.get("finished")),
            "agent_stopped": bool(final_state.get("stopped")),
        },
        "pre_decision_checks": {
            "first_three_trial_diffs": pre_diffs,
            "decision_input_sha256_equal": (
                ready.get("decision_input_sha256") == baseline.get("decision_input_sha256")
            ),
            "warmup_sha256_equal": (
                ready.get("warmup_sampled_trajectory_sha256")
                == baseline.get("warmup_sampled_trajectory_sha256")
            ),
        },
        "baseline_reference": {
            "completed": baseline["outcome"].get("final_success"),
            "body": baseline["outcome"].get("body_compliant_success_12"),
            "first_success": baseline["outcome"].get("first_success_trial"),
        },
        "outcome_summary": dump.get("outcome_summary"),
        "wall_sec": elapsed,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    key = KEY_PATH.read_text(encoding="utf-8").strip()
    if not key:
        raise RuntimeError("local Qwen key is missing")
    record = run_seed(args.seed, args.port, args.out, key)
    summary = record["outcome_summary"]
    print(json.dumps({
        "seed": args.seed,
        "completed": summary.get("completed"),
        "body": summary.get("body_compliant_completed"),
        "first_success": summary.get("first_success_trial"),
        "n_trials": summary.get("n_trials"),
        "agent_finished": record["agent"]["agent_finished"],
        "agent_stopped": record["agent"]["agent_stopped"],
        "tool_sequence": [entry["tool"] for entry in record["agent"]["tool_calls"]],
        "llm_requests": record["agent"]["usage"].get("requests"),
        "input_tokens": record["agent"]["usage"].get("input_tokens"),
        "output_tokens": record["agent"]["usage"].get("output_tokens"),
        "wall_sec": record["wall_sec"],
        "out": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
