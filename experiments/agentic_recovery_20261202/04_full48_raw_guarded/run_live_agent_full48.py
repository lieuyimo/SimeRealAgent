#!/usr/bin/env python3
"""Live tool-loop agent on 12 matched-observation scenes.

The agent's observation tools read the recorded deterministic decision inputs;
`apply_recovery` is live: it runs one action in MuJoCo on webar4070 and returns
the actual trace. Records every agent step, tool call, live result, and the
recorded counterfactual for comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

BASE = Path("/home/yimo/Proj/My/VR-webAR/experiments/recovery_action_selection/revision_20261130_observation_matched/heldout")
KEY = Path("/tmp/webar_agent_spike/qwen38.key")
FREE = Path("/tmp/webar_agent_spike/free48.jsonl")
OUT = Path("/tmp/webar_live_agent_full48")
REMOTE_REPO = "/home/yimo/Proj/VR-webAR"
REMOTE_SCRIPT = "/tmp/webar_live_agent_full48/run_action_once.py"
REMOTE_PYTHONPATH = (
    "/tmp/webar_live12/scripts:"
    f"{REMOTE_REPO}/src:{REMOTE_REPO}/scripts:{REMOTE_REPO}/paper/revision_20261126/tools"
)

SELECTED = [
    (424, "true_drift", "control: physical failure"),
    (424, "wrong_click", "fixed: threshold false positive"),
    (434, "true_drift", "fixed: occluded fallback"),
    (437, "wrong_click", "fixed: occluded fallback"),
    (443, "wrong_click", "fixed: occluded fallback"),
    (447, "true_drift", "fixed: invalid spread"),
    (453, "wrong_click", "fixed: occluded fallback"),
    (456, "true_drift", "fixed: occluded fallback"),
    (463, "true_drift", "control: physical failure"),
    (466, "true_drift", "fixed: occluded fallback"),
    (468, "true_drift", "fixed: occluded fallback"),
    (469, "true_drift", "fixed: occluded fallback"),
]


class RecoveryDecision(BaseModel):
    action: Literal["REALIGN", "REPICK"]
    used_check: bool
    reason: str = Field(description="One or two sentences.")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_data():
    pairs = {r["env_seed"]: r for r in map(json.loads, (BASE / "physical_pairs.jsonl").read_text().splitlines())}
    free = {}
    for line in FREE.read_text().splitlines():
        r = json.loads(line)
        free[(r["seed"], r["cause"])] = r
    return pairs, free


def compact_context(ctx: dict) -> dict:
    latest = ctx.get("latest_trial") or {}
    recent = ctx.get("recent_rollouts") or []
    return {
        "bottleneck_stage": ctx.get("bottleneck_stage"),
        "grounding_residual_mm": ctx.get("grounding_residual_mm"),
        "spoken_feedback": ctx.get("spoken_feedback"),
        "allowed_actions": ctx.get("allowed_actions"),
        "decision_evidence": ctx.get("decision_evidence"),
        "latest_trial": {
            "success": latest.get("success"),
            "failed_stage": latest.get("failed_stage"),
            "executed": latest.get("executed"),
            "physical_cues": latest.get("physical_cues"),
            "tele_scalars": latest.get("tele_scalars"),
            "wm_surprise": latest.get("wm_surprise"),
        },
        "recent_trial_cues": [
            {"t": r.get("t"), "failed_stage": r.get("failed_stage"), "physical_cues": r.get("physical_cues")}
            for r in recent[-2:]
        ],
    }


def build_cases(pairs: dict, free: dict):
    cases = []
    selected = [(seed, cause, "full48") for seed in sorted(pairs) for cause in ("true_drift", "wrong_click")]
    for idx, (seed, cause, note) in enumerate(selected, 1):
        pair = pairs[seed]
        ep = pair["episodes"][cause]
        ev = dict(ep["diagnostic"]["evidence"])
        if not ev.get("available"):
            if ev.get("visible_marks", 0) < 2:
                ev["reason"] = "fewer than two visible reference markers"
            elif ev.get("spread_mm", 0) > 12:
                ev["reason"] = "marker spread exceeds the 12 mm quality gate"
            else:
                ev["reason"] = "reference reading unavailable"
        reacq = dict(ep["execution_calibration"]["evidence"])
        reacq["source"] = "clear_marker_reacquisition"
        recorded = {}
        for action in ("REALIGN", "REPICK"):
            tr = ep["continuations"][action]["trace"]
            recorded[action] = {
                "placement_success": bool(tr.get("final_success")),
                "body_compliant": bool(tr.get("body_compliant_success_12")),
                "first_success_trial": tr.get("first_success_trial"),
            }
        ctx = pair["decision_input"]
        de = ctx.get("decision_evidence") or {}
        high_res = float(ctx.get("grounding_residual_mm") or 0.0) > 2.5
        if ev.get("available"):
            rule = "REALIGN" if abs(float(ev["vertical_offset_mm"])) > float(ev.get("tolerance_mm", 6.0)) else "REPICK"
        else:
            rule = "REALIGN" if (bool(de.get("world_model_drift_in_last_two")) or (high_res and ctx.get("bottleneck_stage") == "grasp" and not bool(de.get("latest_world_model_bad_suggestion")))) else "REPICK"
        f = free.get((seed, cause)) or {}
        cases.append({
            "case_id": f"live_{idx:02d}",
            "seed": seed,
            "cause": cause,
            "note": note,
            "context": compact_context(ctx),
            "evidence": ev,
            "reacquisition": reacq,
            "recorded_outcomes": recorded,
            "oracle": "REALIGN" if cause == "true_drift" else "REPICK",
            "rule_action": rule,
            "offline_action": f.get("action"),
            "offline_outcome": f.get("selected_outcome"),
        })
    return cases


def make_agent(model, case: dict):
    state = {
        "applied": None, "check_calls": 0, "reacq_calls": 0,
        "fallback_calls": 0, "apply_calls": 0, "live_results": [],
    }
    ctx = case["context"]
    ev = case["evidence"]
    reacq = case["reacquisition"]
    fallback_action = case["rule_action"]

    system = (
        "You are the recovery operator for a WebAR tube-transfer system. The first two grasp attempts failed. "
        "You have observation and control tools. Goal: choose the correct recovery action and execute it exactly once.\n"
        "- REALIGN: re-project the existing click when the independent registration reference shows a vertical offset "
        "inconsistent with the current mapping.\n"
        "- REPICK: change the grasp target when the registration reference is within tolerance but the click target or "
        "grasp parameters are unsuitable.\n"
        "The decision-time registration check may be unavailable, or noisy near the 6 mm tolerance. You may request one "
        "clear-marker reacquisition if the check is unavailable or you are unsure. apply_recovery executes live MuJoCo "
        "and may take up to two minutes; call it exactly once. Use any tool order; inspect what you need; do not invent "
        "an offset you did not observe. Then return a RecoveryDecision with the same action, whether you used the check, "
        "and a short reason."
    )
    agent = Agent(model, system_prompt=system, output_type=RecoveryDecision, tool_timeout=300)

    @agent.tool_plain
    def get_belief_state() -> str:
        """Return bottleneck, residual, WM flags, and allowed actions."""
        return json.dumps({
            "bottleneck_stage": ctx.get("bottleneck_stage"),
            "grounding_residual_mm": ctx.get("grounding_residual_mm"),
            "decision_evidence": ctx.get("decision_evidence"),
            "wm_surprise": (ctx.get("latest_trial") or {}).get("wm_surprise"),
            "allowed_actions": ctx.get("allowed_actions"),
        }, ensure_ascii=False)

    @agent.tool_plain
    def get_telemetry() -> str:
        """Return the latest trial's physical cues and telemetry scalars."""
        latest = ctx.get("latest_trial") or {}
        return json.dumps({"physical_cues": latest.get("physical_cues"), "tele_scalars": latest.get("tele_scalars")}, ensure_ascii=False)

    @agent.tool_plain
    def query_world_model() -> str:
        """Return world-model surprise, drift suspicion, bad-suggestion flags, and cues."""
        latest = ctx.get("latest_trial") or {}
        return json.dumps({
            "decision_evidence": ctx.get("decision_evidence"),
            "wm_surprise": latest.get("wm_surprise"),
            "recent_trial_cues": ctx.get("recent_trial_cues"),
        }, ensure_ascii=False)

    @agent.tool_plain
    def get_history() -> str:
        """Return the last two failed trials' stages and physical cues."""
        return json.dumps(ctx.get("recent_trial_cues"), ensure_ascii=False)

    @agent.tool_plain
    def check_registration() -> str:
        """Return the decision-time independent vertical reference reading."""
        state["check_calls"] += 1
        return json.dumps(ev, ensure_ascii=False)

    @agent.tool_plain
    def request_reacquisition() -> str:
        """Request one clear-marker reacquisition and return the resulting offset reading."""
        state["reacq_calls"] += 1
        if state["reacq_calls"] > 1:
            return json.dumps({"error": "reacquisition budget is one"}, ensure_ascii=False)
        return json.dumps(reacq, ensure_ascii=False)

    @agent.tool_plain
    def fallback_recovery() -> str:
        """Deterministic fallback when no usable reference reading can be obtained."""
        state["fallback_calls"] += 1
        return json.dumps({"action": fallback_action, "rule": "stage_gated_fallback"}, ensure_ascii=False)

    @agent.tool_plain
    def apply_recovery(action: Literal["REALIGN", "REPICK"]) -> str:
        """Execute exactly one recovery action in live MuJoCo and return the actual trace."""
        state["apply_calls"] += 1
        if state["applied"] is not None:
            return json.dumps({"error": "apply_recovery may be called only once"}, ensure_ascii=False)
        state["applied"] = action
        cmd = (
            f"cd {REMOTE_REPO} && PYTHONPATH=\"{REMOTE_PYTHONPATH}\" MUJOCO_GL=egl "
            f"third_party/.venv_autobio/bin/python {REMOTE_SCRIPT} "
            f"--seed {case['seed']} --cause {case['cause']} --action {action}"
        )
        t0 = time.time()
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "webar4070", cmd],
            capture_output=True, text=True, timeout=300,
        )
        elapsed = round(time.time() - t0, 2)
        result = None
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT_JSON "):
                result = json.loads(line[len("RESULT_JSON "):])
        if result is None:
            return json.dumps({
                "error": "live_action_failed",
                "returncode": proc.returncode,
                "stdout": proc.stdout[-2000:],
                "stderr": proc.stderr[-2000:],
                "latency_s": elapsed,
            }, ensure_ascii=False)
        result["ssh_wall_s"] = elapsed
        state["live_results"].append(result)
        return json.dumps(result, ensure_ascii=False)

    return agent, state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=None, help="run one case id, e.g. live_02")
    ap.add_argument("--limit", type=int, default=0, help="limit number of cases (0 = all)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    key = KEY.read_text().strip()
    model = OpenAIChatModel("qwen38", provider=OpenAIProvider(base_url="http://100.64.0.64:8001/v1", api_key=key))
    pairs, free = load_data()
    cases = build_cases(pairs, free)
    if args.case:
        cases = [c for c in cases if c["case_id"] == args.case]
        if not cases:
            raise SystemExit(f"unknown case {args.case}")
    elif args.limit:
        cases = cases[: args.limit]
    system_prompt_path = OUT / "system_prompt.txt"
    system_prompt_path.write_text(
        "You are the recovery operator for a WebAR tube-transfer system. The first two grasp attempts failed. "
        "You have observation and control tools. Goal: choose the correct recovery action and execute it exactly once.\n"
        "- REALIGN: re-project the existing click when the independent registration reference shows a vertical offset "
        "inconsistent with the current mapping.\n"
        "- REPICK: change the grasp target when the registration reference is within tolerance but the click target or "
        "grasp parameters are unsuitable.\n"
        "The decision-time registration check may be unavailable, or noisy near the 6 mm tolerance. You may request one "
        "clear-marker reacquisition if the check is unavailable or you are unsure. apply_recovery executes live MuJoCo "
        "and may take up to two minutes; call it exactly once. Use any tool order; inspect what you need; do not invent "
        "an offset you did not observe. Then return a RecoveryDecision with the same action, whether you used the check, "
        "and a short reason.\n"
    )
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest = {
        "experiment": "live_tool_loop_12scene",
        "started": started,
        "cases": [{k: c[k] for k in ("case_id", "seed", "cause", "note", "oracle", "rule_action", "offline_action")} for c in cases],
        "model": "qwen38 (Qwen3.8-27B)",
        "runtime": {
            "python": platform.python_version(),
            "pydantic_ai": __import__("pydantic_ai").__version__,
        },
        "remote": {
            "host": "webar4070",
            "repo": REMOTE_REPO,
            "script": REMOTE_SCRIPT,
            "data": "/tmp/webar_live12/physical_pairs.jsonl",
        },
        "code_hashes": {
            "run_live_agent.py": sha256_file(Path(__file__)),
            "run_action_once.py": sha256_file(OUT / "run_action_once.py") if (OUT / "run_action_once.py").exists() else None,
        },
        "data_hashes": {
            "recorded_physical_pairs": sha256_file(BASE / "physical_pairs.jsonl"),
            "offline_free48": sha256_file(FREE),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    episodes_path = OUT / "episodes.jsonl"
    if episodes_path.exists():
        episodes_path.unlink()
    rows = []
    for case in cases:
        agent, state = make_agent(model, case)
        t0 = time.time()
        rec = {
            "case_id": case["case_id"],
            "seed": case["seed"],
            "cause": case["cause"],
            "note": case["note"],
            "oracle": case["oracle"],
            "rule_action": case["rule_action"],
            "offline_action": case["offline_action"],
            "evidence": case["evidence"],
            "reacquisition": case["reacquisition"],
        }
        try:
            result = agent.run_sync(
                f"{case['case_id']}. A recovery decision is required. Decide which evidence to inspect, whether to reacquire, and which action to execute. apply_recovery is live MuJoCo and may take up to two minutes."
            )
            rec["output"] = result.output.model_dump()
            rec["action"] = result.output.action
            rec["correct"] = result.output.action == case["oracle"]
            rec["recorded_outcome_for_action"] = case["recorded_outcomes"][result.output.action]
            rec["live_result"] = state["live_results"][0] if state["live_results"] else None
            rec["live_completion"] = bool((rec["live_result"] or {}).get("final_success"))
            rec["live_body"] = bool((rec["live_result"] or {}).get("body_compliant"))
            rec["matches_recorded"] = (
                rec["live_completion"] == rec["recorded_outcome_for_action"]["placement_success"]
                and rec["live_body"] == rec["recorded_outcome_for_action"]["body_compliant"]
            )
            rec["check_calls"] = state["check_calls"]
            rec["reacq_calls"] = state["reacq_calls"]
            rec["fallback_calls"] = state["fallback_calls"]
            rec["apply_calls"] = state["apply_calls"]
            rec["applied_action"] = state["applied"]
            rec["invalid"] = state["applied"] != result.output.action
            rec["tool_calls"] = [
                {"tool": p.tool_name, "args": p.args}
                for m in result.all_messages()
                for p in getattr(m, "parts", [])
                if isinstance(p, ToolCallPart)
            ]
            usage = result.usage
            rec["usage"] = {
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "requests": getattr(usage, "requests", None),
            }
        except Exception as exc:  # noqa: BLE001
            rec["error"] = repr(exc)
            rec["correct"] = False
            rec["live_completion"] = False
            rec["matches_recorded"] = False
        rec["latency_s"] = round(time.time() - t0, 2)
        rows.append(rec)
        with episodes_path.open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps({k: rec.get(k) for k in ("case_id", "seed", "cause", "action", "correct", "live_completion", "matches_recorded", "latency_s", "error")}, ensure_ascii=False), flush=True)
    summary = {
        "n": len(rows),
        "correct": sum(1 for r in rows if r.get("correct")),
        "live_completed": sum(1 for r in rows if r.get("live_completion")),
        "live_body": sum(1 for r in rows if r.get("live_body")),
        "matches_recorded": sum(1 for r in rows if r.get("matches_recorded")),
        "errors": sum(1 for r in rows if r.get("error")),
        "invalid": sum(1 for r in rows if r.get("invalid")),
        "check_calls": sum(r.get("check_calls", 0) for r in rows),
        "reacq_calls": sum(r.get("reacq_calls", 0) for r in rows),
        "fallback_calls": sum(r.get("fallback_calls", 0) for r in rows),
        "apply_calls": sum(r.get("apply_calls", 0) for r in rows),
        "mean_latency_s": round(sum(r.get("latency_s", 0) for r in rows) / max(1, len(rows)), 2),
        "input_tokens": sum((r.get("usage") or {}).get("input_tokens", 0) or 0 for r in rows),
        "output_tokens": sum((r.get("usage") or {}).get("output_tokens", 0) or 0 for r in rows),
    }
    manifest["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest["summary"] = summary
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
