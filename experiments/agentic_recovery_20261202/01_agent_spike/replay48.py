#!/usr/bin/env python3
"""48-scene replay: rule vs Qwen selector vs PydanticAI agent+tools.

The agent operates the recovery loop via tools. `apply_recovery` returns the
recorded action counterfactual from the matched-observation experiment; this is
a replay, not a new MuJoCo run. The agent never sees the fault label or oracle.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

BASE = Path("/home/yimo/Proj/My/VR-webAR/experiments/recovery_action_selection/revision_20261130_observation_matched/heldout")
KEY = Path("/tmp/webar_agent_spike/qwen38.key")
OUT = Path("/tmp/webar_agent_spike/replay48.jsonl")


class RecoveryDecision(BaseModel):
    action: Literal["REALIGN", "REPICK"]
    used_check: bool
    reason: str = Field(description="One or two sentences.")


def load_data():
    pairs = {r["env_seed"]: r for r in map(json.loads, (BASE / "physical_pairs.jsonl").read_text().splitlines())}
    outcomes = {r["env_seed"]: r for r in map(json.loads, (BASE / "policy_outcomes.jsonl").read_text().splitlines())}
    return pairs, outcomes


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


def build_cases(pairs: dict, policy: dict):
    cases = []
    idx = 0
    for seed in sorted(pairs):
        pair = pairs[seed]
        for cause in ("true_drift", "wrong_click"):
            idx += 1
            ep = pair["episodes"][cause]
            ev = dict(ep["diagnostic"]["evidence"])
            if not ev.get("available"):
                if ev.get("visible_marks", 0) < 2:
                    ev["reason"] = "fewer than two visible reference markers"
                elif ev.get("spread_mm", 0) > 12:
                    ev["reason"] = "marker spread exceeds the 12 mm quality gate"
                else:
                    ev["reason"] = "reference reading unavailable"
            outs = {}
            for action in ("REALIGN", "REPICK"):
                tr = ep["continuations"][action]["trace"]
                outs[action] = {
                    "placement_success": bool(tr.get("final_success")),
                    "body_compliant": bool(tr.get("body_compliant_success_12")),
                    "first_success_trial": tr.get("first_success_trial"),
                }
            ctx = pair["decision_input"]
            de = ctx.get("decision_evidence") or {}
            if ev.get("available"):
                rule = "REALIGN" if abs(float(ev["vertical_offset_mm"])) > float(ev.get("tolerance_mm", 6.0)) else "REPICK"
            else:
                high_res = float(ctx.get("grounding_residual_mm") or 0.0) > 2.5
                rule = "REALIGN" if (bool(de.get("world_model_drift_in_last_two")) or (high_res and ctx.get("bottleneck_stage") == "grasp" and not bool(de.get("latest_world_model_bad_suggestion")))) else "REPICK"
            base = policy[seed]["results"][cause]
            cases.append({
                "case_id": f"case_{idx:02d}",
                "seed": seed,
                "cause": cause,
                "context": ctx,
                "evidence": ev,
                "outcomes": outs,
                "oracle": "REALIGN" if cause == "true_drift" else "REPICK",
                "rule_action": rule,
                "rule_check": base["rule_check"],
                "qwen_check": base["qwen_check"],
            })
    return cases


def make_agent(model, case: dict):
    state = {"applied": None, "check_calls": 0, "fallback_calls": 0, "apply_calls": 0, "rejected": 0, "invalid": False}
    ctx = compact_context(case["context"])
    ev = dict(case["evidence"])
    fallback_action = case["rule_action"]

    system = (
        "You are the recovery operator for a WebAR tube-transfer system. The first two grasp attempts failed. "
        "Use the tools in this order: (1) get_recovery_context, (2) check_registration. "
        "If the reading is available, compare its absolute offset with the reported tolerance: REALIGN if it exceeds "
        "tolerance, otherwise REPICK. Do not override an available reading with grasp-failure telemetry. "
        "If the reading is unavailable, call fallback_recovery and execute the action it returns. "
        "Then call apply_recovery exactly once with your chosen action, and return a RecoveryDecision repeating that "
        "action, whether you used the check, and a one-sentence reason."
    )
    agent = Agent(model, system_prompt=system, output_type=RecoveryDecision)

    @agent.tool_plain
    def get_recovery_context() -> str:
        """Return the canonical decision state for the current failure."""
        return json.dumps(ctx, ensure_ascii=False)

    @agent.tool_plain
    def check_registration() -> str:
        """Return the independent vertical reference reading and its availability/quality."""
        state["check_calls"] += 1
        return json.dumps(ev, ensure_ascii=False)

    @agent.tool_plain
    def fallback_recovery() -> str:
        """Deterministic fallback when the registration check is unavailable."""
        state["fallback_calls"] += 1
        if ev.get("available"):
            return json.dumps({"error": "the check is available; use check_registration, not fallback"}, ensure_ascii=False)
        return json.dumps({"action": fallback_action, "rule": "stage_gated_fallback"}, ensure_ascii=False)

    @agent.tool_plain
    def apply_recovery(action: Literal["REALIGN", "REPICK"]) -> str:
        """Execute exactly one recovery action and return the recorded placement outcome."""
        state["apply_calls"] += 1
        if state["applied"] is not None:
            return json.dumps({"error": "apply_recovery may be called only once"}, ensure_ascii=False)
        if not ev.get("available") and action != fallback_action:
            state["rejected"] += 1
            return json.dumps({
                "error": "the check is unavailable; call fallback_recovery and execute its action",
                "fallback_action": fallback_action,
            }, ensure_ascii=False)
        state["applied"] = action
        return json.dumps({"executed_action": action, **case["outcomes"][action]}, ensure_ascii=False)

    return agent, state


def run_case(model, case: dict) -> dict:
    agent, state = make_agent(model, case)
    rec = {
        "case_id": case["case_id"],
        "seed": case["seed"],
        "cause": case["cause"],
        "oracle": case["oracle"],
        "rule_action": case["rule_action"],
        "evidence": case["evidence"],
        "rule_check": case["rule_check"],
        "qwen_check": case["qwen_check"],
    }
    t0 = time.time()
    try:
        result = agent.run_sync(
            f"{case['case_id']}. A recovery decision is required. Start with get_recovery_context, then check_registration."
        )
        rec["output"] = result.output.model_dump()
        rec["action"] = result.output.action
        rec["correct"] = result.output.action == case["oracle"]
        rec["selected_outcome"] = case["outcomes"][result.output.action]
        rec["check_calls"] = state["check_calls"]
        rec["fallback_calls"] = state["fallback_calls"]
        rec["apply_calls"] = state["apply_calls"]
        rec["rejected_fallback"] = state["rejected"]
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
    rec["latency_s"] = round(time.time() - t0, 2)
    return rec


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    agent_correct = sum(1 for r in rows if r.get("correct"))
    agent_completed = sum(1 for r in rows if (r.get("selected_outcome") or {}).get("placement_success"))
    agent_body = sum(1 for r in rows if (r.get("selected_outcome") or {}).get("body_compliant"))
    rule_correct = sum(1 for r in rows if (r.get("rule_check") or {}).get("correct"))
    rule_completed = sum(1 for r in rows if (r.get("rule_check") or {}).get("completed"))
    qwen_correct = sum(1 for r in rows if (r.get("qwen_check") or {}).get("correct"))
    qwen_completed = sum(1 for r in rows if (r.get("qwen_check") or {}).get("completed"))
    return {
        "n": n,
        "agent": {"correct": agent_correct, "completed": agent_completed, "body": agent_body},
        "rule_check": {"correct": rule_correct, "completed": rule_completed},
        "qwen_check": {"correct": qwen_correct, "completed": qwen_completed},
        "errors": sum(1 for r in rows if r.get("error")),
        "invalid": sum(1 for r in rows if r.get("invalid")),
        "check_calls": sum(r.get("check_calls", 0) for r in rows),
        "fallback_calls": sum(r.get("fallback_calls", 0) for r in rows),
        "apply_calls": sum(r.get("apply_calls", 0) for r in rows),
        "mean_latency_s": round(sum(r.get("latency_s", 0) for r in rows) / max(1, n), 2),
        "input_tokens": sum((r.get("usage") or {}).get("input_tokens", 0) or 0 for r in rows),
        "output_tokens": sum((r.get("usage") or {}).get("output_tokens", 0) or 0 for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="limit number of cases (0 = all)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    key = KEY.read_text().strip()
    model = OpenAIChatModel("qwen38", provider=OpenAIProvider(base_url="http://100.64.0.64:8001/v1", api_key=key))
    pairs, policy = load_data()
    cases = build_cases(pairs, policy)
    if args.limit:
        cases = cases[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        args.out.unlink()
    lock = threading.Lock()
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run_case, model, c): c for c in cases}
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                results.append(rec)
                with args.out.open("a") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(json.dumps({k: rec.get(k) for k in ("case_id", "seed", "cause", "action", "correct", "latency_s", "error", "invalid")}, ensure_ascii=False), flush=True)
    summary = summarize(results)
    (args.out.parent / "replay48_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
