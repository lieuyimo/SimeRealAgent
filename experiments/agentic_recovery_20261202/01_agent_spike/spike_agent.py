#!/usr/bin/env python3
"""Five-scene PydanticAI spike for the tool-augmented recovery agent.

This is a *replay* spike: `apply_recovery` returns the recorded counterfactual
outcome for the chosen action from the matched-observation experiment. It tests
PydanticAI + Qwen3.8-27B tool calling, the evidence-check tool, and the
binding-vs-advisory difference. It does not rerun MuJoCo.
"""
from __future__ import annotations

import argparse
import json
import os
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
OUT = Path("/tmp/webar_agent_spike/results.jsonl")

# (case_id, seed, cause); causes are hidden from the agent.
CASES = [
    ("c1", 432, "true_drift"),
    ("c2", 426, "true_drift"),
    ("c3", 431, "wrong_click"),
    ("c4", 433, "wrong_click"),
    ("c5", 437, "true_drift"),
]


class RecoveryDecision(BaseModel):
    action: Literal["REALIGN", "REPICK"]
    used_check: bool
    reason: str = Field(description="One or two sentences.")


def load_pairs() -> dict[int, dict]:
    return {r["env_seed"]: r for r in map(json.loads, (BASE / "physical_pairs.jsonl").read_text().splitlines())}


def build_case(seed: int, cause: str) -> dict:
    pair = load_pairs()[seed]
    ep = pair["episodes"][cause]
    ev = dict(ep["diagnostic"]["evidence"])
    if not ev.get("available"):
        if ev.get("visible_marks", 0) < 2:
            ev["reason"] = "fewer than two visible reference markers"
        elif ev.get("spread_mm", 0) > 12:
            ev["reason"] = "marker spread exceeds the 12 mm quality gate"
        else:
            ev["reason"] = "reference reading unavailable"
    outcomes = {}
    for action in ("REALIGN", "REPICK"):
        tr = ep["continuations"][action]["trace"]
        outcomes[action] = {
            "placement_success": bool(tr.get("final_success")),
            "body_compliant": bool(tr.get("body_compliant_success_12")),
            "first_success_trial": tr.get("first_success_trial"),
            "failed_stage": tr.get("pre_recovery_failed_stages"),
        }
    oracle = "REALIGN" if cause == "true_drift" else "REPICK"
    ctx = pair["decision_input"]
    de = ctx.get("decision_evidence") or {}
    if ev.get("available"):
        rule = "REALIGN" if abs(float(ev["vertical_offset_mm"])) > float(ev.get("tolerance_mm", 6.0)) else "REPICK"
    else:
        high_res = float(ctx.get("grounding_residual_mm") or 0.0) > 2.5
        rule = "REALIGN" if (bool(de.get("world_model_drift_in_last_two")) or (high_res and ctx.get("bottleneck_stage") == "grasp" and not bool(de.get("latest_world_model_bad_suggestion")))) else "REPICK"
    return {
        "case_id": None,
        "seed": seed,
        "cause": cause,
        "context": ctx,
        "evidence": ev,
        "outcomes": outcomes,
        "oracle": oracle,
        "rule_action": rule,
    }


def compact_context(ctx: dict) -> dict:
    """Keep the decision input small enough for the prompt but preserve evidence."""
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


def make_agent(model, case: dict, variant: str):
    state = {"applied": None, "check_calls": 0, "apply_calls": 0}
    c = compact_context(case["context"])
    ev = dict(case["evidence"])
    if variant == "binding" and ev.get("available"):
        ev["recommended_action"] = "REALIGN" if abs(float(ev["vertical_offset_mm"])) > float(ev.get("tolerance_mm", 6.0)) else "REPICK"

    system = (
        "You are the recovery operator for a WebAR tube-transfer system. The first two grasp attempts failed. "
        "Use the tools in this order: (1) get_recovery_context to inspect the decision state, "
        "(2) check_registration for the independent vertical reference reading, (3) apply_recovery exactly once "
        "with REALIGN or REPICK. The independent registration check is primary evidence: do not override an "
        "available reading with grasp-failure telemetry. If the reading is available, compare its absolute "
        "offset with the reported tolerance; REALIGN if it exceeds tolerance, otherwise REPICK. If the reading "
        "is unavailable, fall back to the telemetry and explain. After apply_recovery, return a RecoveryDecision "
        "that repeats the executed action, whether you used the check, and a one-sentence reason."
    )
    if variant == "binding":
        system += " For an available reading, the check returns recommended_action; follow it."

    agent = Agent(model, system_prompt=system, output_type=RecoveryDecision)

    @agent.tool_plain
    def get_recovery_context() -> str:
        """Return the canonical decision state for the current failure."""
        return json.dumps(c, ensure_ascii=False)

    @agent.tool_plain
    def check_registration() -> str:
        """Return the independent vertical reference reading and its quality/availability."""
        state["check_calls"] += 1
        return json.dumps(ev, ensure_ascii=False)

    @agent.tool_plain
    def apply_recovery(action: Literal["REALIGN", "REPICK"]) -> str:
        """Execute exactly one recovery action and return the recorded placement outcome."""
        state["apply_calls"] += 1
        if state["apply_calls"] > 1:
            return json.dumps({"error": "apply_recovery may be called only once"}, ensure_ascii=False)
        state["applied"] = action
        return json.dumps({"executed_action": action, **case["outcomes"][action]}, ensure_ascii=False)

    return agent, state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default=None, help="case id, e.g. c3")
    ap.add_argument("--variant", choices=("advisory", "binding"), default="advisory")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    key = KEY.read_text().strip()
    model = OpenAIChatModel(
        "qwen38",
        provider=OpenAIProvider(base_url="http://100.64.0.64:8001/v1", api_key=key),
    )
    pairs = load_pairs()
    selected = [c for c in CASES if args.case is None or c[0] == args.case]
    if not selected:
        raise SystemExit(f"unknown case {args.case}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as fh:
        for case_id, seed, cause in selected:
            case = build_case(seed, cause)
            case["case_id"] = case_id
            agent, state = make_agent(model, case, args.variant)
            prompt = (
                f"Case {case_id}. A recovery decision is required. Start by calling get_recovery_context, "
                "then check_registration, then apply_recovery exactly once. Do not guess the registration offset."
            )
            t0 = time.time()
            rec = {
                "case_id": case_id,
                "variant": args.variant,
                "seed": seed,
                "cause": cause,
                "oracle": case["oracle"],
                "rule_action": case["rule_action"],
                "evidence": case["evidence"],
                "outcomes": case["outcomes"],
            }
            try:
                result = agent.run_sync(prompt)
                rec["output"] = result.output.model_dump()
                rec["action"] = result.output.action
                rec["correct"] = result.output.action == case["oracle"]
                rec["selected_outcome"] = case["outcomes"][result.output.action]
                rec["check_calls"] = state["check_calls"]
                rec["apply_calls"] = state["apply_calls"]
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
            rec["latency_s"] = round(time.time() - t0, 2)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(json.dumps({k: rec.get(k) for k in ("case_id", "variant", "action", "correct", "check_calls", "apply_calls", "latency_s", "error")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
