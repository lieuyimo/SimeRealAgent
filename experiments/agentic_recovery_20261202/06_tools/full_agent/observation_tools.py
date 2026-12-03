#!/usr/bin/env python3
"""Matched-observation case loader for the full-tool agent smoke.

The observation, evidence-control and recovery tools replay a single held-out
case from the matched-observation experiment.  Nothing here is a new physical
measurement:

* ``check_registration`` returns the recorded decision-time diagnostic reading.
* ``request_reacquisition`` returns the recorded clear-marker reacquisition.
* ``apply_recovery`` returns the recorded counterfactual continuation outcome.

The data path can be overridden with ``WEBAR_OBS_BASE``.  The loader is pure
standard library so it imports cleanly in the PydanticAI venv.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

DEFAULT_OBS_BASE = Path(
    os.environ.get("WEBAR_OBS_BASE")
    or "/home/yimo/Proj/My/VR-webAR/experiments/recovery_action_selection/"
    "revision_20261130_observation_matched/heldout"
)

CAUSES = ("true_drift", "wrong_click")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"matched-observation file not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compact_context(ctx: dict[str, Any]) -> dict[str, Any]:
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
            {"t": row.get("t"), "failed_stage": row.get("failed_stage"), "physical_cues": row.get("physical_cues")}
            for row in recent[-2:]
        ],
    }


def _evidence_with_reason(evidence: dict[str, Any]) -> dict[str, Any]:
    ev = dict(evidence or {})
    if not ev.get("available"):
        visible = int(ev.get("visible_marks", 0) or 0)
        spread = float(ev.get("spread_mm", 0.0) or 0.0)
        if visible < 2:
            ev["reason"] = "fewer than two visible reference markers"
        elif spread > 12:
            ev["reason"] = "marker spread exceeds the 12 mm quality gate"
        else:
            ev["reason"] = "reference reading unavailable"
    return ev


@dataclass
class ObservationCase:
    case_id: str
    seed: int
    cause: str
    stratum: str | None
    intended_mm: float | None
    scene_variant: str | None
    context: dict[str, Any]
    evidence: dict[str, Any]
    reacquisition: dict[str, Any]
    outcomes: dict[str, dict[str, Any]]
    oracle: Literal["REALIGN", "REPICK"]
    rule_action: Literal["REALIGN", "REPICK"]
    provenance: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, seed: int, cause: str, base: Path | None = None) -> "ObservationCase":
        if cause not in CAUSES:
            raise ValueError(f"cause must be one of {list(CAUSES)}, got {cause!r}")
        base = Path(base or DEFAULT_OBS_BASE)
        pairs = {row["env_seed"]: row for row in _load_jsonl(base / "physical_pairs.jsonl")}
        if int(seed) not in pairs:
            raise KeyError(f"env_seed {seed} not found in {base / 'physical_pairs.jsonl'}; available={sorted(pairs)[:5]}...")
        pair = pairs[int(seed)]
        episode = pair["episodes"][cause]
        ev = _evidence_with_reason(episode["diagnostic"]["evidence"])
        reacq = dict(episode["execution_calibration"]["evidence"])
        reacq["source"] = "clear_marker_reacquisition_replay"
        reacq["recorded"] = True
        reacq["new_measurement"] = False
        outcomes: dict[str, dict[str, Any]] = {}
        for action in ("REALIGN", "REPICK"):
            trace = episode["continuations"][action]["trace"]
            outcomes[action] = {
                "placement_success": bool(trace.get("final_success")),
                "body_compliant": bool(trace.get("body_compliant_success_12")),
                "first_success_trial": trace.get("first_success_trial"),
                "failed_stage": trace.get("failed_stage"),
                "recorded_counterfactual": True,
                "new_physical_execution": False,
            }
        ctx = compact_context(pair["decision_input"])
        de = ctx.get("decision_evidence") or {}
        high_res = float(ctx.get("grounding_residual_mm") or 0.0) > 2.5
        if ev.get("available"):
            rule = (
                "REALIGN"
                if abs(float(ev.get("vertical_offset_mm") or 0.0)) > float(ev.get("tolerance_mm", 6.0))
                else "REPICK"
            )
        else:
            rule = (
                "REALIGN"
                if (
                    bool(de.get("world_model_drift_in_last_two"))
                    or (
                        high_res
                        and ctx.get("bottleneck_stage") == "grasp"
                        and not bool(de.get("latest_world_model_bad_suggestion"))
                    )
                )
                else "REPICK"
            )
        return cls(
            case_id=f"obs_{int(seed)}_{cause}",
            seed=int(seed),
            cause=cause,
            stratum=pair.get("stratum"),
            intended_mm=pair.get("intended_mm"),
            scene_variant=(pair.get("physical_scene") or {}).get("variant"),
            context=ctx,
            evidence=ev,
            reacquisition=reacq,
            outcomes=outcomes,
            oracle="REALIGN" if cause == "true_drift" else "REPICK",
            rule_action=rule,
            provenance={
                "source": "recorded matched-observation held-out case",
                "base": str(base),
                "files": ["physical_pairs.jsonl", "policy_outcomes.jsonl"],
                "note": (
                    "Observation/evidence/recovery values are replays of recorded measurements "
                    "and recorded counterfactual continuations, not new physical runs."
                ),
            },
        )

    # -- observation tools -------------------------------------------------

    def belief_state(self) -> dict[str, Any]:
        latest = self.context.get("latest_trial") or {}
        return {
            "ok": True,
            "tool": "get_belief_state",
            "provenance": self.provenance["note"],
            "case_id": self.case_id,
            "bottleneck_stage": self.context.get("bottleneck_stage"),
            "grounding_residual_mm": self.context.get("grounding_residual_mm"),
            "decision_evidence": self.context.get("decision_evidence"),
            "wm_surprise": latest.get("wm_surprise"),
            "allowed_actions": self.context.get("allowed_actions"),
            "allowed_actions_note": (
                "Original decision-time action set. The recovery tool also accepts the "
                "recorded REPICK counterfactual used by the matched-observation analysis."
            ),
            "spoken_feedback": self.context.get("spoken_feedback"),
        }

    def telemetry(self) -> dict[str, Any]:
        latest = self.context.get("latest_trial") or {}
        return {
            "ok": True,
            "tool": "get_telemetry",
            "case_id": self.case_id,
            "physical_cues": latest.get("physical_cues"),
            "tele_scalars": latest.get("tele_scalars"),
            "latest_trial": {
                key: latest.get(key)
                for key in ("success", "failed_stage", "executed")
            },
        }

    def world_model(self) -> dict[str, Any]:
        latest = self.context.get("latest_trial") or {}
        return {
            "ok": True,
            "tool": "query_world_model",
            "case_id": self.case_id,
            "decision_evidence": self.context.get("decision_evidence"),
            "wm_surprise": latest.get("wm_surprise"),
            "recent_trial_cues": self.context.get("recent_trial_cues"),
        }

    def history(self) -> dict[str, Any]:
        return {
            "ok": True,
            "tool": "get_history",
            "case_id": self.case_id,
            "recent_trial_cues": self.context.get("recent_trial_cues"),
        }

    def check_registration(self) -> dict[str, Any]:
        ev = dict(self.evidence)
        ev.update(
            {
                "ok": True,
                "tool": "check_registration",
                "case_id": self.case_id,
                "source": "matched_observation_recorded_diagnostic",
                "recorded": True,
                "new_measurement": False,
            }
        )
        if ev.get("available") and ev.get("vertical_offset_mm") is not None:
            tolerance = float(ev.get("tolerance_mm", 6.0))
            ev["abs_vertical_offset_mm"] = round(abs(float(ev["vertical_offset_mm"])), 6)
            ev["within_tolerance"] = bool(abs(float(ev["vertical_offset_mm"])) <= tolerance)
        return ev

    def request_reacquisition(self) -> dict[str, Any]:
        return {
            "ok": True,
            "tool": "request_reacquisition",
            "case_id": self.case_id,
            **self.reacquisition,
        }

    def fallback_recovery(self) -> dict[str, Any]:
        return {
            "ok": True,
            "tool": "fallback_recovery",
            "case_id": self.case_id,
            "action": self.rule_action,
            "rule": "stage_gated_fallback_from_recorded_evidence",
            "note": "Deterministic fallback; it does not use a fresh measurement.",
        }

    def apply_recovery(self, action: str) -> dict[str, Any]:
        action = str(action)
        if action not in self.outcomes:
            return {"ok": False, "tool": "apply_recovery", "error": f"unsupported action {action!r}"}
        return {
            "ok": True,
            "tool": "apply_recovery",
            "case_id": self.case_id,
            "executed_action": action,
            "oracle_action": self.oracle,
            "correct_action": action == self.oracle,
            **self.outcomes[action],
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "seed": self.seed,
            "cause": self.cause,
            "stratum": self.stratum,
            "intended_mm": self.intended_mm,
            "scene_variant": self.scene_variant,
            "oracle_action": self.oracle,
            "rule_action": self.rule_action,
            "evidence": self.evidence,
            "reacquisition": self.reacquisition,
            "outcomes": self.outcomes,
            "provenance": self.provenance,
        }
