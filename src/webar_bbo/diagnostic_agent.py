"""Telemetry-grounded diagnostic agentic policy over MuJoCo BBO rollouts."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

from webar_bbo.protocol import (
    PARAM_BOUNDS,
    PARAM_NAMES,
    SkillEvalResult,
    SkillParams,
    StageName,
)


FORBIDDEN_ORACLE_FIELDS = frozenset(
    {
        "is_drifted",
        "is_good_suggestion",
        "is_false_positive",
        "is_false_negative",
    }
)

DIAGNOSIS_CODES = (
    "SPATIAL_MISS_AIR_GRASP",
    "SPATIAL_COLLISION_APPROACH",
    "GRIP_SLIP_OR_DROP",
    "LIFT_SPEED_OR_SAG",
    "BARRIER_CLEARANCE_COLLISION",
    "TRANSPORT_SHEAR_TO_INSERT_MISS",
    "INSERT_RELEASE_MISALIGN_OR_SPEED",
    "MIXED_PARAMETER_EXPLORATION",
)

DIAGNOSTIC_ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "physical_diagnosis",
        "action",
        "target_stage",
        "bound_adjustments",
        "focus_params",
        "anchor_mode",
        "rationale",
    ],
    "properties": {
        "physical_diagnosis": {
            "type": "string",
            "enum": list(DIAGNOSIS_CODES),
        },
        "action": {
            "type": "string",
            "enum": ["REALIGN", "REPICK", "REFINE_BO_REGION", "EXPLORE"],
        },
        "target_stage": {
            "type": "string",
            "enum": ["none", "grasp", "lift", "transport", "insert"],
        },
        "bound_adjustments": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["param", "low", "high"],
                "properties": {
                    "param": {"type": "string", "enum": list(PARAM_NAMES)},
                    "low": {"type": "number"},
                    "high": {"type": "number"},
                },
            },
        },
        "focus_params": {
            "type": "array",
            "maxItems": 4,
            "items": {"type": "string", "enum": list(PARAM_NAMES)},
        },
        "anchor_mode": {
            "type": "string",
            "enum": ["keep_current", "farthest_from_failure", "best_stage_progress"],
        },
        "rationale": {"type": "string"},
    },
}


def build_action_schema(state: dict[str, Any]) -> dict[str, Any]:
    """Build per-call strict JSON Schema restricting action and target_stage enums."""
    schema = copy.deepcopy(DIAGNOSTIC_ACTION_SCHEMA)
    allowed_actions = list(dict.fromkeys(str(a) for a in (state.get("allowed_actions") or ["EXPLORE"])))
    schema["properties"]["action"]["enum"] = allowed_actions
    if "REPICK" in allowed_actions:
        allowed_stages = ["none", *[str(s) for s in (state.get("allowed_repick_stages") or [])]]
        schema["properties"]["target_stage"]["enum"] = list(dict.fromkeys(allowed_stages))
    else:
        schema["properties"]["target_stage"]["enum"] = ["none"]
    return schema


DIAGNOSTIC_SYSTEM_PROMPT = """You are a robotics contact-physics diagnostic agent steering a 7D Bayesian Optimization controller (AutoBio centrifuge tube transfer: grasp -> lift -> transport -> insert).

You receive:
- `grounding_residual_mm` (noisy E_ground estimate from AR registration, can suffer false positives >2.5mm or false negatives <=2.5mm)
- `remaining_rollouts`, `remaining_queries`, `allowed_actions`, `allowed_repick_stages`, `active_bounds`
- `latest_trial`: the immediately preceding rollout (`op`, `success`, `failed_stage`, `params`, `physical_cues`)
- `last_human_op`: result of the most recent human intervention (`realign` or `repick:<stage>`), or null
- `same_stage_repick_failed`: observable boolean (`true` iff `last_human_op` was `repick:<stage>` and failed at that exact same `<stage>`)
- `best_grasp_params`: parameters from the most recent trial with grip_N >= 30 N (if any)
- `recent_rollouts`: rollouts since `last_human_op` (do NOT confuse pre-intervention failures with post-intervention failures)

STRICT CONSTRAINTS:
- Pick `action` strictly from `allowed_actions`. NEVER output an action outside `allowed_actions`.
- When `action == "REPICK"`, pick `target_stage` strictly from `allowed_repick_stages`. For all other actions, set `target_stage="none"`.
- Set `bound_adjustments=[]` when `action` is `REALIGN`, `REPICK`, or `EXPLORE`.

Post-intervention arbitration (`REALIGN` vs `REPICK` — evaluate STRICTLY in priority order 1 -> 4):
1. HIGHEST PRIORITY — Post-`REPICK` Same-Stage Failure (FN Drift Falsification): If `"REALIGN"` is in `allowed_actions` AND `same_stage_repick_failed` is `true`: spatial registration drift is falsified by same-stage post-repick failure (even if `grounding_residual_mm <= 2.5` or `SOLID_GRASP_AND_LIFT` appeared) -> IMMEDIATELY choose `REALIGN`!
2. Otherwise — Aligned Grasp Proof: If Rule 1 does NOT apply and `latest_trial` shows `SOLID_GRASP_AND_LIFT` or `GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW` (`grip_N >= 30 N`): do NOT choose `REALIGN`; choose `REPICK` on the causal failing stage (`transport` for `BARRIER_COLLISION` / `GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW`; `lift` for `IN_HAND_LIFT_SLIP`/`LIFT_VELOCITY_SPIKE`/`TRANSPORT_SHEAR_SLIP_BEFORE_INSERT`).
3. High Residual + No Contact: If `"REALIGN"` is allowed AND `grounding_residual_mm > 2.5` AND `latest_trial` lacks `grip_N >= 30 N`: choose `REALIGN`.
4. Low Residual Initial Failure: Otherwise choose `REPICK` on the causal stage first (`grasp` for air-grasp/approach collision; `transport` for barrier hit or lift-height-too-low; `lift` for slip/shear/vz).

Causal stage attribution for `REPICK`:
- When `last_human_op` is `null`: inspect ALL `recent_rollouts` and `bottleneck_stage` — if ANY rollout in `recent_rollouts` has `BARRIER_COLLISION` and `"transport"` is in `allowed_repick_stages`, choose `REPICK(transport)` FIRST!
- NEVER choose `REPICK(insert)` unless `latest_trial.failed_stage == "insert"`.
- On `insert` failures in `latest_trial`:
  - If `BARRIER_COLLISION` or `GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW`: choose `REPICK(transport)`.
  - If barrier contact is 0 AND `TRANSPORT_SHEAR_SLIP_BEFORE_INSERT` (`trans_gt > 55 N` or `trans_end_slip_mm > 6 mm` or `trans_horiz_err_mm > 5 mm`): prefer `REPICK(lift)` or `REPICK(grasp)`, NOT `REPICK(insert)`.
  - Choose `REPICK(insert)` ONLY when transport arrived cleanly (`trans_horiz_err_mm < 4 mm`, `trans_end_slip_mm < 6 mm`, `barrier_N == 0`).

Tier-2 `REFINE_BO_REGION` vs `EXPLORE` (0 human cost):
- If `latest_trial` shows `BARRIER_COLLISION` or `GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW`: set `physical_diagnosis="BARRIER_CLEARANCE_COLLISION"`, raise `pre_place_height` to `[0.175, 0.220]`, AND inspect `active_bounds` vs `best_grasp_params`: if `active_bounds` locks out that proven grasp (e.g. `grasp_height` min >= 0.130 or `grip_width` > 0.024), ALSO include `grasp_height: [0.098, 0.125]` and `grip_width: [0.012, 0.022]` so GP does not drift back into air-grasp!
- If `latest_trial` shows `TRANSPORT_SHEAR_SLIP_BEFORE_INSERT` (with `barrier_N == 0`): tighten `lift_speed` to `[0.05, 0.11]` and `grip_width` to `[0.012, 0.018]` (keep `pre_place_height` `[0.180, 0.220]`; add `release_height` `[0.002, 0.010]` if `INSERT_DROP_BOUNCE`).
- If `active_bounds` already covers the causal working region and no barrier/clearance/shear/air-grasp mismatch remains: choose `EXPLORE` so Stage-GP explores without bound churn.

Be decisive and physically grounded. Keep rationale concise (one sentence, <= 25 words). Respond ONLY with the JSON object matching the schema."""


def assert_no_oracle_leak(payload: Any, path: str = "root") -> None:
    """Recursively verify hidden oracle ground-truth labels never enter policy inputs."""
    if isinstance(payload, dict):
        for key, val in payload.items():
            if str(key) in FORBIDDEN_ORACLE_FIELDS:
                raise AssertionError(
                    f"Oracle ground-truth field '{key}' leaked into policy state at {path}.{key}"
                )
            assert_no_oracle_leak(val, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            assert_no_oracle_leak(item, f"{path}[{idx}]")


def resolve_qwen_api_key(explicit_key: str | None = None) -> str:
    """Resolve remote OpenAI-compatible API key from arg, env, or ~/.config/webar-bbo/qwen38.key."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    for env_name in ("WEBAR_LLM_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    key_path = Path.home() / ".config" / "webar-bbo" / "qwen38.key"
    if key_path.is_file():
        val = key_path.read_text(encoding="utf-8").strip()
        if val:
            return val
    return ""


def apply_bound_overrides(
    base_bounds: dict[str, tuple[float, float]] | None,
    adjustments: Sequence[dict[str, Any]],
    min_width_frac: float = 0.12,
) -> dict[str, tuple[float, float]]:
    """Safely clamp LLM-proposed parameter bounds inside global PARAM_BOUNDS with >=12% span."""
    out: dict[str, tuple[float, float]] = {
        p: (
            tuple(base_bounds[p])
            if base_bounds and p in base_bounds
            else tuple(PARAM_BOUNDS[p])
        )
        for p in PARAM_NAMES
    }
    for adj in adjustments:
        if not isinstance(adj, dict):
            continue
        pname = str(adj.get("param", ""))
        if pname not in PARAM_BOUNDS:
            continue
        try:
            lo = float(adj["low"])
            hi = float(adj["high"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(lo) and math.isfinite(hi)):
            continue
        if lo > hi:
            lo, hi = hi, lo
        glo, ghi = PARAM_BOUNDS[pname]
        gspan = ghi - glo
        min_w = min_width_frac * gspan
        lo = max(glo, min(ghi, lo))
        hi = max(glo, min(ghi, hi))
        if hi - lo < min_w:
            mid = 0.5 * (lo + hi)
            lo = mid - 0.5 * min_w
            hi = mid + 0.5 * min_w
            if lo < glo:
                lo = glo
                hi = min(ghi, glo + min_w)
            if hi > ghi:
                hi = ghi
                lo = max(glo, ghi - min_w)
        out[pname] = (round(lo, 6), round(hi, 6))
    return out


def select_farthest_anchor(
    failed_points_u: Sequence[Sequence[float]],
    bounds_dict: dict[str, tuple[float, float]],
    rng: random.Random,
    n_probe: int = 128,
) -> list[float]:
    """Select a point inside active bounds maximizing minimum L2 distance to failed points."""
    u_bounds: list[tuple[float, float]] = []
    for pname in PARAM_NAMES:
        glo, ghi = PARAM_BOUNDS[pname]
        blo, bhi = bounds_dict.get(pname, (glo, ghi))
        u_lo = max(0.0, min(1.0, (blo - glo) / (ghi - glo)))
        u_hi = max(u_lo, min(1.0, (bhi - glo) / (ghi - glo)))
        u_bounds.append((u_lo, u_hi))

    center = [0.5 * (lo + hi) for lo, hi in u_bounds]
    if not failed_points_u:
        return center

    best_u = center
    best_min_d2 = -1.0
    for idx in range(max(1, n_probe)):
        cand = (
            center
            if idx == 0
            else [lo + (hi - lo) * rng.random() for lo, hi in u_bounds]
        )
        min_d2 = min(
            sum((cand[j] - fp[j]) ** 2 for j in range(len(PARAM_NAMES)))
            for fp in failed_points_u
        )
        if min_d2 > best_min_d2:
            best_min_d2 = min_d2
            best_u = cand
    return best_u


def extract_physical_cues(
    failed_stage: str | None,
    telemetry: dict[str, Any] | None,
) -> list[str]:
    """Derive purely observational physics cues (never action rules or oracle flags)."""
    if not telemetry or telemetry.get("runtime_error"):
        return ["TELEMETRY_UNAVAILABLE"]
    scalars = telemetry.get("scalars") or {}
    peaks = telemetry.get("stage_peaks") or {}
    lift_p = peaks.get("lift") or {}
    grasp_p = peaks.get("grasp") or {}
    trans_p = peaks.get("transport") or {}
    ins_p = peaks.get("insert") or {}

    cues: list[str] = []
    app_z_err = scalars.get("app_z_err_mm")
    app_disp = scalars.get("app_disp_mm")
    if app_z_err is not None and float(app_z_err) >= 6.0:
        cues.append(f"APPROACH_Z_ERR_HIGH:{app_z_err}mm")
    if app_disp is not None and float(app_disp) >= 5.0:
        cues.append(f"APPROACH_DISPLACED_TUBE:{app_disp}mm")
    grasp_rack = float(grasp_p.get("peak_rack_contact_N", 0.0))
    if grasp_rack >= 10.0:
        cues.append(f"GRASP_RACK_CONTACT:{grasp_rack}N")

    lift_gn = float(lift_p.get("peak_gripper_normal_N", 0.0))
    lift_rise = scalars.get("lift_rise_mm")
    air_grasp = lift_rise is not None and lift_gn < 5.0 and float(lift_rise) < 5.0
    if air_grasp:
        cues.append(
            f"NO_GRIP_CONTACT_AIR_GRASP:grip_N={lift_gn}N,lift_rise={lift_rise}mm"
        )
    elif lift_rise is not None and lift_gn >= 30.0 and float(lift_rise) >= 62.0:
        cues.append(
            f"SOLID_GRASP_AND_LIFT:grip_N={lift_gn}N,lift_rise={lift_rise}mm"
        )
    elif lift_rise is not None and lift_gn >= 30.0 and float(lift_rise) >= 20.0:
        cues.append(
            f"GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW:grip_N={lift_gn}N,lift_rise={lift_rise}mm(<62mm_min)"
        )
    lift_slip = scalars.get("lift_in_hand_slip_mm")
    if not air_grasp and lift_slip is not None and float(lift_slip) >= 4.0:
        cues.append(f"IN_HAND_LIFT_SLIP:{lift_slip}mm")
    lift_vz = scalars.get("max_lift_vz")
    if lift_vz is not None and float(lift_vz) >= 0.35:
        cues.append(f"LIFT_VELOCITY_SPIKE:{lift_vz}mps")

    barrier_n = float(trans_p.get("peak_barrier_contact_N", 0.0))
    if barrier_n > 0.5:
        cues.append(f"BARRIER_COLLISION:{barrier_n}N")
    trans_gt = float(trans_p.get("peak_gripper_tangent_N", 0.0))
    trans_slip = scalars.get("trans_end_slip_mm")
    trans_herr = scalars.get("trans_horiz_err_mm")
    if failed_stage == "insert" and (
        (trans_slip is not None and float(trans_slip) >= 6.0)
        or trans_gt >= 55.0
        or (trans_herr is not None and float(trans_herr) >= 5.0)
    ):
        cues.append(
            "TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:"
            f"trans_gt={trans_gt}N,trans_slip={trans_slip}mm,trans_herr={trans_herr}mm"
        )
    ins_rack = float(ins_p.get("peak_rack_contact_N", 0.0))
    if ins_rack >= 10.0:
        cues.append(f"INSERT_RACK_FUNNEL_CONTACT:{ins_rack}N")
    ins_drop_vz = scalars.get("max_drop_vz")
    if ins_drop_vz is not None and float(ins_drop_vz) >= 0.25:
        cues.append(f"INSERT_DROP_BOUNCE:{ins_drop_vz}mps")
    return cues or ["NOMINAL_TELEMETRY"]


def summarize_trial_for_agent(
    *,
    trial_index: int,
    action_taken: str,
    recovery_op: str | None,
    params: SkillParams,
    res: SkillEvalResult,
    telemetry: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build compact prompt-friendly trial record with parameters, margins, and 50 Hz cues."""
    failed = res.failed_stage.value if res.failed_stage is not None else None
    peaks = (telemetry or {}).get("stage_peaks") or {}
    scalars = (telemetry or {}).get("scalars") or {}
    compact_peaks = {
        st: {
            "gN": round(float(val.get("peak_gripper_normal_N", 0.0)), 1),
            "gT": round(float(val.get("peak_gripper_tangent_N", 0.0)), 1),
            "barN": round(float(val.get("peak_barrier_contact_N", 0.0)), 1),
            "rackN": round(float(val.get("peak_rack_contact_N", 0.0)), 1),
            "slip_mm": round(float(val.get("max_slip_mm", 0.0)), 2),
        }
        for st, val in peaks.items()
        if float(val.get("samples", 0.0)) > 0.0
    }
    return {
        "t": int(trial_index),
        "op": recovery_op or action_taken,
        "success": bool(res.success),
        "failed_stage": failed,
        "executed": [s.value for s in res.executed_stages],
        "obj": round(float(res.objective_score), 4),
        "margins": {k.value: round(float(v), 3) for k, v in res.stage_margins.items()},
        "params": {k: round(float(v), 4) for k, v in params.to_dict().items()},
        "tele_scalars": scalars,
        "tele_stage_peaks": compact_peaks,
        "physical_cues": extract_physical_cues(failed, telemetry),
    }


def _heuristic_fallback_decision(
    state: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    allowed = list(state.get("allowed_actions") or ["EXPLORE"])
    res_mm = float(state.get("grounding_residual_mm") or 0.0)
    repick_stages = list(state.get("allowed_repick_stages") or [])
    bottleneck = str(state.get("bottleneck_stage", "grasp"))
    recent = list(state.get("recent_rollouts") or [])
    latest = state.get("latest_trial") or (recent[-1] if recent else None)
    latest_cues = list((latest or {}).get("physical_cues") or [])
    last_op = state.get("last_human_op") or {}
    last_op_name = str(last_op.get("op", ""))

    air_grasp = any("NO_GRIP_CONTACT_AIR_GRASP" in c for c in latest_cues)
    solid_or_gripped = any(
        "SOLID_GRASP_AND_LIFT" in c or "GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW" in c
        for c in latest_cues
    )
    barrier_or_low_lift = any(
        "BARRIER_COLLISION" in c or "GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW" in c
        for c in latest_cues
    )
    fn_falsified = (
        res_mm <= 2.5
        and last_op_name.startswith("repick:")
        and not last_op.get("success", False)
        and (
            (last_op_name == "repick:grasp" and any("NO_GRIP_CONTACT_AIR_GRASP" in c for c in last_op.get("physical_cues", [])))
            or (
                last_op_name == "repick:transport"
                and any(
                    "BARRIER_COLLISION" in c or "GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW" in c
                    for c in last_op.get("physical_cues", [])
                )
            )
        )
    )

    action = "EXPLORE"
    target_stage = "none"
    diag = "MIXED_PARAMETER_EXPLORATION"
    adjustments: list[dict[str, Any]] = []
    focus: list[str] = []
    anchor_mode = "keep_current"

    if "REALIGN" in allowed and (fn_falsified or (res_mm > 2.5 and not solid_or_gripped)):
        action = "REALIGN"
        diag = "SPATIAL_MISS_AIR_GRASP" if air_grasp else "SPATIAL_COLLISION_APPROACH"
    elif "REPICK" in allowed and repick_stages:
        action = "REPICK"
        if barrier_or_low_lift and "transport" in repick_stages:
            target_stage = "transport"
            diag = "BARRIER_CLEARANCE_COLLISION"
        elif bottleneck in repick_stages:
            target_stage = bottleneck
        else:
            target_stage = repick_stages[0]
    elif "REFINE_BO_REGION" in allowed:
        action = "REFINE_BO_REGION"
        anchor_mode = "farthest_from_failure" if recent and all(not r.get("success") for r in recent[-2:]) else "best_stage_progress"
        if barrier_or_low_lift:
            diag = "BARRIER_CLEARANCE_COLLISION"
            focus = ["pre_place_height", "grasp_height", "grip_width"]
            adjustments = [{"param": "pre_place_height", "low": 0.175, "high": 0.220}]
            if state.get("best_grasp_params") is not None:
                adjustments.extend(
                    [
                        {"param": "grasp_height", "low": 0.098, "high": 0.125},
                        {"param": "grip_width", "low": 0.012, "high": 0.022},
                    ]
                )

    return {
        "physical_diagnosis": diag,
        "action": action,
        "target_stage": target_stage,
        "bound_adjustments": adjustments,
        "focus_params": focus,
        "anchor_mode": anchor_mode,
        "rationale": f"fallback:{reason}",
        "_used_fallback": True,
        "_fallback_reason": reason,
    }


class DiagnosticAgenticPolicy:
    """OpenAI-compatible strict-schema LLM diagnostic policy with safety & telemetry logging."""

    def __init__(
        self,
        *,
        base_urls: Sequence[str] = (
            "http://100.64.0.64:8001/v1",
            "http://100.64.0.6:8001/v1",
        ),
        model: str = "qwen38",
        api_key: str | None = None,
        seed: int = 701,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_sec: float = 120.0,
        disable_thinking: bool = True,
        transport: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]] | None = None,
    ) -> None:
        self.base_urls = [u.rstrip("/") for u in base_urls if u.strip()]
        if not self.base_urls:
            raise ValueError("At least one OpenAI-compatible base_url is required.")
        self.model = model
        self.api_key = resolve_qwen_api_key(api_key)
        self.seed = int(seed)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_sec = float(timeout_sec)
        self.disable_thinking = bool(disable_thinking)
        self._transport = transport

        self.calls = 0
        self.fallback_count = 0
        self.api_error_count = 0
        self.downgrade_count = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.trace: list[dict[str, Any]] = []

    def _headers(self) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        return hdrs

    def _http_post_json(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(url, body, self._headers(), self.timeout_sec)
        data = json.dumps(body, ensure_ascii=True).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=self._headers(), method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def preflight(self) -> dict[str, Any]:
        """Verify live server accepts both Tier-1 and Tier-2 dynamic constrained schemas cleanly."""
        tier1_state = {
            "trial_index": 5,
            "remaining_rollouts": 8,
            "remaining_queries": 1,
            "grounding_residual_mm": 2.1,
            "bottleneck_stage": "transport",
            "has_feasible_candidate": False,
            "allowed_actions": ["REALIGN", "REPICK"],
            "allowed_repick_stages": ["grasp", "lift", "insert"],
            "active_bounds": {p: list(PARAM_BOUNDS[p]) for p in PARAM_NAMES},
            "latest_trial": {
                "t": 4,
                "op": "repick:transport",
                "success": False,
                "failed_stage": "transport",
                "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=65N,lift_rise=133mm", "BARRIER_COLLISION:14.5N"],
            },
            "last_human_op": {
                "t": 4,
                "op": "repick:transport",
                "success": False,
                "failed_stage": "transport",
                "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=65N,lift_rise=133mm", "BARRIER_COLLISION:14.5N"],
            },
            "same_stage_repick_failed": True,
            "best_grasp_params": {"grasp_height": 0.118, "grip_width": 0.027, "lift_speed": 0.31},
            "recent_rollouts": [],
        }
        tier2_state = {
            "trial_index": 6,
            "remaining_rollouts": 7,
            "remaining_queries": 0,
            "grounding_residual_mm": 1.9,
            "bottleneck_stage": "insert",
            "has_feasible_candidate": False,
            "allowed_actions": ["REFINE_BO_REGION", "EXPLORE"],
            "allowed_repick_stages": [],
            "active_bounds": {p: list(PARAM_BOUNDS[p]) for p in PARAM_NAMES},
            "latest_trial": {
                "t": 5,
                "op": "EXPLORE",
                "success": False,
                "failed_stage": "insert",
                "physical_cues": ["TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=78N,trans_slip=11mm"],
            },
            "last_human_op": None,
            "same_stage_repick_failed": False,
            "best_grasp_params": {"grasp_height": 0.112, "grip_width": 0.015, "lift_speed": 0.14},
            "recent_rollouts": [
                {
                    "t": 5,
                    "op": "EXPLORE",
                    "success": False,
                    "failed_stage": "insert",
                    "obj": -0.95,
                    "physical_cues": ["TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=78N,trans_slip=11mm"],
                }
            ],
        }
        d1 = self.decide(tier1_state)
        d2 = self.decide(tier2_state)
        ok = (
            not d1.get("_used_fallback", False)
            and not d2.get("_used_fallback", False)
            and not d1.get("_downgraded", False)
            and not d2.get("_downgraded", False)
        )
        return {
            "ok": ok,
            "tier1_decision": d1,
            "decision": d2,
            "calls": self.calls,
            "api_error_count": self.api_error_count,
            "fallback_count": self.fallback_count,
            "downgrade_count": self.downgrade_count,
        }

    def _validate_and_normalize(
        self,
        raw: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        allowed_actions = list(state.get("allowed_actions") or ["EXPLORE"])
        allowed_repick = list(state.get("allowed_repick_stages") or [])
        action = str(raw.get("action", "EXPLORE"))
        target_stage = str(raw.get("target_stage", "none"))
        downgraded = False

        if action == "REPICK":
            if "REPICK" not in allowed_actions or not allowed_repick:
                action = "REFINE_BO_REGION" if "REFINE_BO_REGION" in allowed_actions else "EXPLORE"
                target_stage = "none"
                downgraded = True
            elif target_stage not in allowed_repick:
                bneck = str(state.get("bottleneck_stage", "grasp"))
                target_stage = bneck if bneck in allowed_repick else allowed_repick[0]
                downgraded = True
        elif action == "REALIGN":
            target_stage = "none"
            if "REALIGN" not in allowed_actions:
                action = "REFINE_BO_REGION" if "REFINE_BO_REGION" in allowed_actions else "EXPLORE"
                downgraded = True
        else:
            target_stage = "none"

        if action not in allowed_actions:
            action = allowed_actions[0]
            target_stage = "none"
            downgraded = True

        if downgraded:
            self.downgrade_count += 1

        diag = str(raw.get("physical_diagnosis", "MIXED_PARAMETER_EXPLORATION"))
        if diag not in DIAGNOSIS_CODES:
            diag = "MIXED_PARAMETER_EXPLORATION"

        anchor_mode = str(raw.get("anchor_mode", "keep_current"))
        if anchor_mode not in ("keep_current", "farthest_from_failure", "best_stage_progress"):
            anchor_mode = "keep_current"

        focus = [str(p) for p in (raw.get("focus_params") or []) if str(p) in PARAM_BOUNDS][:4]
        raw_adj = raw.get("bound_adjustments") or []
        adj = [a for a in raw_adj if isinstance(a, dict) and str(a.get("param", "")) in PARAM_BOUNDS][:4]

        return {
            "physical_diagnosis": diag,
            "action": action,
            "target_stage": target_stage,
            "bound_adjustments": adj,
            "focus_params": focus,
            "anchor_mode": anchor_mode,
            "rationale": str(raw.get("rationale", ""))[:240],
            "_used_fallback": False,
            "_downgraded": downgraded,
        }

    def decide(self, state: dict[str, Any]) -> dict[str, Any]:
        assert_no_oracle_leak(state)
        self.calls += 1
        payload = {
            "model": self.model,
            "seed": self.seed + self.calls,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": DIAGNOSTIC_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(state, ensure_ascii=True)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "diagnostic_agent_action",
                    "strict": True,
                    "schema": build_action_schema(state),
                },
            },
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        last_err: str | None = None
        for base in self.base_urls:
            url = f"{base}/chat/completions"
            resp: dict[str, Any] | None = None
            for _attempt in range(2):
                try:
                    resp = self._http_post_json(url, payload)
                    break
                except (urllib.error.URLError, TimeoutError) as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
            if resp is None:
                continue

            finish_reason: Any = None
            try:
                usage = resp.get("usage") or {}
                self.prompt_tokens += int(usage.get("prompt_tokens", 0))
                self.completion_tokens += int(usage.get("completion_tokens", 0))
                choice0 = resp["choices"][0]
                finish_reason = choice0.get("finish_reason")
                content = choice0["message"]["content"]
                parsed = json.loads(content)
                norm = self._validate_and_normalize(parsed, state)
                self.trace.append(
                    {
                        "trial_index": state.get("trial_index"),
                        "grounding_residual_mm": state.get("grounding_residual_mm"),
                        "bottleneck_stage": state.get("bottleneck_stage"),
                        "finish_reason": finish_reason,
                        **norm,
                    }
                )
                return norm
            except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                last_err = f"{type(exc).__name__}(finish_reason={finish_reason}): {exc}"
                continue

        self.api_error_count += 1
        self.fallback_count += 1
        fb = _heuristic_fallback_decision(state, last_err or "all_endpoints_failed")
        self.trace.append(
            {
                "trial_index": state.get("trial_index"),
                "grounding_residual_mm": state.get("grounding_residual_mm"),
                "bottleneck_stage": state.get("bottleneck_stage"),
                **fb,
            }
        )
        return fb

    def stats(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "calls": self.calls,
            "fallback_count": self.fallback_count,
            "api_error_count": self.api_error_count,
            "downgrade_count": self.downgrade_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }
