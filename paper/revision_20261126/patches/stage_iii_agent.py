"""Stage III Apple-Aligned Agentic Modules:
1. SemLangCompiler & RegexKeywordCompiler baseline (Open-Language WebAR -> 7D Physics Prior)
2. SpokenConflictVerifier & NaiveSpokenParser ablation (Language + 50 Hz Telemetry + WM Cross-Check)
3. ImpactWorldModelAgent + evaluate_hypothesis_impact (H=0 OOD Physics Mismatch Reshaping)
4. run_stage_iii_agentic_episode (Trust-weighted 4-Stage WM + Residual GP closed-loop runner)
"""

from __future__ import annotations

import copy
import json
import math
import random
import re
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

from webar_bbo.diagnostic_agent import (
    apply_bound_overrides,
    assert_no_oracle_leak,
    resolve_qwen_api_key,
    select_farthest_anchor,
    summarize_trial_for_agent,
)
from webar_bbo.gp_bo import (
    GaussianProcessRBF,
    expected_improvement,
    norm_cdf,
    sample_candidates,
)
from webar_bbo.optimizers import _seed_center_from_hints
from webar_bbo.protocol import (
    AgentActionType,
    BlackBoxEvaluator,
    HintKind,
    PARAM_BOUNDS,
    PARAM_NAMES,
    STAGE_PARAM_SUBSPACE,
    SkillEvalResult,
    SkillParams,
    StageName,
    TaskContext,
    TransferScope,
    WebARSpatialHint,
)
from webar_bbo.spatial_guidance import (
    compile_webar_hints_to_prior,
    prior_weight_at_point,
    update_hint_reliabilities,
)
from webar_bbo.virtual_space import VirtualSceneSpec
from webar_bbo.world_model import (
    PortableStageWorldModel,
    WorldModelPrediction,
    compute_world_model_surprise,
)


_STAGE_NAMES_STR: tuple[str, ...] = tuple(st.value for st in StageName)
_TRANSFER_SCOPE_STR: tuple[str, ...] = tuple(ts.value for ts in TransferScope)

PARAM_PHYSICAL_DESCRIPTIONS: dict[str, dict[str, Any]] = {
    "grasp_height": {
        "bounds_m": list(PARAM_BOUNDS["grasp_height"]),
        "unit": "meters",
        "meaning": "Gripper grasp height along vertical ~120mm tube barrel above source base (lower ~0.095-0.118m avoids high-cap slips).",
    },
    "approach_offset": {
        "bounds_m": list(PARAM_BOUNDS["approach_offset"]),
        "unit": "meters",
        "meaning": "Pre-grasp standoff offset along approach axis before closing.",
    },
    "grip_width": {
        "bounds_m": list(PARAM_BOUNDS["grip_width"]),
        "unit": "meters",
        "meaning": "Closed gripper finger opening target; smaller (0.012-0.018m) pinches tightly for wet/icy/heavy tubes, larger (>0.030m) is loose.",
    },
    "lift_speed": {
        "bounds_m": list(PARAM_BOUNDS["lift_speed"]),
        "unit": "m/s",
        "meaning": "Upward lift speed scale; slower (0.05-0.14) reduces inertial in-hand slip and premature drop on heavy/slick tubes.",
    },
    "pre_place_height": {
        "bounds_m": list(PARAM_BOUNDS["pre_place_height"]),
        "unit": "meters",
        "meaning": "Transport arc clearance rise above source grasp height; must exceed divider wall height plus ~15-25mm tube/tip margin.",
    },
    "insert_speed": {
        "bounds_m": list(PARAM_BOUNDS["insert_speed"]),
        "unit": "m/s",
        "meaning": "Downward axial insertion speed into target funnel collar; slower (0.04-0.16) avoids rim jamming and bounce.",
    },
    "release_height": {
        "bounds_m": list(PARAM_BOUNDS["release_height"]),
        "unit": "meters",
        "meaning": "Height above slot base at finger release; lower (0.002-0.012m) avoids drop impact or bounce-out.",
    },
}


# ---------------------------------------------------------------------------
# Strict OpenAI JSON Schemas (vLLM / Qwen38 strict-schema compliant)
# ---------------------------------------------------------------------------

_BOUND_OVERRIDE_ITEM: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["param", "low", "high"],
    "properties": {
        "param": {"type": "string", "enum": list(PARAM_NAMES)},
        "low": {"type": "number"},
        "high": {"type": "number"},
    },
}

_CENTER_UPDATE_ITEM: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["param", "value"],
    "properties": {
        "param": {"type": "string", "enum": list(PARAM_NAMES)},
        "value": {"type": "number"},
    },
}

SEMLANG_COMPILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["interpreted_conditions", "stage_hints", "wm_stage_trust", "rationale"],
    "properties": {
        "interpreted_conditions": {"type": "string"},
        "stage_hints": {
            "type": "array",
            "minItems": 1,
            "maxItems": 4,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "target_stage",
                    "prior_center_updates",
                    "hard_bounds",
                    "confidence",
                    "transfer_scope",
                ],
                "properties": {
                    "target_stage": {"type": "string", "enum": list(_STAGE_NAMES_STR)},
                    "prior_center_updates": {"type": "array", "maxItems": 3, "items": _CENTER_UPDATE_ITEM},
                    "hard_bounds": {"type": "array", "maxItems": 3, "items": _BOUND_OVERRIDE_ITEM},
                    "confidence": {"type": "number"},
                    "transfer_scope": {"type": "string", "enum": list(_TRANSFER_SCOPE_STR)},
                },
            },
        },
        "wm_stage_trust": {
            "type": "object",
            "additionalProperties": False,
            "required": list(_STAGE_NAMES_STR),
            "properties": {st: {"type": "number"} for st in _STAGE_NAMES_STR},
        },
        "rationale": {"type": "string"},
    },
}

SPOKEN_VERIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "human_consistency",
        "action",
        "target_stage",
        "bound_adjustments",
        "wm_stage_trust_updates",
        "rationale",
    ],
    "properties": {
        "human_consistency": {
            "type": "string",
            "enum": [
                "CONSISTENT",
                "CONFLICT_DRIFT_MISSED",
                "CONFLICT_FALSE_DRIFT_ALARM",
                "AMBIGUOUS",
            ],
        },
        "action": {
            "type": "string",
            "enum": ["REALIGN", "APPLY_SPOKEN_REFINEMENT", "OVERRIDE_WITH_PHYSICAL_REFINEMENT"],
        },
        "target_stage": {"type": "string", "enum": ["none", *_STAGE_NAMES_STR]},
        "bound_adjustments": {"type": "array", "maxItems": 5, "items": _BOUND_OVERRIDE_ITEM},
        "wm_stage_trust_updates": {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["stage", "trust"],
                "properties": {
                    "stage": {"type": "string", "enum": list(_STAGE_NAMES_STR)},
                    "trust": {"type": "number"},
                },
            },
        },
        "rationale": {"type": "string"},
    },
}

NAIVE_SPOKEN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["action", "target_stage", "bound_adjustments", "rationale"],
    "properties": {
        "action": {"type": "string", "enum": ["REALIGN", "APPLY_SPOKEN_REFINEMENT"]},
        "target_stage": {"type": "string", "enum": ["none", *_STAGE_NAMES_STR]},
        "bound_adjustments": {"type": "array", "maxItems": 5, "items": _BOUND_OVERRIDE_ITEM},
        "rationale": {"type": "string"},
    },
}

IMPACT_RESCUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["mismatched_stages", "physical_diagnosis", "hypotheses"],
    "properties": {
        "mismatched_stages": {
            "type": "array",
            "maxItems": 4,
            "items": {"type": "string", "enum": list(_STAGE_NAMES_STR)},
        },
        "physical_diagnosis": {"type": "string"},
        "hypotheses": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "rationale", "bound_adjustments", "anchor_mode"],
                "properties": {
                    "name": {"type": "string"},
                    "rationale": {"type": "string"},
                    "bound_adjustments": {"type": "array", "maxItems": 5, "items": _BOUND_OVERRIDE_ITEM},
                    "anchor_mode": {
                        "type": "string",
                        "enum": ["farthest_from_failure", "best_stage_progress", "keep_current"],
                    },
                },
            },
        },
    },
}


# ---------------------------------------------------------------------------
# System Prompts (general contact-physics semantics, zero scenario leakage)
# ---------------------------------------------------------------------------

SEMLANG_SYSTEM_PROMPT = """You are a WebAR Semantic Language-to-Physics Compiler for robotic centrifuge-tube transfer (grasp -> lift -> transport -> insert).
You receive:
- `utterance`: free-form spoken observation from an operator pointing at a 3D tube on the benchtop
- `click_grasp_height_m`: 3D grasp height along the vertical barrel implied by the operator's WebAR click
- `param_descriptions`: continuous 7D parameters, bounds, and physical units

TASK:
1. Carefully interpret negations (e.g., "don't hold loosely", "avoid skimming low", "do not yank quickly"), indirect physical descriptions (e.g., frozen/icy/slick/heavy fluid tubes -> tight grip_width near 0.012-0.016m and very slow lift_speed 0.05-0.12 m/s), and clearance statements (e.g., tall shield/partition height h -> pre_place_height must safely exceed h with ~15-30mm vertical margin, often [0.185, 0.220] when shields approach 18-20 cm, up to PARAM_BOUNDS["pre_place_height"][1]=0.22m).
2. Output structured `stage_hints` ONLY for stages explicitly mentioned or physically affected by the operator's utterance — DO NOT invent restrictive `hard_bounds` for unmentioned stages (let the World Model handle unmentioned stages). Keep `grasp_height` anchored near `click_grasp_height_m` (e.g. [max(0.092, h-0.014), min(0.126, h+0.014)]) unless the operator says the click itself is misaligned.
3. Output `wm_stage_trust` in [0.1, 1.0] per stage: our pretrained World Model was trained only on standard bench dividers (up to ~180mm) and standard moderate-wet tubes. Whenever the operator describes an unusually tall/raised divider/obstacle, set `wm_stage_trust.transport` low (0.15-0.25); whenever they describe an unusually icy/frost-slick/super-slippery or extra-heavy tube, set `wm_stage_trust.lift` and `wm_stage_trust.grasp` low (0.15-0.30). Leave unchanged stages near 0.85-1.0.

CRITICAL: Keep all `hard_bounds` within each parameter's valid global bounds and keep span at least ~12% of the global parameter range so Bayesian optimization can tune safely. Keep `interpreted_conditions` and `rationale` concise (<= 25 words each). Output strictly matching JSON."""

SPOKEN_VERIFY_SYSTEM_PROMPT = """You are a Multimodal Cross-Verification & Skill Adaptation Agent combining:
(a) Human spoken operator feedback (`spoken_feedback`),
(b) Noisy fiducial registration residual (`grounding_residual_mm`), and
(c) Authoritative 50 Hz MuJoCo contact telemetry & World Model surprise (`latest_trial`, `best_grasp_params`, `recent_rollouts`).

ARBITRATION & CONSTRAINTS:
1. Check `allowed_actions`. Never output an action outside `allowed_actions`. If `action == "REALIGN"`, set `target_stage="none"`, `bound_adjustments=[]`, `wm_stage_trust_updates=[]`.
2. **CONFLICT_DRIFT_MISSED -> REALIGN**: If `"REALIGN"` is in `allowed_actions` AND the human denies drift or asks to tweak grip/speed, YET 50 Hz telemetry proves air-grasp/missing contact (`NO_GRIP_CONTACT_AIR_GRASP`, `grip_N < 15 N`) coupled with `WM_SURPRISE_DRIFT_SUSPECTED` (or repeated grasp misses), the human misdiagnosed hidden spatial drift -> choose `action="REALIGN"`!
3. **CONFLICT_FALSE_DRIFT_ALARM -> OVERRIDE_WITH_PHYSICAL_REFINEMENT**: If the human panics about high `grounding_residual_mm` (> 2.5 mm) and demands recalibration (`REALIGN`), YET 50 Hz telemetry proves solid grasp contact (`SOLID_GRASP_AND_LIFT` or `GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW`, `grip_N >= 30 N`) and failure occurred in `lift`, `transport`, or `insert`: do NOT waste a query on `REALIGN`! Choose `OVERRIDE_WITH_PHYSICAL_REFINEMENT`, target the true downstream bottleneck stage, propose safe `bound_adjustments` anchored from `best_grasp_params` (preserving `grasp_height` & `grip_width` near proven values while fixing clearance/speed), and lower `wm_stage_trust` (~0.15) on any shifted downstream stage.
4. **CONSISTENT -> APPLY_SPOKEN_REFINEMENT**: When spoken feedback aligns with telemetry (e.g., relative clearance increase "raise 3-4 cm higher than before" or slower speed/tighter pinch), compute quantitative `bound_adjustments` directly from `latest_trial.params` (always clamped inside `param_bounds`) while protecting proven grasp parameters (`best_grasp_params` if present), and discount `wm_stage_trust` on shifted stages.

Output strict JSON only."""

NAIVE_SPOKEN_SYSTEM_PROMPT = """You are a literal WebAR Spoken Feedback Parser without access to contact-force sensors.
Translate the operator's `spoken_feedback`, current `grounding_residual_mm`, and the failing stage/parameters of `latest_trial` faithfully into either `REALIGN` (when `REALIGN` is allowed and the user requests recalibration/re-alignment) or `APPLY_SPOKEN_REFINEMENT` with quantitative `bound_adjustments` inside `param_bounds` reflecting the user's stated changes. Output strict JSON only."""

IMPACT_RESCUE_SYSTEM_PROMPT = """You are an Interaction-to-Impact Physical World-Model Mismatch Agent steering 7D continuous robot skill optimization (`H = 0` additional human queries allowed).
Pretrained World Model (WM) priors can silently fail when physical benchtop conditions shift beyond training (e.g. a taller obstacle wall not seen by WM, or lower friction/heavier tube causing unexpected slip).

You receive `recent_trials` containing actual 50 Hz telemetry cues, exact parameter vectors tried, `failed_param_summary`, and `wm_mismatch_cues` comparing WM predictions against real MuJoCo telemetry.

TASK:
1. Identify `mismatched_stages`: list stages where real 50 Hz telemetry contradicts WM predictions (e.g., WM predicted zero barrier collision or high pass probability yet real `obs_bar_N > 1 N` occurred -> `"transport"` is mismatched; WM predicted low slip yet real `lift` slipped/dropped -> `"lift"`/`"grasp"` mismatched; downstream `insert` missed repeatedly despite clean transport -> `"insert"` mismatched).
2. Propose 1 to 3 diverse, concrete 7D search region hypotheses (`bound_adjustments`) constrained within `param_bounds`:
   - For barrier collisions (`obs_bar_N > 0`): explore strictly HIGHER `pre_place_height` intervals above previously failing `pre_place_height` values (e.g., `[0.185, 0.220]` or `[0.195, 0.220]`). CRITICAL: if `best_grasp_params` exists (solid grasp already demonstrated), ALSO keep `grasp_height` and `grip_width` anchored cleanly around `best_grasp_params` (`+-0.015m` grasp_height, tight `grip_width` `<= 0.022m`) so lifting higher does not break grasp!
   - For lift/in-hand slip (`obs_slip_mm >= 4 mm`, or fast lift / drop): shift to smaller `grip_width` (tighter pinch `[0.012, 0.018]`) and slower `lift_speed` (`[0.05, 0.14]`).
   - For insert funnel collisions / bounces: shift to slower `insert_speed` (`[0.04, 0.14]`) and low `release_height` (`[0.002, 0.012]`).
Keep every proposed interval >=12% of the global parameter span and inside `param_bounds`. Keep `physical_diagnosis` and each hypothesis `rationale` concise (<= 20 words). Output strict JSON only."""


IMPACT_RESCUE_SYSTEM_PROMPT_GENERIC = """You are an Interaction-to-Impact Physical World-Model Mismatch Agent steering 7D continuous robot skill optimization (H = 0 additional human queries allowed).

You receive recent_trials with 50 Hz telemetry cues, exact parameter vectors, failed_param_summary, and wm_mismatch_cues comparing WM predictions against real MuJoCo telemetry.

TASK:
1. Identify mismatched_stages: stages where real telemetry contradicts WM predictions.
2. Propose 1 to 3 diverse, concrete 7D search region hypotheses as bound_adjustments, constrained within param_bounds. Each proposed interval must cover at least 12% of the global parameter span.
3. When execution evidence shows that some parameters already produced a solid grasp or a stable phase, keep those parameters anchored near their demonstrated values in at least one hypothesis.
4. Do not prescribe task-specific numeric intervals; derive each region from the observed mismatch and the bounds.
Keep physical_diagnosis and each rationale concise (<= 20 words). Output strict JSON only."""


# ---------------------------------------------------------------------------
# Shared Live Qwen JSON Client
# ---------------------------------------------------------------------------

class _QwenJsonClient:
    """Shared OpenAI-compatible strict-schema client with usage/fallback telemetry."""

    def __init__(
        self,
        *,
        base_urls: Sequence[str] = (
            "http://100.64.0.64:8001/v1",
            "http://100.64.0.6:8001/v1",
        ),
        model: str = "qwen38",
        api_key: str | None = None,
        seed: int = 801,
        temperature: float = 0.0,
        max_tokens: int = 2048,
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

    def _post_json(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(url, body, self._headers(), self.timeout_sec)
        data = json.dumps(body, ensure_ascii=True).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=self._headers(), method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def call_schema(
        self,
        *,
        schema_name: str,
        schema: dict[str, Any],
        system_prompt: str,
        user_payload: dict[str, Any],
        normalize_fn: Callable[[dict[str, Any]], dict[str, Any]],
        fallback_fn: Callable[[str], dict[str, Any]],
    ) -> dict[str, Any]:
        assert_no_oracle_leak(user_payload)
        self.calls += 1
        started = time.perf_counter()
        initial_prompt, initial_completion = self.prompt_tokens, self.completion_tokens
        payload: dict[str, Any] = {
            "model": self.model,
            "seed": self.seed + self.calls,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=True)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        def record_metrics() -> dict[str, Any]:
            return {
                "schema": schema_name,
                "elapsed_ms": round(1000 * (time.perf_counter() - started), 2),
                "prompt_tokens": self.prompt_tokens - initial_prompt,
                "completion_tokens": self.completion_tokens - initial_completion,
            }

        last_err: str | None = None
        for base in self.base_urls:
            url = f"{base}/chat/completions"
            resp: dict[str, Any] | None = None
            for _attempt in range(2):
                try:
                    resp = self._post_json(url, payload)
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
                parsed = json.loads(choice0["message"]["content"])
                norm = normalize_fn(parsed)
                if norm.get("_downgraded"):
                    self.downgrade_count += 1
                self.trace.append({**record_metrics(), "finish_reason": finish_reason, **norm})
                return norm
            except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
                last_err = f"{type(exc).__name__}(finish_reason={finish_reason}): {exc}"
                continue

        self.api_error_count += 1
        self.fallback_count += 1
        fb = fallback_fn(last_err or "all_endpoints_failed")
        self.trace.append({**record_metrics(), **fb})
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
            "per_decision": [
                {k: entry.get(k) for k in ("schema", "elapsed_ms", "prompt_tokens", "completion_tokens", "_used_fallback", "_downgraded")}
                for entry in self.trace
            ],
        }


# ---------------------------------------------------------------------------
# Helpers for sanitizing bounds, centers, and stage WM trust weights
# ---------------------------------------------------------------------------

def _clamp_param_val(pname: str, val: float) -> float:
    lo, hi = PARAM_BOUNDS[pname]
    return max(lo, min(hi, float(val)))


def _clamp_trust_map(raw_map: dict[str, Any] | None, default_val: float = 1.0) -> dict[StageName, float]:
    out: dict[StageName, float] = {}
    src = raw_map or {}
    for st in StageName:
        try:
            v = float(src.get(st.value, default_val))
        except (TypeError, ValueError):
            v = default_val
        if not math.isfinite(v):
            v = default_val
        out[st] = round(max(0.1, min(1.0, v)), 4)
    return out


def _clean_bound_adjustments(raw_adj: Any) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    if not isinstance(raw_adj, Sequence) or isinstance(raw_adj, (str, bytes)):
        return cleaned
    for item in raw_adj:
        if not isinstance(item, dict):
            continue
        pname = str(item.get("param", ""))
        if pname not in PARAM_BOUNDS:
            continue
        try:
            lo = float(item["low"])
            hi = float(item["high"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(lo) and math.isfinite(hi)):
            continue
        temp = apply_bound_overrides(None, [{"param": pname, "low": lo, "high": hi}], min_width_frac=0.12)
        c_lo, c_hi = temp[pname]
        cleaned.append({"param": pname, "low": c_lo, "high": c_hi})
        if len(cleaned) >= 5:
            break
    return cleaned


def _compose_effective_bounds(
    compiled_bounds: dict[str, tuple[float, float]],
    agent_overrides: dict[str, tuple[float, float]],
) -> dict[str, tuple[float, float]]:
    """Combine compiled hint bounds with persistent agent overrides without erasure."""
    eff = dict(compiled_bounds)
    if agent_overrides:
        eff.update(agent_overrides)
    return eff


def _prune_stale_hints_on_overrides(
    hints: list[WebARSpatialHint],
    agent_overrides: dict[str, tuple[float, float]],
) -> list[WebARSpatialHint]:
    """Discount stale prior centers/bounds that lie outside explicit agent bound overrides."""
    if not agent_overrides:
        return hints
    out: list[WebARSpatialHint] = []
    for h in hints:
        cloned = copy.deepcopy(h)
        conflict = False
        for pn, (olo, ohi) in agent_overrides.items():
            if pn in cloned.prior_center:
                pc = float(cloned.prior_center[pn])
                if pc < olo - 1e-4 or pc > ohi + 1e-4:
                    conflict = True
            if pn in cloned.hard_bounds:
                hlo, hhi = cloned.hard_bounds[pn]
                if hhi < olo or hlo > ohi or abs(hlo - olo) > 0.015 or abs(hhi - ohi) > 0.015:
                    conflict = True
        if conflict:
            cloned.confidence = 0.05
        out.append(cloned)
    return out


def default_weak_click_hints(click_grasp_height_m: float = 0.110) -> list[WebARSpatialHint]:
    """Minimal WebAR spatial hint anchored only on the operator's 2D->3D tube click."""
    gh = _clamp_param_val("grasp_height", click_grasp_height_m)
    bounds = apply_bound_overrides(
        None,
        [{"param": "grasp_height", "low": gh - 0.014, "high": gh + 0.014}],
        min_width_frac=0.12,
    )
    return [
        WebARSpatialHint(
            hint_id="webar_click_anchor",
            hint_kind=HintKind.GRASP_POINT_MARKER,
            target_stage=StageName.GRASP,
            target_params=["grasp_height", "approach_offset"],
            prior_center={"grasp_height": round(gh, 4), "approach_offset": 0.055},
            prior_std={"grasp_height": 0.012, "approach_offset": 0.020},
            hard_bounds={"grasp_height": bounds["grasp_height"]},
            confidence=0.82,
            transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
            source_utterance="WebAR barrel click anchor",
        )
    ]


# ---------------------------------------------------------------------------
# Component A: SemLangCompiler & RegexKeywordCompiler (Suite 1)
# ---------------------------------------------------------------------------

class SemLangCompiler:
    """Compile open natural-language WebAR utterances into 7D priors, bounds, and WM trust."""

    def __init__(self, **client_kwargs: Any) -> None:
        self.client = _QwenJsonClient(**client_kwargs)

    def compile(
        self,
        utterance: str,
        *,
        click_grasp_height_m: float = 0.110,
    ) -> tuple[list[WebARSpatialHint], dict[StageName, float], dict[str, Any]]:
        user_payload = {
            "utterance": str(utterance),
            "click_grasp_height_m": round(float(click_grasp_height_m), 4),
            "param_descriptions": PARAM_PHYSICAL_DESCRIPTIONS,
        }

        def _normalize(raw: dict[str, Any]) -> dict[str, Any]:
            raw_hints = raw.get("stage_hints") or []
            norm_hints: list[dict[str, Any]] = []
            for h in raw_hints[:4]:
                if not isinstance(h, dict):
                    continue
                st_str = str(h.get("target_stage", "grasp"))
                if st_str not in _STAGE_NAMES_STR:
                    st_str = "grasp"
                scope_str = str(h.get("transfer_scope", TransferScope.TASK_SPECIFIC.value))
                if scope_str not in _TRANSFER_SCOPE_STR:
                    scope_str = TransferScope.TASK_SPECIFIC.value
                try:
                    conf = max(0.25, min(0.96, float(h.get("confidence", 0.85))))
                except (TypeError, ValueError):
                    conf = 0.85
                centers: dict[str, float] = {}
                for cu in (h.get("prior_center_updates") or []):
                    if isinstance(cu, dict) and str(cu.get("param", "")) in PARAM_BOUNDS:
                        pn = str(cu["param"])
                        try:
                            val = float(cu["value"])
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(val):
                            centers[pn] = round(_clamp_param_val(pn, val), 5)
                hb_list = _clean_bound_adjustments(h.get("hard_bounds"))
                hard_bounds = {it["param"]: (it["low"], it["high"]) for it in hb_list}
                for pn, (lo, hi) in hard_bounds.items():
                    if pn in centers:
                        centers[pn] = round(max(lo, min(hi, centers[pn])), 5)
                    else:
                        centers[pn] = round(0.5 * (lo + hi), 5)
                if centers or hard_bounds:
                    norm_hints.append(
                        {
                            "target_stage": st_str,
                            "prior_center": centers,
                            "hard_bounds": hard_bounds,
                            "confidence": conf,
                            "transfer_scope": scope_str,
                        }
                    )
            trust_map = _clamp_trust_map(raw.get("wm_stage_trust"), default_val=1.0)
            return {
                "interpreted_conditions": str(raw.get("interpreted_conditions", ""))[:240],
                "normalized_hints": norm_hints,
                "wm_stage_trust": {st.value: trust_map[st] for st in StageName},
                "rationale": str(raw.get("rationale", ""))[:240],
                "_used_fallback": False,
                "_downgraded": False,
            }

        def _fallback(reason: str) -> dict[str, Any]:
            return {
                "interpreted_conditions": f"fallback:{reason}",
                "normalized_hints": [],
                "wm_stage_trust": {st.value: 1.0 for st in StageName},
                "rationale": f"fallback:{reason}",
                "_used_fallback": True,
                "_downgraded": False,
            }

        res = self.client.call_schema(
            schema_name="semlang_compile",
            schema=SEMLANG_COMPILE_SCHEMA,
            system_prompt=SEMLANG_SYSTEM_PROMPT,
            user_payload=user_payload,
            normalize_fn=_normalize,
            fallback_fn=_fallback,
        )

        hints: list[WebARSpatialHint] = []
        has_grasp_h = False
        kind_for_stage = {
            StageName.GRASP: HintKind.GRASP_POINT_MARKER,
            StageName.LIFT: HintKind.SPEED_CAUTION_TAG,
            StageName.TRANSPORT: HintKind.AVOID_VOLUME_BOX,
            StageName.INSERT: HintKind.INSERTION_AXIS_GUIDE,
        }
        for idx, nh in enumerate(res.get("normalized_hints") or []):
            st = StageName(nh["target_stage"])
            if "grasp_height" in nh["prior_center"] or "grasp_height" in nh["hard_bounds"]:
                has_grasp_h = True
            prior_std = {}
            for pn in nh["prior_center"]:
                glo, ghi = PARAM_BOUNDS[pn]
                if pn in nh["hard_bounds"]:
                    lo, hi = nh["hard_bounds"][pn]
                    prior_std[pn] = round(max(0.002, 0.35 * (hi - lo)), 5)
                else:
                    prior_std[pn] = round(0.15 * (ghi - glo), 5)
            hints.append(
                WebARSpatialHint(
                    hint_id=f"semlang_{st.value}_{idx}",
                    hint_kind=kind_for_stage[st],
                    target_stage=st,
                    target_params=sorted(set(nh["prior_center"].keys()) | set(nh["hard_bounds"].keys())),
                    prior_center=dict(nh["prior_center"]),
                    prior_std=prior_std,
                    hard_bounds=dict(nh["hard_bounds"]),
                    confidence=float(nh["confidence"]),
                    transfer_scope=TransferScope(nh["transfer_scope"]),
                    source_utterance=str(utterance)[:240],
                )
            )
        if not has_grasp_h:
            hints = default_weak_click_hints(click_grasp_height_m) + hints
        trust = _clamp_trust_map(res.get("wm_stage_trust"), default_val=1.0)
        return hints, trust, res


class RegexKeywordCompiler:
    """Non-LLM keyword-rule compiler baseline vulnerable to negations & indirect physics idioms."""

    def compile(
        self,
        utterance: str,
        *,
        click_grasp_height_m: float = 0.110,
    ) -> tuple[list[WebARSpatialHint], dict[StageName, float], dict[str, Any]]:
        low = str(utterance).lower()
        hints = default_weak_click_hints(click_grasp_height_m)
        matched_rules: list[str] = []

        # Surface keyword matching (naturally misses negation scope like "don't hold loosely" or "not low")
        if re.search(r"\b(low|skim|lower|shallow)\b", low):
            matched_rules.append("kw_low_clearance")
            hints.append(
                WebARSpatialHint(
                    hint_id="regex_transport_low",
                    hint_kind=HintKind.AVOID_VOLUME_BOX,
                    target_stage=StageName.TRANSPORT,
                    target_params=["pre_place_height"],
                    prior_center={"pre_place_height": 0.120},
                    prior_std={"pre_place_height": 0.020},
                    hard_bounds={"pre_place_height": (0.085, 0.155)},
                    confidence=0.80,
                    transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                    source_utterance=utterance[:160],
                )
            )
        elif re.search(r"\b(tall|high|wall|barrier|divider|shield|19\s*cm|20\s*cm)\b", low):
            matched_rules.append("kw_high_clearance")
            hints.append(
                WebARSpatialHint(
                    hint_id="regex_transport_high",
                    hint_kind=HintKind.AVOID_VOLUME_BOX,
                    target_stage=StageName.TRANSPORT,
                    target_params=["pre_place_height"],
                    prior_center={"pre_place_height": 0.205},
                    prior_std={"pre_place_height": 0.012},
                    hard_bounds={"pre_place_height": (0.185, 0.220)},
                    confidence=0.85,
                    transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                    source_utterance=utterance[:160],
                )
            )

        if re.search(r"\b(fast|quick|quickly|yank|rush|rapid)\b", low):
            matched_rules.append("kw_fast_lift")
            hints.append(
                WebARSpatialHint(
                    hint_id="regex_lift_fast",
                    hint_kind=HintKind.SPEED_CAUTION_TAG,
                    target_stage=StageName.LIFT,
                    target_params=["lift_speed"],
                    prior_center={"lift_speed": 0.36},
                    prior_std={"lift_speed": 0.08},
                    hard_bounds={"lift_speed": (0.24, 0.52)},
                    confidence=0.82,
                    transfer_scope=TransferScope.TASK_SPECIFIC,
                    source_utterance=utterance[:160],
                )
            )
        elif re.search(r"\b(slow|slowly|gentle|gently|careful)\b", low):
            matched_rules.append("kw_slow_lift")
            hints.append(
                WebARSpatialHint(
                    hint_id="regex_lift_slow",
                    hint_kind=HintKind.SPEED_CAUTION_TAG,
                    target_stage=StageName.LIFT,
                    target_params=["lift_speed"],
                    prior_center={"lift_speed": 0.09},
                    prior_std={"lift_speed": 0.03},
                    hard_bounds={"lift_speed": (0.05, 0.16)},
                    confidence=0.84,
                    transfer_scope=TransferScope.TASK_SPECIFIC,
                    source_utterance=utterance[:160],
                )
            )

        if re.search(r"\b(loose|loosely|wide|slack|gentle)\b", low):
            matched_rules.append("kw_loose_grip")
            hints.append(
                WebARSpatialHint(
                    hint_id="regex_grip_loose",
                    hint_kind=HintKind.GRIP_TIGHTNESS_TAG,
                    target_stage=StageName.GRASP,
                    target_params=["grip_width"],
                    prior_center={"grip_width": 0.032},
                    prior_std={"grip_width": 0.006},
                    hard_bounds={"grip_width": (0.025, 0.044)},
                    confidence=0.80,
                    transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                    source_utterance=utterance[:160],
                )
            )
        elif re.search(r"\b(tight|tightly|firm|firmly|pinch|slip|slippery|wet|icy)\b", low):
            matched_rules.append("kw_tight_grip")
            hints.append(
                WebARSpatialHint(
                    hint_id="regex_grip_tight",
                    hint_kind=HintKind.GRIP_TIGHTNESS_TAG,
                    target_stage=StageName.GRASP,
                    target_params=["grip_width"],
                    prior_center={"grip_width": 0.015},
                    prior_std={"grip_width": 0.003},
                    hard_bounds={"grip_width": (0.012, 0.022)},
                    confidence=0.85,
                    transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                    source_utterance=utterance[:160],
                )
            )

        trust = {st: 1.0 for st in StageName}
        return hints, trust, {"matched_rules": matched_rules}


# ---------------------------------------------------------------------------
# Component B: SpokenConflictVerifier & NaiveSpokenParser (Suite 2)
# ---------------------------------------------------------------------------

class SpokenConflictVerifier:
    """Live Qwen agent verifying spoken feedback against 50 Hz telemetry and WM predictions."""

    def __init__(self, **client_kwargs: Any) -> None:
        self.client = _QwenJsonClient(**client_kwargs)

    def verify_and_act(self, state: dict[str, Any]) -> dict[str, Any]:
        allowed_actions = list(state.get("allowed_actions") or ["APPLY_SPOKEN_REFINEMENT"])

        def _normalize(raw: dict[str, Any]) -> dict[str, Any]:
            cons = str(raw.get("human_consistency", "AMBIGUOUS"))
            if cons not in ("CONSISTENT", "CONFLICT_DRIFT_MISSED", "CONFLICT_FALSE_DRIFT_ALARM", "AMBIGUOUS"):
                cons = "AMBIGUOUS"
            action = str(raw.get("action", allowed_actions[0]))
            downgraded = False
            if action not in allowed_actions:
                action = "APPLY_SPOKEN_REFINEMENT" if "APPLY_SPOKEN_REFINEMENT" in allowed_actions else allowed_actions[0]
                downgraded = True
            t_stage = str(raw.get("target_stage", "none"))
            if action == "REALIGN":
                t_stage = "none"
                adj: list[dict[str, Any]] = []
                trust_upd: dict[str, float] = {}
            else:
                if t_stage not in _STAGE_NAMES_STR:
                    t_stage = str(state.get("bottleneck_stage", "transport"))
                adj = _clean_bound_adjustments(raw.get("bound_adjustments"))
                trust_upd = {}
                for it in (raw.get("wm_stage_trust_updates") or []):
                    if isinstance(it, dict) and str(it.get("stage", "")) in _STAGE_NAMES_STR:
                        try:
                            trust_upd[str(it["stage"])] = round(max(0.1, min(1.0, float(it["trust"]))), 4)
                        except (TypeError, ValueError):
                            pass
            return {
                "human_consistency": cons,
                "action": action,
                "target_stage": t_stage,
                "bound_adjustments": adj,
                "wm_stage_trust_updates": trust_upd,
                "rationale": str(raw.get("rationale", ""))[:240],
                "_used_fallback": False,
                "_downgraded": downgraded,
            }

        def _fallback(reason: str) -> dict[str, Any]:
            bneck = str(state.get("bottleneck_stage", "grasp"))
            latest = state.get("latest_trial") or {}
            cues = list(latest.get("physical_cues") or [])
            air = any("NO_GRIP_CONTACT_AIR_GRASP" in c for c in cues)
            solid = any("SOLID_GRASP_AND_LIFT" in c or "GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW" in c for c in cues)
            if "REALIGN" in allowed_actions and air:
                act = "REALIGN"
                st = "none"
            elif "OVERRIDE_WITH_PHYSICAL_REFINEMENT" in allowed_actions and solid:
                act = "OVERRIDE_WITH_PHYSICAL_REFINEMENT"
                st = bneck
            else:
                act = allowed_actions[0]
                st = "none" if act == "REALIGN" else bneck
            return {
                "human_consistency": "AMBIGUOUS",
                "action": act,
                "target_stage": st,
                "bound_adjustments": [],
                "wm_stage_trust_updates": {},
                "rationale": f"fallback:{reason}",
                "_used_fallback": True,
                "_downgraded": False,
            }

        prompt = SPOKEN_VERIFY_SYSTEM_PROMPT
        if "pnp_reproj_err_px" in state:
            prompt += (
                "\nFor this Studio session, grounding_residual_mm may be null. "
                "pnp_reproj_err_px is an image-space reprojection error in pixels. "
                "The millimeter threshold does not apply to it. When recalibration is requested, "
                "use contact and stage evidence to distinguish a missed grasp from a downstream failure."
            )
        return self.client.call_schema(
            schema_name="spoken_conflict_verify",
            schema=SPOKEN_VERIFY_SCHEMA,
            system_prompt=prompt,
            user_payload=state,
            normalize_fn=_normalize,
            fallback_fn=_fallback,
        )


class NaiveSpokenParser:
    """Translate spoken feedback without providing contact telemetry or world-model diagnostics."""

    def __init__(self, **client_kwargs: Any) -> None:
        self.client = _QwenJsonClient(**client_kwargs)

    def parse_and_act(self, state: dict[str, Any]) -> dict[str, Any]:
        allowed_actions = list(state.get("allowed_actions") or ["APPLY_SPOKEN_REFINEMENT"])

        def _normalize(raw: dict[str, Any]) -> dict[str, Any]:
            action = str(raw.get("action", "APPLY_SPOKEN_REFINEMENT"))
            downgraded = False
            if action not in allowed_actions:
                action = allowed_actions[0]
                downgraded = True
            t_stage = str(raw.get("target_stage", "none"))
            if action == "REALIGN":
                t_stage = "none"
                adj: list[dict[str, Any]] = []
            else:
                if t_stage not in _STAGE_NAMES_STR:
                    t_stage = str(state.get("bottleneck_stage", "grasp"))
                adj = _clean_bound_adjustments(raw.get("bound_adjustments"))
            return {
                "action": action,
                "target_stage": t_stage,
                "bound_adjustments": adj,
                "rationale": str(raw.get("rationale", ""))[:240],
                "_used_fallback": False,
                "_downgraded": downgraded,
            }

        def _fallback(reason: str) -> dict[str, Any]:
            return {
                "action": allowed_actions[0],
                "target_stage": "none" if allowed_actions[0] == "REALIGN" else str(state.get("bottleneck_stage", "grasp")),
                "bound_adjustments": [],
                "rationale": f"fallback:{reason}",
                "_used_fallback": True,
                "_downgraded": False,
            }

        return self.client.call_schema(
            schema_name="naive_spoken_parse",
            schema=NAIVE_SPOKEN_SCHEMA,
            system_prompt=NAIVE_SPOKEN_SYSTEM_PROMPT,
            user_payload=state,
            normalize_fn=_normalize,
            fallback_fn=_fallback,
        )


# ---------------------------------------------------------------------------
# Component C: ImpactWorldModelAgent & Hypothesis Impact Tool (Suite 3, H=0)
# ---------------------------------------------------------------------------

def compute_wm_mismatch_report(
    pred: WorldModelPrediction | None,
    *,
    params: SkillParams,
    res: SkillEvalResult,
    telemetry: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare 4-stage WM expectations against actual 50 Hz telemetry to detect OOD physics shifts."""
    if pred is None or res.runtime_error is not None:
        return {"mismatched_stages": [], "cues": []}

    peaks = (telemetry or {}).get("stage_peaks") or {}
    scalars = (telemetry or {}).get("scalars") or {}
    executed = set(res.executed_stages or [])
    failed = res.failed_stage

    obs_grip_n = max(
        float((peaks.get("grasp") or {}).get("peak_gripper_normal_N", 0.0)),
        float((peaks.get("lift") or {}).get("peak_gripper_normal_N", 0.0)),
    )
    obs_bar_n = max(
        float((peaks.get("lift") or {}).get("peak_barrier_contact_N", 0.0)),
        float((peaks.get("transport") or {}).get("peak_barrier_contact_N", 0.0)),
    )
    obs_slip_mm = max(
        float(scalars.get("lift_in_hand_slip_mm", 0.0) or 0.0),
        float(scalars.get("trans_end_slip_mm", 0.0) or 0.0),
    )

    mismatches: list[str] = []
    cues: list[str] = []

    if StageName.GRASP in executed and failed == StageName.GRASP:
        pg = pred.stage_pof.get("grasp", 0.5)
        if pg >= 0.55 or pred.tele_pred.get("pred_grip_N", 0.0) >= 60.0:
            mismatches.append("grasp")
            cues.append(
                f"WM_MISMATCH_GRASP:wm_p={pg:.2f},pred_grip_N={pred.tele_pred.get('pred_grip_N', 0.0):.1f},"
                f"obs_grip_N={obs_grip_n:.1f},tried_gh={params.grasp_height:.4f},tried_gw={params.grip_width:.4f}"
            )

    if StageName.LIFT in executed and failed == StageName.LIFT:
        pl = pred.stage_pof.get("lift", 0.5)
        pred_slip = pred.tele_pred.get("pred_lift_slip_mm", 0.0)
        if pl >= 0.45 or obs_slip_mm >= pred_slip + 1.5:
            mismatches.append("lift")
            cues.append(
                f"WM_MISMATCH_LIFT_SLIP:wm_p={pl:.2f},pred_slip_mm={pred_slip:.1f},obs_slip_mm={obs_slip_mm:.1f},"
                f"tried_lift_speed={params.lift_speed:.3f},tried_grip_width={params.grip_width:.4f}"
            )

    if StageName.TRANSPORT in executed and failed == StageName.TRANSPORT:
        pt = pred.stage_pof.get("transport", 0.5)
        pred_bar = pred.tele_pred.get("pred_barrier_N", 0.0)
        if pt >= 0.45 or (obs_bar_n >= 1.5 and pred_bar < 10.0) or obs_slip_mm >= 4.0:
            mismatches.append("transport")
            cues.append(
                f"WM_MISMATCH_TRANSPORT:wm_p={pt:.2f},pred_bar_N={pred_bar:.1f},obs_bar_N={obs_bar_n:.1f},"
                f"obs_slip_mm={obs_slip_mm:.1f},tried_pre_place={params.pre_place_height:.4f},tried_grip_width={params.grip_width:.4f}"
            )

    if StageName.INSERT in executed and failed == StageName.INSERT:
        pi = pred.stage_pof.get("insert", 0.5)
        if pi >= 0.45 or obs_bar_n >= 1.5 or obs_slip_mm >= 4.0:
            mismatches.append("insert")
            cues.append(
                f"WM_MISMATCH_INSERT:wm_p={pi:.2f},obs_bar_N={obs_bar_n:.1f},obs_slip_mm={obs_slip_mm:.1f},"
                f"tried_pre_place={params.pre_place_height:.4f},tried_ins_spd={params.insert_speed:.3f},tried_rel={params.release_height:.4f}"
            )

    return {
        "mismatched_stages": list(dict.fromkeys(mismatches)),
        "obs_grip_N": round(obs_grip_n, 2),
        "obs_bar_N": round(obs_bar_n, 2),
        "obs_slip_mm": round(obs_slip_mm, 2),
        "cues": cues,
    }


def evaluate_hypothesis_impact(
    hypotheses: Sequence[dict[str, Any]],
    *,
    base_bounds: dict[str, tuple[float, float]],
    wm: PortableStageWorldModel | None,
    scene_feat: list[float],
    stage_res_gps: dict[StageName, GaussianProcessRBF | None],
    wm_stage_trust: dict[StageName, float],
    failed_points_u: Sequence[Sequence[float]],
    best_grasp_params: dict[str, float] | None,
    rng: random.Random,
    n_samples: int = 96,
) -> tuple[dict[str, Any], dict[str, tuple[float, float]]]:
    """Preview expected joint feasibility & failure-clearance impact of Qwen's 1-3 hypotheses."""
    best_hyp: dict[str, Any] = dict(hypotheses[0]) if hypotheses else {
        "name": "default",
        "rationale": "keep current bounds",
        "bound_adjustments": [],
        "anchor_mode": "farthest_from_failure",
    }
    best_bounds = dict(base_bounds)
    best_score = -1e9

    for hyp in hypotheses:
        adj_list = _clean_bound_adjustments(hyp.get("bound_adjustments"))
        cand_bounds = apply_bound_overrides(
            base_bounds,
            [{"param": a["param"], "low": a["low"], "high": a["high"]} for a in adj_list],
            min_width_frac=0.12,
        )
        # Preserve proven grasp band if best_grasp_params exists and candidate box doesn't lock it out intentionally
        if best_grasp_params is not None:
            gh = float(best_grasp_params["grasp_height"])
            gw = float(best_grasp_params["grip_width"])
            if "grasp_height" not in {a["param"] for a in adj_list}:
                cand_bounds = apply_bound_overrides(
                    cand_bounds,
                    [{"param": "grasp_height", "low": gh - 0.015, "high": gh + 0.015}],
                    min_width_frac=0.12,
                )
            if "grip_width" not in {a["param"] for a in adj_list} and gw <= 0.025:
                cand_bounds = apply_bound_overrides(
                    cand_bounds,
                    [{"param": "grip_width", "low": 0.012, "high": max(0.020, gw + 0.005)}],
                    min_width_frac=0.12,
                )

        pool = sample_candidates(n_samples, len(PARAM_NAMES), rng, bounds_dict=cand_bounds)
        preds = wm.predict_batch(scene_feat, pool) if wm is not None else [None] * len(pool)

        top_pofs: list[float] = []
        novelty_scores: list[float] = []
        for u, wmp in zip(pool, preds):
            joint_pof = 1.0
            for st in StageName:
                tau = wm_stage_trust.get(st, 1.0)
                wm_m = (wmp.stage_margin_mean[st.value] if wmp is not None else 0.0) * tau
                wm_sd = (wmp.stage_margin_std[st.value] if wmp is not None else 0.35) / max(0.25, tau)
                gp_s = stage_res_gps.get(st)
                if gp_s is None:
                    comb_m = wm_m
                    comb_sd = max(1e-4, wm_sd)
                else:
                    rm, rsd = gp_s.predict(u)
                    comb_m = wm_m + rm
                    comb_sd = math.sqrt(max(1e-6, wm_sd * wm_sd + rsd * rsd))
                joint_pof *= norm_cdf(comb_m / comb_sd)
            top_pofs.append(joint_pof)
            if failed_points_u:
                min_d = math.sqrt(min(sum((u[j] - fp[j]) ** 2 for j in range(len(u))) for fp in failed_points_u))
                novelty_scores.append(min(0.6, min_d))
            else:
                novelty_scores.append(0.3)

        top_pofs.sort(reverse=True)
        mean_top_pof = sum(top_pofs[:16]) / max(1, min(16, len(top_pofs)))
        mean_novelty = sum(novelty_scores) / max(1, len(novelty_scores))
        # Reward non-empty targeted refinement that moves away from failed region with strong residual GP impact
        bonus = 0.06 if adj_list else 0.0
        score = mean_top_pof + 0.35 * mean_novelty + bonus
        if score > best_score:
            best_score = score
            best_hyp = dict(hyp)
            best_hyp["impact_score"] = round(score, 4)
            best_hyp["mean_top_pof"] = round(mean_top_pof, 4)
            best_bounds = cand_bounds

    return best_hyp, best_bounds


class ImpactWorldModelAgent:
    """Zero-human-query (`H=0`) agent diagnosing OOD physical WM mismatches via Interaction-to-Impact."""

    def __init__(self, *, prompt_variant: str = "specific", **client_kwargs: Any) -> None:
        if prompt_variant not in ("specific", "generic"):
            raise ValueError("prompt_variant must be 'specific' or 'generic'")
        self.prompt_variant = prompt_variant
        self.client = _QwenJsonClient(**client_kwargs)

    def propose(self, state: dict[str, Any]) -> dict[str, Any]:
        def _normalize(raw: dict[str, Any]) -> dict[str, Any]:
            mismatched = [str(s) for s in (raw.get("mismatched_stages") or []) if str(s) in _STAGE_NAMES_STR]
            hyps_out: list[dict[str, Any]] = []
            for h in (raw.get("hypotheses") or [])[:3]:
                if not isinstance(h, dict):
                    continue
                amode = str(h.get("anchor_mode", "farthest_from_failure"))
                if amode not in ("farthest_from_failure", "best_stage_progress", "keep_current"):
                    amode = "farthest_from_failure"
                hyps_out.append(
                    {
                        "name": str(h.get("name", f"hyp_{len(hyps_out)}"))[:80],
                        "rationale": str(h.get("rationale", ""))[:200],
                        "bound_adjustments": _clean_bound_adjustments(h.get("bound_adjustments")),
                        "anchor_mode": amode,
                    }
                )
            if not hyps_out:
                hyps_out.append(
                    {
                        "name": "fallback_explore",
                        "rationale": "empty hypotheses list",
                        "bound_adjustments": [],
                        "anchor_mode": "farthest_from_failure",
                    }
                )
            return {
                "mismatched_stages": list(dict.fromkeys(mismatched)),
                "physical_diagnosis": str(raw.get("physical_diagnosis", ""))[:240],
                "hypotheses": hyps_out,
                "_used_fallback": False,
                "_downgraded": False,
            }

        def _fallback(reason: str) -> dict[str, Any]:
            return {
                "mismatched_stages": [],
                "physical_diagnosis": f"fallback:{reason}",
                "hypotheses": [
                    {
                        "name": "fallback_keep",
                        "rationale": reason,
                        "bound_adjustments": [],
                        "anchor_mode": "farthest_from_failure",
                    }
                ],
                "_used_fallback": True,
                "_downgraded": False,
            }

        return self.client.call_schema(
            schema_name="impact_world_model_rescue",
            schema=IMPACT_RESCUE_SCHEMA,
            system_prompt=(
                IMPACT_RESCUE_SYSTEM_PROMPT_GENERIC
                if self.prompt_variant == "generic"
                else IMPACT_RESCUE_SYSTEM_PROMPT
            ),
            user_payload=state,
            normalize_fn=_normalize,
            fallback_fn=_fallback,
        )


# ---------------------------------------------------------------------------
# Unified Trust-Weighted Closed-Loop Stage III Runner
# ---------------------------------------------------------------------------

def _rank_candidates_trust_weighted(
    wm: PortableStageWorldModel | None,
    scene_feat: list[float],
    cands: list[list[float]],
    valid_hints: list[WebARSpatialHint],
    wm_stage_trust: dict[StageName, float],
    *,
    beta_decay: float,
    has_feasible: bool,
    top_k: int = 64,
    rank_prior: bool = False,
) -> tuple[list[list[float]], list[WorldModelPrediction | None]]:
    if wm is None:
        if rank_prior:
            ranked = sorted(cands, key=lambda u: prior_weight_at_point(u, valid_hints), reverse=True)
            return ranked[:top_k], [None] * min(len(cands), top_k)
        return cands[:top_k], [None] * min(len(cands), top_k)
    preds = wm.predict_batch(scene_feat, cands)
    mean_trust = sum(wm_stage_trust.get(st, 1.0) for st in StageName) / 4.0
    scored: list[tuple[float, list[float], WorldModelPrediction]] = []
    for u, pred in zip(cands, preds):
        pw = prior_weight_at_point(u, valid_hints) ** beta_decay if valid_hints else 1.0
        eff_joint = 1.0
        for st in StageName:
            tau = wm_stage_trust.get(st, 1.0)
            # Softly blend WM PoF toward neutral 0.5 when trust is lowered on shifted stage
            eff_p = tau * pred.stage_pof[st.value] + (1.0 - tau) * 0.5
            eff_joint *= eff_p
        if not has_feasible:
            base = (
                eff_joint * (0.35 + 0.65 * pw)
                + 0.08 * mean_trust * max(-1.0, min(1.0, pred.objective_mean))
                - 0.15 * pred.epistemic_std
                + (1.0 - mean_trust) * 0.12 * pw
            )
        else:
            base = max(0.05, 1.0 + pred.objective_mean) * eff_joint * pw + 0.15 * pred.objective_std
        scored.append((base, u, pred))
    scored.sort(key=lambda item: item[0], reverse=True)
    kept = scored[:top_k]
    return [item[1] for item in kept], [item[2] for item in kept]


def _identify_bottleneck_trust_weighted(
    phys_logs: list[dict[str, Any]],
    stage_res_gps: dict[StageName, GaussianProcessRBF | None],
    incumbent_u: list[float] | None,
    scene_feat: list[float],
    wm: PortableStageWorldModel | None,
    wm_stage_trust: dict[StageName, float],
) -> StageName | None:
    fail_stats: dict[StageName, tuple[int, int]] = {}
    for pos, rec in enumerate(phys_logs[-4:]):
        fs = rec.get("failed_stage")
        if not rec.get("success") and fs:
            st = fs if isinstance(fs, StageName) else StageName(str(fs))
            prev_cnt, _ = fail_stats.get(st, (0, -1))
            fail_stats[st] = (prev_cnt + 1, pos)
    if fail_stats:
        return max(fail_stats.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]
    if incumbent_u is None:
        return None
    wmp = wm.predict(scene_feat, incumbent_u) if wm is not None else None
    worst_stage: StageName | None = None
    worst_pof = 2.0
    for st in StageName:
        tau = wm_stage_trust.get(st, 1.0)
        wm_m = (wmp.stage_margin_mean[st.value] if wmp is not None else 0.0) * tau
        wm_sd = (wmp.stage_margin_std[st.value] if wmp is not None else 0.35) / max(0.25, tau)
        gp_s = stage_res_gps.get(st)
        if gp_s is None:
            comb_m, comb_sd = wm_m, max(1e-4, wm_sd)
        else:
            rm, rsd = gp_s.predict(incumbent_u)
            comb_m = wm_m + rm
            comb_sd = math.sqrt(max(1e-6, wm_sd * wm_sd + rsd * rsd))
        pof = norm_cdf(comb_m / comb_sd)
        if pof < worst_pof:
            worst_pof = pof
            worst_stage = st
    return worst_stage


def _extract_best_grasp_params(agent_history: Sequence[dict[str, Any]]) -> dict[str, float] | None:
    for rec in reversed(agent_history):
        peaks = rec.get("tele_stage_peaks") or {}
        gn = max(
            float((peaks.get("grasp") or {}).get("gN", 0.0)),
            float((peaks.get("lift") or {}).get("gN", 0.0)),
        )
        if rec.get("success") or (gn >= 30.0 and rec.get("failed_stage") != "grasp"):
            return dict(rec.get("params") or {})
    return None


def _summarize_failed_params_by_stage(trials_out: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, dict[str, dict[str, float]]] = {}
    for st in StageName:
        st_rows = [r["params"] for r in trials_out if (not r["success"]) and r.get("failed_stage") == st.value]
        if not st_rows:
            continue
        pstats: dict[str, dict[str, float]] = {}
        for pname in STAGE_PARAM_SUBSPACE[st]:
            vals = [float(p[pname]) for p in st_rows]
            pstats[pname] = {
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
                "last": round(vals[-1], 4),
            }
        summary[st.value] = pstats
    return summary


def run_stage_iii_agentic_episode(
    *,
    evaluator: BlackBoxEvaluator,
    ctx: TaskContext,
    scene_spec: VirtualSceneSpec,
    initial_hints: list[WebARSpatialHint],
    residual_mm: float | None,
    wm: PortableStageWorldModel | None,
    mode: str,
    initial_wm_trust: dict[StageName, float] | None = None,
    spoken_verifier: SpokenConflictVerifier | None = None,
    naive_parser: NaiveSpokenParser | None = None,
    impact_agent: ImpactWorldModelAgent | None = None,
    spoken_feedback_fn: Callable[[StageName, int, dict[str, Any] | None], str] | None = None,
    oracle_answer_fn: Callable[[StageName, int], tuple[WebARSpatialHint, float]] | None = None,
    realign_fn: Callable[[list[WebARSpatialHint], int], tuple[list[WebARSpatialHint], float | None]] | None = None,
    pnp_reproj_err_px: float | None = None,
    initial_llm_stats: dict[str, Any] | None = None,
    budget: int = 12,
    human_budget: int = 0,
    proposal_pool: int | None = None,
    seed: int = 0,
    on_trial: Callable[[dict[str, Any]], None] | None = None,
    required_bounds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Run one Stage III 7D closed-loop episode across Suite 1 / Suite 2 / Suite 3 modes."""
    valid_modes = {
        "nolang_wm",
        "regex_wm",
        "qwen_semlang_wm",
        "rule_stage_wm",
        "naive_spoken_llm",
        "qwen_verified_wm",
        "rule_stage_wm_h0",
        "qwen_impact_wm",
    }
    if mode not in valid_modes:
        raise ValueError(f"Unsupported Stage III mode '{mode}', expected one of {sorted(valid_modes)}")
    if proposal_pool is not None and (not isinstance(proposal_pool, int) or proposal_pool < 1):
        raise ValueError("proposal_pool must be a positive integer or None")

    rng = random.Random(seed)
    scene_feat = scene_spec.feature_vector()

    global_bounds = dict(PARAM_BOUNDS)
    for name, (low, high) in (required_bounds or {}).items():
        lower, upper = PARAM_BOUNDS[name]
        if not lower <= low < high <= upper:
            raise ValueError(f"Invalid required bound for {name}: {(low, high)}")
        global_bounds[name] = low, high

    def constrain(bounds: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        for name, (low, high) in (required_bounds or {}).items():
            preferred_low, preferred_high = bounds[name]
            fitted = max(low, preferred_low), min(high, preferred_high)
            # A disjoint language hint cannot relax a task constraint.
            bounds[name] = fitted if fitted[1] - fitted[0] >= 0.0001 else (low, high)
        return bounds

    active_hints = copy.deepcopy(initial_hints)
    compiled_bounds, valid_hints = compile_webar_hints_to_prior(active_hints, min_confidence_for_hard_bounds=0.35)
    agent_bound_overrides: dict[str, tuple[float, float]] = {}
    eff_bounds = constrain(_compose_effective_bounds(compiled_bounds, agent_bound_overrides))
    seed_center = _seed_center_from_hints(valid_hints)
    wm_stage_trust: dict[StageName, float] = dict(initial_wm_trust) if initial_wm_trust else {st: 1.0 for st in StageName}

    X: list[list[float]] = []
    y_obj: list[float] = []
    X_stages: dict[StageName, list[list[float]]] = {st: [] for st in StageName}
    stage_observations: dict[StageName, list[tuple[float, float]]] = {st: [] for st in StageName}

    def fit_stage_residual_gp(stage: StageName) -> GaussianProcessRBF | None:
        if len(X_stages[stage]) < 2:
            return None
        tau = wm_stage_trust.get(stage, 1.0)
        # Center all observations on the same prior mean used to score candidates.
        residuals = [margin - tau * wm_mean for margin, wm_mean in stage_observations[stage]]
        gp = GaussianProcessRBF(lengthscale=0.24, noise_var=1e-3)
        gp.fit(X_stages[stage], residuals)
        return gp

    best_feas_u: list[float] | None = None
    best_feas_obj: float | None = None
    first_succ: int | None = None
    verified_best = False
    queries_used = 0
    realign_calls = 0
    repick_calls = 0
    override_calls = 0
    impact_refines = 0
    cur_residual_mm = None if residual_mm is None else float(residual_mm)
    cur_pnp_px = pnp_reproj_err_px
    asked_stages: set[StageName] = set()
    runtime_errors = 0
    wm_surprise_count = 0
    last_impact_trial = 0

    trials_out: list[dict[str, Any]] = []
    agent_history: list[dict[str, Any]] = []
    wm_traces: list[dict[str, Any]] = []
    mismatch_traces: list[dict[str, Any]] = []
    llm_decisions: list[dict[str, Any]] = []
    t0_wall = time.perf_counter()

    for t in range(1, budget + 1):
        action = AgentActionType.EXPLORE
        recovery_op = "none"
        is_verify = False
        anchor_u: list[float] | None = None
        dec_record: dict[str, Any] | None = None

        if t <= 2 or len(X) < 2:
            if wm is not None:
                # Sample mostly within eff_bounds when SemLang/prior narrowed bounds, plus global diversity
                in_box = sample_candidates(
                    384,
                    len(PARAM_NAMES),
                    rng,
                    bounds_dict=eff_bounds,
                    local_centers=[seed_center] if seed_center else None,
                )
                glo_box = sample_candidates(128, len(PARAM_NAMES), rng, bounds_dict=global_bounds)
                ranked, _ = _rank_candidates_trust_weighted(
                    wm,
                    scene_feat,
                    in_box + glo_box,
                    valid_hints,
                    wm_stage_trust,
                    beta_decay=1.0 if t == 1 else 0.5,
                    has_feasible=False,
                    top_k=16,
                )
                if not X:
                    u_next = ranked[0]
                else:
                    def _nov(cand: list[float]) -> float:
                        return math.sqrt(min(sum((cand[j] - px[j]) ** 2 for j in range(len(cand))) for px in X))

                    u_next = max(
                        enumerate(ranked),
                        key=lambda kv: (1.0 - 0.03 * kv[0]) + 0.6 * min(0.5, _nov(kv[1])),
                    )[1]
            else:
                if proposal_pool is not None:
                    in_box = sample_candidates(
                        384, len(PARAM_NAMES), rng, bounds_dict=eff_bounds,
                        local_centers=[seed_center] if seed_center else None,
                    )
                    glo_box = sample_candidates(128, len(PARAM_NAMES), rng, bounds_dict=global_bounds)
                    cands = in_box + glo_box
                else:
                    cands = sample_candidates(48, len(PARAM_NAMES), rng, bounds_dict=eff_bounds, local_centers=[seed_center] if seed_center else None)
                u_next = max(cands, key=lambda u: prior_weight_at_point(u, valid_hints) + 0.05 * rng.random()) if valid_hints else cands[0]
        else:
            gp_y = GaussianProcessRBF(lengthscale=0.36, noise_var=1e-3)
            gp_y.fit(X, y_obj)
            stage_res_gps = {st: fit_stage_residual_gp(st) for st in StageName}

            def update_stage_trust(stage: StageName, trust: float) -> None:
                if wm_stage_trust.get(stage, 1.0) != trust:
                    wm_stage_trust[stage] = trust
                    stage_res_gps[stage] = fit_stage_residual_gp(stage)

            phys_logs = [r for r in trials_out if r["runtime_error"] is None]
            bottleneck = _identify_bottleneck_trust_weighted(
                phys_logs,
                stage_res_gps,
                best_feas_u,
                scene_feat,
                wm,
                wm_stage_trust,
            ) or StageName.GRASP
            recent_fails = sum(1 for r in phys_logs[-3:] if not r["success"])
            stagnating = (best_feas_obj is None and recent_fails >= 2) or (recent_fails == 3)
            last_surprise = wm_traces[-1] if wm_traces else {}
            high_res = cur_residual_mm is not None and cur_residual_mm > 2.5
            wm_drift = (realign_calls == 0) and any(bool(tr.get("drift_suspected_by_wm")) for tr in wm_traces[-2:])
            wm_bad = bool(last_surprise.get("bad_suggestion_confirmed_by_wm"))
            avail_repick_stages = [st for st in StageName if st not in asked_stages]
            best_grasp = _extract_best_grasp_params(agent_history)

            do_verify = best_feas_u is not None and not verified_best and t == budget
            can_ask_human = (
                (human_budget > 0)
                and best_feas_u is None
                and stagnating
                and queries_used < human_budget
                and ((realign_calls == 0) or bool(avail_repick_stages))
            )
            can_impact_rescue = (
                mode == "qwen_impact_wm"
                and impact_agent is not None
                and best_feas_u is None
                and (len(phys_logs) >= 2 and not phys_logs[-1]["success"])
                and (t - last_impact_trial >= 2)
            )

            if do_verify:
                u_next = list(best_feas_u)
                action = AgentActionType.VERIFY
                is_verify = True
            else:
                if can_ask_human and mode in ("qwen_verified_wm", "naive_spoken_llm", "rule_stage_wm"):
                    queries_used += 1
                    action = AgentActionType.ASK_HUMAN
                    spoken_text = (
                        spoken_feedback_fn(bottleneck, queries_used, agent_history[-1] if agent_history else None)
                        if spoken_feedback_fn is not None
                        else ""
                    )
                    choose_realign = False
                    target_stage = bottleneck

                    if mode == "qwen_verified_wm" and spoken_verifier is not None:
                        allowed = (["REALIGN"] if realign_calls == 0 else []) + [
                            "APPLY_SPOKEN_REFINEMENT",
                            "OVERRIDE_WITH_PHYSICAL_REFINEMENT",
                        ]
                        latest_copy = dict(agent_history[-1])
                        base_cues = list(latest_copy.get("physical_cues") or [])
                        for c in (last_surprise.get("cues") or []):
                            if c not in base_cues:
                                base_cues.append(c)
                        latest_copy["physical_cues"] = base_cues
                        latest_copy["wm_surprise"] = last_surprise
                        state = {
                            "trial_index": t,
                            "remaining_rollouts": budget - t + 1,
                            "remaining_queries": human_budget - queries_used,
                            "grounding_residual_mm": None if cur_residual_mm is None else round(cur_residual_mm, 3),
                            "bottleneck_stage": bottleneck.value,
                            "spoken_feedback": spoken_text,
                            "allowed_actions": allowed,
                            "active_bounds": {p: [round(lo, 4), round(hi, 4)] for p, (lo, hi) in eff_bounds.items()},
                            "param_bounds": {p: list(b) for p, b in PARAM_BOUNDS.items()},
                            "latest_trial": latest_copy,
                            "best_grasp_params": best_grasp,
                            "recent_rollouts": agent_history[-3:],
                        }
                        if pnp_reproj_err_px is not None:
                            state["pnp_reproj_err_px"] = None if cur_pnp_px is None else round(cur_pnp_px, 3)
                        dec_record = spoken_verifier.verify_and_act(state)
                        llm_decisions.append({"trial": t, **dec_record})
                        choose_realign = (realign_calls == 0) and (dec_record["action"] == "REALIGN")
                        if dec_record["action"] == "OVERRIDE_WITH_PHYSICAL_REFINEMENT":
                            override_calls += 1
                        if not choose_realign:
                            if dec_record.get("target_stage") in _STAGE_NAMES_STR:
                                target_stage = StageName(dec_record["target_stage"])
                            for st_k, tv in (dec_record.get("wm_stage_trust_updates") or {}).items():
                                update_stage_trust(StageName(st_k), float(tv))
                            for adj in (dec_record.get("bound_adjustments") or []):
                                agent_bound_overrides[adj["param"]] = (float(adj["low"]), float(adj["high"]))
                    elif mode == "naive_spoken_llm" and naive_parser is not None:
                        allowed = (["REALIGN"] if realign_calls == 0 else []) + ["APPLY_SPOKEN_REFINEMENT"]
                        latest_basic = {
                            "t": agent_history[-1]["t"],
                            "failed_stage": agent_history[-1]["failed_stage"],
                            "params": agent_history[-1]["params"],
                        }
                        state = {
                            "trial_index": t,
                            "remaining_rollouts": budget - t + 1,
                            "grounding_residual_mm": None if cur_residual_mm is None else round(cur_residual_mm, 3),
                            "bottleneck_stage": bottleneck.value,
                            "spoken_feedback": spoken_text,
                            "allowed_actions": allowed,
                            "active_bounds": {p: [round(lo, 4), round(hi, 4)] for p, (lo, hi) in eff_bounds.items()},
                            "param_bounds": {p: list(b) for p, b in PARAM_BOUNDS.items()},
                            "latest_trial_basic": latest_basic,
                        }
                        dec_record = naive_parser.parse_and_act(state)
                        llm_decisions.append({"trial": t, **dec_record})
                        choose_realign = (realign_calls == 0) and (dec_record["action"] == "REALIGN")
                        if not choose_realign:
                            if dec_record.get("target_stage") in _STAGE_NAMES_STR:
                                target_stage = StageName(dec_record["target_stage"])
                            for adj in (dec_record.get("bound_adjustments") or []):
                                agent_bound_overrides[adj["param"]] = (float(adj["low"]), float(adj["high"]))
                    else:
                        choose_realign = (realign_calls == 0) and ((high_res and not wm_bad) or wm_drift)
                        if not choose_realign and target_stage in asked_stages and avail_repick_stages:
                            target_stage = avail_repick_stages[0]

                    if choose_realign:
                        realign_calls += 1
                        recovery_op = "realign"
                        if realign_fn is not None:
                            active_hints, cur_residual_mm = realign_fn(active_hints, t)
                        elif cur_residual_mm is not None:
                            cur_residual_mm = max(0.5, min(1.8, cur_residual_mm * 0.25))
                        cur_pnp_px = None  # Verify again only when a new reprojection reading is available.
                    else:
                        repick_calls += 1
                        recovery_op = f"spoken:{target_stage.value}"
                        asked_stages.add(target_stage)
                        if oracle_answer_fn is not None:
                            new_hint, _ = oracle_answer_fn(target_stage, queries_used)
                            active_hints.append(new_hint)
                        elif mode == "rule_stage_wm" and spoken_text:
                            rx_hints, _, _ = RegexKeywordCompiler().compile(spoken_text)
                            active_hints.extend([h for h in rx_hints if h.hint_id != "webar_click_anchor"])

                    active_hints = _prune_stale_hints_on_overrides(active_hints, agent_bound_overrides)
                    compiled_bounds, valid_hints = compile_webar_hints_to_prior(
                        active_hints, min_confidence_for_hard_bounds=0.35
                    )
                    eff_bounds = constrain(_compose_effective_bounds(compiled_bounds, agent_bound_overrides))
                    seed_center = _seed_center_from_hints(valid_hints)
                    if agent_bound_overrides:
                        adj_center = list(seed_center) if seed_center else [0.5] * len(PARAM_NAMES)
                        for pn, (blo, bhi) in agent_bound_overrides.items():
                            idx = PARAM_NAMES.index(pn)
                            glo, ghi = PARAM_BOUNDS[pn]
                            adj_center[idx] = max(0.0, min(1.0, (0.5 * (blo + bhi) - glo) / (ghi - glo)))
                        seed_center = adj_center
                        anchor_u = adj_center
                elif can_impact_rescue:
                    last_impact_trial = t
                    recent_rich = []
                    for ah, mm in zip(agent_history[-3:], mismatch_traces[-3:]):
                        rec = dict(ah)
                        rec["wm_mismatch_cues"] = mm.get("cues", [])
                        rec["wm_mismatched_stages"] = mm.get("mismatched_stages", [])
                        recent_rich.append(rec)
                    impact_state = {
                        "trial_index": t,
                        "remaining_rollouts": budget - t + 1,
                        "bottleneck_stage": bottleneck.value,
                        "active_bounds": {p: [round(lo, 4), round(hi, 4)] for p, (lo, hi) in eff_bounds.items()},
                        "wm_stage_trust": {st.value: wm_stage_trust[st] for st in StageName},
                        "best_grasp_params": best_grasp,
                        "failed_param_summary": _summarize_failed_params_by_stage(phys_logs),
                        "recent_trials": recent_rich,
                        "param_bounds": {p: list(b) for p, b in PARAM_BOUNDS.items()},
                    }
                    imp_res = impact_agent.propose(impact_state)
                    for mst in (imp_res.get("mismatched_stages") or []):
                        st_e = StageName(mst)
                        update_stage_trust(st_e, min(wm_stage_trust.get(st_e, 1.0), 0.15))
                    best_hyp, selected_bounds = evaluate_hypothesis_impact(
                        imp_res["hypotheses"],
                        base_bounds=eff_bounds,
                        wm=wm,
                        scene_feat=scene_feat,
                        stage_res_gps=stage_res_gps,
                        wm_stage_trust=wm_stage_trust,
                        failed_points_u=X,
                        best_grasp_params=best_grasp,
                        rng=rng,
                    )
                    for adj in (best_hyp.get("bound_adjustments") or []):
                        agent_bound_overrides[adj["param"]] = (float(adj["low"]), float(adj["high"]))
                    active_hints = _prune_stale_hints_on_overrides(active_hints, agent_bound_overrides)
                    compiled_bounds, valid_hints = compile_webar_hints_to_prior(
                        active_hints, min_confidence_for_hard_bounds=0.35
                    )
                    eff_bounds = _compose_effective_bounds(compiled_bounds, selected_bounds)
                    eff_bounds = constrain(_compose_effective_bounds(eff_bounds, agent_bound_overrides))
                    seed_center = _seed_center_from_hints(valid_hints)
                    if best_hyp.get("anchor_mode") == "farthest_from_failure":
                        anchor_u = select_farthest_anchor(X, eff_bounds, rng)
                    else:
                        anchor_u = [
                            max(0.0, min(1.0, (0.5 * (eff_bounds[pn][0] + eff_bounds[pn][1]) - PARAM_BOUNDS[pn][0]) / (PARAM_BOUNDS[pn][1] - PARAM_BOUNDS[pn][0])))
                            for pn in PARAM_NAMES
                        ]
                    recovery_op = f"impact_refine:{best_hyp.get('name', 'hyp')}"
                    impact_refines += 1
                    dec_record = {"diagnosis": imp_res["physical_diagnosis"], "selected_hypothesis": best_hyp, "wm_stage_trust": {st.value: wm_stage_trust[st] for st in StageName}}
                    llm_decisions.append({"trial": t, **dec_record})

                # Select next candidate inside updated eff_bounds with trust-weighted WM + Residual GP
                local_centers = [c for c in (best_feas_u, anchor_u, seed_center) if c is not None]
                sub_indices = [PARAM_NAMES.index(p) for p in STAGE_PARAM_SUBSPACE[bottleneck]] if bottleneck else None
                raw_pool = sample_candidates(
                    proposal_pool if proposal_pool is not None else (512 if wm is not None else 84),
                    len(PARAM_NAMES),
                    rng,
                    bounds_dict=eff_bounds,
                    local_centers=local_centers or None,
                    subspace_indices=sub_indices,
                )
                beta_decay = 2.4 / max(1, t - 2)
                cands, wm_preds = _rank_candidates_trust_weighted(
                    wm,
                    scene_feat,
                    raw_pool,
                    valid_hints,
                    wm_stage_trust,
                    beta_decay=beta_decay,
                    has_feasible=best_feas_obj is not None,
                    top_k=64,
                    rank_prior=(proposal_pool is not None and wm is None),
                )
                best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                best_acq = -1.0
                u_next = cands[0]
                for u, wmp in zip(cands, wm_preds):
                    m_y, s_y = gp_y.predict(u)
                    mean_tau = sum(wm_stage_trust.values()) / 4.0
                    if wmp is not None and len(X) < 5 and mean_tau > 0.6:
                        m_y = 0.5 * m_y + 0.5 * wmp.objective_mean
                    joint_pof = 1.0
                    for st in StageName:
                        tau = wm_stage_trust.get(st, 1.0)
                        wm_m = (wmp.stage_margin_mean[st.value] if wmp is not None else 0.0) * tau
                        wm_sd = (wmp.stage_margin_std[st.value] if wmp is not None else 0.35) / max(0.25, tau)
                        gp_s = stage_res_gps[st]
                        if gp_s is None:
                            comb_m, comb_sd = wm_m, max(1e-4, wm_sd)
                        else:
                            rm, rsd = gp_s.predict(u)
                            comb_m = wm_m + rm
                            comb_sd = math.sqrt(max(1e-6, wm_sd * wm_sd + rsd * rsd))
                        joint_pof *= norm_cdf(comb_m / comb_sd)
                    pw = prior_weight_at_point(u, valid_hints) ** beta_decay if valid_hints else 1.0
                    acq = (
                        joint_pof * (0.25 + 0.75 * pw)
                        if best_feas_obj is None
                        else (expected_improvement(m_y, s_y, best_y) + 1e-4) * joint_pof * pw
                    )
                    if acq > best_acq:
                        best_acq = acq
                        u_next = u

        params = SkillParams.from_unit(u_next)
        if any(not low - 1e-9 <= getattr(params, name) <= high + 1e-9
               for name, (low, high) in (required_bounds or {}).items()):
            raise RuntimeError("Candidate violates a mandatory search bound")
        pred_before = wm.predict(scene_feat, u_next) if wm is not None else None
        res = evaluator.evaluate(ctx, params, is_verification=is_verify)
        tele = getattr(evaluator, "last_telemetry", None)
        obs_stages = res.executed_stages if res.executed_stages else list(StageName)

        if res.runtime_error is not None:
            runtime_errors += 1
        else:
            X.append(u_next)
            y_obj.append(res.objective_score)
            for st in obs_stages:
                wm_mean = pred_before.stage_margin_mean[st.value] if pred_before is not None else 0.0
                X_stages[st].append(u_next)
                stage_observations[st].append((res.stage_margins[st], wm_mean))
            if active_hints:
                active_hints = update_hint_reliabilities(active_hints, params, res)
                compiled_bounds, valid_hints = compile_webar_hints_to_prior(active_hints, min_confidence_for_hard_bounds=0.35)
                eff_bounds = constrain(_compose_effective_bounds(compiled_bounds, agent_bound_overrides))
                seed_center = _seed_center_from_hints(valid_hints)

        if pred_before is not None:
            surp = compute_world_model_surprise(
                pred_before,
                success=res.success,
                failed_stage=res.failed_stage.value if res.failed_stage else None,
                telemetry=tele,
            )
            if surp["drift_suspected_by_wm"]:
                wm_surprise_count += 1
            wm_traces.append(surp)
        else:
            wm_traces.append({})

        mm_rep = compute_wm_mismatch_report(pred_before, params=params, res=res, telemetry=tele)
        mismatch_traces.append(mm_rep)

        if res.success:
            if first_succ is None:
                first_succ = t
            if best_feas_obj is None or res.objective_score > best_feas_obj:
                best_feas_obj = res.objective_score
                best_feas_u = list(u_next)
                verified_best = is_verify
            elif is_verify:
                verified_best = True

        trials_out.append(
            {
                "trial_index": t,
                "action_taken": action.value,
                "recovery_op": recovery_op,
                "success": bool(res.success),
                "failed_stage": res.failed_stage.value if res.failed_stage else None,
                "executed_stages": [s.value for s in res.executed_stages],
                "runtime_error": res.runtime_error,
                "objective_score": round(float(res.objective_score), 4),
                "params": {k: round(float(v), 5) for k, v in params.to_dict().items()},
                "residual_mm": None if cur_residual_mm is None else round(cur_residual_mm, 3),
                "wm_stage_trust": {st.value: wm_stage_trust[st] for st in StageName},
                "wm_mismatch_cues": mm_rep.get("cues", []),
                "agent_decision": dec_record,
            }
        )
        if on_trial is not None:
            on_trial(trials_out[-1])
        agent_history.append(
            summarize_trial_for_agent(
                trial_index=t,
                action_taken=action.value,
                recovery_op=recovery_op,
                params=params,
                res=res,
                telemetry=tele,
            )
        )

    # Collect LLM telemetry from active client or upfront compiler stats
    llm_stats: dict[str, Any] = {
        "calls": 0,
        "fallback_count": 0,
        "api_error_count": 0,
        "downgrade_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }
    active_client: _QwenJsonClient | None = None
    if mode == "qwen_verified_wm" and spoken_verifier is not None:
        active_client = spoken_verifier.client
    elif mode == "naive_spoken_llm" and naive_parser is not None:
        active_client = naive_parser.client
    elif mode == "qwen_impact_wm" and impact_agent is not None:
        active_client = impact_agent.client
    reported_stats = [initial_llm_stats or {}, active_client.stats() if active_client else {}]
    for key in llm_stats:
        llm_stats[key] = sum(int(report.get(key, 0)) for report in reported_stats)
    llm_stats["per_decision"] = [decision for report in reported_stats for decision in report.get("per_decision", [])]
    llm_stats["model"] = next((report["model"] for report in reported_stats if "model" in report), None)

    return {
        "env_seed": scene_spec.env_seed,
        "scene_id": scene_spec.scene_id,
        "mode": mode,
        "final_success": best_feas_obj is not None,
        "first_success_trial": first_succ,
        "best_feasible_objective": round(float(best_feas_obj), 4) if best_feas_obj is not None else None,
        "verified_best": verified_best,
        "human_queries_used": queries_used,
        "realign_calls": realign_calls,
        "repick_calls": repick_calls,
        "override_calls": override_calls,
        "impact_refines": impact_refines,
        "wm_surprise_flags": wm_surprise_count,
        "runtime_error_count": runtime_errors,
        "wm_stage_trust": {st.value: wm_stage_trust[st] for st in StageName},
        "llm_stats": llm_stats,
        "llm_decisions": llm_decisions,
        "wall_sec": round(time.perf_counter() - t0_wall, 2),
        "trials": trials_out,
    }
