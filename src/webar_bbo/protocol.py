"""Core pure-stdlib protocol, 7D parameter space, WebAR spatial hints, and evaluator/oracle contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any


class SchemaValidationError(ValueError):
    """Raised when skill parameters, hints, or task contexts violate bounds or schema contracts."""


class StageName(str, Enum):
    GRASP = "grasp"
    LIFT = "lift"
    TRANSPORT = "transport"
    INSERT = "insert"


STAGE_ORDER: tuple[StageName, ...] = (
    StageName.GRASP,
    StageName.LIFT,
    StageName.TRANSPORT,
    StageName.INSERT,
)


def derive_executed_stages(
    failed_stage: StageName | None,
    runtime_error: str | None = None,
) -> list[StageName]:
    """Return only stages actually executed before sequential early termination (empty on runtime crash)."""
    if runtime_error is not None:
        return []
    if failed_stage is None:
        return list(STAGE_ORDER)
    idx = STAGE_ORDER.index(failed_stage)
    return list(STAGE_ORDER[: idx + 1])


PARAM_NAMES: tuple[str, ...] = (
    "grasp_height",
    "approach_offset",
    "grip_width",
    "lift_speed",
    "pre_place_height",
    "insert_speed",
    "release_height",
)

PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "grasp_height": (0.02, 0.14),
    "approach_offset": (0.02, 0.16),
    "grip_width": (0.012, 0.055),
    "lift_speed": (0.05, 0.60),
    "pre_place_height": (0.03, 0.22),
    "insert_speed": (0.02, 0.45),
    "release_height": (0.002, 0.050),
}

STAGE_PARAM_SUBSPACE: dict[StageName, tuple[str, ...]] = {
    StageName.GRASP: ("grasp_height", "approach_offset", "grip_width"),
    StageName.LIFT: ("grasp_height", "grip_width", "lift_speed"),
    StageName.TRANSPORT: ("approach_offset", "pre_place_height"),
    StageName.INSERT: ("pre_place_height", "insert_speed", "release_height"),
}


class HintKind(str, Enum):
    GRASP_POINT_MARKER = "grasp_point_marker"
    AVOID_VOLUME_BOX = "avoid_volume_box"
    INSERTION_AXIS_GUIDE = "insertion_axis_guide"
    SPEED_CAUTION_TAG = "speed_caution_tag"
    GRIP_TIGHTNESS_TAG = "grip_tightness_tag"
    STAGE_CORRECTION_FEEDBACK = "stage_correction_feedback"


class TransferScope(str, Enum):
    FRAME_RELATIVE_INVARIANT = "frame_relative_invariant"
    OBJECT_GEOMETRY_DEPENDENT = "object_geometry_dependent"
    CLEARANCE_DEPENDENT = "clearance_dependent"
    TASK_SPECIFIC = "task_specific"


class AgentActionType(str, Enum):
    EXPLORE = "EXPLORE"
    VERIFY = "VERIFY"
    ASK_HUMAN = "ASK_HUMAN"


class MethodId(str, Enum):
    B1_STANDARD_CBO = "B1_STANDARD_CBO"
    B2_STATIC_PRIOR_BO = "B2_STATIC_PRIOR_BO"
    B3_GENERIC_LLM_BBO = "B3_GENERIC_LLM_BBO"
    B4_INTERACTIVE_BO = "B4_INTERACTIVE_BO"
    FULL_AGENTIC_WEBAR_BBO = "FULL_AGENTIC_WEBAR_BBO"


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


@dataclass
class SkillParams:
    grasp_height: float
    approach_offset: float
    grip_width: float
    lift_speed: float
    pre_place_height: float
    insert_speed: float
    release_height: float

    def to_vector(self) -> list[float]:
        return [float(getattr(self, name)) for name in PARAM_NAMES]

    @classmethod
    def from_vector(cls, vec: list[float]) -> SkillParams:
        if len(vec) != len(PARAM_NAMES):
            raise SchemaValidationError(f"Expected 7D vector, got length {len(vec)}")
        return cls(*[float(v) for v in vec])

    def to_unit(self) -> list[float]:
        out: list[float] = []
        for name in PARAM_NAMES:
            lo, hi = PARAM_BOUNDS[name]
            val = float(getattr(self, name))
            out.append(max(0.0, min(1.0, (val - lo) / (hi - lo))))
        return out

    @classmethod
    def from_unit(cls, u: list[float]) -> SkillParams:
        if len(u) != len(PARAM_NAMES):
            raise SchemaValidationError(f"Expected 7D unit vector, got length {len(u)}")
        vals: list[float] = []
        for name, uv in zip(PARAM_NAMES, u):
            lo, hi = PARAM_BOUNDS[name]
            clamped = max(0.0, min(1.0, float(uv)))
            vals.append(lo + clamped * (hi - lo))
        return cls(*vals)

    def clamp(self) -> SkillParams:
        vals: dict[str, float] = {}
        for name in PARAM_NAMES:
            lo, hi = PARAM_BOUNDS[name]
            vals[name] = max(lo, min(hi, float(getattr(self, name))))
        return SkillParams(**vals)

    def to_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in PARAM_NAMES}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SkillParams:
        return cls(**{name: float(data[name]) for name in PARAM_NAMES})


@dataclass(frozen=True)
class TaskContext:
    task_id: str
    tube_diameter_m: float
    tube_height_m: float
    tube_mass_kg: float
    com_height_m: float
    surface_friction: float
    rack_height_m: float
    slot_clearance_mm: float
    obstacle_height_m: float
    obstacle_lateral_gap_m: float
    rack_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "tube_diameter_m": float(self.tube_diameter_m),
            "tube_height_m": float(self.tube_height_m),
            "tube_mass_kg": float(self.tube_mass_kg),
            "com_height_m": float(self.com_height_m),
            "surface_friction": float(self.surface_friction),
            "rack_height_m": float(self.rack_height_m),
            "slot_clearance_mm": float(self.slot_clearance_mm),
            "obstacle_height_m": float(self.obstacle_height_m),
            "obstacle_lateral_gap_m": float(self.obstacle_lateral_gap_m),
            "rack_offset_xyz": [float(v) for v in self.rack_offset_xyz],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskContext:
        off = data["rack_offset_xyz"]
        return cls(
            task_id=str(data["task_id"]),
            tube_diameter_m=float(data["tube_diameter_m"]),
            tube_height_m=float(data["tube_height_m"]),
            tube_mass_kg=float(data["tube_mass_kg"]),
            com_height_m=float(data["com_height_m"]),
            surface_friction=float(data["surface_friction"]),
            rack_height_m=float(data["rack_height_m"]),
            slot_clearance_mm=float(data["slot_clearance_mm"]),
            obstacle_height_m=float(data["obstacle_height_m"]),
            obstacle_lateral_gap_m=float(data["obstacle_lateral_gap_m"]),
            rack_offset_xyz=(float(off[0]), float(off[1]), float(off[2])),
        )


@dataclass
class SkillEvalResult:
    params: SkillParams
    success: bool
    failed_stage: StageName | None
    dropped: bool
    collided: bool
    max_tilt_rad: float
    pos_error_m: float
    exec_time_sec: float
    stage_margins: dict[StageName, float]
    objective_score: float
    sim_ms: float = 0.0
    is_verification: bool = False
    executed_stages: list[StageName] = field(default_factory=list)
    runtime_error: str | None = None

    def __post_init__(self) -> None:
        if not self.executed_stages and self.runtime_error is None:
            self.executed_stages = derive_executed_stages(self.failed_stage, None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "params": self.params.to_dict(),
            "success": bool(self.success),
            "failed_stage": self.failed_stage.value if self.failed_stage else None,
            "dropped": bool(self.dropped),
            "collided": bool(self.collided),
            "max_tilt_rad": float(self.max_tilt_rad),
            "pos_error_m": float(self.pos_error_m),
            "exec_time_sec": float(self.exec_time_sec),
            "stage_margins": {k.value: float(v) for k, v in self.stage_margins.items()},
            "objective_score": float(self.objective_score),
            "sim_ms": float(self.sim_ms),
            "is_verification": bool(self.is_verification),
            "executed_stages": [s.value for s in self.executed_stages],
            "runtime_error": self.runtime_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SkillEvalResult:
        fs = data.get("failed_stage")
        failed_stage = StageName(fs) if fs is not None else None
        rt_err = data.get("runtime_error")
        if "executed_stages" in data and data["executed_stages"] is not None:
            exec_stages = [StageName(s) for s in data["executed_stages"]]
        else:
            exec_stages = derive_executed_stages(failed_stage, rt_err)
        return cls(
            params=SkillParams.from_dict(data["params"]),
            success=bool(data["success"]),
            failed_stage=failed_stage,
            dropped=bool(data["dropped"]),
            collided=bool(data["collided"]),
            max_tilt_rad=float(data["max_tilt_rad"]),
            pos_error_m=float(data["pos_error_m"]),
            exec_time_sec=float(data["exec_time_sec"]),
            stage_margins={
                StageName(k): float(v) for k, v in data["stage_margins"].items()
            },
            objective_score=float(data["objective_score"]),
            sim_ms=float(data.get("sim_ms", 0.0)),
            is_verification=bool(data.get("is_verification", False)),
            executed_stages=exec_stages,
            runtime_error=str(rt_err) if rt_err is not None else None,
        )


@dataclass
class WebARSpatialHint:
    hint_id: str
    hint_kind: HintKind
    target_stage: StageName | None
    target_params: list[str]
    prior_center: dict[str, float]
    prior_std: dict[str, float]
    hard_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    confidence: float = 0.85
    transfer_scope: TransferScope = TransferScope.TASK_SPECIFIC
    source_utterance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "hint_id": self.hint_id,
            "hint_kind": self.hint_kind.value,
            "target_stage": self.target_stage.value if self.target_stage else None,
            "target_params": list(self.target_params),
            "prior_center": {str(k): float(v) for k, v in self.prior_center.items()},
            "prior_std": {str(k): float(v) for k, v in self.prior_std.items()},
            "hard_bounds": {
                str(k): [float(b[0]), float(b[1])] for k, b in self.hard_bounds.items()
            },
            "confidence": float(self.confidence),
            "transfer_scope": self.transfer_scope.value,
            "source_utterance": self.source_utterance,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WebARSpatialHint:
        ts = data.get("target_stage")
        return cls(
            hint_id=str(data["hint_id"]),
            hint_kind=HintKind(data["hint_kind"]),
            target_stage=StageName(ts) if ts is not None else None,
            target_params=[str(p) for p in data["target_params"]],
            prior_center={str(k): float(v) for k, v in data["prior_center"].items()},
            prior_std={str(k): float(v) for k, v in data["prior_std"].items()},
            hard_bounds={
                str(k): (float(b[0]), float(b[1]))
                for k, b in data.get("hard_bounds", {}).items()
            },
            confidence=float(data["confidence"]),
            transfer_scope=TransferScope(data["transfer_scope"]),
            source_utterance=str(data.get("source_utterance", "")),
        )


@dataclass
class OptimizationTrialRecord:
    task_id: str
    method_id: MethodId
    trial_index: int
    action_type: AgentActionType
    params: SkillParams
    eval_result: SkillEvalResult
    best_feasible_obj_so_far: float | None
    first_success_trial: int | None
    human_queries_used: int
    human_clicks: int
    human_interaction_sec: float
    llm_input_tokens: int
    llm_output_tokens: int
    optimizer_overhead_ms: float
    active_hint_confidences: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "method_id": self.method_id.value,
            "trial_index": int(self.trial_index),
            "action_type": self.action_type.value,
            "params": self.params.to_dict(),
            "eval_result": self.eval_result.to_dict(),
            "best_feasible_obj_so_far": (
                float(self.best_feasible_obj_so_far)
                if self.best_feasible_obj_so_far is not None
                else None
            ),
            "first_success_trial": self.first_success_trial,
            "human_queries_used": int(self.human_queries_used),
            "human_clicks": int(self.human_clicks),
            "human_interaction_sec": float(self.human_interaction_sec),
            "llm_input_tokens": int(self.llm_input_tokens),
            "llm_output_tokens": int(self.llm_output_tokens),
            "optimizer_overhead_ms": float(self.optimizer_overhead_ms),
            "active_hint_confidences": {
                str(k): float(v) for k, v in self.active_hint_confidences.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OptimizationTrialRecord:
        return cls(
            task_id=str(data["task_id"]),
            method_id=MethodId(data["method_id"]),
            trial_index=int(data["trial_index"]),
            action_type=AgentActionType(data["action_type"]),
            params=SkillParams.from_dict(data["params"]),
            eval_result=SkillEvalResult.from_dict(data["eval_result"]),
            best_feasible_obj_so_far=data.get("best_feasible_obj_so_far"),
            first_success_trial=data.get("first_success_trial"),
            human_queries_used=int(data["human_queries_used"]),
            human_clicks=int(data["human_clicks"]),
            human_interaction_sec=float(data["human_interaction_sec"]),
            llm_input_tokens=int(data["llm_input_tokens"]),
            llm_output_tokens=int(data["llm_output_tokens"]),
            optimizer_overhead_ms=float(data["optimizer_overhead_ms"]),
            active_hint_confidences={
                str(k): float(v) for k, v in data.get("active_hint_confidences", {}).items()
            },
        )


@dataclass
class RunSummary:
    task_id: str
    method_id: MethodId
    prior_regime: str
    seed: int
    budget: int
    human_budget: int
    final_success: bool
    best_feasible_objective: float | None
    first_success_trial: int | None
    total_trials: int
    human_queries_used: int
    total_human_clicks: int
    total_human_sec: float
    total_llm_tokens: int
    total_sim_ms: float
    total_optimizer_ms: float
    verified_best: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "method_id": self.method_id.value,
            "prior_regime": self.prior_regime,
            "seed": int(self.seed),
            "budget": int(self.budget),
            "human_budget": int(self.human_budget),
            "final_success": bool(self.final_success),
            "best_feasible_objective": (
                float(self.best_feasible_objective)
                if self.best_feasible_objective is not None
                else None
            ),
            "first_success_trial": self.first_success_trial,
            "total_trials": int(self.total_trials),
            "human_queries_used": int(self.human_queries_used),
            "total_human_clicks": int(self.total_human_clicks),
            "total_human_sec": float(self.total_human_sec),
            "total_llm_tokens": int(self.total_llm_tokens),
            "total_sim_ms": float(self.total_sim_ms),
            "total_optimizer_ms": float(self.total_optimizer_ms),
            "verified_best": bool(self.verified_best),
        }


class BlackBoxEvaluator(ABC):
    """Interface shared by the pure-Python physics evaluator and MuJoCo/robosuite backends."""

    @abstractmethod
    def evaluate(
        self,
        ctx: TaskContext,
        params: SkillParams,
        is_verification: bool = False,
    ) -> SkillEvalResult:
        """Execute a 7D skill parameter vector and return stage diagnostics and objective score."""


class HumanOracle(ABC):
    """Interface modeling initial WebAR spatial hints and interactive stage clarification replies."""

    @abstractmethod
    def initial_hints(self, ctx: TaskContext) -> tuple[list[WebARSpatialHint], int, float]:
        """Return (hints, human_clicks, interaction_sec) provided before trial 1."""

    @abstractmethod
    def answer_query(
        self,
        ctx: TaskContext,
        stage: StageName | None,
        last_result: SkillEvalResult | None,
    ) -> tuple[WebARSpatialHint, int, float]:
        """Return (targeted_hint, human_clicks, interaction_sec) for an ASK_HUMAN query."""


def validate_params(params: SkillParams) -> None:
    """Validate all 7 skill parameters lie within PARAM_BOUNDS."""
    for name in PARAM_NAMES:
        val = getattr(params, name)
        if not _is_finite(val):
            raise SchemaValidationError(f"Parameter {name} must be finite, got {val!r}")
        lo, hi = PARAM_BOUNDS[name]
        if val < lo - 1e-12 or val > hi + 1e-12:
            raise SchemaValidationError(
                f"Parameter {name}={val} out of bounds [{lo}, {hi}]"
            )


def validate_task_context(ctx: TaskContext) -> None:
    """Validate physical task context dimensions."""
    if not ctx.task_id.strip():
        raise SchemaValidationError("task_id must be non-empty")
    for fname in (
        "tube_diameter_m",
        "tube_height_m",
        "tube_mass_kg",
        "com_height_m",
        "surface_friction",
        "slot_clearance_mm",
    ):
        val = getattr(ctx, fname)
        if not _is_finite(val) or val <= 0.0:
            raise SchemaValidationError(f"{fname} must be positive finite, got {val!r}")
    if len(ctx.rack_offset_xyz) != 3 or not all(_is_finite(v) for v in ctx.rack_offset_xyz):
        raise SchemaValidationError("rack_offset_xyz must contain 3 finite numbers")


def validate_hint(hint: WebARSpatialHint) -> None:
    """Validate WebAR spatial hint targets, variances, bounds, and confidence."""
    if not hint.hint_id.strip():
        raise SchemaValidationError("hint_id must be non-empty")
    if not (0.0 <= hint.confidence <= 1.0):
        raise SchemaValidationError(f"confidence={hint.confidence} must lie in [0, 1]")
    for p in hint.target_params:
        if p not in PARAM_BOUNDS:
            raise SchemaValidationError(f"Unknown parameter {p!r} in hint {hint.hint_id}")
    for p, val in hint.prior_center.items():
        if p not in PARAM_BOUNDS or not _is_finite(val):
            raise SchemaValidationError(f"Invalid prior_center for {p!r} in {hint.hint_id}")
    for p, std in hint.prior_std.items():
        if p not in PARAM_BOUNDS or not _is_finite(std) or std <= 0.0:
            raise SchemaValidationError(f"Invalid prior_std for {p!r} in {hint.hint_id}")
    for p, (lo, hi) in hint.hard_bounds.items():
        if p not in PARAM_BOUNDS or lo > hi:
            raise SchemaValidationError(f"Invalid hard_bounds for {p!r} in {hint.hint_id}")
