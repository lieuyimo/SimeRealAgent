"""Baseline capability boundaries, cost/quality/diagnostic records, and backend interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from webar_ns.protocol import (
    DualWorldState,
    EventType,
    ReplayEvent,
    SpatialInstructionRecord,
    TaskProgram,
)


class MethodId(str, Enum):
    B1_PARAM_BT = "B1_PARAM_BT"
    B2_EVENT_FULL_REPLAN = "B2_EVENT_FULL_REPLAN"
    B3_PLAIN_SEMANTIC_CACHE = "B3_PLAIN_SEMANTIC_CACHE"
    B4_INCREMENTAL_CAUSAL_REPAIR = "B4_INCREMENTAL_CAUSAL_REPAIR"
    FULL_DEPENDENCY_AWARE_NS = "FULL_DEPENDENCY_AWARE_NS"


class RepairTier(str, Enum):
    TIER0_DISPLAY_ONLY = "TIER0_DISPLAY_ONLY"
    TIER1_PARAM_GEOM_UPDATE = "TIER1_PARAM_GEOM_UPDATE"
    TIER2_SYMBOLIC_REBIND = "TIER2_SYMBOLIC_REBIND"
    TIER3_SYMBOLIC_REPAIR = "TIER3_SYMBOLIC_REPAIR"
    TIER4_CLARIFY_USER = "TIER4_CLARIFY_USER"
    TIER5_LLM_LOCAL_PATCH = "TIER5_LLM_LOCAL_PATCH"
    TIER6_LLM_FULL_REPLAN = "TIER6_LLM_FULL_REPLAN"
    UNSUPPORTED_FAIL = "UNSUPPORTED_FAIL"


@dataclass(frozen=True)
class MethodCapabilities:
    uses_llm: bool
    supports_local_repair: bool
    uses_four_tuple_deps: bool
    respects_selection_policy: bool
    isolates_instruction_scope: bool
    uses_frame_relative_geometry: bool
    tracks_negative_corridor_footprints: bool
    lazy_frontier_verification: bool


BASELINE_CAPABILITY_MATRIX: dict[MethodId, MethodCapabilities] = {
    MethodId.B1_PARAM_BT: MethodCapabilities(
        uses_llm=False,
        supports_local_repair=False,
        uses_four_tuple_deps=False,
        respects_selection_policy=True,
        isolates_instruction_scope=True,
        uses_frame_relative_geometry=True,
        tracks_negative_corridor_footprints=True,
        lazy_frontier_verification=False,
    ),
    MethodId.B2_EVENT_FULL_REPLAN: MethodCapabilities(
        uses_llm=True,
        supports_local_repair=False,
        uses_four_tuple_deps=False,
        respects_selection_policy=False,
        isolates_instruction_scope=False,
        uses_frame_relative_geometry=False,
        tracks_negative_corridor_footprints=False,
        lazy_frontier_verification=False,
    ),
    MethodId.B3_PLAIN_SEMANTIC_CACHE: MethodCapabilities(
        uses_llm=True,
        supports_local_repair=False,
        uses_four_tuple_deps=False,
        respects_selection_policy=False,
        isolates_instruction_scope=False,
        uses_frame_relative_geometry=False,
        tracks_negative_corridor_footprints=False,
        lazy_frontier_verification=False,
    ),
    MethodId.B4_INCREMENTAL_CAUSAL_REPAIR: MethodCapabilities(
        uses_llm=True,
        supports_local_repair=True,
        uses_four_tuple_deps=False,
        respects_selection_policy=False,
        isolates_instruction_scope=False,
        uses_frame_relative_geometry=False,
        tracks_negative_corridor_footprints=True,
        lazy_frontier_verification=False,
    ),
    MethodId.FULL_DEPENDENCY_AWARE_NS: MethodCapabilities(
        uses_llm=True,
        supports_local_repair=True,
        uses_four_tuple_deps=True,
        respects_selection_policy=True,
        isolates_instruction_scope=True,
        uses_frame_relative_geometry=True,
        tracks_negative_corridor_footprints=True,
        lazy_frontier_verification=True,
    ),
}


@dataclass(frozen=True)
class ValidityReport:
    fragment_id: str
    action_legal: bool
    selection_compliant: bool
    intent_adequate: bool
    dirty_dimensions: tuple[str, ...]
    requires_conservative_recheck: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "fragment_id": self.fragment_id,
            "action_legal": self.action_legal,
            "selection_compliant": self.selection_compliant,
            "intent_adequate": self.intent_adequate,
            "dirty_dimensions": list(self.dirty_dimensions),
            "requires_conservative_recheck": self.requires_conservative_recheck,
            "reason": self.reason,
        }


@dataclass
class CostBreakdown:
    model_input_tokens: int = 0
    model_output_tokens: int = 0
    llm_calls: int = 0
    clarification_turns: int = 0
    human_clicks: int = 0
    human_correction_sec: float = 0.0
    dependency_eval_ms: float = 0.0
    symbolic_check_ms: float = 0.0
    sim_step_ms: float = 0.0
    llm_latency_ms: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.model_input_tokens + self.model_output_tokens

    def add(self, other: CostBreakdown) -> CostBreakdown:
        return CostBreakdown(
            model_input_tokens=self.model_input_tokens + other.model_input_tokens,
            model_output_tokens=self.model_output_tokens + other.model_output_tokens,
            llm_calls=self.llm_calls + other.llm_calls,
            clarification_turns=self.clarification_turns + other.clarification_turns,
            human_clicks=self.human_clicks + other.human_clicks,
            human_correction_sec=self.human_correction_sec + other.human_correction_sec,
            dependency_eval_ms=self.dependency_eval_ms + other.dependency_eval_ms,
            symbolic_check_ms=self.symbolic_check_ms + other.symbolic_check_ms,
            sim_step_ms=self.sim_step_ms + other.sim_step_ms,
            llm_latency_ms=self.llm_latency_ms + other.llm_latency_ms,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_input_tokens": int(self.model_input_tokens),
            "model_output_tokens": int(self.model_output_tokens),
            "llm_calls": int(self.llm_calls),
            "clarification_turns": int(self.clarification_turns),
            "human_clicks": int(self.human_clicks),
            "human_correction_sec": float(self.human_correction_sec),
            "dependency_eval_ms": float(self.dependency_eval_ms),
            "symbolic_check_ms": float(self.symbolic_check_ms),
            "sim_step_ms": float(self.sim_step_ms),
            "llm_latency_ms": float(self.llm_latency_ms),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CostBreakdown:
        return cls(
            model_input_tokens=int(data["model_input_tokens"]),
            model_output_tokens=int(data["model_output_tokens"]),
            llm_calls=int(data["llm_calls"]),
            clarification_turns=int(data["clarification_turns"]),
            human_clicks=int(data["human_clicks"]),
            human_correction_sec=float(data["human_correction_sec"]),
            dependency_eval_ms=float(data["dependency_eval_ms"]),
            symbolic_check_ms=float(data["symbolic_check_ms"]),
            sim_step_ms=float(data["sim_step_ms"]),
            llm_latency_ms=float(data["llm_latency_ms"]),
        )


@dataclass
class QualityOutcome:
    task_completed: bool
    wrong_object_or_target: bool
    constraint_violated: bool
    stale_constraint_used: bool
    plan_edit_distance: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_completed": bool(self.task_completed),
            "wrong_object_or_target": bool(self.wrong_object_or_target),
            "constraint_violated": bool(self.constraint_violated),
            "stale_constraint_used": bool(self.stale_constraint_used),
            "plan_edit_distance": int(self.plan_edit_distance),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QualityOutcome:
        return cls(
            task_completed=bool(data["task_completed"]),
            wrong_object_or_target=bool(data["wrong_object_or_target"]),
            constraint_violated=bool(data["constraint_violated"]),
            stale_constraint_used=bool(data["stale_constraint_used"]),
            plan_edit_distance=int(data["plan_edit_distance"]),
        )


@dataclass
class MechanismDiagnostics:
    dirty_fragment_ratio: float = 0.0
    reverified_count: int = 0
    reused_without_recheck_count: int = 0
    local_patch_fragment_count: int = 0
    event_to_recovery_ms: float = 0.0
    candidate_rejected_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dirty_fragment_ratio": float(self.dirty_fragment_ratio),
            "reverified_count": int(self.reverified_count),
            "reused_without_recheck_count": int(self.reused_without_recheck_count),
            "local_patch_fragment_count": int(self.local_patch_fragment_count),
            "event_to_recovery_ms": float(self.event_to_recovery_ms),
            "candidate_rejected_count": int(self.candidate_rejected_count),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MechanismDiagnostics:
        return cls(
            dirty_fragment_ratio=float(data["dirty_fragment_ratio"]),
            reverified_count=int(data["reverified_count"]),
            reused_without_recheck_count=int(data["reused_without_recheck_count"]),
            local_patch_fragment_count=int(data["local_patch_fragment_count"]),
            event_to_recovery_ms=float(data["event_to_recovery_ms"]),
            candidate_rejected_count=int(data["candidate_rejected_count"]),
        )


@dataclass
class RepairOutcome:
    updated_program: TaskProgram
    tier_used: RepairTier
    validity_reports: list[ValidityReport] = field(default_factory=list)
    rechecked_fragment_ids: list[str] = field(default_factory=list)
    rebound_roles: dict[str, str] = field(default_factory=dict)
    patched_fragment_ids: list[str] = field(default_factory=list)
    regenerated_full: bool = False
    clarification_prompt: str | None = None
    cost: CostBreakdown = field(default_factory=CostBreakdown)
    diagnostics: MechanismDiagnostics = field(default_factory=MechanismDiagnostics)
    notes: str = ""


@dataclass
class EvaluationRecord:
    scenario_id: str
    method_id: MethodId
    event_index: int
    event_type: EventType
    tier_used: RepairTier
    quality: QualityOutcome
    cost: CostBreakdown
    diagnostics: MechanismDiagnostics = field(default_factory=MechanismDiagnostics)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "method_id": self.method_id.value,
            "event_index": int(self.event_index),
            "event_type": self.event_type.value,
            "tier_used": self.tier_used.value,
            "quality": self.quality.to_dict(),
            "cost": self.cost.to_dict(),
            "diagnostics": self.diagnostics.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationRecord:
        return cls(
            scenario_id=str(data["scenario_id"]),
            method_id=MethodId(data["method_id"]),
            event_index=int(data["event_index"]),
            event_type=EventType(data["event_type"]),
            tier_used=RepairTier(data["tier_used"]),
            quality=QualityOutcome.from_dict(data["quality"]),
            cost=CostBreakdown.from_dict(data["cost"]),
            diagnostics=MechanismDiagnostics.from_dict(data["diagnostics"]),
        )


@dataclass
class LLMCallResult:
    program_or_patch: dict[str, Any]
    model_input_tokens: int
    model_output_tokens: int
    llm_latency_ms: float
    raw_text: str = ""


class LLMAdapter(ABC):
    """Interface for frozen LLM backends (deterministic mock or live API) with strict token accounting."""

    @abstractmethod
    def synthesize_program(
        self,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
    ) -> LLMCallResult:
        """Synthesize an initial restricted JSON TaskProgram from world snapshot and instructions."""

    @abstractmethod
    def patch_subgraph(
        self,
        subgraph_context: dict[str, Any],
    ) -> LLMCallResult:
        """Generate a schema-compliant local patch for a dirty subgraph and boundary contract."""

    @abstractmethod
    def full_replan(
        self,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
        completed_fragment_ids: list[str],
    ) -> LLMCallResult:
        """Regenerate the remaining TaskProgram from scratch given current state and active instructions."""


class ReplayBackend(ABC):
    """Contract shared by B1-B4 and the Full Dependency-Aware Neuro-Symbolic method."""

    @property
    @abstractmethod
    def method_id(self) -> MethodId:
        """Return unique identifier for this baseline or proposed method."""

    @property
    def capabilities(self) -> MethodCapabilities:
        """Return declared architectural capability profile for this backend."""
        return BASELINE_CAPABILITY_MATRIX[self.method_id]

    @abstractmethod
    def initialize(
        self,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
    ) -> tuple[TaskProgram, CostBreakdown]:
        """Compile initial spatial instructions into a TaskProgram and return compilation cost."""

    @abstractmethod
    def handle_event(
        self,
        world: DualWorldState,
        program: TaskProgram,
        instructions: list[SpatialInstructionRecord],
        event: ReplayEvent,
    ) -> RepairOutcome:
        """Process an incoming replay event (scene change, user revision, batch advance) and repair program."""
