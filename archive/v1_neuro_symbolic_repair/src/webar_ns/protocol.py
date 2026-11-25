"""Pure-stdlib data models, serialization, and strict validators matching schemas/*.schema.json."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import re
from typing import Any


FRAME_PATTERN = re.compile(
    r"^(world|table|rack:[^:\s]+|station:[^:\s]+|object:[^:\s]+)$"
)


class SchemaValidationError(ValueError):
    """Raised when an instruction, task program, world state, or scenario violates contract invariants."""


class BindingType(str, Enum):
    OBJECT_ID = "object_id"
    SLOT_ROLE = "slot_role"
    DYNAMIC_SELECTOR = "dynamic_selector"
    ZONE_CONSTRAINT = "zone_constraint"


class SelectionPolicy(str, Enum):
    SATISFICING = "satisficing"
    OPTIMAL_ORDER = "optimal_order"
    NONE = "none"


class BindingTime(str, Enum):
    AT_CONFIRM = "at_confirm"
    PER_EXECUTION = "per_execution"


class ScopeLevel(str, Enum):
    SINGLE_ITEM = "single_item"
    CURRENT_BATCH = "current_batch"
    PERSISTENT_CLASS = "persistent_class"


class InstructionStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"


class SkillName(str, Enum):
    APPROACH = "approach"
    GRASP = "grasp"
    MOVE_TO = "move_to"
    PLACE_IN_FIXTURE = "place_in_fixture"
    CLAMP_TUBE = "clamp_tube"
    UNCLAMP_TUBE = "unclamp_tube"
    DECAP = "decap"
    VERIFY_STATE = "verify_state"
    PLACE_IN_SLOT = "place_in_slot"
    RELEASE = "release"
    RETREAT = "retreat"


class PredicateName(str, Enum):
    GRIPPER_EMPTY = "gripper_empty"
    HOLDING = "holding"
    REACHABLE = "reachable"
    PATH_COLLISION_FREE = "path_collision_free"
    SLOT_EMPTY = "slot_empty"
    SLOT_OCCUPIED = "slot_occupied"
    TUBE_CAPPED = "tube_capped"
    TUBE_CAP_LOOSE = "tube_cap_loose"
    TUBE_UNCAPPED = "tube_uncapped"
    TUBE_CLAMPED = "tube_clamped"
    TUBE_UNCLAMPED = "tube_unclamped"
    IN_FIXTURE = "in_fixture"
    CUSTOM_UNVERIFIED = "custom_unverified"


class StateSource(str, Enum):
    OBSERVED = "observed"
    SIMULATED = "simulated"
    UNKNOWN = "unknown"


class VerificationStatus(str, Enum):
    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    STALE_PENDING_REVERIFY = "stale_pending_reverify"
    FAILED = "failed"


class CapState(str, Enum):
    ATTACHED = "attached"
    LOOSE = "loose"
    DETACHED = "detached"


class FragmentKind(str, Enum):
    SKILL_STEP = "skill_step"
    CONDITIONAL_BRANCH = "conditional_branch"
    BATCH_LOOP = "batch_loop"


class ExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class EventType(str, Enum):
    CAMERA_MOVE = "camera_move"
    RACK_RIGID_TRANSLATE = "rack_rigid_translate"
    TUBE_SWAP = "tube_swap"
    SLOT_OCCUPANCY_CHANGE = "slot_occupancy_change"
    OBSTACLE_ADDED = "obstacle_added"
    OBSTACLE_REMOVED = "obstacle_removed"
    SIM_OUTCOME_ANOMALY = "sim_outcome_anomaly"
    USER_PARAM_REVISION = "user_param_revision"
    USER_EXCEPTION_REVISION = "user_exception_revision"
    USER_STRUCTURAL_REVISION = "user_structural_revision"
    USER_GLOBAL_REVISION = "user_global_revision"
    BATCH_ADVANCE = "batch_advance"
    REAL_RESYNC = "real_resync"


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _require_non_empty_str(val: Any, field_name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise SchemaValidationError(f"{field_name} must be a non-empty string")
    return val


def _validate_frame_id(frame_id: str, field_name: str) -> None:
    _require_non_empty_str(frame_id, field_name)
    if not FRAME_PATTERN.match(frame_id):
        raise SchemaValidationError(
            f"{field_name}={frame_id!r} does not match frame pattern {FRAME_PATTERN.pattern}"
        )


def _validate_pose3d(pose: Pose3D, field_name: str) -> None:
    if len(pose.position) != 3 or not all(_is_number(v) for v in pose.position):
        raise SchemaValidationError(f"{field_name}.position must contain 3 finite numbers")
    if len(pose.quat_xyzw) != 4 or not all(_is_number(v) for v in pose.quat_xyzw):
        raise SchemaValidationError(f"{field_name}.quat_xyzw must contain 4 finite numbers")
    norm_sq = sum(q * q for q in pose.quat_xyzw)
    if norm_sq <= 1e-12:
        raise SchemaValidationError(f"{field_name}.quat_xyzw must have non-zero norm")


def _validate_aabb3d(aabb: AABB3D, field_name: str) -> None:
    if len(aabb.aabb_min) != 3 or not all(_is_number(v) for v in aabb.aabb_min):
        raise SchemaValidationError(f"{field_name}.aabb_min must contain 3 finite numbers")
    if len(aabb.aabb_max) != 3 or not all(_is_number(v) for v in aabb.aabb_max):
        raise SchemaValidationError(f"{field_name}.aabb_max must contain 3 finite numbers")
    for idx in range(3):
        if aabb.aabb_min[idx] > aabb.aabb_max[idx]:
            raise SchemaValidationError(
                f"{field_name}.aabb_min[{idx}]={aabb.aabb_min[idx]} exceeds aabb_max[{idx}]={aabb.aabb_max[idx]}"
            )


def _parse_enum(enum_cls: type[Enum], raw: Any, field_name: str) -> Any:
    try:
        return enum_cls(raw)
    except ValueError as exc:
        raise SchemaValidationError(
            f"Invalid {enum_cls.__name__} value {raw!r} for {field_name}"
        ) from exc


@dataclass
class Pose3D:
    position: list[float]
    quat_xyzw: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": [float(v) for v in self.position],
            "quat_xyzw": [float(v) for v in self.quat_xyzw],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Pose3D:
        return cls(
            position=[float(v) for v in data["position"]],
            quat_xyzw=[float(v) for v in data["quat_xyzw"]],
        )


@dataclass
class AABB3D:
    aabb_min: list[float]
    aabb_max: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "aabb_min": [float(v) for v in self.aabb_min],
            "aabb_max": [float(v) for v in self.aabb_max],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AABB3D:
        return cls(
            aabb_min=[float(v) for v in data["aabb_min"]],
            aabb_max=[float(v) for v in data["aabb_max"]],
        )


@dataclass
class ScopeSpec:
    scope_id: str
    level: ScopeLevel
    target_ref: str | None = None
    ttl: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope_id": self.scope_id,
            "level": self.level.value,
            "target_ref": self.target_ref,
            "ttl": self.ttl,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScopeSpec:
        return cls(
            scope_id=str(data["scope_id"]),
            level=_parse_enum(ScopeLevel, data["level"], "scope.level"),
            target_ref=data.get("target_ref"),
            ttl=data.get("ttl"),
        )


@dataclass
class SelectorSpec:
    candidate_set_spec: str
    ordering_key: str
    selection_policy: SelectionPolicy
    filter_expr: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_set_spec": self.candidate_set_spec,
            "ordering_key": self.ordering_key,
            "selection_policy": self.selection_policy.value,
            "filter_expr": self.filter_expr,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelectorSpec:
        return cls(
            candidate_set_spec=str(data["candidate_set_spec"]),
            ordering_key=str(data["ordering_key"]),
            selection_policy=_parse_enum(
                SelectionPolicy, data["selection_policy"], "selector.selection_policy"
            ),
            filter_expr=data.get("filter_expr"),
        )


@dataclass
class ZoneGeometry:
    zone_id: str
    reference_frame: str
    aabb_min: list[float]
    aabb_max: list[float]
    zone_role: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "reference_frame": self.reference_frame,
            "aabb_min": [float(v) for v in self.aabb_min],
            "aabb_max": [float(v) for v in self.aabb_max],
            "zone_role": self.zone_role,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ZoneGeometry:
        return cls(
            zone_id=str(data["zone_id"]),
            reference_frame=str(data["reference_frame"]),
            aabb_min=[float(v) for v in data["aabb_min"]],
            aabb_max=[float(v) for v in data["aabb_max"]],
            zone_role=str(data["zone_role"]),
        )


@dataclass
class SpatialInstructionRecord:
    id: str
    binding_type: BindingType
    reference_frame: str
    binding_time: BindingTime
    scope: ScopeSpec
    constraint_spec: dict[str, Any]
    utterance: str
    version: int
    allow_substitution: bool = False
    status: InstructionStatus = InstructionStatus.ACTIVE
    binding_target: str | None = None
    selector: SelectorSpec | None = None
    zone_geometry: ZoneGeometry | None = None
    supersedes_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "binding_type": self.binding_type.value,
            "binding_target": self.binding_target,
            "selector": self.selector.to_dict() if self.selector else None,
            "zone_geometry": self.zone_geometry.to_dict() if self.zone_geometry else None,
            "reference_frame": self.reference_frame,
            "binding_time": self.binding_time.value,
            "scope": self.scope.to_dict(),
            "allow_substitution": bool(self.allow_substitution),
            "constraint_spec": dict(self.constraint_spec),
            "utterance": self.utterance,
            "version": int(self.version),
            "status": self.status.value,
            "supersedes_id": self.supersedes_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpatialInstructionRecord:
        selector_raw = data.get("selector")
        zone_raw = data.get("zone_geometry")
        return cls(
            id=str(data["id"]),
            binding_type=_parse_enum(
                BindingType, data["binding_type"], "instruction.binding_type"
            ),
            binding_target=data.get("binding_target"),
            selector=SelectorSpec.from_dict(selector_raw) if selector_raw is not None else None,
            zone_geometry=ZoneGeometry.from_dict(zone_raw) if zone_raw is not None else None,
            reference_frame=str(data["reference_frame"]),
            binding_time=_parse_enum(
                BindingTime, data["binding_time"], "instruction.binding_time"
            ),
            scope=ScopeSpec.from_dict(data["scope"]),
            allow_substitution=bool(data["allow_substitution"]),
            constraint_spec=dict(data["constraint_spec"]),
            utterance=str(data["utterance"]),
            version=int(data["version"]),
            status=_parse_enum(
                InstructionStatus, data["status"], "instruction.status"
            ),
            supersedes_id=data.get("supersedes_id"),
        )


@dataclass
class InstructionSet:
    batch_id: str
    instructions: list[SpatialInstructionRecord]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "instructions": [instr.to_dict() for instr in self.instructions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InstructionSet:
        return cls(
            batch_id=str(data["batch_id"]),
            instructions=[
                SpatialInstructionRecord.from_dict(item)
                for item in data["instructions"]
            ],
        )


@dataclass
class PredicateExpr:
    predicate: PredicateName
    args: dict[str, Any] = field(default_factory=dict)
    negated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicate": self.predicate.value,
            "args": dict(self.args),
            "negated": bool(self.negated),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PredicateExpr:
        return cls(
            predicate=_parse_enum(PredicateName, data["predicate"], "predicate"),
            args=dict(data.get("args", {})),
            negated=bool(data.get("negated", False)),
        )


@dataclass
class IntentDep:
    instruction_id: str
    instruction_version: int
    scope_id: str
    constraint_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "instruction_id": self.instruction_id,
            "instruction_version": int(self.instruction_version),
            "scope_id": self.scope_id,
            "constraint_hash": self.constraint_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IntentDep:
        return cls(
            instruction_id=str(data["instruction_id"]),
            instruction_version=int(data["instruction_version"]),
            scope_id=str(data["scope_id"]),
            constraint_hash=str(data["constraint_hash"]),
        )


@dataclass
class BindingDep:
    role_var: str
    instruction_id: str
    binding_type: BindingType
    selection_policy: SelectionPolicy
    candidate_set_spec: str
    ordering_key: str
    bound_entity_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "role_var": self.role_var,
            "instruction_id": self.instruction_id,
            "binding_type": self.binding_type.value,
            "selection_policy": self.selection_policy.value,
            "candidate_set_spec": self.candidate_set_spec,
            "ordering_key": self.ordering_key,
            "bound_entity_id": self.bound_entity_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BindingDep:
        return cls(
            role_var=str(data["role_var"]),
            instruction_id=str(data["instruction_id"]),
            binding_type=_parse_enum(
                BindingType, data["binding_type"], "binding_dep.binding_type"
            ),
            selection_policy=_parse_enum(
                SelectionPolicy,
                data["selection_policy"],
                "binding_dep.selection_policy",
            ),
            candidate_set_spec=str(data["candidate_set_spec"]),
            ordering_key=str(data["ordering_key"]),
            bound_entity_id=data.get("bound_entity_id"),
        )


@dataclass
class GeometryDep:
    frame_id: str
    frame_pose_hash: str
    target_pose_in_frame: Pose3D | None = None
    swept_corridor_aabb: AABB3D | None = None
    avoid_zone_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "frame_pose_hash": self.frame_pose_hash,
            "target_pose_in_frame": (
                self.target_pose_in_frame.to_dict()
                if self.target_pose_in_frame is not None
                else None
            ),
            "swept_corridor_aabb": (
                self.swept_corridor_aabb.to_dict()
                if self.swept_corridor_aabb is not None
                else None
            ),
            "avoid_zone_ids": list(self.avoid_zone_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeometryDep:
        pose_raw = data.get("target_pose_in_frame")
        aabb_raw = data.get("swept_corridor_aabb")
        return cls(
            frame_id=str(data["frame_id"]),
            frame_pose_hash=str(data["frame_pose_hash"]),
            target_pose_in_frame=(
                Pose3D.from_dict(pose_raw) if pose_raw is not None else None
            ),
            swept_corridor_aabb=(
                AABB3D.from_dict(aabb_raw) if aabb_raw is not None else None
            ),
            avoid_zone_ids=[str(z) for z in data.get("avoid_zone_ids", [])],
        )


@dataclass
class StateDep:
    predicate: PredicateName
    region_or_entity: str
    expected_value: bool
    required_source: StateSource | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicate": self.predicate.value,
            "region_or_entity": self.region_or_entity,
            "expected_value": bool(self.expected_value),
            "required_source": (
                self.required_source.value if self.required_source is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateDep:
        req_src = data.get("required_source")
        return cls(
            predicate=_parse_enum(PredicateName, data["predicate"], "state_dep.predicate"),
            region_or_entity=str(data["region_or_entity"]),
            expected_value=bool(data["expected_value"]),
            required_source=(
                _parse_enum(StateSource, req_src, "state_dep.required_source")
                if req_src is not None
                else None
            ),
        )


@dataclass
class DependencyTuple:
    d_intent: list[IntentDep] = field(default_factory=list)
    d_binding: list[BindingDep] = field(default_factory=list)
    d_geometry: list[GeometryDep] = field(default_factory=list)
    d_state: list[StateDep] = field(default_factory=list)
    footprint_complete: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "d_intent": [d.to_dict() for d in self.d_intent],
            "d_binding": [d.to_dict() for d in self.d_binding],
            "d_geometry": [d.to_dict() for d in self.d_geometry],
            "d_state": [d.to_dict() for d in self.d_state],
            "footprint_complete": bool(self.footprint_complete),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DependencyTuple:
        return cls(
            d_intent=[IntentDep.from_dict(x) for x in data.get("d_intent", [])],
            d_binding=[BindingDep.from_dict(x) for x in data.get("d_binding", [])],
            d_geometry=[GeometryDep.from_dict(x) for x in data.get("d_geometry", [])],
            d_state=[StateDep.from_dict(x) for x in data.get("d_state", [])],
            footprint_complete=bool(data["footprint_complete"]),
        )


@dataclass
class VerificationEvidence:
    verified_at_world_version: int
    verified_at_instruction_versions: dict[str, int]
    passed: bool
    checked_tier: str
    status: VerificationStatus = VerificationStatus.VERIFIED
    validator_config_hash: str = "default_v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified_at_world_version": int(self.verified_at_world_version),
            "verified_at_instruction_versions": {
                str(k): int(v) for k, v in self.verified_at_instruction_versions.items()
            },
            "passed": bool(self.passed),
            "checked_tier": self.checked_tier,
            "status": self.status.value,
            "validator_config_hash": self.validator_config_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationEvidence:
        return cls(
            verified_at_world_version=int(data["verified_at_world_version"]),
            verified_at_instruction_versions={
                str(k): int(v)
                for k, v in data["verified_at_instruction_versions"].items()
            },
            passed=bool(data["passed"]),
            checked_tier=str(data["checked_tier"]),
            status=_parse_enum(
                VerificationStatus, data["status"], "verification_evidence.status"
            ),
            validator_config_hash=str(data["validator_config_hash"]),
        )


@dataclass
class RoleBinding:
    role_var: str
    instruction_id: str
    binding_type: BindingType
    binding_time: BindingTime
    selection_policy: SelectionPolicy
    bound_entity_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "role_var": self.role_var,
            "instruction_id": self.instruction_id,
            "bound_entity_id": self.bound_entity_id,
            "binding_type": self.binding_type.value,
            "binding_time": self.binding_time.value,
            "selection_policy": self.selection_policy.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoleBinding:
        return cls(
            role_var=str(data["role_var"]),
            instruction_id=str(data["instruction_id"]),
            bound_entity_id=data.get("bound_entity_id"),
            binding_type=_parse_enum(
                BindingType, data["binding_type"], "role_binding.binding_type"
            ),
            binding_time=_parse_enum(
                BindingTime, data["binding_time"], "role_binding.binding_time"
            ),
            selection_policy=_parse_enum(
                SelectionPolicy,
                data["selection_policy"],
                "role_binding.selection_policy",
            ),
        )


@dataclass
class UserConstraint:
    constraint_id: str
    instruction_id: str
    kind: str
    params: dict[str, Any]
    scope: ScopeSpec

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "instruction_id": self.instruction_id,
            "kind": self.kind,
            "params": dict(self.params),
            "scope": self.scope.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UserConstraint:
        return cls(
            constraint_id=str(data["constraint_id"]),
            instruction_id=str(data["instruction_id"]),
            kind=str(data["kind"]),
            params=dict(data["params"]),
            scope=ScopeSpec.from_dict(data["scope"]),
        )


@dataclass
class ProgramFragment:
    fragment_id: str
    kind: FragmentKind
    description: str
    dependencies: DependencyTuple
    preconditions: list[PredicateExpr] = field(default_factory=list)
    effects: list[PredicateExpr] = field(default_factory=list)
    execution_status: ExecutionStatus = ExecutionStatus.PENDING
    verification_evidence: VerificationEvidence | None = None
    # skill_step fields
    skill_name: SkillName | None = None
    params: dict[str, Any] = field(default_factory=dict)
    # conditional_branch fields
    condition: PredicateExpr | None = None
    then_branch: list[ProgramFragment] = field(default_factory=list)
    else_branch: list[ProgramFragment] = field(default_factory=list)
    # batch_loop fields
    item_var: str | None = None
    selector_instruction_id: str | None = None
    body: list[ProgramFragment] = field(default_factory=list)
    item_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "fragment_id": self.fragment_id,
            "kind": self.kind.value,
            "description": self.description,
            "preconditions": [p.to_dict() for p in self.preconditions],
            "effects": [e.to_dict() for e in self.effects],
            "execution_status": self.execution_status.value,
            "verification_evidence": (
                self.verification_evidence.to_dict()
                if self.verification_evidence is not None
                else None
            ),
            "dependencies": self.dependencies.to_dict(),
        }
        if self.kind == FragmentKind.SKILL_STEP:
            out["skill_name"] = self.skill_name.value if self.skill_name is not None else None
            out["params"] = dict(self.params)
        elif self.kind == FragmentKind.CONDITIONAL_BRANCH:
            out["condition"] = self.condition.to_dict() if self.condition is not None else None
            out["then_branch"] = [f.to_dict() for f in self.then_branch]
            out["else_branch"] = [f.to_dict() for f in self.else_branch]
        elif self.kind == FragmentKind.BATCH_LOOP:
            out["item_var"] = self.item_var
            out["selector_instruction_id"] = self.selector_instruction_id
            out["body"] = [f.to_dict() for f in self.body]
            out["item_overrides"] = {
                str(k): dict(v) for k, v in self.item_overrides.items()
            }
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProgramFragment:
        kind = _parse_enum(FragmentKind, data["kind"], "fragment.kind")
        ev_raw = data.get("verification_evidence")
        skill_raw = data.get("skill_name")
        cond_raw = data.get("condition")
        return cls(
            fragment_id=str(data["fragment_id"]),
            kind=kind,
            description=str(data["description"]),
            preconditions=[
                PredicateExpr.from_dict(p) for p in data.get("preconditions", [])
            ],
            effects=[PredicateExpr.from_dict(e) for e in data.get("effects", [])],
            execution_status=_parse_enum(
                ExecutionStatus,
                data["execution_status"],
                "fragment.execution_status",
            ),
            verification_evidence=(
                VerificationEvidence.from_dict(ev_raw) if ev_raw is not None else None
            ),
            dependencies=DependencyTuple.from_dict(data["dependencies"]),
            skill_name=(
                _parse_enum(SkillName, skill_raw, "fragment.skill_name")
                if skill_raw is not None
                else None
            ),
            params=dict(data.get("params", {})),
            condition=(
                PredicateExpr.from_dict(cond_raw) if cond_raw is not None else None
            ),
            then_branch=[
                ProgramFragment.from_dict(f) for f in data.get("then_branch", [])
            ],
            else_branch=[
                ProgramFragment.from_dict(f) for f in data.get("else_branch", [])
            ],
            item_var=data.get("item_var"),
            selector_instruction_id=data.get("selector_instruction_id"),
            body=[ProgramFragment.from_dict(f) for f in data.get("body", [])],
            item_overrides={
                str(k): dict(v) for k, v in data.get("item_overrides", {}).items()
            },
        )


@dataclass
class TaskProgram:
    prog_id: str
    batch_id: str
    program_version: int
    role_bindings: list[RoleBinding]
    user_constraints: list[UserConstraint]
    fragments: list[ProgramFragment]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prog_id": self.prog_id,
            "batch_id": self.batch_id,
            "program_version": int(self.program_version),
            "role_bindings": [rb.to_dict() for rb in self.role_bindings],
            "user_constraints": [uc.to_dict() for uc in self.user_constraints],
            "fragments": [f.to_dict() for f in self.fragments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskProgram:
        return cls(
            prog_id=str(data["prog_id"]),
            batch_id=str(data["batch_id"]),
            program_version=int(data["program_version"]),
            role_bindings=[
                RoleBinding.from_dict(rb) for rb in data.get("role_bindings", [])
            ],
            user_constraints=[
                UserConstraint.from_dict(uc) for uc in data.get("user_constraints", [])
            ],
            fragments=[
                ProgramFragment.from_dict(f) for f in data.get("fragments", [])
            ],
        )


@dataclass
class SlotState:
    slot_id: str
    local_pose: Pose3D
    occupied_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "local_pose": self.local_pose.to_dict(),
            "occupied_by": self.occupied_by,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SlotState:
        return cls(
            slot_id=str(data["slot_id"]),
            local_pose=Pose3D.from_dict(data["local_pose"]),
            occupied_by=data.get("occupied_by"),
        )


@dataclass
class RackState:
    rack_id: str
    pose_world: Pose3D
    slots: list[SlotState]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rack_id": self.rack_id,
            "pose_world": self.pose_world.to_dict(),
            "slots": [s.to_dict() for s in self.slots],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RackState:
        return cls(
            rack_id=str(data["rack_id"]),
            pose_world=Pose3D.from_dict(data["pose_world"]),
            slots=[SlotState.from_dict(s) for s in data["slots"]],
        )


@dataclass
class TubeRealState:
    tube_id: str
    pose_world: Pose3D
    cap_state: CapState
    state_source: StateSource = StateSource.OBSERVED
    rack_id: str | None = None
    slot_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tube_id": self.tube_id,
            "pose_world": self.pose_world.to_dict(),
            "rack_id": self.rack_id,
            "slot_id": self.slot_id,
            "cap_state": self.cap_state.value,
            "state_source": self.state_source.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TubeRealState:
        return cls(
            tube_id=str(data["tube_id"]),
            pose_world=Pose3D.from_dict(data["pose_world"]),
            rack_id=data.get("rack_id"),
            slot_id=data.get("slot_id"),
            cap_state=_parse_enum(CapState, data["cap_state"], "tube_real.cap_state"),
            state_source=_parse_enum(
                StateSource, data["state_source"], "tube_real.state_source"
            ),
        )


@dataclass
class TubeSimState:
    tube_id: str
    pose_world: Pose3D
    cap_state: CapState
    cap_rel_angle_rad: float = 0.0
    cap_axial_disp_m: float = 0.0
    state_source: StateSource = StateSource.SIMULATED
    clamped: bool = False
    in_fixture: bool = False
    held_by_gripper: bool = False
    rack_id: str | None = None
    slot_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tube_id": self.tube_id,
            "pose_world": self.pose_world.to_dict(),
            "rack_id": self.rack_id,
            "slot_id": self.slot_id,
            "cap_state": self.cap_state.value,
            "cap_rel_angle_rad": float(self.cap_rel_angle_rad),
            "cap_axial_disp_m": float(self.cap_axial_disp_m),
            "state_source": self.state_source.value,
            "clamped": bool(self.clamped),
            "in_fixture": bool(self.in_fixture),
            "held_by_gripper": bool(self.held_by_gripper),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TubeSimState:
        return cls(
            tube_id=str(data["tube_id"]),
            pose_world=Pose3D.from_dict(data["pose_world"]),
            rack_id=data.get("rack_id"),
            slot_id=data.get("slot_id"),
            cap_state=_parse_enum(CapState, data["cap_state"], "tube_sim.cap_state"),
            cap_rel_angle_rad=float(data["cap_rel_angle_rad"]),
            cap_axial_disp_m=float(data["cap_axial_disp_m"]),
            state_source=_parse_enum(
                StateSource, data["state_source"], "tube_sim.state_source"
            ),
            clamped=bool(data["clamped"]),
            in_fixture=bool(data["in_fixture"]),
            held_by_gripper=bool(data["held_by_gripper"]),
        )


@dataclass
class ObstacleState:
    obstacle_id: str
    reference_frame: str
    aabb_world: AABB3D
    is_avoid_zone: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "obstacle_id": self.obstacle_id,
            "reference_frame": self.reference_frame,
            "aabb_world": self.aabb_world.to_dict(),
            "is_avoid_zone": bool(self.is_avoid_zone),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObstacleState:
        return cls(
            obstacle_id=str(data["obstacle_id"]),
            reference_frame=str(data["reference_frame"]),
            aabb_world=AABB3D.from_dict(data["aabb_world"]),
            is_avoid_zone=bool(data["is_avoid_zone"]),
        )


@dataclass
class RealSceneSnapshot:
    snapshot_id: str
    timestamp_sec: float
    racks: dict[str, RackState]
    tubes: dict[str, TubeRealState]
    obstacles: dict[str, ObstacleState]

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "timestamp_sec": float(self.timestamp_sec),
            "racks": {k: v.to_dict() for k, v in self.racks.items()},
            "tubes": {k: v.to_dict() for k, v in self.tubes.items()},
            "obstacles": {k: v.to_dict() for k, v in self.obstacles.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RealSceneSnapshot:
        return cls(
            snapshot_id=str(data["snapshot_id"]),
            timestamp_sec=float(data["timestamp_sec"]),
            racks={k: RackState.from_dict(v) for k, v in data["racks"].items()},
            tubes={k: TubeRealState.from_dict(v) for k, v in data["tubes"].items()},
            obstacles={
                k: ObstacleState.from_dict(v) for k, v in data["obstacles"].items()
            },
        )


@dataclass
class VirtualExecutionState:
    round_id: int
    gripper_empty: bool
    end_effector_pose: Pose3D
    fixture_clamped: bool
    racks: dict[str, RackState]
    tubes: dict[str, TubeSimState]
    obstacles: dict[str, ObstacleState]
    holding_tube_id: str | None = None
    fixture_tube_id: str | None = None
    completed_fragment_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_id": int(self.round_id),
            "gripper_empty": bool(self.gripper_empty),
            "holding_tube_id": self.holding_tube_id,
            "end_effector_pose": self.end_effector_pose.to_dict(),
            "fixture_tube_id": self.fixture_tube_id,
            "fixture_clamped": bool(self.fixture_clamped),
            "racks": {k: v.to_dict() for k, v in self.racks.items()},
            "tubes": {k: v.to_dict() for k, v in self.tubes.items()},
            "obstacles": {k: v.to_dict() for k, v in self.obstacles.items()},
            "completed_fragment_ids": list(self.completed_fragment_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VirtualExecutionState:
        return cls(
            round_id=int(data["round_id"]),
            gripper_empty=bool(data["gripper_empty"]),
            holding_tube_id=data.get("holding_tube_id"),
            end_effector_pose=Pose3D.from_dict(data["end_effector_pose"]),
            fixture_tube_id=data.get("fixture_tube_id"),
            fixture_clamped=bool(data["fixture_clamped"]),
            racks={k: RackState.from_dict(v) for k, v in data["racks"].items()},
            tubes={k: TubeSimState.from_dict(v) for k, v in data["tubes"].items()},
            obstacles={
                k: ObstacleState.from_dict(v) for k, v in data["obstacles"].items()
            },
            completed_fragment_ids=[
                str(fid) for fid in data.get("completed_fragment_ids", [])
            ],
        )


@dataclass
class DualWorldState:
    real_snapshot: RealSceneSnapshot
    sim_state: VirtualExecutionState
    camera_pose_world: Pose3D
    version: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "real_snapshot": self.real_snapshot.to_dict(),
            "sim_state": self.sim_state.to_dict(),
            "camera_pose_world": self.camera_pose_world.to_dict(),
            "version": int(self.version),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DualWorldState:
        return cls(
            real_snapshot=RealSceneSnapshot.from_dict(data["real_snapshot"]),
            sim_state=VirtualExecutionState.from_dict(data["sim_state"]),
            camera_pose_world=Pose3D.from_dict(data["camera_pose_world"]),
            version=int(data["version"]),
        )


@dataclass
class ReplayEvent:
    step_index: int
    event_id: str
    event_type: EventType
    timestamp_sec: float
    payload: dict[str, Any]
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": int(self.step_index),
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "timestamp_sec": float(self.timestamp_sec),
            "payload": dict(self.payload),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplayEvent:
        return cls(
            step_index=int(data["step_index"]),
            event_id=str(data["event_id"]),
            event_type=_parse_enum(EventType, data["event_type"], "event.event_type"),
            timestamp_sec=float(data["timestamp_sec"]),
            payload=dict(data["payload"]),
            description=str(data["description"]),
        )


@dataclass
class ReplayScenario:
    scenario_id: str
    task_family: str
    description: str
    initial_world: DualWorldState
    initial_instructions: list[SpatialInstructionRecord]
    events: list[ReplayEvent]
    initial_program: TaskProgram | None = None
    expected_behaviors: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "task_family": self.task_family,
            "description": self.description,
            "initial_world": self.initial_world.to_dict(),
            "initial_instructions": [i.to_dict() for i in self.initial_instructions],
            "initial_program": (
                self.initial_program.to_dict()
                if self.initial_program is not None
                else None
            ),
            "events": [e.to_dict() for e in self.events],
            "expected_behaviors": dict(self.expected_behaviors),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplayScenario:
        prog_raw = data.get("initial_program")
        return cls(
            scenario_id=str(data["scenario_id"]),
            task_family=str(data["task_family"]),
            description=str(data["description"]),
            initial_world=DualWorldState.from_dict(data["initial_world"]),
            initial_instructions=[
                SpatialInstructionRecord.from_dict(item)
                for item in data["initial_instructions"]
            ],
            initial_program=(
                TaskProgram.from_dict(prog_raw) if prog_raw is not None else None
            ),
            events=[ReplayEvent.from_dict(ev) for ev in data["events"]],
            expected_behaviors=dict(data.get("expected_behaviors", {})),
        )


def _validate_scope(scope: ScopeSpec, field_prefix: str) -> None:
    _require_non_empty_str(scope.scope_id, f"{field_prefix}.scope_id")
    if scope.level in (ScopeLevel.SINGLE_ITEM, ScopeLevel.CURRENT_BATCH):
        _require_non_empty_str(scope.target_ref, f"{field_prefix}.target_ref")
    if scope.ttl is not None and scope.ttl < 0:
        raise SchemaValidationError(f"{field_prefix}.ttl must be >= 0")


def validate_instruction(instr: SpatialInstructionRecord) -> None:
    """Validate spatial instruction structure, binding invariants, substitution policy, and scope."""
    _require_non_empty_str(instr.id, "instruction.id")
    _validate_frame_id(instr.reference_frame, "instruction.reference_frame")
    if instr.version < 1:
        raise SchemaValidationError("instruction.version must be >= 1")
    _validate_scope(instr.scope, "instruction.scope")

    if instr.binding_type == BindingType.DYNAMIC_SELECTOR:
        if instr.selector is None:
            raise SchemaValidationError(
                f"instruction {instr.id}: dynamic_selector requires non-null selector"
            )
        _require_non_empty_str(
            instr.selector.candidate_set_spec,
            f"instruction {instr.id}.selector.candidate_set_spec",
        )
        _require_non_empty_str(
            instr.selector.ordering_key,
            f"instruction {instr.id}.selector.ordering_key",
        )
        if instr.selector.selection_policy == SelectionPolicy.NONE:
            raise SchemaValidationError(
                f"instruction {instr.id}: dynamic_selector cannot use selection_policy='none'"
            )
        if (
            instr.selector.selection_policy == SelectionPolicy.SATISFICING
            and not instr.allow_substitution
        ):
            raise SchemaValidationError(
                f"instruction {instr.id}: satisficing dynamic_selector must set allow_substitution=True"
            )
    elif instr.binding_type == BindingType.ZONE_CONSTRAINT:
        if instr.zone_geometry is None:
            raise SchemaValidationError(
                f"instruction {instr.id}: zone_constraint requires non-null zone_geometry"
            )
        _require_non_empty_str(
            instr.zone_geometry.zone_id,
            f"instruction {instr.id}.zone_geometry.zone_id",
        )
        _validate_frame_id(
            instr.zone_geometry.reference_frame,
            f"instruction {instr.id}.zone_geometry.reference_frame",
        )
        _validate_aabb3d(
            AABB3D(instr.zone_geometry.aabb_min, instr.zone_geometry.aabb_max),
            f"instruction {instr.id}.zone_geometry",
        )
        if instr.zone_geometry.zone_role not in (
            "avoid",
            "target_region",
            "staging_region",
        ):
            raise SchemaValidationError(
                f"instruction {instr.id}: invalid zone_role {instr.zone_geometry.zone_role!r}"
            )
    elif instr.binding_type in (BindingType.OBJECT_ID, BindingType.SLOT_ROLE):
        _require_non_empty_str(
            instr.binding_target,
            f"instruction {instr.id}.binding_target",
        )
        if instr.constraint_spec.get("strict_target") is True and instr.allow_substitution:
            raise SchemaValidationError(
                f"instruction {instr.id}: strict_target=True cannot enable allow_substitution=True"
            )


def _validate_fragment_recursive(
    frag: ProgramFragment, seen_ids: set[str]
) -> None:
    _require_non_empty_str(frag.fragment_id, "fragment.fragment_id")
    if frag.fragment_id in seen_ids:
        raise SchemaValidationError(
            f"Duplicate fragment_id {frag.fragment_id!r} in TaskProgram"
        )
    seen_ids.add(frag.fragment_id)

    if frag.verification_evidence is not None:
        ev = frag.verification_evidence
        if ev.verified_at_world_version < 0:
            raise SchemaValidationError(
                f"fragment {frag.fragment_id}: verified_at_world_version must be >= 0"
            )
        _require_non_empty_str(
            ev.validator_config_hash,
            f"fragment {frag.fragment_id}.verification_evidence.validator_config_hash",
        )
        if ev.status == VerificationStatus.VERIFIED and not ev.passed:
            raise SchemaValidationError(
                f"fragment {frag.fragment_id}: VerificationStatus.VERIFIED requires passed=True"
            )
        if ev.status == VerificationStatus.FAILED and ev.passed:
            raise SchemaValidationError(
                f"fragment {frag.fragment_id}: VerificationStatus.FAILED requires passed=False"
            )

    for idx, gdep in enumerate(frag.dependencies.d_geometry):
        _validate_frame_id(
            gdep.frame_id, f"fragment {frag.fragment_id}.d_geometry[{idx}].frame_id"
        )
        _require_non_empty_str(
            gdep.frame_pose_hash,
            f"fragment {frag.fragment_id}.d_geometry[{idx}].frame_pose_hash",
        )
        if gdep.target_pose_in_frame is not None:
            _validate_pose3d(
                gdep.target_pose_in_frame,
                f"fragment {frag.fragment_id}.d_geometry[{idx}].target_pose_in_frame",
            )
        if gdep.swept_corridor_aabb is not None:
            _validate_aabb3d(
                gdep.swept_corridor_aabb,
                f"fragment {frag.fragment_id}.d_geometry[{idx}].swept_corridor_aabb",
            )

    # Conservative fallback invariant: unverified predicates disallow footprint_complete=True
    all_preds = list(frag.preconditions) + list(frag.effects)
    if frag.condition is not None:
        all_preds.append(frag.condition)
    has_unverified = any(
        expr.predicate == PredicateName.CUSTOM_UNVERIFIED for expr in all_preds
    )
    if has_unverified and frag.dependencies.footprint_complete:
        raise SchemaValidationError(
            f"fragment {frag.fragment_id}: custom_unverified predicate requires dependencies.footprint_complete=False"
        )

    if frag.kind == FragmentKind.SKILL_STEP:
        if frag.skill_name is None:
            raise SchemaValidationError(
                f"fragment {frag.fragment_id}: skill_step requires skill_name"
            )
    elif frag.kind == FragmentKind.CONDITIONAL_BRANCH:
        if frag.condition is None:
            raise SchemaValidationError(
                f"fragment {frag.fragment_id}: conditional_branch requires condition"
            )
        if not frag.then_branch:
            raise SchemaValidationError(
                f"fragment {frag.fragment_id}: conditional_branch requires non-empty then_branch"
            )
        for child in frag.then_branch:
            _validate_fragment_recursive(child, seen_ids)
        for child in frag.else_branch:
            _validate_fragment_recursive(child, seen_ids)
    elif frag.kind == FragmentKind.BATCH_LOOP:
        _require_non_empty_str(
            frag.item_var, f"fragment {frag.fragment_id}.item_var"
        )
        _require_non_empty_str(
            frag.selector_instruction_id,
            f"fragment {frag.fragment_id}.selector_instruction_id",
        )
        if not frag.body:
            raise SchemaValidationError(
                f"fragment {frag.fragment_id}: batch_loop requires non-empty body"
            )
        for child in frag.body:
            _validate_fragment_recursive(child, seen_ids)


def validate_program(prog: TaskProgram) -> None:
    """Validate task program DSL structure, unique IDs, evidence consistency, and conservative fallback."""
    _require_non_empty_str(prog.prog_id, "program.prog_id")
    _require_non_empty_str(prog.batch_id, "program.batch_id")
    if prog.program_version < 1:
        raise SchemaValidationError("program.program_version must be >= 1")
    for idx, uc in enumerate(prog.user_constraints):
        _require_non_empty_str(uc.constraint_id, f"user_constraints[{idx}].constraint_id")
        _validate_scope(uc.scope, f"user_constraints[{idx}].scope")
    seen_ids: set[str] = set()
    for frag in prog.fragments:
        _validate_fragment_recursive(frag, seen_ids)


def _validate_racks(racks: dict[str, RackState], tubes_keys: set[str], prefix: str) -> None:
    for rack_key, rack in racks.items():
        if rack_key != rack.rack_id:
            raise SchemaValidationError(
                f"{prefix}.racks[{rack_key!r}] key does not match rack_id={rack.rack_id!r}"
            )
        _validate_pose3d(rack.pose_world, f"{prefix}.racks[{rack_key}].pose_world")
        for slot in rack.slots:
            _require_non_empty_str(slot.slot_id, f"{prefix}.racks[{rack_key}].slot_id")
            _validate_pose3d(
                slot.local_pose,
                f"{prefix}.racks[{rack_key}].slots[{slot.slot_id}].local_pose",
            )
            if slot.occupied_by is not None and slot.occupied_by not in tubes_keys:
                raise SchemaValidationError(
                    f"{prefix}.racks[{rack_key}].slots[{slot.slot_id}] occupied_by unknown tube {slot.occupied_by!r}"
                )


def _validate_obstacles(obstacles: dict[str, ObstacleState], prefix: str) -> None:
    for obs_key, obs in obstacles.items():
        if obs_key != obs.obstacle_id:
            raise SchemaValidationError(
                f"{prefix}.obstacles[{obs_key!r}] key does not match obstacle_id={obs.obstacle_id!r}"
            )
        _validate_frame_id(
            obs.reference_frame, f"{prefix}.obstacles[{obs_key}].reference_frame"
        )
        _validate_aabb3d(obs.aabb_world, f"{prefix}.obstacles[{obs_key}].aabb_world")


def validate_world_state(world: DualWorldState) -> None:
    """Validate real/sim poses, AABBs, cap kinematics, and dual-state entity consistency."""
    if world.version < 0:
        raise SchemaValidationError("world.version must be >= 0")
    if world.sim_state.round_id < 0:
        raise SchemaValidationError("world.sim_state.round_id must be >= 0")
    if world.real_snapshot.timestamp_sec < 0:
        raise SchemaValidationError("world.real_snapshot.timestamp_sec must be >= 0")

    _validate_pose3d(world.camera_pose_world, "world.camera_pose_world")
    _validate_pose3d(
        world.sim_state.end_effector_pose, "world.sim_state.end_effector_pose"
    )

    real_tube_ids = set(world.real_snapshot.tubes.keys())
    sim_tube_ids = set(world.sim_state.tubes.keys())
    if real_tube_ids != sim_tube_ids:
        raise SchemaValidationError(
            f"Real/sim tube ID mismatch: real={sorted(real_tube_ids)}, sim={sorted(sim_tube_ids)}"
        )

    real_rack_ids = set(world.real_snapshot.racks.keys())
    sim_rack_ids = set(world.sim_state.racks.keys())
    if real_rack_ids != sim_rack_ids:
        raise SchemaValidationError(
            f"Real/sim rack ID mismatch: real={sorted(real_rack_ids)}, sim={sorted(sim_rack_ids)}"
        )

    _validate_racks(world.real_snapshot.racks, real_tube_ids, "real_snapshot")
    _validate_racks(world.sim_state.racks, sim_tube_ids, "sim_state")
    _validate_obstacles(world.real_snapshot.obstacles, "real_snapshot")
    _validate_obstacles(world.sim_state.obstacles, "sim_state")

    for tid, t_real in world.real_snapshot.tubes.items():
        if tid != t_real.tube_id:
            raise SchemaValidationError(f"real tube key {tid!r} != tube_id {t_real.tube_id!r}")
        _validate_pose3d(t_real.pose_world, f"real_snapshot.tubes[{tid}].pose_world")

    for tid, t_sim in world.sim_state.tubes.items():
        if tid != t_sim.tube_id:
            raise SchemaValidationError(f"sim tube key {tid!r} != tube_id {t_sim.tube_id!r}")
        _validate_pose3d(t_sim.pose_world, f"sim_state.tubes[{tid}].pose_world")
        if not _is_number(t_sim.cap_rel_angle_rad):
            raise SchemaValidationError(
                f"sim_state.tubes[{tid}].cap_rel_angle_rad must be finite"
            )
        if not _is_number(t_sim.cap_axial_disp_m):
            raise SchemaValidationError(
                f"sim_state.tubes[{tid}].cap_axial_disp_m must be finite"
            )

    if world.sim_state.gripper_empty:
        if world.sim_state.holding_tube_id is not None:
            raise SchemaValidationError(
                "sim_state.gripper_empty=True contradicts non-null holding_tube_id"
            )
        if any(t.held_by_gripper for t in world.sim_state.tubes.values()):
            raise SchemaValidationError(
                "sim_state.gripper_empty=True contradicts tube with held_by_gripper=True"
            )
    else:
        held_id = world.sim_state.holding_tube_id
        if not held_id or held_id not in world.sim_state.tubes:
            raise SchemaValidationError(
                "sim_state.gripper_empty=False requires valid holding_tube_id in sim_state.tubes"
            )
        if not world.sim_state.tubes[held_id].held_by_gripper:
            raise SchemaValidationError(
                f"sim_state.holding_tube_id={held_id!r} must have held_by_gripper=True"
            )

    fix_id = world.sim_state.fixture_tube_id
    if fix_id is not None:
        if fix_id not in world.sim_state.tubes:
            raise SchemaValidationError(
                f"sim_state.fixture_tube_id={fix_id!r} not in sim_state.tubes"
            )
        if not world.sim_state.tubes[fix_id].in_fixture:
            raise SchemaValidationError(
                f"sim_state.fixture_tube_id={fix_id!r} must have in_fixture=True"
            )


def validate_replay_scenario(scenario: ReplayScenario) -> None:
    """Validate a complete decoupled replay scenario, world, instructions, program, and event stream."""
    _require_non_empty_str(scenario.scenario_id, "scenario.scenario_id")
    _require_non_empty_str(scenario.task_family, "scenario.task_family")
    validate_world_state(scenario.initial_world)

    seen_instr_ids: set[str] = set()
    for instr in scenario.initial_instructions:
        validate_instruction(instr)
        if instr.id in seen_instr_ids:
            raise SchemaValidationError(
                f"Duplicate instruction id {instr.id!r} in scenario {scenario.scenario_id!r}"
            )
        seen_instr_ids.add(instr.id)

    if scenario.initial_program is not None:
        validate_program(scenario.initial_program)

    prev_idx = -1
    for ev in scenario.events:
        _require_non_empty_str(ev.event_id, "event.event_id")
        if ev.step_index <= prev_idx:
            raise SchemaValidationError(
                f"Replay events must have strictly monotonic step_index: got {ev.step_index} after {prev_idx}"
            )
        if ev.timestamp_sec < 0:
            raise SchemaValidationError(f"event {ev.event_id}: timestamp_sec must be >= 0")
        prev_idx = ev.step_index
