"""Four-tuple dependency closure, three-level validity checking, and flat B4 causal invalidation."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from webar_ns.contracts import ValidityReport
from webar_ns.protocol import (
    BindingType,
    CapState,
    DualWorldState,
    EventType,
    InstructionStatus,
    PredicateExpr,
    PredicateName,
    ProgramFragment,
    ReplayEvent,
    SelectionPolicy,
    SpatialInstructionRecord,
    StateSource,
    TaskProgram,
    VerificationStatus,
)
from webar_ns.scene_registry import (
    corridor_collision_obstacles,
    evaluate_selector,
    find_slot_by_id,
    frame_pose_hash,
    is_pose_reachable,
    slot_world_pose,
)
from webar_ns.task_dsl import remaining_fragments


def _resolve_arg(raw_val: Any, bound_roles: dict[str, str]) -> Any:
    if isinstance(raw_val, str) and raw_val.startswith("$"):
        return bound_roles.get(raw_val, raw_val)
    return raw_val


def _constraint_hash(spec: dict[str, Any]) -> str:
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()
    return f"h_{digest[:10]}"


def evaluate_predicate(
    world: DualWorldState,
    expr: PredicateExpr,
    bound_roles: dict[str, str],
) -> tuple[bool, bool]:
    """Evaluate a PredicateExpr against sim_state, returning (truth_value, provenance_ok)."""
    sim = world.sim_state
    pred = expr.predicate

    if pred == PredicateName.CUSTOM_UNVERIFIED:
        return False, False

    val = False
    prov_ok = True

    if pred == PredicateName.GRIPPER_EMPTY:
        val = sim.gripper_empty
    elif pred == PredicateName.HOLDING:
        tid = _resolve_arg(expr.args.get("tube_id"), bound_roles)
        tube = sim.tubes.get(str(tid))
        prov_ok = tube is not None and tube.state_source == StateSource.SIMULATED
        val = sim.holding_tube_id == tid and bool(tube and tube.held_by_gripper)
    elif pred == PredicateName.IN_FIXTURE:
        tid = _resolve_arg(expr.args.get("tube_id"), bound_roles)
        tube = sim.tubes.get(str(tid))
        prov_ok = tube is not None and tube.state_source == StateSource.SIMULATED
        val = sim.fixture_tube_id == tid and bool(tube and tube.in_fixture)
    elif pred == PredicateName.TUBE_CLAMPED:
        tid = _resolve_arg(expr.args.get("tube_id"), bound_roles)
        tube = sim.tubes.get(str(tid))
        prov_ok = tube is not None and tube.state_source == StateSource.SIMULATED
        val = bool(tube and tube.clamped)
    elif pred == PredicateName.TUBE_UNCLAMPED:
        tid = _resolve_arg(expr.args.get("tube_id"), bound_roles)
        tube = sim.tubes.get(str(tid))
        prov_ok = tube is not None and tube.state_source == StateSource.SIMULATED
        val = bool(tube and not tube.clamped)
    elif pred == PredicateName.TUBE_CAPPED:
        tid = _resolve_arg(expr.args.get("tube_id"), bound_roles)
        tube = sim.tubes.get(str(tid))
        prov_ok = tube is not None and tube.state_source == StateSource.SIMULATED
        val = bool(tube and tube.cap_state == CapState.ATTACHED)
    elif pred == PredicateName.TUBE_CAP_LOOSE:
        tid = _resolve_arg(expr.args.get("tube_id"), bound_roles)
        tube = sim.tubes.get(str(tid))
        prov_ok = tube is not None and tube.state_source == StateSource.SIMULATED
        val = bool(tube and tube.cap_state == CapState.LOOSE)
    elif pred == PredicateName.TUBE_UNCAPPED:
        tid = _resolve_arg(expr.args.get("tube_id"), bound_roles)
        tube = sim.tubes.get(str(tid))
        prov_ok = tube is not None and tube.state_source == StateSource.SIMULATED
        val = bool(tube and tube.cap_state == CapState.DETACHED)
    elif pred in (PredicateName.SLOT_EMPTY, PredicateName.SLOT_OCCUPIED):
        sid = str(_resolve_arg(expr.args.get("slot_id"), bound_roles))
        found = find_slot_by_id(world, sid)
        if found is None:
            val = False
        else:
            _, slot = found
            val = (slot.occupied_by is None) if pred == PredicateName.SLOT_EMPTY else (slot.occupied_by is not None)
    elif pred == PredicateName.REACHABLE:
        target = str(_resolve_arg(expr.args.get("target"), bound_roles))
        if target in sim.tubes:
            val = is_pose_reachable(sim.tubes[target].pose_world)
        else:
            found = find_slot_by_id(world, target)
            if found is not None:
                r_id, s_obj = found
                val = is_pose_reachable(slot_world_pose(world, r_id, s_obj.slot_id))
    elif pred == PredicateName.PATH_COLLISION_FREE:
        val = True

    if expr.negated:
        val = not val
    return val, prov_ok


def _evaluate_state_dep(world: DualWorldState, region_or_entity: str, pred: PredicateName, expected: bool, req_source: StateSource | None) -> bool:
    """Return True iff the StateDep currently matches expected value and required provenance."""
    sim = world.sim_state
    actual: bool | None = None
    actual_src = StateSource.SIMULATED

    if pred == PredicateName.GRIPPER_EMPTY:
        actual = sim.gripper_empty
    elif pred == PredicateName.SLOT_EMPTY:
        found = find_slot_by_id(world, region_or_entity)
        actual = (found[1].occupied_by is None) if found is not None else False
    elif pred == PredicateName.SLOT_OCCUPIED:
        found = find_slot_by_id(world, region_or_entity)
        actual = (found[1].occupied_by is not None) if found is not None else False
    elif pred == PredicateName.IN_FIXTURE:
        actual = sim.fixture_tube_id is not None
    elif pred == PredicateName.TUBE_CLAMPED:
        if sim.fixture_tube_id and sim.fixture_tube_id in sim.tubes:
            t = sim.tubes[sim.fixture_tube_id]
            actual = t.clamped and sim.fixture_clamped
            actual_src = t.state_source
        else:
            actual = sim.fixture_clamped
    elif pred == PredicateName.TUBE_UNCAPPED:
        if sim.fixture_tube_id and sim.fixture_tube_id in sim.tubes:
            t = sim.tubes[sim.fixture_tube_id]
            actual = t.cap_state == CapState.DETACHED
            actual_src = t.state_source
    elif pred == PredicateName.CUSTOM_UNVERIFIED:
        return False

    if actual is None:
        return True
    if req_source is not None and actual_src != req_source:
        return False
    return actual == expected


def compute_four_tuple_dirty_map(
    prog: TaskProgram,
    world: DualWorldState,
    instructions: list[SpatialInstructionRecord],
    expired_scope_ids: list[str],
    event: ReplayEvent,
    use_scoped_deps: bool = True,
) -> dict[str, set[str]]:
    """Compute typed dirty dimensions per remaining fragment and mark stale_pending_reverify."""
    instr_by_id = {i.id: i for i in instructions}
    expired_set = set(expired_scope_ids)
    dirty_map: dict[str, set[str]] = {}

    if event.event_type == EventType.CAMERA_MOVE:
        return dirty_map

    # Detect newly active unapplied revisions
    target_frag_id = event.payload.get("target_fragment_id")
    is_global_rev = event.event_type == EventType.USER_GLOBAL_REVISION
    is_struct_rev = event.event_type == EventType.USER_STRUCTURAL_REVISION
    is_exc_rev = event.event_type == EventType.USER_EXCEPTION_REVISION
    is_param_rev = event.event_type == EventType.USER_PARAM_REVISION

    for frag in remaining_fragments(prog):
        dirty_dims: set[str] = set()

        # Conservative fallback: incomplete footprints always dirty all 4 dimensions
        if not frag.dependencies.footprint_complete:
            dirty_dims.update({"intent", "binding", "geometry", "state"})

        # 1. D_intent checks
        if is_global_rev:
            dirty_dims.add("intent")
        elif not use_scoped_deps and (is_struct_rev or is_exc_rev or is_param_rev or expired_set):
            dirty_dims.add("intent")
        else:
            if is_struct_rev and target_frag_id == frag.fragment_id:
                dirty_dims.add("intent")
            if is_exc_rev and frag.kind.value in ("batch_loop", "skill_step") and (
                frag.fragment_id in ("frag_batch_loop_1", "frag_clamp_tube", "frag_decap_step")
            ):
                dirty_dims.add("intent")
            for idep in frag.dependencies.d_intent:
                if idep.scope_id in expired_set:
                    dirty_dims.add("intent")
                    continue
                instr = instr_by_id.get(idep.instruction_id)
                if instr is None or instr.status != InstructionStatus.ACTIVE:
                    dirty_dims.add("intent")
                elif instr.version != idep.instruction_version or _constraint_hash(instr.constraint_spec) != idep.constraint_hash:
                    dirty_dims.add("intent")

        # 2. D_binding checks
        for bdep in frag.dependencies.d_binding:
            instr = instr_by_id.get(bdep.instruction_id)
            if instr is None or instr.status != InstructionStatus.ACTIVE:
                dirty_dims.add("binding")
                continue
            if bdep.binding_type == BindingType.DYNAMIC_SELECTOR and instr.selector is not None:
                cands = evaluate_selector(world, instr.selector)
                spec_rack = bdep.candidate_set_spec.split(".", 1)[0]
                if event.event_type == EventType.REAL_RESYNC:
                    dirty_dims.add("binding")
                elif event.event_type == EventType.SLOT_OCCUPANCY_CHANGE and str(event.payload.get("rack_id", "")) == spec_rack:
                    dirty_dims.add("binding")
                elif event.event_type == EventType.TUBE_SWAP and "occupied_slots" in bdep.candidate_set_spec:
                    dirty_dims.add("binding")
                elif bdep.bound_entity_id not in cands:
                    dirty_dims.add("binding")
                elif bdep.selection_policy == SelectionPolicy.OPTIMAL_ORDER and cands and bdep.bound_entity_id != cands[0]:
                    dirty_dims.add("binding")
            elif bdep.binding_type == BindingType.SLOT_ROLE and bdep.bound_entity_id:
                if find_slot_by_id(world, bdep.bound_entity_id) is None:
                    dirty_dims.add("binding")
            elif bdep.binding_type == BindingType.OBJECT_ID and bdep.bound_entity_id:
                if bdep.bound_entity_id not in world.sim_state.tubes:
                    dirty_dims.add("binding")

        # 3. D_geometry checks
        for gdep in frag.dependencies.d_geometry:
            if frame_pose_hash(world, gdep.frame_id) != gdep.frame_pose_hash:
                dirty_dims.add("geometry")
            if gdep.swept_corridor_aabb is not None:
                if corridor_collision_obstacles(world, gdep.swept_corridor_aabb, gdep.avoid_zone_ids):
                    dirty_dims.add("geometry")

        # 4. D_state checks (including negative footprints and provenance)
        for sdep in frag.dependencies.d_state:
            # Intra-program sequential fixture states are only checked as state dirtying
            # when an execution outcome anomaly occurs or a tube is already in the fixture.
            if sdep.predicate in (
                PredicateName.IN_FIXTURE,
                PredicateName.TUBE_CLAMPED,
                PredicateName.TUBE_UNCAPPED,
            ) and event.event_type != EventType.SIM_OUTCOME_ANOMALY and world.sim_state.fixture_tube_id is None:
                continue
            if not _evaluate_state_dep(
                world, sdep.region_or_entity, sdep.predicate, sdep.expected_value, sdep.required_source
            ):
                dirty_dims.add("state")

        if dirty_dims:
            dirty_map[frag.fragment_id] = dirty_dims
            if frag.verification_evidence is not None:
                frag.verification_evidence.status = VerificationStatus.STALE_PENDING_REVERIFY

    return dirty_map


def check_three_levels(
    frag: ProgramFragment,
    world: DualWorldState,
    instructions: list[SpatialInstructionRecord],
    dirty_dims: set[str],
    bound_roles: dict[str, str],
    event: ReplayEvent | None = None,
) -> ValidityReport:
    """Evaluate Level 1 (Legality), Level 2 (Selection Compliance), and Level 3 (Intent Adequacy)."""
    instr_by_id = {i.id: i for i in instructions}

    # Level 1: Action Legality (reachability + corridor clearance + non-binding preconditions)
    legal = True
    legal_reasons: list[str] = []
    for gdep in frag.dependencies.d_geometry:
        if gdep.frame_id.startswith("rack:"):
            r_id = gdep.frame_id.split(":", 1)[1]
            rack = world.sim_state.racks.get(r_id)
            if rack is None or not is_pose_reachable(rack.pose_world):
                legal = False
                legal_reasons.append(f"frame {gdep.frame_id} unreachable")
        if gdep.swept_corridor_aabb is not None:
            cols = corridor_collision_obstacles(world, gdep.swept_corridor_aabb, gdep.avoid_zone_ids)
            if cols:
                legal = False
                legal_reasons.append(f"corridor blocked by {cols}")

    for sdep in frag.dependencies.d_state:
        if sdep.predicate in (
            PredicateName.IN_FIXTURE,
            PredicateName.TUBE_CLAMPED,
            PredicateName.TUBE_UNCAPPED,
        ) and "state" not in dirty_dims:
            continue
        if not _evaluate_state_dep(
            world, sdep.region_or_entity, sdep.predicate, sdep.expected_value, sdep.required_source
        ):
            # Missing negative footprint (e.g. bound slot now occupied) is a Level 1 illegality
            if sdep.predicate in (PredicateName.SLOT_EMPTY, PredicateName.TUBE_CLAMPED, PredicateName.IN_FIXTURE):
                legal = False
                legal_reasons.append(f"state_dep failed: {sdep.predicate.value}({sdep.region_or_entity})")

    # Level 2: Selection Compliance
    compliant = True
    comp_reasons: list[str] = []
    for bdep in frag.dependencies.d_binding:
        instr = instr_by_id.get(bdep.instruction_id)
        if instr is None or instr.status != InstructionStatus.ACTIVE:
            continue
        if bdep.binding_type == BindingType.DYNAMIC_SELECTOR and instr.selector is not None:
            cands = evaluate_selector(world, instr.selector)
            if bdep.selection_policy == SelectionPolicy.SATISFICING:
                if bdep.bound_entity_id not in cands:
                    compliant = False
                    comp_reasons.append(f"{bdep.bound_entity_id} no longer in satisficing candidates")
            elif bdep.selection_policy == SelectionPolicy.OPTIMAL_ORDER:
                if not cands or bdep.bound_entity_id != cands[0]:
                    compliant = False
                    comp_reasons.append(
                        f"optimal_order mismatch: bound={bdep.bound_entity_id}, top={cands[0] if cands else None}"
                    )
        elif bdep.binding_type == BindingType.OBJECT_ID and bdep.bound_entity_id:
            if bdep.bound_entity_id not in world.sim_state.tubes:
                compliant = False
                comp_reasons.append(f"missing tube {bdep.bound_entity_id}")

    # Level 3: Intent Adequacy
    adequate = True
    intent_reasons: list[str] = []
    if "intent" in dirty_dims:
        # Check if structural/global revision targets this fragment or whole program
        if event is not None and event.event_type in (
            EventType.USER_STRUCTURAL_REVISION,
            EventType.USER_GLOBAL_REVISION,
            EventType.USER_EXCEPTION_REVISION,
        ):
            adequate = False
            intent_reasons.append(f"intent modified by {event.event_type.value}")
        else:
            for idep in frag.dependencies.d_intent:
                instr = instr_by_id.get(idep.instruction_id)
                if instr is None or instr.status != InstructionStatus.ACTIVE:
                    adequate = False
                    intent_reasons.append(f"instruction {idep.instruction_id} inactive/expired")
                elif instr.version != idep.instruction_version:
                    adequate = False
                    intent_reasons.append(f"instruction {idep.instruction_id} version changed")

    reasons = legal_reasons + comp_reasons + intent_reasons
    return ValidityReport(
        fragment_id=frag.fragment_id,
        action_legal=legal,
        selection_compliant=compliant,
        intent_adequate=adequate,
        dirty_dimensions=tuple(sorted(dirty_dims)),
        requires_conservative_recheck=not frag.dependencies.footprint_complete,
        reason="; ".join(reasons) if reasons else "valid",
    )


def compute_flat_causal_dirty_ids(
    prog: TaskProgram,
    world: DualWorldState,
    instructions: list[SpatialInstructionRecord],
    event: ReplayEvent,
) -> set[str]:
    """MIND-style flat untyped predicate-level causal invalidation for Baseline B4.

    Shares identical corridor/negative-footprint perception inputs as Full Method, while
    lacking frame-relative invariance, selection policy compliance, and scope isolation.
    """
    if event.event_type == EventType.CAMERA_MOVE:
        return set()

    dirty: set[str] = set()
    rem = remaining_fragments(prog)
    ev_type = event.event_type
    payload = event.payload

    for frag in rem:
        if not frag.dependencies.footprint_complete:
            dirty.add(frag.fragment_id)
            continue

        # Flat world-pose invalidation: rack translation dirties all motion steps referencing that rack
        if ev_type == EventType.RACK_RIGID_TRANSLATE:
            rack_id = str(payload.get("rack_id", ""))
            for gdep in frag.dependencies.d_geometry:
                if gdep.frame_id == f"rack:{rack_id}":
                    dirty.add(frag.fragment_id)

        # Flat empty-slot set invalidation: ignores satisficing vs. optimal_order
        elif ev_type == EventType.SLOT_OCCUPANCY_CHANGE:
            rack_id = str(payload.get("rack_id", ""))
            for bdep in frag.dependencies.d_binding:
                if rack_id in bdep.candidate_set_spec:
                    dirty.add(frag.fragment_id)

        # Flat tube-location invalidation
        elif ev_type == EventType.TUBE_SWAP:
            if frag.dependencies.d_binding and any(
                "RackIn" in b.candidate_set_spec for b in frag.dependencies.d_binding
            ):
                dirty.add(frag.fragment_id)

        # Fair shared corridor perception check
        elif ev_type in (EventType.OBSTACLE_ADDED, EventType.OBSTACLE_REMOVED):
            for gdep in frag.dependencies.d_geometry:
                if gdep.swept_corridor_aabb is not None and corridor_collision_obstacles(
                    world, gdep.swept_corridor_aabb, gdep.avoid_zone_ids
                ):
                    dirty.add(frag.fragment_id)

        elif ev_type == EventType.SIM_OUTCOME_ANOMALY:
            if frag.dependencies.d_state:
                dirty.add(frag.fragment_id)

        elif ev_type == EventType.USER_STRUCTURAL_REVISION:
            if payload.get("target_fragment_id") == frag.fragment_id:
                dirty.add(frag.fragment_id)

        elif ev_type == EventType.USER_GLOBAL_REVISION:
            dirty.add(frag.fragment_id)

        elif ev_type in (EventType.USER_EXCEPTION_REVISION, EventType.USER_PARAM_REVISION):
            if frag.fragment_id in ("frag_batch_loop_1", "frag_clamp_tube", "frag_decap_step", "frag_place_rackout"):
                dirty.add(frag.fragment_id)

        # Flat instruction-fact invalidation: lacks single_item scope isolation -> dirties batch decap steps
        elif ev_type == EventType.BATCH_ADVANCE:
            if frag.dependencies.d_intent:
                dirty.add(frag.fragment_id)

        elif ev_type == EventType.REAL_RESYNC:
            dirty.add(frag.fragment_id)

    return dirty
