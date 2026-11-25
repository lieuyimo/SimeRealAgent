"""Restricted JSON task DSL traversal, boundary extraction, splicing, and canonical construction."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from webar_ns.protocol import (
    AABB3D,
    BindingDep,
    BindingTime,
    BindingType,
    DependencyTuple,
    DualWorldState,
    ExecutionStatus,
    FragmentKind,
    GeometryDep,
    InstructionStatus,
    IntentDep,
    Pose3D,
    PredicateExpr,
    PredicateName,
    ProgramFragment,
    RoleBinding,
    ScopeSpec,
    SelectionPolicy,
    SkillName,
    SpatialInstructionRecord,
    StateDep,
    StateSource,
    TaskProgram,
    UserConstraint,
    VerificationEvidence,
    VerificationStatus,
    validate_program,
)
from webar_ns.scene_registry import evaluate_selector, frame_pose_hash


def iter_fragments(fragments: list[ProgramFragment]) -> list[ProgramFragment]:
    """Return pre-order traversal of all ProgramFragments across loops and branches."""
    ordered: list[ProgramFragment] = []
    for frag in fragments:
        ordered.append(frag)
        if frag.kind == FragmentKind.CONDITIONAL_BRANCH:
            ordered.extend(iter_fragments(frag.then_branch))
            ordered.extend(iter_fragments(frag.else_branch))
        elif frag.kind == FragmentKind.BATCH_LOOP:
            ordered.extend(iter_fragments(frag.body))
    return ordered


def find_fragment(prog: TaskProgram, fragment_id: str) -> ProgramFragment | None:
    """Locate a ProgramFragment by fragment_id anywhere in the TaskProgram tree."""
    for frag in iter_fragments(prog.fragments):
        if frag.fragment_id == fragment_id:
            return frag
    return None


def remaining_fragments(prog: TaskProgram) -> list[ProgramFragment]:
    """Return all fragments whose execution_status is PENDING or RUNNING."""
    return [
        frag
        for frag in iter_fragments(prog.fragments)
        if frag.execution_status in (ExecutionStatus.PENDING, ExecutionStatus.RUNNING)
    ]


def next_executable_frontier(
    prog: TaskProgram,
    dirty_ids: set[str],
    priority_ids: set[str] | None = None,
) -> list[ProgramFragment]:
    """Select the earliest dirty executable frontier, leaving downstream dirty fragments lazy."""
    if not dirty_ids:
        return []
    rem = remaining_fragments(prog)
    frontier: list[ProgramFragment] = []
    seen: set[str] = set()
    p_set = priority_ids or set()

    # Select earliest dirty concrete step (plus enclosing container if dirty)
    for frag in rem:
        if frag.fragment_id not in dirty_ids:
            continue
        if frag.kind == FragmentKind.BATCH_LOOP and frag.fragment_id not in p_set:
            # Include loop header only if body has no dirty child, otherwise let child represent frontier
            body_ids = {c.fragment_id for c in iter_fragments(frag.body)}
            if body_ids & dirty_ids:
                frontier.append(frag)
                seen.add(frag.fragment_id)
                continue
        frontier.append(frag)
        seen.add(frag.fragment_id)
        break

    # Also include explicit revision targets or conflict targets in current frontier
    for frag in rem:
        if frag.fragment_id in p_set and frag.fragment_id not in seen:
            frontier.append(frag)
            seen.add(frag.fragment_id)

    return frontier


def _fragment_instruction_ids(frag: ProgramFragment) -> set[str]:
    ids: set[str] = set()
    for dep in frag.dependencies.d_intent:
        ids.add(dep.instruction_id)
    for bdep in frag.dependencies.d_binding:
        ids.add(bdep.instruction_id)
    if frag.selector_instruction_id:
        ids.add(frag.selector_instruction_id)
    return ids


def extract_boundary_context(
    prog: TaskProgram,
    dirty_ids: set[str],
    instructions: list[SpatialInstructionRecord],
    world_version: int,
) -> dict[str, Any]:
    """Build minimal subgraph + boundary contract + relevant instructions for scoped LLM patching."""
    all_rem = remaining_fragments(prog)
    sub_frags = [f for f in all_rem if f.fragment_id in dirty_ids]
    rel_instr_ids: set[str] = set()
    for f in sub_frags:
        rel_instr_ids.update(_fragment_instruction_ids(f))

    # Always include newly introduced active structural/exception revisions
    rel_instructions = [
        instr.to_dict()
        for instr in instructions
        if instr.status == InstructionStatus.ACTIVE
        and (
            instr.id in rel_instr_ids
            or instr.constraint_spec.get("structural_revision")
            or instr.constraint_spec.get("exception_revision")
            or instr.constraint_spec.get("global_revision")
        )
    ]

    entry_pre = [p.to_dict() for f in sub_frags[:1] for p in f.preconditions]
    exit_eff = [e.to_dict() for f in sub_frags[-1:] for e in f.effects]

    return {
        "prog_id": prog.prog_id,
        "world_version": int(world_version),
        "boundary_contract": {
            "entry_preconditions": entry_pre,
            "exit_effects": exit_eff,
        },
        "target_subgraph": [f.to_dict() for f in sub_frags],
        "relevant_instructions": rel_instructions,
        "role_bindings": [rb.to_dict() for rb in prog.role_bindings],
    }


def _replace_in_list(
    frag_list: list[ProgramFragment],
    target_fragment_id: str,
    replacement: list[ProgramFragment],
) -> tuple[list[ProgramFragment], bool]:
    new_list: list[ProgramFragment] = []
    replaced = False
    for frag in frag_list:
        if frag.fragment_id == target_fragment_id:
            new_list.extend(copy.deepcopy(replacement))
            replaced = True
            continue
        cloned = copy.deepcopy(frag)
        if cloned.kind == FragmentKind.CONDITIONAL_BRANCH:
            cloned.then_branch, r1 = _replace_in_list(
                cloned.then_branch, target_fragment_id, replacement
            )
            cloned.else_branch, r2 = _replace_in_list(
                cloned.else_branch, target_fragment_id, replacement
            )
            replaced = replaced or r1 or r2
        elif cloned.kind == FragmentKind.BATCH_LOOP:
            cloned.body, r3 = _replace_in_list(
                cloned.body, target_fragment_id, replacement
            )
            replaced = replaced or r3
        new_list.append(cloned)
    return new_list, replaced


def check_interface_compatibility(
    prog: TaskProgram,
    target_fragment_id: str,
    replacement: list[ProgramFragment],
) -> bool:
    """Verify replacement is non-empty, preserves entry/exit contracts, and passes validate_program."""
    if not replacement:
        return False
    target = find_fragment(prog, target_fragment_id)
    if target is None:
        return False
    # Entry precondition check if target had explicit preconditions
    if target.preconditions:
        rep_entry_preds = {
            (p.predicate, p.negated) for p in replacement[0].preconditions
        }
        tgt_preds = {(p.predicate, p.negated) for p in target.preconditions}
        # Replacement cannot silently require completely incompatible entry state without preconditions
        if not rep_entry_preds and tgt_preds:
            return False

    try:
        spliced = splice_subgraph(prog, target_fragment_id, replacement)
        validate_program(spliced)
    except Exception:
        return False
    return True


def splice_subgraph(
    prog: TaskProgram,
    target_fragment_id: str,
    replacement: list[ProgramFragment],
) -> TaskProgram:
    """Return a validated copy of prog with target_fragment_id replaced by replacement fragments."""
    spliced = copy.deepcopy(prog)
    new_frags, found = _replace_in_list(
        spliced.fragments, target_fragment_id, replacement
    )
    if not found:
        raise KeyError(f"Target fragment {target_fragment_id!r} not found for splicing")
    spliced.fragments = new_frags
    spliced.program_version += 1
    validate_program(spliced)
    return spliced


def _fragment_signature(frag: ProgramFragment) -> str:
    sig = {
        "kind": frag.kind.value,
        "skill": frag.skill_name.value if frag.skill_name else None,
        "params": frag.params,
        "item_overrides": frag.item_overrides,
        "bindings": [(b.role_var, b.bound_entity_id) for b in frag.dependencies.d_binding],
    }
    return json.dumps(sig, sort_keys=True)


def plan_edit_distance(before: TaskProgram, after: TaskProgram) -> int:
    """Compute structural plan edit distance between two TaskPrograms."""
    map_a = {f.fragment_id: _fragment_signature(f) for f in iter_fragments(before.fragments)}
    map_b = {f.fragment_id: _fragment_signature(f) for f in iter_fragments(after.fragments)}
    keys_a = set(map_a.keys())
    keys_b = set(map_b.keys())
    added_or_removed = len(keys_a ^ keys_b)
    modified = sum(1 for k in (keys_a & keys_b) if map_a[k] != map_b[k])
    return added_or_removed + modified


def _constraint_hash(spec: dict[str, Any]) -> str:
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()
    return f"h_{digest[:10]}"


def build_canonical_program(
    world: DualWorldState,
    instructions: list[SpatialInstructionRecord],
    prog_id: str = "prog_canonical",
    program_version: int = 1,
) -> TaskProgram:
    """Construct a schema-valid, 4-tuple dependency-annotated TaskProgram from world & instructions."""
    active = [i for i in instructions if i.status == InstructionStatus.ACTIVE]

    src_instr = next(
        (
            i
            for i in active
            if i.binding_type == BindingType.DYNAMIC_SELECTOR
            and i.selector is not None
            and "occupied_slots" in i.selector.candidate_set_spec
        ),
        None,
    )
    dst_instr = next(
        (
            i
            for i in active
            if i.binding_type == BindingType.DYNAMIC_SELECTOR
            and i.selector is not None
            and "empty_slots" in i.selector.candidate_set_spec
        ),
        None,
    )
    fallback_instr = next(
        (i for i in active if i.binding_type == BindingType.SLOT_ROLE),
        None,
    )
    avoid_instrs = [i for i in active if i.binding_type == BindingType.ZONE_CONSTRAINT]
    avoid_ids = [
        i.zone_geometry.zone_id for i in avoid_instrs if i.zone_geometry is not None
    ]

    src_candidates = (
        evaluate_selector(world, src_instr.selector)
        if src_instr and src_instr.selector
        else sorted(world.sim_state.tubes.keys())
    )
    src_bound = src_candidates[0] if src_candidates else "T1"
    dst_candidates = (
        evaluate_selector(world, dst_instr.selector)
        if dst_instr and dst_instr.selector
        else ["RackOut.B2"]
    )
    dst_bound = dst_candidates[0] if dst_candidates else "RackOut.B2"
    fallback_bound = (
        fallback_instr.binding_target if fallback_instr and fallback_instr.binding_target else "BufferZone.BUF1"
    )

    inst_versions = {i.id: i.version for i in active}
    keep_cap_instrs = [
        i
        for i in active
        if i.constraint_spec.get("skip_decap") or i.constraint_spec.get("action") == "keep_cap"
    ]
    item_overrides: dict[str, dict[str, Any]] = {}
    user_constraints: list[UserConstraint] = []
    for kc in keep_cap_instrs:
        tid = kc.binding_target or kc.scope.target_ref or "T2"
        item_overrides[tid] = {
            "skip_decap": True,
            "scope_id": kc.scope.scope_id,
            "instruction_id": kc.id,
        }
        user_constraints.append(
            UserConstraint(
                constraint_id=f"uc_{kc.id}",
                instruction_id=kc.id,
                kind="keep_cap",
                params={"tube_id": tid, "skip_decap": True},
                scope=copy.deepcopy(kc.scope),
            )
        )

    def make_ev(ids: list[str]) -> VerificationEvidence:
        return VerificationEvidence(
            verified_at_world_version=world.version,
            verified_at_instruction_versions={
                iid: inst_versions[iid] for iid in ids if iid in inst_versions
            },
            passed=True,
            checked_tier="INIT",
            status=VerificationStatus.VERIFIED,
            validator_config_hash="sim_checker_v1",
        )

    src_id = src_instr.id if src_instr else "instr_src_batch"
    src_ver = src_instr.version if src_instr else 1
    src_scope = src_instr.scope.scope_id if src_instr else "scope_batch_01"
    src_hash = _constraint_hash(src_instr.constraint_spec) if src_instr else "h_src"
    src_pol = (
        src_instr.selector.selection_policy
        if src_instr and src_instr.selector
        else SelectionPolicy.OPTIMAL_ORDER
    )
    src_cand_spec = (
        src_instr.selector.candidate_set_spec
        if src_instr and src_instr.selector
        else "RackIn.occupied_slots"
    )
    src_ord = src_instr.selector.ordering_key if src_instr and src_instr.selector else "x_asc"

    dst_id = dst_instr.id if dst_instr else "instr_dst_any_empty"
    dst_ver = dst_instr.version if dst_instr else 1
    dst_scope = dst_instr.scope.scope_id if dst_instr else "scope_batch_01"
    dst_hash = _constraint_hash(dst_instr.constraint_spec) if dst_instr else "h_dst"
    dst_pol = (
        dst_instr.selector.selection_policy
        if dst_instr and dst_instr.selector
        else SelectionPolicy.SATISFICING
    )
    dst_cand_spec = (
        dst_instr.selector.candidate_set_spec
        if dst_instr and dst_instr.selector
        else "RackOut.empty_slots"
    )
    dst_ord = (
        dst_instr.selector.ordering_key
        if dst_instr and dst_instr.selector
        else "slot_index_asc"
    )

    fb_id = fallback_instr.id if fallback_instr else "instr_buffer_slot"
    fb_ver = fallback_instr.version if fallback_instr else 1
    fb_scope = fallback_instr.scope.scope_id if fallback_instr else "scope_batch_01"
    fb_hash = _constraint_hash(fallback_instr.constraint_spec) if fallback_instr else "h_fb"

    keep_intent_deps = [
        IntentDep(
            instruction_id=kc.id,
            instruction_version=kc.version,
            scope_id=kc.scope.scope_id,
            constraint_hash=_constraint_hash(kc.constraint_spec),
        )
        for kc in keep_cap_instrs
    ]

    frag_approach = ProgramFragment(
        fragment_id="frag_approach_src",
        kind=FragmentKind.SKILL_STEP,
        description="Approach bound source tube in RackIn local frame",
        skill_name=SkillName.APPROACH,
        params={"target_role": "$source_tube", "frame_id": "rack:RackIn", "offset_z": 0.08},
        preconditions=[
            PredicateExpr(PredicateName.GRIPPER_EMPTY),
            PredicateExpr(PredicateName.PATH_COLLISION_FREE, {"corridor": "rack:RackIn->approach"}),
        ],
        effects=[PredicateExpr(PredicateName.REACHABLE, {"target": "$source_tube"})],
        verification_evidence=make_ev([src_id]),
        dependencies=DependencyTuple(
            d_intent=[IntentDep(src_id, src_ver, src_scope, src_hash)],
            d_binding=[
                BindingDep(
                    role_var="$source_tube",
                    instruction_id=src_id,
                    binding_type=BindingType.DYNAMIC_SELECTOR,
                    selection_policy=src_pol,
                    candidate_set_spec=src_cand_spec,
                    ordering_key=src_ord,
                    bound_entity_id=src_bound,
                )
            ],
            d_geometry=[
                GeometryDep(
                    frame_id="rack:RackIn",
                    frame_pose_hash=frame_pose_hash(world, "rack:RackIn"),
                    target_pose_in_frame=Pose3D([0.0, 0.0, 0.08], [0.0, 0.0, 0.0, 1.0]),
                    swept_corridor_aabb=AABB3D([-0.35, -0.2, 0.02], [-0.1, 0.2, 0.28]),
                    avoid_zone_ids=avoid_ids,
                )
            ],
            d_state=[
                StateDep(PredicateName.GRIPPER_EMPTY, "robot_gripper", True, StateSource.SIMULATED)
            ],
            footprint_complete=True,
        ),
    )

    frag_grasp = ProgramFragment(
        fragment_id="frag_grasp_src",
        kind=FragmentKind.SKILL_STEP,
        description="Grasp bound source tube",
        skill_name=SkillName.GRASP,
        params={"target_role": "$source_tube"},
        preconditions=[PredicateExpr(PredicateName.GRIPPER_EMPTY)],
        effects=[PredicateExpr(PredicateName.HOLDING, {"tube_id": "$source_tube"})],
        verification_evidence=make_ev([src_id]),
        dependencies=DependencyTuple(
            d_intent=[IntentDep(src_id, src_ver, src_scope, src_hash)],
            d_binding=[
                BindingDep(
                    role_var="$source_tube",
                    instruction_id=src_id,
                    binding_type=BindingType.DYNAMIC_SELECTOR,
                    selection_policy=src_pol,
                    candidate_set_spec=src_cand_spec,
                    ordering_key=src_ord,
                    bound_entity_id=src_bound,
                )
            ],
            d_state=[
                StateDep(PredicateName.GRIPPER_EMPTY, "robot_gripper", True, StateSource.SIMULATED)
            ],
            footprint_complete=True,
        ),
    )

    frag_place_fix = ProgramFragment(
        fragment_id="frag_place_fixture",
        kind=FragmentKind.SKILL_STEP,
        description="Place held tube into DecapStation fixture",
        skill_name=SkillName.PLACE_IN_FIXTURE,
        params={"station_id": "DecapStation", "target_role": "$source_tube"},
        preconditions=[PredicateExpr(PredicateName.HOLDING, {"tube_id": "$source_tube"})],
        effects=[PredicateExpr(PredicateName.IN_FIXTURE, {"tube_id": "$source_tube"})],
        verification_evidence=make_ev([src_id]),
        dependencies=DependencyTuple(
            d_intent=[IntentDep(src_id, src_ver, src_scope, src_hash)],
            d_geometry=[
                GeometryDep(
                    frame_id="station:DecapStation",
                    frame_pose_hash=frame_pose_hash(world, "station:DecapStation"),
                    target_pose_in_frame=Pose3D([0.0, 0.0, 0.05], [0.0, 0.0, 0.0, 1.0]),
                    swept_corridor_aabb=AABB3D([-0.25, -0.15, 0.04], [0.1, 0.15, 0.3]),
                    avoid_zone_ids=avoid_ids,
                )
            ],
            footprint_complete=True,
        ),
    )

    frag_clamp = ProgramFragment(
        fragment_id="frag_clamp_tube",
        kind=FragmentKind.SKILL_STEP,
        description="Clamp tube body inside DecapStation",
        skill_name=SkillName.CLAMP_TUBE,
        params={"station_id": "DecapStation", "target_role": "$source_tube"},
        preconditions=[PredicateExpr(PredicateName.IN_FIXTURE, {"tube_id": "$source_tube"})],
        effects=[PredicateExpr(PredicateName.TUBE_CLAMPED, {"tube_id": "$source_tube"})],
        verification_evidence=make_ev([kc.id for kc in keep_cap_instrs]),
        dependencies=DependencyTuple(
            d_intent=copy.deepcopy(keep_intent_deps),
            d_state=[
                StateDep(PredicateName.IN_FIXTURE, "DecapStation", True, StateSource.SIMULATED)
            ],
            footprint_complete=True,
        ),
    )

    frag_decap = ProgramFragment(
        fragment_id="frag_decap_step",
        kind=FragmentKind.SKILL_STEP,
        description="Task-level decap via relative rotation and axial lift",
        skill_name=SkillName.DECAP,
        params={"target_role": "$source_tube", "delta_yaw_rad": 6.28318, "lift_z_m": 0.04},
        preconditions=[
            PredicateExpr(PredicateName.TUBE_CLAMPED, {"tube_id": "$source_tube"}),
            PredicateExpr(PredicateName.TUBE_CAPPED, {"tube_id": "$source_tube"}),
        ],
        effects=[PredicateExpr(PredicateName.TUBE_UNCAPPED, {"tube_id": "$source_tube"})],
        verification_evidence=make_ev([kc.id for kc in keep_cap_instrs]),
        dependencies=DependencyTuple(
            d_intent=copy.deepcopy(keep_intent_deps),
            d_state=[
                StateDep(PredicateName.TUBE_CLAMPED, "DecapStation", True, StateSource.SIMULATED)
            ],
            footprint_complete=True,
        ),
    )

    frag_unclamp = ProgramFragment(
        fragment_id="frag_unclamp_step",
        kind=FragmentKind.SKILL_STEP,
        description="Release fixture clamp and re-grasp tube",
        skill_name=SkillName.UNCLAMP_TUBE,
        params={"station_id": "DecapStation", "target_role": "$source_tube"},
        preconditions=[PredicateExpr(PredicateName.TUBE_CLAMPED, {"tube_id": "$source_tube"})],
        effects=[PredicateExpr(PredicateName.TUBE_UNCLAMPED, {"tube_id": "$source_tube"})],
        verification_evidence=make_ev([]),
        dependencies=DependencyTuple(footprint_complete=True),
    )

    frag_place_out = ProgramFragment(
        fragment_id="frag_place_rackout",
        kind=FragmentKind.SKILL_STEP,
        description="Place processed tube into selected slot of RackOut",
        skill_name=SkillName.PLACE_IN_SLOT,
        params={"target_slot": "$dest_slot", "frame_id": "rack:RackOut"},
        preconditions=[
            PredicateExpr(PredicateName.SLOT_EMPTY, {"slot_id": "$dest_slot"}),
            PredicateExpr(PredicateName.PATH_COLLISION_FREE, {"corridor": "station:DecapStation->rack:RackOut"}),
        ],
        effects=[PredicateExpr(PredicateName.SLOT_OCCUPIED, {"slot_id": "$dest_slot"})],
        verification_evidence=make_ev([dst_id]),
        dependencies=DependencyTuple(
            d_intent=[IntentDep(dst_id, dst_ver, dst_scope, dst_hash)],
            d_binding=[
                BindingDep(
                    role_var="$dest_slot",
                    instruction_id=dst_id,
                    binding_type=BindingType.DYNAMIC_SELECTOR,
                    selection_policy=dst_pol,
                    candidate_set_spec=dst_cand_spec,
                    ordering_key=dst_ord,
                    bound_entity_id=dst_bound,
                )
            ],
            d_geometry=[
                GeometryDep(
                    frame_id="rack:RackOut",
                    frame_pose_hash=frame_pose_hash(world, "rack:RackOut"),
                    target_pose_in_frame=Pose3D([0.0, 0.0, 0.04], [0.0, 0.0, 0.0, 1.0]),
                    swept_corridor_aabb=AABB3D([-0.05, -0.2, 0.02], [0.35, 0.2, 0.3]),
                    avoid_zone_ids=avoid_ids,
                )
            ],
            d_state=[
                StateDep(PredicateName.SLOT_EMPTY, dst_bound, True, StateSource.SIMULATED)
            ],
            footprint_complete=True,
        ),
    )

    frag_place_buf = ProgramFragment(
        fragment_id="frag_place_buffer_fallback",
        kind=FragmentKind.SKILL_STEP,
        description="Route unclamped tube to BufferZone staging slot",
        skill_name=SkillName.PLACE_IN_SLOT,
        params={"target_slot": "$fallback_slot", "frame_id": "rack:BufferZone"},
        preconditions=[PredicateExpr(PredicateName.SLOT_EMPTY, {"slot_id": "$fallback_slot"})],
        effects=[PredicateExpr(PredicateName.SLOT_OCCUPIED, {"slot_id": "$fallback_slot"})],
        verification_evidence=make_ev([fb_id]),
        dependencies=DependencyTuple(
            d_intent=[IntentDep(fb_id, fb_ver, fb_scope, fb_hash)],
            d_binding=[
                BindingDep(
                    role_var="$fallback_slot",
                    instruction_id=fb_id,
                    binding_type=BindingType.SLOT_ROLE,
                    selection_policy=SelectionPolicy.NONE,
                    candidate_set_spec="BufferZone.slots",
                    ordering_key="none",
                    bound_entity_id=fallback_bound,
                )
            ],
            d_geometry=[
                GeometryDep(
                    frame_id="rack:BufferZone",
                    frame_pose_hash=frame_pose_hash(world, "rack:BufferZone"),
                    target_pose_in_frame=Pose3D([0.0, 0.0, 0.04], [0.0, 0.0, 0.0, 1.0]),
                    swept_corridor_aabb=AABB3D([-0.1, -0.35, 0.02], [0.2, -0.1, 0.25]),
                    avoid_zone_ids=avoid_ids,
                )
            ],
            d_state=[
                StateDep(PredicateName.SLOT_EMPTY, fallback_bound, True, StateSource.SIMULATED)
            ],
            footprint_complete=True,
        ),
    )

    frag_branch = ProgramFragment(
        fragment_id="frag_check_clamp_branch",
        kind=FragmentKind.CONDITIONAL_BRANCH,
        description="If clamped cleanly, decap and transfer to RackOut; otherwise route to BufferZone.",
        condition=PredicateExpr(PredicateName.TUBE_CLAMPED, {"tube_id": "$source_tube"}),
        preconditions=[PredicateExpr(PredicateName.IN_FIXTURE, {"tube_id": "$source_tube"})],
        then_branch=[frag_decap, frag_unclamp, frag_place_out],
        else_branch=[frag_place_buf],
        verification_evidence=make_ev([dst_id]),
        dependencies=DependencyTuple(
            d_intent=[IntentDep(dst_id, dst_ver, dst_scope, dst_hash)],
            d_state=[
                StateDep(PredicateName.TUBE_CLAMPED, "DecapStation", True, StateSource.SIMULATED)
            ],
            footprint_complete=True,
        ),
    )

    frag_loop = ProgramFragment(
        fragment_id="frag_batch_loop_1",
        kind=FragmentKind.BATCH_LOOP,
        description="Batch loop over source selector with scoped item_overrides.",
        item_var="$source_tube",
        selector_instruction_id=src_id,
        item_overrides=item_overrides,
        body=[frag_approach, frag_grasp, frag_place_fix, frag_clamp, frag_branch],
        preconditions=[PredicateExpr(PredicateName.GRIPPER_EMPTY)],
        effects=[PredicateExpr(PredicateName.SLOT_OCCUPIED, {"slot_id": "$dest_slot"})],
        verification_evidence=make_ev([src_id, dst_id]),
        dependencies=DependencyTuple(
            d_intent=[IntentDep(src_id, src_ver, src_scope, src_hash)],
            d_binding=[
                BindingDep(
                    role_var="$source_tube",
                    instruction_id=src_id,
                    binding_type=BindingType.DYNAMIC_SELECTOR,
                    selection_policy=src_pol,
                    candidate_set_spec=src_cand_spec,
                    ordering_key=src_ord,
                    bound_entity_id=src_bound,
                )
            ],
            footprint_complete=True,
        ),
    )

    # Also record structural revisions if building from scratch (e.g., B2 full_replan)
    for instr in active:
        if instr.constraint_spec.get("structural_revision") or instr.constraint_spec.get("global_revision"):
            frag_decap.dependencies.d_intent.append(
                IntentDep(
                    instruction_id=instr.id,
                    instruction_version=instr.version,
                    scope_id=instr.scope.scope_id,
                    constraint_hash=_constraint_hash(instr.constraint_spec),
                )
            )
            frag_decap.verification_evidence = make_ev([instr.id])

    prog = TaskProgram(
        prog_id=prog_id,
        batch_id="batch_2026_11_20_01",
        program_version=program_version,
        role_bindings=[
            RoleBinding(
                role_var="$source_tube",
                instruction_id=src_id,
                bound_entity_id=src_bound,
                binding_type=BindingType.DYNAMIC_SELECTOR,
                binding_time=src_instr.binding_time if src_instr else BindingTime.PER_EXECUTION,
                selection_policy=src_pol,
            ),
            RoleBinding(
                role_var="$dest_slot",
                instruction_id=dst_id,
                bound_entity_id=dst_bound,
                binding_type=BindingType.DYNAMIC_SELECTOR,
                binding_time=dst_instr.binding_time if dst_instr else BindingTime.PER_EXECUTION,
                selection_policy=dst_pol,
            ),
            RoleBinding(
                role_var="$fallback_slot",
                instruction_id=fb_id,
                bound_entity_id=fallback_bound,
                binding_type=BindingType.SLOT_ROLE,
                binding_time=BindingTime.AT_CONFIRM,
                selection_policy=SelectionPolicy.NONE,
            ),
        ],
        user_constraints=user_constraints,
        fragments=[frag_loop],
    )
    validate_program(prog)
    return prog
