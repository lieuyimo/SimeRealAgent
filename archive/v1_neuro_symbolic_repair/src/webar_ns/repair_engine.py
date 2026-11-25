"""Tier 0-6 dependency-aware repair engine, B1-B4 baselines, ablations, and deterministic mock LLM."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import time
from typing import Any, Callable

from webar_ns.contracts import (
    CostBreakdown,
    LLMAdapter,
    LLMCallResult,
    MechanismDiagnostics,
    MethodId,
    RepairOutcome,
    RepairTier,
    ReplayBackend,
    ValidityReport,
)
from webar_ns.dependency_index import (
    check_three_levels,
    compute_flat_causal_dirty_ids,
    compute_four_tuple_dirty_map,
)
from webar_ns.protocol import (
    BindingType,
    DependencyTuple,
    DualWorldState,
    EventType,
    FragmentKind,
    InstructionStatus,
    IntentDep,
    PredicateExpr,
    PredicateName,
    ProgramFragment,
    ReplayEvent,
    SelectionPolicy,
    SkillName,
    SpatialInstructionRecord,
    StateDep,
    StateSource,
    TaskProgram,
    VerificationEvidence,
    VerificationStatus,
    validate_program,
)
from webar_ns.scene_registry import (
    apply_event,
    corridor_collision_obstacles,
    evaluate_selector,
    find_slot_by_id,
    frame_pose_hash,
)
from webar_ns.task_dsl import (
    build_canonical_program,
    check_interface_compatibility,
    extract_boundary_context,
    find_fragment,
    iter_fragments,
    next_executable_frontier,
    remaining_fragments,
    splice_subgraph,
)


_TIER_RANK: dict[RepairTier, int] = {
    RepairTier.TIER0_DISPLAY_ONLY: 0,
    RepairTier.TIER1_PARAM_GEOM_UPDATE: 1,
    RepairTier.TIER2_SYMBOLIC_REBIND: 2,
    RepairTier.TIER3_SYMBOLIC_REPAIR: 3,
    RepairTier.TIER4_CLARIFY_USER: 4,
    RepairTier.TIER5_LLM_LOCAL_PATCH: 5,
    RepairTier.TIER6_LLM_FULL_REPLAN: 6,
    RepairTier.UNSUPPORTED_FAIL: 7,
}


def _max_tier(a: RepairTier, b: RepairTier) -> RepairTier:
    return a if _TIER_RANK[a] >= _TIER_RANK[b] else b


@dataclass(frozen=True)
class AblationConfig:
    use_scoped_deps: bool = True
    use_local_verification: bool = True
    use_local_repair: bool = True
    use_lazy_frontier: bool = True
    theta_full: float = 0.65


class DeterministicMockLLMAdapter(LLMAdapter):
    """Reproducible LLM adapter computing token counts from actual serialized JSON payloads."""

    def __init__(
        self,
        fail_first_patch_invalid: bool = False,
        on_patch_call: Callable[[], None] | None = None,
    ) -> None:
        self.fail_first_patch_invalid = fail_first_patch_invalid
        self.on_patch_call = on_patch_call
        self._patch_attempts = 0

    @staticmethod
    def _estimate_tokens(obj: Any) -> int:
        raw = json.dumps(obj, sort_keys=True, ensure_ascii=True)
        return max(64, len(raw) // 4)

    def synthesize_program(
        self,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
    ) -> LLMCallResult:
        prompt_obj = {
            "world": world.to_dict(),
            "instructions": [i.to_dict() for i in instructions],
        }
        prog = build_canonical_program(world, instructions)
        out_dict = prog.to_dict()
        in_tok = self._estimate_tokens(prompt_obj)
        out_tok = self._estimate_tokens(out_dict)
        return LLMCallResult(
            program_or_patch=out_dict,
            model_input_tokens=in_tok,
            model_output_tokens=out_tok,
            llm_latency_ms=120.0 + 0.35 * out_tok,
        )

    def patch_subgraph(
        self,
        subgraph_context: dict[str, Any],
    ) -> LLMCallResult:
        self._patch_attempts += 1
        if self.on_patch_call is not None:
            self.on_patch_call()

        in_tok = self._estimate_tokens(subgraph_context)
        target_frags = subgraph_context.get("target_subgraph", [])
        target_dict = target_frags[0] if target_frags else None
        world_ver = int(subgraph_context.get("world_version", 0))

        if self.fail_first_patch_invalid and self._patch_attempts == 1:
            bad_patch = {
                "target_fragment_id": target_dict["fragment_id"] if target_dict else "missing",
                "replacement": [
                    {
                        "fragment_id": "frag_approach_src",  # collides with preserved step
                        "kind": "skill_step",
                        "description": "Invalid colliding patch",
                        "skill_name": "decap",
                        "params": {},
                        "preconditions": [],
                        "effects": [],
                        "execution_status": "pending",
                        "verification_evidence": None,
                        "dependencies": {
                            "d_intent": [],
                            "d_binding": [],
                            "d_geometry": [],
                            "d_state": [],
                            "footprint_complete": True,
                        },
                    }
                ],
            }
            out_tok = self._estimate_tokens(bad_patch)
            return LLMCallResult(
                program_or_patch=bad_patch,
                model_input_tokens=in_tok,
                model_output_tokens=out_tok,
                llm_latency_ms=120.0 + 0.35 * out_tok,
            )

        if target_dict is None:
            empty_res = {"target_fragment_id": "", "replacement": []}
            out_tok = self._estimate_tokens(empty_res)
            return LLMCallResult(empty_res, in_tok, out_tok, 120.0 + 0.35 * out_tok)

        target_id = str(target_dict["fragment_id"])
        rel_instrs = subgraph_context.get("relevant_instructions", [])
        struct_instr = next(
            (i for i in rel_instrs if i.get("constraint_spec", {}).get("structural_revision")),
            None,
        )

        if struct_instr is not None and "decap" in target_id:
            # Build verify + retry/fallback conditional branch preserving entry/exit contracts
            base_frag = ProgramFragment.from_dict(target_dict)
            new_intent = IntentDep(
                instruction_id=str(struct_instr["id"]),
                instruction_version=int(struct_instr["version"]),
                scope_id=str(struct_instr["scope"]["scope_id"]),
                constraint_hash="h_struct_rev",
            )
            decap_exec = copy.deepcopy(base_frag)
            decap_exec.fragment_id = f"{target_id}_exec"
            decap_exec.dependencies.d_intent.append(new_intent)
            decap_exec.verification_evidence = VerificationEvidence(
                verified_at_world_version=world_ver,
                verified_at_instruction_versions={new_intent.instruction_id: new_intent.instruction_version},
                passed=True,
                checked_tier=RepairTier.TIER5_LLM_LOCAL_PATCH.value,
                status=VerificationStatus.VERIFIED,
                validator_config_hash="sim_checker_v1",
            )

            retry_step = ProgramFragment(
                fragment_id=f"{target_id}_retry",
                kind=FragmentKind.SKILL_STEP,
                description="Retry decap with extra rotation if still attached/loose",
                skill_name=SkillName.DECAP,
                params={"target_role": "$source_tube", "delta_yaw_rad": 6.28318, "lift_z_m": 0.04},
                preconditions=[PredicateExpr(PredicateName.TUBE_CLAMPED, {"tube_id": "$source_tube"})],
                effects=[PredicateExpr(PredicateName.TUBE_UNCAPPED, {"tube_id": "$source_tube"})],
                verification_evidence=copy.deepcopy(decap_exec.verification_evidence),
                dependencies=DependencyTuple(
                    d_intent=copy.deepcopy(decap_exec.dependencies.d_intent),
                    d_state=[StateDep(PredicateName.TUBE_CLAMPED, "DecapStation", True, StateSource.SIMULATED)],
                    footprint_complete=True,
                ),
            )
            fallback_step = ProgramFragment(
                fragment_id=f"{target_id}_fallback_verify",
                kind=FragmentKind.SKILL_STEP,
                description="Verify cap state before transfer",
                skill_name=SkillName.VERIFY_STATE,
                params={"target_role": "$source_tube", "expected": "detached"},
                preconditions=[PredicateExpr(PredicateName.IN_FIXTURE, {"tube_id": "$source_tube"})],
                effects=[PredicateExpr(PredicateName.TUBE_UNCAPPED, {"tube_id": "$source_tube"})],
                verification_evidence=copy.deepcopy(decap_exec.verification_evidence),
                dependencies=DependencyTuple(
                    d_intent=copy.deepcopy(decap_exec.dependencies.d_intent),
                    footprint_complete=True,
                ),
            )
            branch = ProgramFragment(
                fragment_id=f"{target_id}_verify_branch",
                kind=FragmentKind.CONDITIONAL_BRANCH,
                description="Verify tube_uncapped; retry decap once else escalate to fallback",
                condition=PredicateExpr(PredicateName.TUBE_UNCAPPED, {"tube_id": "$source_tube"}, negated=True),
                preconditions=[PredicateExpr(PredicateName.IN_FIXTURE, {"tube_id": "$source_tube"})],
                then_branch=[retry_step],
                else_branch=[fallback_step],
                verification_evidence=copy.deepcopy(decap_exec.verification_evidence),
                dependencies=DependencyTuple(
                    d_intent=copy.deepcopy(decap_exec.dependencies.d_intent),
                    footprint_complete=True,
                ),
            )
            replacement = [decap_exec.to_dict(), branch.to_dict()]
        else:
            # Refresh target fragment in place with updated verification metadata
            refreshed = ProgramFragment.from_dict(target_dict)
            refreshed.verification_evidence = VerificationEvidence(
                verified_at_world_version=world_ver,
                verified_at_instruction_versions={
                    str(i["id"]): int(i["version"]) for i in rel_instrs
                },
                passed=True,
                checked_tier=RepairTier.TIER5_LLM_LOCAL_PATCH.value,
                status=VerificationStatus.VERIFIED,
                validator_config_hash="sim_checker_v1",
            )
            replacement = [refreshed.to_dict()]

        patch_obj = {"target_fragment_id": target_id, "replacement": replacement}
        out_tok = self._estimate_tokens(patch_obj)
        return LLMCallResult(
            program_or_patch=patch_obj,
            model_input_tokens=in_tok,
            model_output_tokens=out_tok,
            llm_latency_ms=120.0 + 0.35 * out_tok,
        )

    def full_replan(
        self,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
        completed_fragment_ids: list[str],
    ) -> LLMCallResult:
        prompt_obj = {
            "world": world.to_dict(),
            "instructions": [i.to_dict() for i in instructions],
            "completed_fragment_ids": list(completed_fragment_ids),
        }
        prog = build_canonical_program(
            world,
            instructions,
            prog_id="prog_replanned",
            program_version=max(1, world.version + 1),
        )
        out_dict = prog.to_dict()
        in_tok = self._estimate_tokens(prompt_obj)
        out_tok = self._estimate_tokens(out_dict)
        return LLMCallResult(
            program_or_patch=out_dict,
            model_input_tokens=in_tok,
            model_output_tokens=out_tok,
            llm_latency_ms=120.0 + 0.35 * out_tok,
        )


def _detect_explicit_conflict(
    world: DualWorldState,
    instructions: list[SpatialInstructionRecord],
) -> str | None:
    """Detect non-substitutable explicit target conflicts requiring TIER4_CLARIFY_USER."""
    for instr in instructions:
        if instr.status != InstructionStatus.ACTIVE:
            continue
        if instr.binding_type == BindingType.SLOT_ROLE and not instr.allow_substitution and instr.binding_target:
            found = find_slot_by_id(world, instr.binding_target)
            if found is None:
                return f"Target slot {instr.binding_target} does not exist and substitution is disallowed."
            _, slot_obj = found
            if slot_obj.occupied_by is not None:
                return (
                    f"Explicit target {instr.binding_target} is occupied by {slot_obj.occupied_by} "
                    f"and allow_substitution=False; please choose an alternate slot or clear {instr.binding_target}."
                )
        elif instr.binding_type == BindingType.OBJECT_ID and not instr.allow_substitution and instr.binding_target:
            if instr.binding_target not in world.sim_state.tubes:
                return f"Target tube {instr.binding_target} not found in scene; please re-select."
    return None


def _current_bound_roles(prog: TaskProgram) -> dict[str, str]:
    return {
        rb.role_var: rb.bound_entity_id
        for rb in prog.role_bindings
        if rb.bound_entity_id is not None
    }


def _mark_fragment_verified(
    frag: ProgramFragment,
    world: DualWorldState,
    instructions: list[SpatialInstructionRecord],
    tier: RepairTier,
) -> None:
    inst_vers = {i.id: i.version for i in instructions if i.status == InstructionStatus.ACTIVE}
    frag.verification_evidence = VerificationEvidence(
        verified_at_world_version=world.version,
        verified_at_instruction_versions=inst_vers,
        passed=True,
        checked_tier=tier.value,
        status=VerificationStatus.VERIFIED,
        validator_config_hash="sim_checker_v1",
    )


def _rebind_fragment_by_policy(
    frag: ProgramFragment,
    world: DualWorldState,
    instructions: list[SpatialInstructionRecord],
    prog: TaskProgram,
) -> dict[str, str]:
    """Re-evaluate selector bindings for frag according to selection_policy, updating prog role_bindings."""
    instr_by_id = {i.id: i for i in instructions}
    rebound: dict[str, str] = {}

    for bdep in frag.dependencies.d_binding:
        instr = instr_by_id.get(bdep.instruction_id)
        if instr is None or instr.selector is None:
            continue
        cands = evaluate_selector(world, instr.selector)
        if not cands:
            continue
        if bdep.selection_policy == SelectionPolicy.SATISFICING and bdep.bound_entity_id in cands:
            continue
        new_ent = cands[0]
        if new_ent != bdep.bound_entity_id:
            bdep.bound_entity_id = new_ent
            rebound[bdep.role_var] = new_ent
            for rb in prog.role_bindings:
                if rb.role_var == bdep.role_var:
                    rb.bound_entity_id = new_ent
            if bdep.role_var == "$dest_slot":
                for sdep in frag.dependencies.d_state:
                    if sdep.predicate == PredicateName.SLOT_EMPTY:
                        sdep.region_or_entity = new_ent
    return rebound


def _apply_scoped_lifecycle_cleanup(
    prog: TaskProgram,
    instructions: list[SpatialInstructionRecord],
    expired_scopes: list[str],
) -> bool:
    """Deterministically apply/remove single_item or current_batch overrides without LLM."""
    expired_set = set(expired_scopes)
    changed = False

    if expired_set:
        prog.user_constraints = [
            uc for uc in prog.user_constraints if uc.scope.scope_id not in expired_set
        ]
        for frag in iter_fragments(prog.fragments):
            if frag.kind == FragmentKind.BATCH_LOOP:
                to_del = [
                    tid
                    for tid, ov in frag.item_overrides.items()
                    if ov.get("scope_id") in expired_set
                ]
                for tid in to_del:
                    frag.item_overrides.pop(tid, None)
                    changed = True
            before_len = len(frag.dependencies.d_intent)
            frag.dependencies.d_intent = [
                dep for dep in frag.dependencies.d_intent if dep.scope_id not in expired_set
            ]
            if len(frag.dependencies.d_intent) != before_len:
                changed = True

    # Activate any newly added single_item exception instructions
    for instr in instructions:
        if instr.status == InstructionStatus.ACTIVE and instr.constraint_spec.get("exception_revision"):
            tid = instr.binding_target or instr.scope.target_ref or "T2"
            for frag in iter_fragments(prog.fragments):
                if frag.kind == FragmentKind.BATCH_LOOP:
                    frag.item_overrides[tid] = {
                        "skip_decap": bool(instr.constraint_spec.get("skip_decap", True)),
                        "scope_id": instr.scope.scope_id,
                        "instruction_id": instr.id,
                    }
                    changed = True
    return changed


class B1ParamBTBackend(ReplayBackend):
    """Strong parameterized Behavior Tree baseline (zero LLM; fails on structural revisions)."""

    @property
    def method_id(self) -> MethodId:
        return MethodId.B1_PARAM_BT

    def initialize(
        self,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
    ) -> tuple[TaskProgram, CostBreakdown]:
        t0 = time.perf_counter()
        prog = build_canonical_program(world, instructions, prog_id="prog_b1_bt")
        elapsed = (time.perf_counter() - t0) * 1000.0
        return prog, CostBreakdown(symbolic_check_ms=elapsed)

    def handle_event(
        self,
        world: DualWorldState,
        program: TaskProgram,
        instructions: list[SpatialInstructionRecord],
        event: ReplayEvent,
    ) -> RepairOutcome:
        t0 = time.perf_counter()
        if event.event_type == EventType.CAMERA_MOVE:
            return RepairOutcome(
                updated_program=copy.deepcopy(program),
                tier_used=RepairTier.TIER0_DISPLAY_ONLY,
                cost=CostBreakdown(symbolic_check_ms=(time.perf_counter() - t0) * 1000.0),
                notes="Camera move isolated at display tier.",
            )

        w, instrs, expired_scopes = apply_event(world, instructions, event)
        prog = copy.deepcopy(program)

        if event.event_type in (
            EventType.USER_STRUCTURAL_REVISION,
            EventType.USER_GLOBAL_REVISION,
            EventType.SIM_OUTCOME_ANOMALY,
        ):
            if event.event_type == EventType.USER_STRUCTURAL_REVISION or event.event_type == EventType.USER_GLOBAL_REVISION:
                return RepairOutcome(
                    updated_program=prog,
                    tier_used=RepairTier.UNSUPPORTED_FAIL,
                    cost=CostBreakdown(symbolic_check_ms=(time.perf_counter() - t0) * 1000.0),
                    diagnostics=MechanismDiagnostics(
                        dirty_fragment_ratio=1.0,
                        event_to_recovery_ms=(time.perf_counter() - t0) * 1000.0,
                    ),
                    notes="Parameterized BT cannot synthesize unmodeled structural control flow.",
                )

        conflict = _detect_explicit_conflict(w, instrs)
        if conflict is not None:
            return RepairOutcome(
                updated_program=prog,
                tier_used=RepairTier.TIER4_CLARIFY_USER,
                clarification_prompt=conflict,
                cost=CostBreakdown(
                    clarification_turns=1,
                    human_clicks=1,
                    human_correction_sec=4.0,
                    symbolic_check_ms=(time.perf_counter() - t0) * 1000.0,
                ),
                diagnostics=MechanismDiagnostics(
                    event_to_recovery_ms=(time.perf_counter() - t0) * 1000.0,
                ),
            )

        _apply_scoped_lifecycle_cleanup(prog, instrs, expired_scopes)
        rebound_roles: dict[str, str] = {}
        highest_tier = RepairTier.TIER1_PARAM_GEOM_UPDATE
        rem = remaining_fragments(prog)
        for frag in rem:
            for gdep in frag.dependencies.d_geometry:
                gdep.frame_pose_hash = frame_pose_hash(w, gdep.frame_id)
            rebound = _rebind_fragment_by_policy(frag, w, instrs, prog)
            if rebound:
                rebound_roles.update(rebound)
                highest_tier = _max_tier(highest_tier, RepairTier.TIER2_SYMBOLIC_REBIND)
            _mark_fragment_verified(frag, w, instrs, highest_tier)

        elapsed = (time.perf_counter() - t0) * 1000.0
        return RepairOutcome(
            updated_program=prog,
            tier_used=highest_tier,
            rechecked_fragment_ids=[f.fragment_id for f in rem],
            rebound_roles=rebound_roles,
            cost=CostBreakdown(symbolic_check_ms=elapsed),
            diagnostics=MechanismDiagnostics(
                reverified_count=len(rem),
                event_to_recovery_ms=elapsed,
            ),
        )


class B2EventFullReplanBackend(ReplayBackend):
    """Event-triggered full replanning baseline (ignores camera_move; replans on all task events)."""

    def __init__(self, llm: LLMAdapter | None = None) -> None:
        self.llm = llm or DeterministicMockLLMAdapter()

    @property
    def method_id(self) -> MethodId:
        return MethodId.B2_EVENT_FULL_REPLAN

    def initialize(
        self,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
    ) -> tuple[TaskProgram, CostBreakdown]:
        res = self.llm.synthesize_program(world, instructions)
        prog = TaskProgram.from_dict(res.program_or_patch)
        validate_program(prog)
        return prog, CostBreakdown(
            model_input_tokens=res.model_input_tokens,
            model_output_tokens=res.model_output_tokens,
            llm_calls=1,
            llm_latency_ms=res.llm_latency_ms,
        )

    def handle_event(
        self,
        world: DualWorldState,
        program: TaskProgram,
        instructions: list[SpatialInstructionRecord],
        event: ReplayEvent,
    ) -> RepairOutcome:
        t0 = time.perf_counter()
        if event.event_type == EventType.CAMERA_MOVE:
            return RepairOutcome(
                updated_program=copy.deepcopy(program),
                tier_used=RepairTier.TIER0_DISPLAY_ONLY,
                cost=CostBreakdown(symbolic_check_ms=(time.perf_counter() - t0) * 1000.0),
            )

        w, instrs, _ = apply_event(world, instructions, event)
        conflict = _detect_explicit_conflict(w, instrs)
        if conflict is not None:
            return RepairOutcome(
                updated_program=copy.deepcopy(program),
                tier_used=RepairTier.TIER4_CLARIFY_USER,
                clarification_prompt=conflict,
                cost=CostBreakdown(
                    clarification_turns=1,
                    human_clicks=1,
                    human_correction_sec=4.0,
                    symbolic_check_ms=(time.perf_counter() - t0) * 1000.0,
                ),
            )

        res = self.llm.full_replan(w, instrs, w.sim_state.completed_fragment_ids)
        new_prog = TaskProgram.from_dict(res.program_or_patch)
        validate_program(new_prog)
        rem_ids = [f.fragment_id for f in remaining_fragments(new_prog)]
        elapsed = (time.perf_counter() - t0) * 1000.0 + res.llm_latency_ms
        return RepairOutcome(
            updated_program=new_prog,
            tier_used=RepairTier.TIER6_LLM_FULL_REPLAN,
            rechecked_fragment_ids=rem_ids,
            regenerated_full=True,
            cost=CostBreakdown(
                model_input_tokens=res.model_input_tokens,
                model_output_tokens=res.model_output_tokens,
                llm_calls=1,
                llm_latency_ms=res.llm_latency_ms,
            ),
            diagnostics=MechanismDiagnostics(
                dirty_fragment_ratio=1.0,
                reverified_count=len(rem_ids),
                event_to_recovery_ms=elapsed,
            ),
        )


class B3PlainSemanticCacheBackend(ReplayBackend):
    """Whole-program semantic cache baseline (whole cache invalidation on any task change)."""

    def __init__(self, llm: LLMAdapter | None = None) -> None:
        self.llm = llm or DeterministicMockLLMAdapter()

    @property
    def method_id(self) -> MethodId:
        return MethodId.B3_PLAIN_SEMANTIC_CACHE

    def initialize(
        self,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
    ) -> tuple[TaskProgram, CostBreakdown]:
        res = self.llm.synthesize_program(world, instructions)
        prog = TaskProgram.from_dict(res.program_or_patch)
        validate_program(prog)
        return prog, CostBreakdown(
            model_input_tokens=res.model_input_tokens,
            model_output_tokens=res.model_output_tokens,
            llm_calls=1,
            llm_latency_ms=res.llm_latency_ms,
        )

    def handle_event(
        self,
        world: DualWorldState,
        program: TaskProgram,
        instructions: list[SpatialInstructionRecord],
        event: ReplayEvent,
    ) -> RepairOutcome:
        t0 = time.perf_counter()
        if event.event_type == EventType.CAMERA_MOVE:
            return RepairOutcome(
                updated_program=copy.deepcopy(program),
                tier_used=RepairTier.TIER0_DISPLAY_ONLY,
                cost=CostBreakdown(symbolic_check_ms=(time.perf_counter() - t0) * 1000.0),
            )

        w, instrs, expired = apply_event(world, instructions, event)
        conflict = _detect_explicit_conflict(w, instrs)
        if conflict is not None:
            return RepairOutcome(
                updated_program=copy.deepcopy(program),
                tier_used=RepairTier.TIER4_CLARIFY_USER,
                clarification_prompt=conflict,
                cost=CostBreakdown(
                    clarification_turns=1,
                    human_clicks=1,
                    human_correction_sec=4.0,
                    symbolic_check_ms=(time.perf_counter() - t0) * 1000.0,
                ),
            )

        # Whole-program cache check: hit only if zero state/geometry/binding/intent facts changed
        dirty = compute_four_tuple_dirty_map(
            copy.deepcopy(program), w, instrs, expired, event, use_scoped_deps=False
        )
        if (
            not dirty
            and event.event_type == EventType.OBSTACLE_ADDED
        ):
            rem = remaining_fragments(program)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RepairOutcome(
                updated_program=copy.deepcopy(program),
                tier_used=RepairTier.TIER1_PARAM_GEOM_UPDATE,
                rechecked_fragment_ids=[f.fragment_id for f in rem],
                cost=CostBreakdown(symbolic_check_ms=elapsed),
                diagnostics=MechanismDiagnostics(
                    reverified_count=len(rem),
                    event_to_recovery_ms=elapsed,
                ),
                notes="Whole-program semantic cache hit.",
            )

        # Otherwise whole cache invalidated -> full replan
        res = self.llm.full_replan(w, instrs, w.sim_state.completed_fragment_ids)
        new_prog = TaskProgram.from_dict(res.program_or_patch)
        validate_program(new_prog)
        rem_ids = [f.fragment_id for f in remaining_fragments(new_prog)]
        elapsed = (time.perf_counter() - t0) * 1000.0 + res.llm_latency_ms
        return RepairOutcome(
            updated_program=new_prog,
            tier_used=RepairTier.TIER6_LLM_FULL_REPLAN,
            rechecked_fragment_ids=rem_ids,
            regenerated_full=True,
            cost=CostBreakdown(
                model_input_tokens=res.model_input_tokens,
                model_output_tokens=res.model_output_tokens,
                llm_calls=1,
                llm_latency_ms=res.llm_latency_ms,
            ),
            diagnostics=MechanismDiagnostics(
                dirty_fragment_ratio=1.0,
                reverified_count=len(rem_ids),
                event_to_recovery_ms=elapsed,
            ),
        )


class B4IncrementalCausalRepairBackend(ReplayBackend):
    """MIND-style flat predicate-level incremental causal invalidation + local LLM patch baseline."""

    def __init__(self, llm: LLMAdapter | None = None, theta_full: float = 0.65) -> None:
        self.llm = llm or DeterministicMockLLMAdapter()
        self.theta_full = theta_full

    @property
    def method_id(self) -> MethodId:
        return MethodId.B4_INCREMENTAL_CAUSAL_REPAIR

    def initialize(
        self,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
    ) -> tuple[TaskProgram, CostBreakdown]:
        res = self.llm.synthesize_program(world, instructions)
        prog = TaskProgram.from_dict(res.program_or_patch)
        validate_program(prog)
        return prog, CostBreakdown(
            model_input_tokens=res.model_input_tokens,
            model_output_tokens=res.model_output_tokens,
            llm_calls=1,
            llm_latency_ms=res.llm_latency_ms,
        )

    def handle_event(
        self,
        world: DualWorldState,
        program: TaskProgram,
        instructions: list[SpatialInstructionRecord],
        event: ReplayEvent,
    ) -> RepairOutcome:
        t0 = time.perf_counter()
        if event.event_type == EventType.CAMERA_MOVE:
            rem = remaining_fragments(program)
            return RepairOutcome(
                updated_program=copy.deepcopy(program),
                tier_used=RepairTier.TIER0_DISPLAY_ONLY,
                cost=CostBreakdown(symbolic_check_ms=(time.perf_counter() - t0) * 1000.0),
                diagnostics=MechanismDiagnostics(
                    reused_without_recheck_count=len(rem),
                    event_to_recovery_ms=(time.perf_counter() - t0) * 1000.0,
                ),
            )

        w, instrs, _ = apply_event(world, instructions, event)
        prog = copy.deepcopy(program)

        conflict = _detect_explicit_conflict(w, instrs)
        if conflict is not None:
            return RepairOutcome(
                updated_program=prog,
                tier_used=RepairTier.TIER4_CLARIFY_USER,
                clarification_prompt=conflict,
                cost=CostBreakdown(
                    clarification_turns=1,
                    human_clicks=1,
                    human_correction_sec=4.0,
                    symbolic_check_ms=(time.perf_counter() - t0) * 1000.0,
                ),
                diagnostics=MechanismDiagnostics(
                    event_to_recovery_ms=(time.perf_counter() - t0) * 1000.0,
                ),
            )

        t_dep = time.perf_counter()
        flat_dirty = compute_flat_causal_dirty_ids(prog, w, instrs, event)
        dep_ms = (time.perf_counter() - t_dep) * 1000.0
        rem = remaining_fragments(prog)
        reused_count = max(0, len(rem) - len(flat_dirty))
        dirty_ratio = len(flat_dirty) / max(1, len(rem))

        if not flat_dirty:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RepairOutcome(
                updated_program=prog,
                tier_used=RepairTier.TIER1_PARAM_GEOM_UPDATE,
                cost=CostBreakdown(dependency_eval_ms=dep_ms, symbolic_check_ms=elapsed),
                diagnostics=MechanismDiagnostics(
                    dirty_fragment_ratio=0.0,
                    reused_without_recheck_count=len(rem),
                    event_to_recovery_ms=elapsed,
                ),
                notes="Flat causal check found zero affected fragments (outside-corridor obstacle).",
            )

        if event.event_type == EventType.USER_GLOBAL_REVISION or dirty_ratio > self.theta_full:
            res = self.llm.full_replan(w, instrs, w.sim_state.completed_fragment_ids)
            new_prog = TaskProgram.from_dict(res.program_or_patch)
            validate_program(new_prog)
            elapsed = (time.perf_counter() - t0) * 1000.0 + res.llm_latency_ms
            return RepairOutcome(
                updated_program=new_prog,
                tier_used=RepairTier.TIER6_LLM_FULL_REPLAN,
                rechecked_fragment_ids=sorted(flat_dirty),
                regenerated_full=True,
                cost=CostBreakdown(
                    model_input_tokens=res.model_input_tokens,
                    model_output_tokens=res.model_output_tokens,
                    llm_calls=1,
                    dependency_eval_ms=dep_ms,
                    llm_latency_ms=res.llm_latency_ms,
                ),
                diagnostics=MechanismDiagnostics(
                    dirty_fragment_ratio=dirty_ratio,
                    reverified_count=len(flat_dirty),
                    reused_without_recheck_count=reused_count,
                    event_to_recovery_ms=elapsed,
                ),
            )

        # Flat causal invalidation lacks typed policy/frame/scope separation -> patches flat-dirty subgraph via LLM
        ctx = extract_boundary_context(prog, flat_dirty, instrs, w.version)
        res = self.llm.patch_subgraph(ctx)
        patch = res.program_or_patch
        target_fid = str(patch.get("target_fragment_id", ""))
        rep_frags = [ProgramFragment.from_dict(x) for x in patch.get("replacement", [])]
        if target_fid and check_interface_compatibility(prog, target_fid, rep_frags):
            spliced = splice_subgraph(prog, target_fid, rep_frags)
            elapsed = (time.perf_counter() - t0) * 1000.0 + res.llm_latency_ms
            return RepairOutcome(
                updated_program=spliced,
                tier_used=RepairTier.TIER5_LLM_LOCAL_PATCH,
                rechecked_fragment_ids=sorted(flat_dirty),
                patched_fragment_ids=[f.fragment_id for f in rep_frags],
                cost=CostBreakdown(
                    model_input_tokens=res.model_input_tokens,
                    model_output_tokens=res.model_output_tokens,
                    llm_calls=1,
                    dependency_eval_ms=dep_ms,
                    llm_latency_ms=res.llm_latency_ms,
                ),
                diagnostics=MechanismDiagnostics(
                    dirty_fragment_ratio=dirty_ratio,
                    reverified_count=len(flat_dirty),
                    reused_without_recheck_count=reused_count,
                    local_patch_fragment_count=len(rep_frags),
                    event_to_recovery_ms=elapsed,
                ),
            )

        res_fb = self.llm.full_replan(w, instrs, w.sim_state.completed_fragment_ids)
        fb_prog = TaskProgram.from_dict(res_fb.program_or_patch)
        validate_program(fb_prog)
        elapsed = (time.perf_counter() - t0) * 1000.0 + res.llm_latency_ms + res_fb.llm_latency_ms
        return RepairOutcome(
            updated_program=fb_prog,
            tier_used=RepairTier.TIER6_LLM_FULL_REPLAN,
            rechecked_fragment_ids=sorted(flat_dirty),
            regenerated_full=True,
            cost=CostBreakdown(
                model_input_tokens=res.model_input_tokens + res_fb.model_input_tokens,
                model_output_tokens=res.model_output_tokens + res_fb.model_output_tokens,
                llm_calls=2,
                dependency_eval_ms=dep_ms,
                llm_latency_ms=res.llm_latency_ms + res_fb.llm_latency_ms,
            ),
            diagnostics=MechanismDiagnostics(
                dirty_fragment_ratio=dirty_ratio,
                reverified_count=len(flat_dirty),
                reused_without_recheck_count=reused_count,
                candidate_rejected_count=1,
                event_to_recovery_ms=elapsed,
            ),
        )


class FullDependencyAwareNSBackend(ReplayBackend):
    """Proposed Full Method implementing Algorithm 1: 4-tuple D(p), 3-level validity, lazy frontier & Tier 0-6."""

    def __init__(
        self,
        llm: LLMAdapter | None = None,
        ablation: AblationConfig | None = None,
    ) -> None:
        self.llm = llm or DeterministicMockLLMAdapter()
        self.ablation = ablation or AblationConfig()

    @property
    def method_id(self) -> MethodId:
        return MethodId.FULL_DEPENDENCY_AWARE_NS

    def initialize(
        self,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
    ) -> tuple[TaskProgram, CostBreakdown]:
        res = self.llm.synthesize_program(world, instructions)
        prog = TaskProgram.from_dict(res.program_or_patch)
        validate_program(prog)
        return prog, CostBreakdown(
            model_input_tokens=res.model_input_tokens,
            model_output_tokens=res.model_output_tokens,
            llm_calls=1,
            llm_latency_ms=res.llm_latency_ms,
        )

    def _try_symbolic_repair(
        self,
        frag: ProgramFragment,
        world: DualWorldState,
        instructions: list[SpatialInstructionRecord],
        prog: TaskProgram,
    ) -> tuple[bool, dict[str, str]]:
        instr_by_id = {i.id: i for i in instructions}
        rebound: dict[str, str] = {}

        # 1. Alternate empty slot substitution only if allow_substitution=True
        for bdep in frag.dependencies.d_binding:
            instr = instr_by_id.get(bdep.instruction_id)
            if instr is None or not instr.allow_substitution or instr.selector is None:
                continue
            cands = evaluate_selector(world, instr.selector)
            if cands and bdep.bound_entity_id not in cands:
                bdep.bound_entity_id = cands[0]
                rebound[bdep.role_var] = cands[0]
                for rb in prog.role_bindings:
                    if rb.role_var == bdep.role_var:
                        rb.bound_entity_id = cands[0]
                for sdep in frag.dependencies.d_state:
                    if sdep.predicate == PredicateName.SLOT_EMPTY:
                        sdep.region_or_entity = cands[0]
                return True, rebound

        # 2. Avoid-zone waypoint detour if corridor blocked and substitution/detour allowed
        for gdep in frag.dependencies.d_geometry:
            if gdep.swept_corridor_aabb is not None:
                cols = corridor_collision_obstacles(world, gdep.swept_corridor_aabb, gdep.avoid_zone_ids)
                if cols and len(cols) == 1 and not frag.params.get("detour_waypoint"):
                    frag.params["detour_waypoint"] = True
                    frag.params["detour_offset_z"] = 0.12
                    return True, rebound

        return False, rebound

    def handle_event(
        self,
        world: DualWorldState,
        program: TaskProgram,
        instructions: list[SpatialInstructionRecord],
        event: ReplayEvent,
    ) -> RepairOutcome:
        t0 = time.perf_counter()
        if event.event_type == EventType.CAMERA_MOVE:
            rem = remaining_fragments(program)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RepairOutcome(
                updated_program=copy.deepcopy(program),
                tier_used=RepairTier.TIER0_DISPLAY_ONLY,
                cost=CostBreakdown(symbolic_check_ms=elapsed),
                diagnostics=MechanismDiagnostics(
                    reused_without_recheck_count=len(rem),
                    event_to_recovery_ms=elapsed,
                ),
            )

        w, instrs, expired_scopes = apply_event(world, instructions, event)
        prog = copy.deepcopy(program)
        rem = remaining_fragments(prog)

        # Step A: Typed 4-tuple dependency closure (marks dirty fragments stale_pending_reverify)
        t_dep = time.perf_counter()
        dirty_map = compute_four_tuple_dirty_map(
            prog,
            w,
            instrs,
            expired_scopes,
            event,
            use_scoped_deps=self.ablation.use_scoped_deps,
        )
        dep_ms = (time.perf_counter() - t_dep) * 1000.0
        dirty_ids = set(dirty_map.keys())
        dirty_ratio = len(dirty_ids) / max(1, len(rem))

        # Step B: Select verification frontier (lazy vs. eager vs. whole-program ablation)
        priority_ids: set[str] = set()
        if "target_fragment_id" in event.payload:
            priority_ids.add(str(event.payload["target_fragment_id"]))
        if expired_scopes or event.event_type == EventType.USER_EXCEPTION_REVISION:
            for f in rem:
                if f.fragment_id in dirty_ids and any(
                    d.scope_id in expired_scopes for d in f.dependencies.d_intent
                ):
                    priority_ids.add(f.fragment_id)

        if not self.ablation.use_local_verification:
            frontier = list(rem)
        elif self.ablation.use_lazy_frontier:
            frontier = next_executable_frontier(prog, dirty_ids, priority_ids=priority_ids)
        else:
            frontier = [f for f in rem if f.fragment_id in dirty_ids]

        # Update frame-relative geometry hashes on dirty geometry fragments (Tier 1)
        for frag in frontier:
            if "geometry" in dirty_map.get(frag.fragment_id, set()):
                for gdep in frag.dependencies.d_geometry:
                    gdep.frame_pose_hash = frame_pose_hash(w, gdep.frame_id)

        # Step C: Explicit-target conflict / ambiguity gate (Tier 4)
        conflict = _detect_explicit_conflict(w, instrs)
        if conflict is not None:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RepairOutcome(
                updated_program=prog,
                tier_used=RepairTier.TIER4_CLARIFY_USER,
                clarification_prompt=conflict,
                cost=CostBreakdown(
                    clarification_turns=1,
                    human_clicks=1,
                    human_correction_sec=4.0,
                    dependency_eval_ms=dep_ms,
                    symbolic_check_ms=max(0.0, elapsed - dep_ms),
                ),
                diagnostics=MechanismDiagnostics(
                    dirty_fragment_ratio=dirty_ratio,
                    reverified_count=len(frontier),
                    reused_without_recheck_count=max(0, len(rem) - len(frontier)),
                    event_to_recovery_ms=elapsed,
                ),
            )

        # Step D: Three-level validity evaluation on frontier
        t_sym = time.perf_counter()
        highest_tier = RepairTier.TIER1_PARAM_GEOM_UPDATE
        reports: list[ValidityReport] = []
        rebound_roles: dict[str, str] = {}
        structural_gap_ids: list[str] = []
        bound_roles = _current_bound_roles(prog)

        for frag in frontier:
            dims = dirty_map.get(frag.fragment_id, set())
            report = check_three_levels(frag, w, instrs, dims, bound_roles, event=event)
            reports.append(report)

            if report.intent_adequate and not report.selection_compliant:
                rebound = _rebind_fragment_by_policy(frag, w, instrs, prog)
                if rebound:
                    rebound_roles.update(rebound)
                    bound_roles.update(rebound)
                    post_check = check_three_levels(frag, w, instrs, dims, bound_roles, event=event)
                    if post_check.action_legal:
                        _mark_fragment_verified(frag, w, instrs, RepairTier.TIER2_SYMBOLIC_REBIND)
                        highest_tier = _max_tier(highest_tier, RepairTier.TIER2_SYMBOLIC_REBIND)
                        continue
                structural_gap_ids.append(frag.fragment_id)

            elif report.intent_adequate and report.selection_compliant and not report.action_legal:
                ok, sym_rebound = self._try_symbolic_repair(frag, w, instrs, prog)
                if ok:
                    rebound_roles.update(sym_rebound)
                    _mark_fragment_verified(frag, w, instrs, RepairTier.TIER3_SYMBOLIC_REPAIR)
                    highest_tier = _max_tier(highest_tier, RepairTier.TIER3_SYMBOLIC_REPAIR)
                else:
                    structural_gap_ids.append(frag.fragment_id)

            elif not report.intent_adequate:
                can_scope_fix = (
                    self.ablation.use_scoped_deps
                    and event.event_type in (EventType.BATCH_ADVANCE, EventType.USER_EXCEPTION_REVISION)
                    and _apply_scoped_lifecycle_cleanup(prog, instrs, expired_scopes)
                )
                if can_scope_fix:
                    _mark_fragment_verified(frag, w, instrs, RepairTier.TIER1_PARAM_GEOM_UPDATE)
                    highest_tier = _max_tier(highest_tier, RepairTier.TIER1_PARAM_GEOM_UPDATE)
                else:
                    structural_gap_ids.append(frag.fragment_id)

            else:
                # Action legal, selection compliant, intent adequate (e.g. frame shift or satisficing slot retained)
                _mark_fragment_verified(frag, w, instrs, RepairTier.TIER1_PARAM_GEOM_UPDATE)

        sym_ms = (time.perf_counter() - t_sym) * 1000.0
        reverified_ids = [f.fragment_id for f in frontier]
        reused_count = max(0, len(rem) - len(frontier))

        if not structural_gap_ids:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RepairOutcome(
                updated_program=prog,
                tier_used=highest_tier,
                validity_reports=reports,
                rechecked_fragment_ids=reverified_ids,
                rebound_roles=rebound_roles,
                cost=CostBreakdown(
                    dependency_eval_ms=dep_ms,
                    symbolic_check_ms=sym_ms,
                ),
                diagnostics=MechanismDiagnostics(
                    dirty_fragment_ratio=dirty_ratio,
                    reverified_count=len(frontier),
                    reused_without_recheck_count=reused_count,
                    event_to_recovery_ms=elapsed,
                ),
            )

        # Step E: Blast-radius gate (H2) or whole-program repair ablation
        gap_ratio = len(structural_gap_ids) / max(1, len(rem))
        if (
            not self.ablation.use_local_repair
            or event.event_type == EventType.USER_GLOBAL_REVISION
            or gap_ratio > self.ablation.theta_full
        ):
            res = self.llm.full_replan(w, instrs, w.sim_state.completed_fragment_ids)
            full_prog = TaskProgram.from_dict(res.program_or_patch)
            validate_program(full_prog)
            elapsed = (time.perf_counter() - t0) * 1000.0 + res.llm_latency_ms
            return RepairOutcome(
                updated_program=full_prog,
                tier_used=RepairTier.TIER6_LLM_FULL_REPLAN,
                validity_reports=reports,
                rechecked_fragment_ids=reverified_ids,
                regenerated_full=True,
                cost=CostBreakdown(
                    model_input_tokens=res.model_input_tokens,
                    model_output_tokens=res.model_output_tokens,
                    llm_calls=1,
                    dependency_eval_ms=dep_ms,
                    symbolic_check_ms=sym_ms,
                    llm_latency_ms=res.llm_latency_ms,
                ),
                diagnostics=MechanismDiagnostics(
                    dirty_fragment_ratio=dirty_ratio,
                    reverified_count=len(frontier),
                    reused_without_recheck_count=reused_count,
                    event_to_recovery_ms=elapsed,
                ),
            )

        # Step F: Tier 5 minimal subgraph LLM patch + interface contract + optimistic version gate
        v_call = w.version
        ctx = extract_boundary_context(prog, set(structural_gap_ids), instrs, v_call)
        res = self.llm.patch_subgraph(ctx)
        patch = res.program_or_patch
        target_fid = str(patch.get("target_fragment_id", ""))
        rejected_count = 0

        try:
            rep_frags = [ProgramFragment.from_dict(x) for x in patch.get("replacement", [])]
            compatible = bool(target_fid) and check_interface_compatibility(prog, target_fid, rep_frags)
        except Exception:
            rep_frags = []
            compatible = False

        if compatible:
            spliced = splice_subgraph(prog, target_fid, rep_frags)
            # Optimistic concurrency version check: world state drifted during LLM latency!
            if w.version != v_call:
                rejected_count += 1
                res_fb = self.llm.full_replan(w, instrs, w.sim_state.completed_fragment_ids)
                fb_prog = TaskProgram.from_dict(res_fb.program_or_patch)
                validate_program(fb_prog)
                elapsed = (time.perf_counter() - t0) * 1000.0 + res.llm_latency_ms + res_fb.llm_latency_ms
                return RepairOutcome(
                    updated_program=fb_prog,
                    tier_used=RepairTier.TIER6_LLM_FULL_REPLAN,
                    validity_reports=reports,
                    rechecked_fragment_ids=reverified_ids,
                    regenerated_full=True,
                    cost=CostBreakdown(
                        model_input_tokens=res.model_input_tokens + res_fb.model_input_tokens,
                        model_output_tokens=res.model_output_tokens + res_fb.model_output_tokens,
                        llm_calls=2,
                        dependency_eval_ms=dep_ms,
                        symbolic_check_ms=sym_ms,
                        llm_latency_ms=res.llm_latency_ms + res_fb.llm_latency_ms,
                    ),
                    diagnostics=MechanismDiagnostics(
                        dirty_fragment_ratio=dirty_ratio,
                        reverified_count=len(frontier),
                        reused_without_recheck_count=reused_count,
                        candidate_rejected_count=rejected_count,
                        event_to_recovery_ms=elapsed,
                    ),
                    notes="Optimistic version check failed during LLM latency; escalated to full replan.",
                )

            elapsed = (time.perf_counter() - t0) * 1000.0 + res.llm_latency_ms
            return RepairOutcome(
                updated_program=spliced,
                tier_used=RepairTier.TIER5_LLM_LOCAL_PATCH,
                validity_reports=reports,
                rechecked_fragment_ids=reverified_ids,
                rebound_roles=rebound_roles,
                patched_fragment_ids=[f.fragment_id for f in rep_frags],
                cost=CostBreakdown(
                    model_input_tokens=res.model_input_tokens,
                    model_output_tokens=res.model_output_tokens,
                    llm_calls=1,
                    dependency_eval_ms=dep_ms,
                    symbolic_check_ms=sym_ms,
                    llm_latency_ms=res.llm_latency_ms,
                ),
                diagnostics=MechanismDiagnostics(
                    dirty_fragment_ratio=dirty_ratio,
                    reverified_count=len(frontier),
                    reused_without_recheck_count=reused_count,
                    local_patch_fragment_count=len(rep_frags),
                    candidate_rejected_count=rejected_count,
                    event_to_recovery_ms=elapsed,
                ),
            )

        # Invalid patch rejected -> safe Tier 6 fallback
        rejected_count += 1
        res_fb = self.llm.full_replan(w, instrs, w.sim_state.completed_fragment_ids)
        fb_prog = TaskProgram.from_dict(res_fb.program_or_patch)
        validate_program(fb_prog)
        elapsed = (time.perf_counter() - t0) * 1000.0 + res.llm_latency_ms + res_fb.llm_latency_ms
        return RepairOutcome(
            updated_program=fb_prog,
            tier_used=RepairTier.TIER6_LLM_FULL_REPLAN,
            validity_reports=reports,
            rechecked_fragment_ids=reverified_ids,
            regenerated_full=True,
            cost=CostBreakdown(
                model_input_tokens=res.model_input_tokens + res_fb.model_input_tokens,
                model_output_tokens=res.model_output_tokens + res_fb.model_output_tokens,
                llm_calls=2,
                dependency_eval_ms=dep_ms,
                symbolic_check_ms=sym_ms,
                llm_latency_ms=res.llm_latency_ms + res_fb.llm_latency_ms,
            ),
            diagnostics=MechanismDiagnostics(
                dirty_fragment_ratio=dirty_ratio,
                reverified_count=len(frontier),
                reused_without_recheck_count=reused_count,
                candidate_rejected_count=rejected_count,
                event_to_recovery_ms=elapsed,
            ),
            notes="Candidate patch failed interface/schema verification; fell back to full replan.",
        )


def create_backend(
    method_id: MethodId,
    llm: LLMAdapter | None = None,
    ablation: AblationConfig | None = None,
) -> ReplayBackend:
    """Instantiate one of the 5 evaluated ReplayBackend implementations."""
    if method_id == MethodId.B1_PARAM_BT:
        return B1ParamBTBackend()
    if method_id == MethodId.B2_EVENT_FULL_REPLAN:
        return B2EventFullReplanBackend(llm=llm)
    if method_id == MethodId.B3_PLAIN_SEMANTIC_CACHE:
        return B3PlainSemanticCacheBackend(llm=llm)
    if method_id == MethodId.B4_INCREMENTAL_CAUSAL_REPAIR:
        theta = ablation.theta_full if ablation else 0.65
        return B4IncrementalCausalRepairBackend(llm=llm, theta_full=theta)
    if method_id == MethodId.FULL_DEPENDENCY_AWARE_NS:
        return FullDependencyAwareNSBackend(llm=llm, ablation=ablation)
    raise ValueError(f"Unsupported MethodId: {method_id}")
