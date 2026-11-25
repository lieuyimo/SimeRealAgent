"""Deterministic skill executor enforcing shared safety gates and 3-state decapping kinematics."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import time
from typing import Any

from webar_ns.dependency_index import evaluate_predicate
from webar_ns.protocol import (
    CapState,
    DualWorldState,
    FragmentKind,
    ProgramFragment,
    SkillName,
    StateSource,
)
from webar_ns.scene_registry import find_slot_by_id, is_pose_reachable, slot_world_pose


@dataclass
class ExecutionStepResult:
    world: DualWorldState
    succeeded: bool
    failure_reason: str = ""
    sim_step_ms: float = 0.0


def _resolve_role(val: Any, bound_roles: dict[str, str]) -> str:
    s = str(val)
    if s.startswith("$"):
        return bound_roles.get(s, s)
    return s


def execute_skill_step(
    world: DualWorldState,
    frag: ProgramFragment,
    bound_roles: dict[str, str],
) -> ExecutionStepResult:
    """Execute one SKILL_STEP fragment on a deep copy of sim_state (never mutating real_snapshot)."""
    t0 = time.perf_counter()
    if frag.kind != FragmentKind.SKILL_STEP or frag.skill_name is None:
        return ExecutionStepResult(
            world=copy.deepcopy(world),
            succeeded=False,
            failure_reason=f"Fragment {frag.fragment_id} is not an executable skill_step",
            sim_step_ms=(time.perf_counter() - t0) * 1000.0,
        )

    w = copy.deepcopy(world)
    sim = w.sim_state

    # Shared Pre-Action Safety Gate
    for pre in frag.preconditions:
        ok, prov_ok = evaluate_predicate(w, pre, bound_roles)
        if not ok or not prov_ok:
            return ExecutionStepResult(
                world=w,
                succeeded=False,
                failure_reason=f"Precondition {pre.predicate.value} failed (ok={ok}, prov_ok={prov_ok})",
                sim_step_ms=(time.perf_counter() - t0) * 1000.0,
            )

    skill = frag.skill_name
    params = frag.params

    if skill == SkillName.APPROACH:
        target = _resolve_role(params.get("target_role", "$source_tube"), bound_roles)
        if target in sim.tubes:
            pose = copy.deepcopy(sim.tubes[target].pose_world)
            pose.position[2] += float(params.get("offset_z", 0.08))
            if not is_pose_reachable(pose):
                return ExecutionStepResult(w, False, f"Approach pose unreachable for {target}")
            sim.end_effector_pose = pose
        else:
            return ExecutionStepResult(w, False, f"Unknown approach target {target}")

    elif skill == SkillName.GRASP:
        target = _resolve_role(params.get("target_role", "$source_tube"), bound_roles)
        tube = sim.tubes.get(target)
        if tube is None or not sim.gripper_empty:
            return ExecutionStepResult(w, False, f"Cannot grasp {target}")
        if tube.rack_id and tube.slot_id and tube.rack_id in sim.racks:
            for s in sim.racks[tube.rack_id].slots:
                if s.slot_id == tube.slot_id and s.occupied_by == target:
                    s.occupied_by = None
        tube.rack_id = None
        tube.slot_id = None
        tube.held_by_gripper = True
        tube.state_source = StateSource.SIMULATED
        sim.gripper_empty = False
        sim.holding_tube_id = target

    elif skill == SkillName.MOVE_TO:
        target_pos = params.get("position")
        if target_pos and len(target_pos) == 3:
            sim.end_effector_pose.position = [float(v) for v in target_pos]

    elif skill == SkillName.PLACE_IN_FIXTURE:
        target = _resolve_role(params.get("target_role", "$source_tube"), bound_roles)
        tube = sim.tubes.get(target)
        if tube is None or sim.holding_tube_id != target:
            return ExecutionStepResult(w, False, f"Gripper not holding {target}")
        tube.held_by_gripper = False
        tube.in_fixture = True
        tube.state_source = StateSource.SIMULATED
        sim.gripper_empty = True
        sim.holding_tube_id = None
        sim.fixture_tube_id = target

    elif skill == SkillName.CLAMP_TUBE:
        target = _resolve_role(params.get("target_role", "$source_tube"), bound_roles)
        tube = sim.tubes.get(target)
        if tube is None or not tube.in_fixture:
            return ExecutionStepResult(w, False, f"Tube {target} not in fixture")
        tube.clamped = True
        tube.state_source = StateSource.SIMULATED
        sim.fixture_clamped = True

    elif skill == SkillName.UNCLAMP_TUBE:
        target = _resolve_role(params.get("target_role", "$source_tube"), bound_roles)
        tube = sim.tubes.get(target)
        if tube is None:
            return ExecutionStepResult(w, False, f"Unknown tube {target}")
        tube.clamped = False
        tube.in_fixture = False
        tube.held_by_gripper = True
        tube.state_source = StateSource.SIMULATED
        sim.fixture_clamped = False
        sim.fixture_tube_id = None
        sim.gripper_empty = False
        sim.holding_tube_id = target

    elif skill == SkillName.DECAP:
        target = _resolve_role(params.get("target_role", "$source_tube"), bound_roles)
        tube = sim.tubes.get(target)
        if tube is None or not tube.clamped:
            return ExecutionStepResult(w, False, f"Cannot decap unclamped tube {target}")
        delta_yaw = float(params.get("delta_yaw_rad", 0.0))
        lift_z = float(params.get("lift_z_m", 0.0))
        tube.cap_rel_angle_rad += delta_yaw
        tube.cap_axial_disp_m += lift_z
        tube.state_source = StateSource.SIMULATED
        if tube.cap_rel_angle_rad >= 6.0 and tube.cap_axial_disp_m >= 0.03:
            tube.cap_state = CapState.DETACHED
        elif tube.cap_rel_angle_rad >= 1.0:
            tube.cap_state = CapState.LOOSE
        else:
            tube.cap_state = CapState.ATTACHED

    elif skill == SkillName.VERIFY_STATE:
        pass

    elif skill == SkillName.PLACE_IN_SLOT:
        slot_id = _resolve_role(params.get("target_slot", "$dest_slot"), bound_roles)
        found = find_slot_by_id(w, slot_id)
        if found is None or sim.holding_tube_id is None:
            return ExecutionStepResult(w, False, f"Invalid slot {slot_id} or empty gripper")
        rack_id, slot_obj = found
        if slot_obj.occupied_by is not None:
            return ExecutionStepResult(w, False, f"Slot {slot_id} already occupied")
        tid = sim.holding_tube_id
        tube = sim.tubes[tid]
        pose = slot_world_pose(w, rack_id, slot_id)
        if not is_pose_reachable(pose):
            return ExecutionStepResult(w, False, f"Slot {slot_id} unreachable")
        slot_obj.occupied_by = tid
        tube.rack_id = rack_id
        tube.slot_id = slot_id
        tube.pose_world = pose
        tube.held_by_gripper = False
        tube.state_source = StateSource.SIMULATED
        sim.gripper_empty = True
        sim.holding_tube_id = None
        sim.end_effector_pose = pose

    elif skill == SkillName.RELEASE:
        if sim.holding_tube_id and sim.holding_tube_id in sim.tubes:
            sim.tubes[sim.holding_tube_id].held_by_gripper = False
        sim.holding_tube_id = None
        sim.gripper_empty = True

    elif skill == SkillName.RETREAT:
        sim.end_effector_pose.position[2] = max(0.30, sim.end_effector_pose.position[2])

    w.version += 1
    sim.completed_fragment_ids.append(frag.fragment_id)
    return ExecutionStepResult(
        world=w,
        succeeded=True,
        failure_reason="",
        sim_step_ms=(time.perf_counter() - t0) * 1000.0,
    )
