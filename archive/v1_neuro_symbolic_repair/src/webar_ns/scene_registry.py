"""Dual-state scene registry, frame-relative transforms, selector evaluation, and event transitions."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
from typing import Any

from webar_ns.protocol import (
    AABB3D,
    BindingTime,
    BindingType,
    CapState,
    DualWorldState,
    EventType,
    InstructionStatus,
    ObstacleState,
    Pose3D,
    RackState,
    ReplayEvent,
    ScopeLevel,
    ScopeSpec,
    SelectorSpec,
    SpatialInstructionRecord,
    StateSource,
    TubeSimState,
)


_FILTER_IN_RE = re.compile(r"^\s*tube_id\s+in\s+(\[.*\])\s*$")


def frame_pose_hash(world: DualWorldState, frame_id: str) -> str:
    """Compute a deterministic pose digest for a reference frame (independent of camera pose)."""
    if frame_id in ("world", "table"):
        payload: Any = {"frame": frame_id, "origin": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]}
    elif frame_id.startswith("rack:"):
        rack_id = frame_id.split(":", 1)[1]
        rack = world.sim_state.racks.get(rack_id)
        payload = rack.pose_world.to_dict() if rack is not None else {"missing": rack_id}
    elif frame_id.startswith("station:"):
        station_id = frame_id.split(":", 1)[1]
        rack = world.sim_state.racks.get(station_id)
        if rack is not None:
            payload = rack.pose_world.to_dict()
        else:
            payload = {"station": station_id, "pose": [0.0, 0.15, 0.0, 0.0, 0.0, 0.0, 1.0]}
    elif frame_id.startswith("object:"):
        tube_id = frame_id.split(":", 1)[1]
        tube = world.sim_state.tubes.get(tube_id)
        payload = tube.pose_world.to_dict() if tube is not None else {"missing": tube_id}
    else:
        payload = {"unknown_frame": frame_id}

    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:12]


def aabb_intersects(a: AABB3D, b: AABB3D) -> bool:
    """Return True iff two 3D axis-aligned bounding boxes overlap on all three axes."""
    return all(
        a.aabb_min[i] <= b.aabb_max[i] and b.aabb_min[i] <= a.aabb_max[i]
        for i in range(3)
    )


def slot_world_pose(world: DualWorldState, rack_id: str, slot_id: str) -> Pose3D:
    """Compute world-space Pose3D of a rack slot from the rack pose and slot local pose."""
    rack = world.sim_state.racks[rack_id]
    for slot in rack.slots:
        if slot.slot_id == slot_id:
            pos = [
                rack.pose_world.position[i] + slot.local_pose.position[i]
                for i in range(3)
            ]
            return Pose3D(position=pos, quat_xyzw=list(slot.local_pose.quat_xyzw))
    raise KeyError(f"Slot {slot_id!r} not found in rack {rack_id!r}")


def find_slot_by_id(world: DualWorldState, slot_id: str) -> tuple[str, Any] | None:
    """Look up (rack_id, SlotState) for a fully qualified or bare slot_id."""
    for rack_id, rack in world.sim_state.racks.items():
        for slot in rack.slots:
            if slot.slot_id == slot_id:
                return rack_id, slot
    return None


def is_pose_reachable(pose: Pose3D) -> bool:
    """Deterministic benchtop kinematic workspace reachability check."""
    x, y, z = pose.position
    return (-0.65 <= x <= 0.65) and (-0.55 <= y <= 0.55) and (0.0 <= z <= 0.65)


def corridor_collision_obstacles(
    world: DualWorldState,
    corridor: AABB3D,
    avoid_zone_ids: list[str] | None = None,
) -> list[str]:
    """Return obstacle IDs in sim_state intersecting the given swept corridor AABB."""
    colliding: list[str] = []
    avoid_set = set(avoid_zone_ids or [])
    for obs_id, obs in world.sim_state.obstacles.items():
        if aabb_intersects(corridor, obs.aabb_world):
            colliding.append(obs_id)
        elif obs_id in avoid_set and obs.is_avoid_zone and aabb_intersects(corridor, obs.aabb_world):
            colliding.append(obs_id)
    return sorted(set(colliding))


def _parse_allowed_tube_ids(filter_expr: str | None) -> set[str] | None:
    if not filter_expr:
        return None
    match = _FILTER_IN_RE.match(filter_expr)
    if not match:
        return None
    raw_list = ast.literal_eval(match.group(1))
    if isinstance(raw_list, (list, tuple, set)):
        return {str(item) for item in raw_list}
    return None


def evaluate_selector(world: DualWorldState, selector: SelectorSpec) -> list[str]:
    """Evaluate a dynamic selector specification deterministically over sim_state."""
    if "." not in selector.candidate_set_spec:
        return []
    rack_id, mode = selector.candidate_set_spec.split(".", 1)
    rack: RackState | None = world.sim_state.racks.get(rack_id)
    if rack is None:
        return []

    allowed_tubes = _parse_allowed_tube_ids(selector.filter_expr)
    candidates: list[tuple[str, float, int]] = []
    for idx, slot in enumerate(rack.slots):
        world_x = rack.pose_world.position[0] + slot.local_pose.position[0]
        if mode == "occupied_slots":
            if slot.occupied_by is not None:
                if allowed_tubes is not None and slot.occupied_by not in allowed_tubes:
                    continue
                tube = world.sim_state.tubes.get(slot.occupied_by)
                tx = tube.pose_world.position[0] if tube is not None else world_x
                candidates.append((slot.occupied_by, tx, idx))
        elif mode == "empty_slots":
            if slot.occupied_by is None:
                candidates.append((slot.slot_id, world_x, idx))
        elif mode == "slots":
            candidates.append((slot.slot_id, world_x, idx))

    if selector.ordering_key == "x_asc":
        candidates.sort(key=lambda item: (item[1], item[2]))
    else:
        candidates.sort(key=lambda item: item[2])
    return [item[0] for item in candidates]


def _set_slot_occupancy(
    world: DualWorldState, rack_id: str, slot_id: str, occupied_by: str | None
) -> None:
    rack = world.sim_state.racks.get(rack_id)
    if rack is None:
        return
    for slot in rack.slots:
        if slot.slot_id != slot_id:
            continue
        prev_tid = slot.occupied_by
        if prev_tid is not None and prev_tid in world.sim_state.tubes:
            prev_tube = world.sim_state.tubes[prev_tid]
            if prev_tube.slot_id == slot_id:
                prev_tube.rack_id = None
                prev_tube.slot_id = None
        slot.occupied_by = occupied_by
        if occupied_by is not None and occupied_by in world.sim_state.tubes:
            tube = world.sim_state.tubes[occupied_by]
            # Clear tube's previous slot if it was seated elsewhere
            if tube.rack_id and tube.slot_id and (tube.rack_id != rack_id or tube.slot_id != slot_id):
                old_rack = world.sim_state.racks.get(tube.rack_id)
                if old_rack is not None:
                    for old_slot in old_rack.slots:
                        if old_slot.slot_id == tube.slot_id and old_slot.occupied_by == occupied_by:
                            old_slot.occupied_by = None
            tube.rack_id = rack_id
            tube.slot_id = slot_id
            tube.pose_world = slot_world_pose(world, rack_id, slot_id)
        break


def apply_event(
    world: DualWorldState,
    instructions: list[SpatialInstructionRecord],
    event: ReplayEvent,
) -> tuple[DualWorldState, list[SpatialInstructionRecord], list[str]]:
    """Apply an exogenous event on deep copies of world and instructions, returning expired scope IDs."""
    w = copy.deepcopy(world)
    instrs = copy.deepcopy(instructions)
    expired_scopes: list[str] = []
    payload = event.payload

    if event.event_type == EventType.CAMERA_MOVE:
        w.camera_pose_world = Pose3D.from_dict(payload["camera_pose_world"])
        return w, instrs, expired_scopes

    w.version += 1

    if event.event_type == EventType.RACK_RIGID_TRANSLATE:
        rack_id = str(payload["rack_id"])
        dx, dy, dz = [float(v) for v in payload["delta_xyz"]]
        rack = w.sim_state.racks.get(rack_id)
        if rack is not None:
            rack.pose_world.position = [
                rack.pose_world.position[0] + dx,
                rack.pose_world.position[1] + dy,
                rack.pose_world.position[2] + dz,
            ]
            for tube in w.sim_state.tubes.values():
                if tube.rack_id == rack_id:
                    tube.pose_world.position = [
                        tube.pose_world.position[0] + dx,
                        tube.pose_world.position[1] + dy,
                        tube.pose_world.position[2] + dz,
                    ]

    elif event.event_type == EventType.TUBE_SWAP:
        ta_id = str(payload["tube_a"])
        tb_id = str(payload["tube_b"])
        ta = w.sim_state.tubes[ta_id]
        tb = w.sim_state.tubes[tb_id]
        ta.pose_world, tb.pose_world = tb.pose_world, ta.pose_world
        ta.rack_id, tb.rack_id = tb.rack_id, ta.rack_id
        ta.slot_id, tb.slot_id = tb.slot_id, ta.slot_id
        for rack_id, slot_id, new_occ in (
            (ta.rack_id, ta.slot_id, ta_id),
            (tb.rack_id, tb.slot_id, tb_id),
        ):
            if rack_id and slot_id and rack_id in w.sim_state.racks:
                for slot in w.sim_state.racks[rack_id].slots:
                    if slot.slot_id == slot_id:
                        slot.occupied_by = new_occ

    elif event.event_type == EventType.SLOT_OCCUPANCY_CHANGE:
        rack_id = str(payload["rack_id"])
        slot_id = str(payload["slot_id"])
        occ = payload.get("occupied_by")
        _set_slot_occupancy(w, rack_id, slot_id, str(occ) if occ is not None else None)

    elif event.event_type == EventType.OBSTACLE_ADDED:
        obs_data = payload.get("obstacle", payload)
        obs = ObstacleState.from_dict(obs_data)
        w.sim_state.obstacles[obs.obstacle_id] = obs

    elif event.event_type == EventType.OBSTACLE_REMOVED:
        obs_id = str(payload["obstacle_id"])
        w.sim_state.obstacles.pop(obs_id, None)

    elif event.event_type == EventType.SIM_OUTCOME_ANOMALY:
        if "fixture_clamped" in payload:
            w.sim_state.fixture_clamped = bool(payload["fixture_clamped"])
        tube_id = payload.get("tube_id")
        if tube_id and str(tube_id) in w.sim_state.tubes:
            t = w.sim_state.tubes[str(tube_id)]
            if "clamped" in payload:
                t.clamped = bool(payload["clamped"])
            if "cap_state" in payload:
                t.cap_state = CapState(payload["cap_state"])
            if "cap_rel_angle_rad" in payload:
                t.cap_rel_angle_rad = float(payload["cap_rel_angle_rad"])
            if "cap_axial_disp_m" in payload:
                t.cap_axial_disp_m = float(payload["cap_axial_disp_m"])

    elif event.event_type == EventType.USER_PARAM_REVISION:
        target_slot = payload.get("target_slot")
        if target_slot and "occupied_by" in payload:
            slot_str = str(target_slot)
            found = find_slot_by_id(w, slot_str)
            if found is not None:
                r_id, _ = found
                occ = payload["occupied_by"]
                _set_slot_occupancy(w, r_id, slot_str, str(occ) if occ is not None else None)

        instr_id = payload.get("instruction_id")
        matched = next((i for i in instrs if i.id == instr_id), None) if instr_id else None
        if matched is not None:
            matched.version += 1
            matched.status = InstructionStatus.ACTIVE
            if "allow_substitution" in payload:
                matched.allow_substitution = bool(payload["allow_substitution"])
            if "binding_target" in payload:
                matched.binding_target = payload["binding_target"]
            if "utterance" in payload:
                matched.utterance = str(payload["utterance"])
            matched.constraint_spec.update(
                {k: v for k, v in payload.items() if k not in ("instruction_id", "utterance")}
            )
        else:
            slot_str = str(target_slot) if target_slot else "RackOut.B2"
            rack_prefix = slot_str.split(".", 1)[0] if "." in slot_str else "RackOut"
            instrs.append(
                SpatialInstructionRecord(
                    id=f"instr_{event.event_id}",
                    binding_type=BindingType.SLOT_ROLE,
                    binding_target=slot_str,
                    reference_frame=f"rack:{rack_prefix}",
                    binding_time=BindingTime.AT_CONFIRM,
                    scope=ScopeSpec(
                        scope_id=str(payload.get("scope_id", f"scope_{event.event_id}")),
                        level=ScopeLevel(payload.get("scope_level", "single_item")),
                        target_ref=str(payload.get("target_tube", "T2")),
                        ttl=1,
                    ),
                    allow_substitution=bool(payload.get("allow_substitution", False)),
                    constraint_spec={
                        "strict_target": bool(payload.get("strict_target", True)),
                        "target_tube": payload.get("target_tube", "T2"),
                        "target_slot": slot_str,
                        "param_revision": True,
                    },
                    utterance=str(payload.get("utterance", event.description)),
                    version=1,
                    status=InstructionStatus.ACTIVE,
                )
            )

    elif event.event_type == EventType.USER_EXCEPTION_REVISION:
        instr_id = payload.get("instruction_id")
        matched = next((i for i in instrs if i.id == instr_id), None) if instr_id else None
        target_tube = str(payload.get("target_tube", "T2"))
        if matched is not None:
            matched.version += 1
            matched.status = InstructionStatus.ACTIVE
            matched.constraint_spec.update(payload)
        else:
            instrs.append(
                SpatialInstructionRecord(
                    id=str(instr_id or f"instr_{event.event_id}"),
                    binding_type=BindingType.OBJECT_ID,
                    binding_target=target_tube,
                    reference_frame=f"object:{target_tube}",
                    binding_time=BindingTime.AT_CONFIRM,
                    scope=ScopeSpec(
                        scope_id=str(payload.get("scope_id", f"scope_{event.event_id}")),
                        level=ScopeLevel(payload.get("scope_level", "single_item")),
                        target_ref=target_tube,
                        ttl=int(payload.get("ttl", 1)),
                    ),
                    allow_substitution=bool(payload.get("allow_substitution", False)),
                    constraint_spec={
                        "action": payload.get("action", "keep_cap"),
                        "skip_decap": bool(payload.get("skip_decap", True)),
                        "exception_revision": True,
                    },
                    utterance=str(payload.get("utterance", event.description)),
                    version=1,
                    status=InstructionStatus.ACTIVE,
                )
            )

    elif event.event_type == EventType.USER_STRUCTURAL_REVISION:
        instr_id = str(payload.get("instruction_id", f"instr_{event.event_id}"))
        instrs.append(
            SpatialInstructionRecord(
                id=instr_id,
                binding_type=BindingType.OBJECT_ID,
                binding_target=str(payload.get("target_tube", "T1")),
                reference_frame=str(payload.get("reference_frame", "station:DecapStation")),
                binding_time=BindingTime.AT_CONFIRM,
                scope=ScopeSpec(
                    scope_id=str(payload.get("scope_id", f"scope_{event.event_id}")),
                    level=ScopeLevel(payload.get("scope_level", "current_batch")),
                    target_ref=str(payload.get("target_ref", "batch_2026_11_20_01")),
                ),
                allow_substitution=bool(payload.get("allow_substitution", False)),
                constraint_spec={
                    "structural_revision": True,
                    "target_fragment_id": str(
                        payload.get("target_fragment_id", "frag_decap_step")
                    ),
                    "revision_kind": str(
                        payload.get("revision_kind", "verify_and_retry")
                    ),
                },
                utterance=str(payload.get("utterance", event.description)),
                version=1,
                status=InstructionStatus.ACTIVE,
            )
        )

    elif event.event_type == EventType.USER_GLOBAL_REVISION:
        instr_id = str(payload.get("instruction_id", f"instr_{event.event_id}"))
        instrs.append(
            SpatialInstructionRecord(
                id=instr_id,
                binding_type=BindingType.OBJECT_ID,
                binding_target=str(payload.get("target_tube", "T1")),
                reference_frame="table",
                binding_time=BindingTime.AT_CONFIRM,
                scope=ScopeSpec(
                    scope_id=str(payload.get("scope_id", f"scope_{event.event_id}")),
                    level=ScopeLevel.CURRENT_BATCH,
                    target_ref=str(payload.get("target_ref", "batch_2026_11_20_01")),
                ),
                allow_substitution=bool(payload.get("allow_substitution", False)),
                constraint_spec={
                    "global_revision": True,
                    "affected_scope": "global",
                    "revision_kind": str(payload.get("revision_kind", "global_replan")),
                },
                utterance=str(payload.get("utterance", event.description)),
                version=1,
                status=InstructionStatus.ACTIVE,
            )
        )

    elif event.event_type == EventType.BATCH_ADVANCE:
        completed_item = payload.get("completed_item_id")
        batch_completed = bool(payload.get("batch_completed", False))
        for instr in instrs:
            if instr.status != InstructionStatus.ACTIVE:
                continue
            if instr.scope.level == ScopeLevel.SINGLE_ITEM:
                if (
                    completed_item is None
                    or instr.scope.target_ref == completed_item
                    or (instr.scope.ttl is not None and instr.scope.ttl <= 1)
                ):
                    instr.status = InstructionStatus.EXPIRED
                    expired_scopes.append(instr.scope.scope_id)
                elif instr.scope.ttl is not None:
                    instr.scope.ttl = max(0, instr.scope.ttl - 1)
            elif instr.scope.level == ScopeLevel.CURRENT_BATCH and batch_completed:
                instr.status = InstructionStatus.EXPIRED
                expired_scopes.append(instr.scope.scope_id)

    elif event.event_type == EventType.REAL_RESYNC:
        w.sim_state.round_id += 1
        w.sim_state.gripper_empty = True
        w.sim_state.holding_tube_id = None
        w.sim_state.fixture_tube_id = None
        w.sim_state.fixture_clamped = False
        w.sim_state.racks = copy.deepcopy(w.real_snapshot.racks)
        w.sim_state.obstacles = copy.deepcopy(w.real_snapshot.obstacles)
        w.sim_state.completed_fragment_ids = []
        w.sim_state.tubes = {
            tid: TubeSimState(
                tube_id=t_real.tube_id,
                pose_world=copy.deepcopy(t_real.pose_world),
                cap_state=t_real.cap_state,
                cap_rel_angle_rad=0.0,
                cap_axial_disp_m=0.0,
                state_source=StateSource.SIMULATED,
                clamped=False,
                in_fixture=False,
                held_by_gripper=False,
                rack_id=t_real.rack_id,
                slot_id=t_real.slot_id,
            )
            for tid, t_real in w.real_snapshot.tubes.items()
        }

    return w, instrs, expired_scopes
