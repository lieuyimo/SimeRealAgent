"""Real MuJoCo 3.3.0 AutoBio 7D evaluator and calibrated WebAR human oracle bridge.

This module keeps MuJoCo/NumPy imports lazy inside AutoBioMuJoCoEvaluator so pure-stdlib
Python environments can still import AUTOBIO_7D_TASK_CONTEXT and AutoBioWebARHumanOracle.
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable
import xml.etree.ElementTree as ET

from webar_bbo.protocol import (
    BlackBoxEvaluator,
    HintKind,
    HumanOracle,
    SkillEvalResult,
    SkillParams,
    StageName,
    TaskContext,
    TransferScope,
    WebARSpatialHint,
    derive_executed_stages,
    validate_params,
)

AUTOBIO_7D_TASK_CONTEXT = TaskContext(
    task_id="autobio_insert_7d",
    tube_diameter_m=0.028,
    tube_height_m=0.11965,
    tube_mass_kg=0.040,
    com_height_m=0.060,
    surface_friction=0.80,
    rack_height_m=0.054,
    slot_clearance_mm=3.5,
    obstacle_height_m=0.054,
    obstacle_lateral_gap_m=0.015,
)

AUTOBIO_HARD_7D_TASK_CONTEXT = TaskContext(
    task_id="autobio_cluttered_wet_7d",
    tube_diameter_m=0.028,
    tube_height_m=0.11965,
    tube_mass_kg=0.202,
    com_height_m=0.060,
    surface_friction=0.14,
    rack_height_m=0.092,
    slot_clearance_mm=1.5,
    obstacle_height_m=0.162,
    obstacle_lateral_gap_m=0.015,
)


TUBE_CAP_LOWER_LIP_M = 0.10725
TUBE_CAP_TOP_M = 0.11965


def classify_grasp_height_zone(grasp_height_m: float) -> str:
    """Partition commanded grasp_height against the AutoBio 50 mL body/cap STL geometry."""
    h = float(grasp_height_m)
    if h < TUBE_CAP_LOWER_LIP_M:
        return "body_zone"
    if h <= TUBE_CAP_TOP_M:
        return "cap_zone"
    return "cap_top_envelope"


def classify_grasp_contact_mode(
    pad_body_hits: int,
    pad_cap_hits: int,
    *,
    pad_body_peak_N: float = 0.0,
    pad_cap_peak_N: float = 0.0,
    force_threshold_N: float = 0.5,
) -> str:
    """Classify realized finger-pad contact geometry during grasp/lift into body/cap/mixed/none."""
    thr = float(force_threshold_N)
    has_body = int(pad_body_hits) > 0 and float(pad_body_peak_N) >= thr
    has_cap = int(pad_cap_hits) > 0 and float(pad_cap_peak_N) >= thr
    if has_body and has_cap:
        return "mixed"
    if has_body:
        return "body"
    if has_cap:
        return "cap"
    return "none"


def _tilt_deg_from_quat(quat_wxyz: Any) -> float:
    _w, x, y, _z = [float(v) for v in quat_wxyz]
    zz = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(zz))


def _configure_cluttered_wet_spec(
    spec: Any,
    mujoco_mod: Any,
    *,
    wall_x: float = 0.318,
    source_xy: tuple[float, float] = (0.318, -0.128),
    target_xy: tuple[float, float] = (0.318, 0.128),
    include_target_collar: bool = True,
    include_barrier: bool = True,
    barrier_y: float = 0.0,
    barrier_height_m: float = 0.164,
    barrier_half_x: float = 0.18,
    barrier_half_y: float = 0.012,
    barrier_rgba: tuple[float, float, float, float] | None = None,
    include_cryo_collar: bool = True,
    barrier_mocap: bool = False,
) -> None:
    """Attach barrier wall, source cryo-collar, and optional tight target funnel collar onto AutoBio MjSpec."""
    spec.memory = 64 * 1024 * 1024

    if include_barrier and barrier_height_m > 0.0:
        half_z = 0.5 * float(barrier_height_m)
        if barrier_mocap:
            bar_body = spec.worldbody.add_body(name="bench_barrier_body", mocap=True)
            bar_body.pos = [float(wall_x), float(barrier_y), 0.828 + half_z]
            wall = bar_body.add_geom()
            wall.pos = [0.0, 0.0, 0.0]
        else:
            wall = spec.worldbody.add_geom()
            wall.pos = [float(wall_x), float(barrier_y), 0.828 + half_z]
        wall.name = "bench_barrier_wall"
        wall.type = mujoco_mod.mjtGeom.mjGEOM_BOX
        wall.size = [float(barrier_half_x), float(barrier_half_y), half_z]
        if barrier_rgba is not None:
            wall.rgba = [float(v) for v in barrier_rgba]

    if include_cryo_collar:
        sx, sy = float(source_xy[0]), float(source_xy[1])
        for idx, (dx, dy, hx, hy) in enumerate([
            (0.0, 0.025, 0.029, 0.004),
            (0.0, -0.025, 0.029, 0.004),
            (0.025, 0.0, 0.004, 0.021),
            (-0.025, 0.0, 0.004, 0.021),
        ]):
            g = spec.worldbody.add_geom()
            g.name = f"cryo_collar_{idx}"
            g.type = mujoco_mod.mjtGeom.mjGEOM_BOX
            g.pos = [sx + dx, sy + dy, 0.905]
            g.size = [hx, hy, 0.017]

    if include_target_collar:
        tx, ty = float(target_xy[0]), float(target_xy[1])
        for idx, (dx, dy, hx, hy) in enumerate([
            (0.0, 0.0185, 0.0215, 0.003),
            (0.0, -0.0185, 0.0215, 0.003),
            (0.0185, 0.0, 0.003, 0.0155),
            (-0.0185, 0.0, 0.003, 0.0155),
        ]):
            g = spec.worldbody.add_geom()
            g.name = f"target_collar_{idx}"
            g.type = mujoco_mod.mjtGeom.mjGEOM_BOX
            g.pos = [tx + dx, ty + dy, 0.896]
            g.size = [hx, hy, 0.008]


def _apply_wet_heavy_tube_physics(
    model: Any,
    mujoco_mod: Any,
    *,
    mass_scale: float = 6.0,
    friction: float = 0.14,
) -> None:
    """Scale tube mass/inertia and enforce priority=1 friction on compiled MjModel."""
    for bname in ("2/centrifuge_50ml_screw_body", "1/centrifuge_50ml_screw_cap"):
        bid = mujoco_mod.mj_name2id(model, mujoco_mod.mjtObj.mjOBJ_BODY, bname)
        model.body_mass[bid] *= float(mass_scale)
        model.body_inertia[bid] *= float(mass_scale)
    for g in range(model.ngeom):
        bname = mujoco_mod.mj_id2name(model, mujoco_mod.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
        if bname and ("centrifuge_50ml_screw_body" in bname or "centrifuge_50ml_screw_cap" in bname):
            model.geom_priority[g] = 1
            model.geom_friction[g][0] = float(friction)
            model.geom_friction[g][1] = 0.001


def _classify_contact_geom_name(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("2f85", "pad", "follower", "driver", "coupler", "spring_link", "base_mount")):
        return "gripper"
    if "bench_barrier_wall" in low or "lab_prop_" in low:
        return "barrier"
    if any(k in low for k in ("cryo_collar", "target_collar", "rack")):
        return "rack"
    return "other"


_STRIP_LAB_PROP_TAGS = frozenset(
    {"extension", "plugin", "joint", "freejoint", "equality", "actuator", "tendon", "sensor", "site"}
)


def _attach_autobio_lab_props(
    spec: Any,
    mujoco_mod: Any,
    autobio_dir: Path,
    lab_props: list[dict[str, Any]],
) -> None:
    """Attach real AutoBio CAD instruments/consumables onto insert MjSpec with 0 extra DOFs."""
    from webar_bbo.virtual_space import AUTOBIO_LAB_PROP_CATALOG

    base_dir = Path(autobio_dir).resolve()
    for idx, prop in enumerate(lab_props):
        prop_type = str(prop["prop_type"])
        meta = AUTOBIO_LAB_PROP_CATALOG.get(prop_type)
        if meta is None:
            raise ValueError(f"Unsupported AutoBio lab prop_type: {prop_type}")
        xml_path = (base_dir / str(meta["rel_xml"])).resolve()
        if not xml_path.is_file():
            raise FileNotFoundError(f"AutoBio prop XML not found: {xml_path}")

        tree = ET.parse(xml_path)
        root = tree.getroot()
        for comp in root.findall(".//compiler"):
            for attr in ("assetdir", "meshdir", "texturedir"):
                val = comp.get(attr)
                if val:
                    comp.set(attr, str((xml_path.parent / val).resolve()))

        collidable = bool(prop.get("collidable", True))
        for parent in list(root.iter()):
            for child in list(parent):
                if child.tag in _STRIP_LAB_PROP_TAGS:
                    parent.remove(child)
                elif child.tag == "geom":
                    mesh_attr = child.get("mesh") or ""
                    if (
                        child.get("type") == "plane"
                        or child.get("group") in ("4", "5")
                        or child.get("class") == "inertia"
                        or "rotor-collision" in mesh_attr
                    ):
                        parent.remove(child)
                    else:
                        is_visual = (
                            child.get("class") == "visual"
                            or child.get("group") == "2"
                            or (child.get("contype") == "0" and child.get("conaffinity") == "0")
                        )
                        if not is_visual:
                            child.set("contype", "0")
                            child.set("conaffinity", "1" if collidable else "0")

        for body_el in root.findall(".//body"):
            if body_el.find("inertial") is None:
                ET.SubElement(
                    body_el,
                    "inertial",
                    {"pos": "0 0 0", "mass": "1.0", "diaginertia": "0.01 0.01 0.01"},
                )

        sub_spec = mujoco_mod.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
        pos = [float(v) for v in prop["pos_m"]]
        yaw_rad = math.radians(float(prop.get("yaw_deg", 0.0)))
        prop_body = spec.worldbody.add_body(name=f"lab_prop_{idx}_{prop_type}_mocap", mocap=True)
        prop_body.pos = pos
        prop_body.quat = [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]
        frame = prop_body.add_frame()
        spec.attach(sub_spec, prefix=f"lab_prop_{idx}_{prop_type}/", frame=frame)


class AutoBioMuJoCoEvaluator(BlackBoxEvaluator):
    """Execute 7D SkillParams in real AutoBio MuJoCo 3.3.0 with sequential 4-stage early termination."""

    def __init__(
        self,
        autobio_dir: Path,
        env_seed: int = 0,
        variant: str = "nominal",
        collect_telemetry: bool = False,
        scene_spec: dict[str, Any] | None = None,
        release_gate: Callable[[Any], tuple[bool, float]] | None = None,
    ) -> None:
        if variant not in ("nominal", "cluttered_wet"):
            raise ValueError(f"Unsupported AutoBio evaluator variant: {variant}")
        self.autobio_dir = Path(autobio_dir).resolve()
        self.env_seed = int(env_seed)
        self.variant = variant
        self.replay_frame_callback: Callable[[Any], None] | None = None
        self.collect_telemetry = bool(collect_telemetry)
        self.release_gate = release_gate
        self.scene_spec = dict(scene_spec) if scene_spec is not None else None
        self.scene_geometry: dict[str, Any] | None = None
        self.last_telemetry: dict[str, Any] | None = None
        if not self.autobio_dir.is_dir():
            raise FileNotFoundError(f"AutoBio directory not found: {self.autobio_dir}")

        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")

        if str(self.autobio_dir) not in sys.path:
            sys.path.insert(0, str(self.autobio_dir))
        os.chdir(self.autobio_dir)

        import mujoco  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        from kinematics import Pose  # type: ignore[import-not-found]
        from topp import Topp  # type: ignore[import-not-found]
        import transfer_centrifuge_tube as tct  # type: ignore[import-not-found]

        self._mujoco = mujoco
        self._np = np
        self._Pose = Pose
        self._Topp = Topp
        self._tct = tct
        is_hard = self.variant == "cluttered_wet"

        class Parametric7DExpert(tct.Insert.Expert):
            """Insert.Expert parameterized by all 7 SkillParams with sequential stage early stop."""

            def __init__(expert_self, spec: Any) -> None:
                super().__init__(spec)
                expert_self._outer = self
                expert_self._tube_z_dof = expert_self.model.joint("centrifuge_50ml_screw_body").dofadr.item() + 2
                expert_self._f6 = self._np.zeros(6, dtype=self._np.float64)
                tube_geoms: set[int] = set()
                tube_body_geoms: set[int] = set()
                tube_cap_geoms: set[int] = set()
                gripper_pad_geoms: set[int] = set()
                geom_kinds: list[str] = []
                for gid in range(expert_self.model.ngeom):
                    gname = self._mujoco.mj_id2name(expert_self.model, self._mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                    bname = (
                        self._mujoco.mj_id2name(
                            expert_self.model,
                            self._mujoco.mjtObj.mjOBJ_BODY,
                            int(expert_self.model.geom_bodyid[gid]),
                        )
                        or ""
                    )
                    if "centrifuge_50ml" in bname or "centrifuge_50ml" in gname:
                        tube_geoms.add(gid)
                    if "centrifuge_50ml_screw_body" in bname or "centrifuge_50ml_screw_body" in gname:
                        tube_body_geoms.add(gid)
                    elif "centrifuge_50ml_screw_cap" in bname or "centrifuge_50ml_screw_cap" in gname:
                        tube_cap_geoms.add(gid)
                    kind = _classify_contact_geom_name(f"{gname}|{bname}")
                    if kind == "gripper" and "pad" in gname.lower():
                        gripper_pad_geoms.add(gid)
                    geom_kinds.append(kind)
                expert_self._tube_geom_ids = frozenset(tube_geoms)
                expert_self._tube_body_geom_ids = frozenset(tube_body_geoms)
                expert_self._tube_cap_geom_ids = frozenset(tube_cap_geoms)
                expert_self._gripper_pad_geom_ids = frozenset(gripper_pad_geoms)
                expert_self._geom_kinds = tuple(geom_kinds)
                expert_self._tele_reset()

            def _tele_reset(expert_self, active: bool = False, stage: str = "grasp") -> None:
                expert_self._tele_active = bool(active)
                expert_self._tele_step = 0
                expert_self._tele_stage = stage
                expert_self._tele_pinch_eef = None
                expert_self._tele_pinch_body = None
                expert_self._pad_body_hits = 0
                expert_self._pad_cap_hits = 0
                expert_self._pad_body_peak_N = 0.0
                expert_self._pad_cap_peak_N = 0.0
                expert_self._nonpad_cap_hits = 0
                expert_self._tele_scalars: dict[str, Any] = {}
                expert_self._tele_peaks: dict[str, dict[str, float]] = {
                    st: {
                        "samples": 0.0,
                        "peak_gripper_normal_N": 0.0,
                        "peak_gripper_tangent_N": 0.0,
                        "peak_barrier_contact_N": 0.0,
                        "peak_rack_contact_N": 0.0,
                        "peak_tilt_deg": 0.0,
                        "max_slip_mm": 0.0,
                        "max_z_sag_mm": 0.0,
                    }
                    for st in ("grasp", "lift", "transport", "insert")
                }

            def _tele_anchor_pinch(expert_self) -> None:
                expert_self._tele_pinch_eef = expert_self.arm.get_site_pose(expert_self.data).pos.copy()
                expert_self._tele_pinch_body = expert_self.object.get_body_pose(expert_self.data).pos.copy()

            def _tele_measure_slip(expert_self) -> tuple[float, float]:
                if expert_self._tele_pinch_eef is None or expert_self._tele_pinch_body is None:
                    return 0.0, 0.0
                arm_p = expert_self.arm.get_site_pose(expert_self.data).pos
                body_p = expert_self.object.get_body_pose(expert_self.data).pos
                rel_now = body_p - arm_p
                rel_init = expert_self._tele_pinch_body - expert_self._tele_pinch_eef
                slip_mm = float(self._np.linalg.norm(rel_now - rel_init) * 1000.0)
                z_sag_mm = float(
                    (
                        (arm_p[2] - expert_self._tele_pinch_eef[2])
                        - (body_p[2] - expert_self._tele_pinch_body[2])
                    )
                    * 1000.0
                )
                return slip_mm, z_sag_mm

            def _sample_telemetry_step(expert_self) -> None:
                bucket = expert_self._tele_peaks.get(expert_self._tele_stage)
                if bucket is None:
                    return
                body = expert_self.object.get_body_pose(expert_self.data)
                tilt_deg = _tilt_deg_from_quat(body.quat)
                slip_mm, z_sag_mm = expert_self._tele_measure_slip()

                g_norm = 0.0
                g_tang = 0.0
                b_force = 0.0
                r_force = 0.0
                ncon = int(expert_self.data.ncon)
                contacts = expert_self.data.contact
                tube_ids = expert_self._tube_geom_ids
                kinds = expert_self._geom_kinds
                mj_cf = expert_self._outer._mujoco.mj_contactForce
                f6 = expert_self._f6
                model = expert_self.model
                data = expert_self.data
                for ci in range(ncon):
                    con = contacts[ci]
                    g1 = int(con.geom1)
                    g2 = int(con.geom2)
                    t1 = g1 in tube_ids
                    t2 = g2 in tube_ids
                    if t1 == t2:
                        continue
                    mj_cf(model, data, ci, f6)
                    fn = abs(float(f6[0]))
                    ft = float(math.hypot(f6[1], f6[2]))
                    kind = kinds[g2 if t1 else g1]
                    if kind == "gripper":
                        g_norm += fn
                        g_tang += ft
                        if expert_self._tele_stage in ("grasp", "lift"):
                            tube_gid = g1 if t1 else g2
                            other_gid = g2 if t1 else g1
                            if other_gid in expert_self._gripper_pad_geom_ids:
                                if tube_gid in expert_self._tube_body_geom_ids:
                                    expert_self._pad_body_hits += 1
                                    if fn > expert_self._pad_body_peak_N:
                                        expert_self._pad_body_peak_N = fn
                                elif tube_gid in expert_self._tube_cap_geom_ids:
                                    expert_self._pad_cap_hits += 1
                                    if fn > expert_self._pad_cap_peak_N:
                                        expert_self._pad_cap_peak_N = fn
                            elif tube_gid in expert_self._tube_cap_geom_ids:
                                expert_self._nonpad_cap_hits += 1
                    elif kind == "barrier":
                        b_force += math.hypot(fn, ft)
                    elif kind == "rack":
                        r_force += math.hypot(fn, ft)

                bucket["samples"] += 1.0
                if g_norm > bucket["peak_gripper_normal_N"]:
                    bucket["peak_gripper_normal_N"] = g_norm
                if g_tang > bucket["peak_gripper_tangent_N"]:
                    bucket["peak_gripper_tangent_N"] = g_tang
                if b_force > bucket["peak_barrier_contact_N"]:
                    bucket["peak_barrier_contact_N"] = b_force
                if r_force > bucket["peak_rack_contact_N"]:
                    bucket["peak_rack_contact_N"] = r_force
                if tilt_deg > bucket["peak_tilt_deg"]:
                    bucket["peak_tilt_deg"] = tilt_deg
                if slip_mm > bucket["max_slip_mm"]:
                    bucket["max_slip_mm"] = slip_mm
                if z_sag_mm > bucket["max_z_sag_mm"]:
                    bucket["max_z_sag_mm"] = z_sag_mm

            def _tele_finalize(expert_self) -> dict[str, Any]:
                peaks = {
                    st: {
                        k: (int(v) if k == "samples" else round(float(v), 3))
                        for k, v in vals.items()
                    }
                    for st, vals in expert_self._tele_peaks.items()
                }
                mode = classify_grasp_contact_mode(
                    expert_self._pad_body_hits,
                    expert_self._pad_cap_hits,
                    pad_body_peak_N=expert_self._pad_body_peak_N,
                    pad_cap_peak_N=expert_self._pad_cap_peak_N,
                )
                scalars = {
                    k: (round(float(v), 3) if isinstance(v, (int, float)) else v)
                    for k, v in expert_self._tele_scalars.items()
                }
                scalars["realized_contact_mode"] = mode
                return {
                    "sample_hz": 50,
                    "scalars": scalars,
                    "stage_peaks": peaks,
                    "contact_summary": {
                        "realized_contact_mode": mode,
                        "pad_body_hits": int(expert_self._pad_body_hits),
                        "pad_cap_hits": int(expert_self._pad_cap_hits),
                        "pad_body_peak_N": round(float(expert_self._pad_body_peak_N), 3),
                        "pad_cap_peak_N": round(float(expert_self._pad_cap_peak_N), 3),
                        "nonpad_cap_hits": int(expert_self._nonpad_cap_hits),
                    },
                }

            def step_and_log(expert_self, info: dict) -> None:
                super().step_and_log(info)
                if expert_self._tele_active:
                    if expert_self._tele_step % 10 == 0:
                        expert_self._sample_telemetry_step()
                        callback = expert_self._outer.replay_frame_callback
                        if callback is not None and expert_self._tele_step % 50 == 0:
                            callback(expert_self.data)
                    expert_self._tele_step += 1

            def _follow_with_planner(
                expert_self,
                planner: Any,
                path: list[Any],
                track_vz: bool = False,
            ) -> float:
                trajectory = planner.jnt_traj(path)
                run_time = trajectory.duration + 0.15
                num_steps = int(run_time / expert_self.dt)
                max_vz = 0.0
                for step in range(num_steps):
                    if step % expert_self.period == 0:
                        ctrl = planner.query(trajectory, step * expert_self.dt)
                        expert_self.data.ctrl[expert_self.arm.act_span] = ctrl
                    expert_self.step_and_log({})
                    if track_vz:
                        vz = abs(float(expert_self.data.qvel[expert_self._tube_z_dof]))
                        if vz > max_vz:
                            max_vz = vz
                return max_vz

            def execute_7d(expert_self, params: SkillParams) -> dict[str, Any]:
                np_mod = self._np
                PoseCls = self._Pose
                ToppCls = self._Topp
                collect_tel = bool(expert_self._outer.collect_telemetry)
                expert_self._tele_reset(active=collect_tel, stage="grasp")
                if collect_tel:
                    expert_self._tele_scalars["grasp_height_zone"] = classify_grasp_height_zone(float(params.grasp_height))

                expert_self.arm.ik.initial_qpos = expert_self.data.qpos[expert_self.arm.jnt_span]
                start_body = expert_self.object.get_body_pose(expert_self.data)
                start_body_pos = start_body.pos.copy()
                start_cap_pos = expert_self.object.get_cap_pose(expert_self.data).pos.copy()
                vanilla_pose = expert_self.object.get_end_effector_pose(expert_self.data)

                target_grasp_z = float(start_body_pos[2]) + float(params.grasp_height)
                pre_z = target_grasp_z + float(params.approach_offset)
                eef_pose = PoseCls(
                    pos=np_mod.array(
                        [start_cap_pos[0], start_cap_pos[1], target_grasp_z],
                        dtype=np_mod.float64,
                    ),
                    quat=vanilla_pose.quat.copy(),
                )
                eef_pre_pose = PoseCls(
                    pos=np_mod.array(
                        [start_cap_pos[0], start_cap_pos[1], pre_z],
                        dtype=np_mod.float64,
                    ),
                    quat=vanilla_pose.quat.copy(),
                )

                lift_v_c, lift_a_c = (2.8, 4.0) if is_hard else (2.2, 2.5)
                ins_v_c, ins_a_c = (2.5, 3.0) if is_hard else (2.0, 2.0)
                lift_planner = ToppCls(
                    dof=expert_self.arm.dof,
                    qc_vel=0.25 + lift_v_c * float(params.lift_speed),
                    qc_acc=0.25 + lift_a_c * float(params.lift_speed),
                    ik=expert_self.arm.ik.solve,
                )
                insert_planner = ToppCls(
                    dof=expert_self.arm.dof,
                    qc_vel=0.20 + ins_v_c * float(params.insert_speed),
                    qc_acc=0.20 + ins_a_c * float(params.insert_speed),
                    ik=expert_self.arm.ik.solve,
                )

                grip_ctrl = float(
                    max(0.0, min(255.0, (0.085 - float(params.grip_width)) / 0.085 * 255.0))
                )
                max_tilt_deg = 0.0

                # ---- STAGE 1: GRASP (approach + close + initial pull) ----
                expert_self.gripper_control(0.0)
                cur_pose = expert_self.arm.get_site_pose(expert_self.data)
                path1 = expert_self.interpolate(cur_pose, eef_pre_pose, 5)
                path2 = expert_self.interpolate(eef_pre_pose, eef_pose, 10)
                expert_self.path_follow(path1)
                expert_self.path_follow(path2)

                arm_app = expert_self.arm.get_site_pose(expert_self.data)
                body_app = expert_self.object.get_body_pose(expert_self.data)
                app_z_err_mm = abs(float(arm_app.pos[2]) - target_grasp_z) * 1000.0
                app_disp_mm = float(np_mod.linalg.norm(body_app.pos - start_body_pos) * 1000.0)
                app_tilt_deg = _tilt_deg_from_quat(body_app.quat)
                max_tilt_deg = max(max_tilt_deg, app_tilt_deg)
                if collect_tel:
                    expert_self._tele_scalars["app_z_err_mm"] = app_z_err_mm
                    expert_self._tele_scalars["app_disp_mm"] = app_disp_mm
                    expert_self._tele_scalars["app_tilt_deg"] = app_tilt_deg

                max_app_disp = 10.0 if is_hard else 12.0
                if app_z_err_mm >= 10.0 or app_disp_mm >= max_app_disp or app_tilt_deg >= 12.0:
                    m_grasp = min(
                        (10.0 - app_z_err_mm) / 10.0,
                        (max_app_disp - app_disp_mm) / max_app_disp,
                        (12.0 - app_tilt_deg) / 12.0,
                    )
                    return {
                        "success": False,
                        "failed_stage": StageName.GRASP,
                        "dropped": False,
                        "collided": True,
                        "max_tilt_deg": max_tilt_deg,
                        "pos_error_m": float(np_mod.linalg.norm(body_app.pos[:2] - expert_self.tube_end_pos[:2])),
                        "stage_margins": {
                            StageName.GRASP: max(-1.0, min(-0.02, m_grasp)),
                            StageName.LIFT: 0.0,
                            StageName.TRANSPORT: 0.0,
                            StageName.INSERT: 0.0,
                        },
                        "telemetry": expert_self._tele_finalize() if collect_tel else None,
                    }

                expert_self.gripper_control(grip_ctrl)
                if collect_tel:
                    expert_self._tele_anchor_pinch()
                    expert_self._tele_stage = "lift"
                cur_pose = expert_self.arm.get_site_pose(expert_self.data)
                grasp_pinch_z = float(cur_pose.pos[2])
                lift_delta = float(params.pre_place_height)
                terminal_pose = PoseCls(
                    pos=cur_pose.pos + np_mod.array([0.0, 0.0, lift_delta]),
                    quat=cur_pose.quat,
                )
                path_lift = expert_self.interpolate(cur_pose, terminal_pose, 20)
                max_lift_vz = expert_self._follow_with_planner(lift_planner, path_lift, track_vz=is_hard)

                arm_lift = expert_self.arm.get_site_pose(expert_self.data)
                body_lift = expert_self.object.get_body_pose(expert_self.data)
                lift_rise_mm = (float(body_lift.pos[2]) - float(start_body_pos[2])) * 1000.0
                lift_tilt_deg = _tilt_deg_from_quat(body_lift.quat)
                max_tilt_deg = max(max_tilt_deg, lift_tilt_deg)
                if collect_tel:
                    expert_self._tele_scalars["lift_rise_mm"] = lift_rise_mm
                    expert_self._tele_scalars["lift_tilt_deg"] = lift_tilt_deg
                    expert_self._tele_scalars["max_lift_vz"] = max_lift_vz
                    expert_self._tele_scalars["lift_in_hand_slip_mm"] = abs(
                        (float(arm_lift.pos[2]) - grasp_pinch_z) * 1000.0 - lift_rise_mm
                    )

                min_lift_grasp = 20.0 if is_hard else 15.0
                if lift_rise_mm < min_lift_grasp:
                    m_grasp = max(-1.0, (lift_rise_mm - min_lift_grasp) / min_lift_grasp)
                    return {
                        "success": False,
                        "failed_stage": StageName.GRASP,
                        "dropped": True,
                        "collided": False,
                        "max_tilt_deg": max_tilt_deg,
                        "pos_error_m": float(np_mod.linalg.norm(body_lift.pos[:2] - expert_self.tube_end_pos[:2])),
                        "stage_margins": {
                            StageName.GRASP: min(-0.02, m_grasp),
                            StageName.LIFT: 0.0,
                            StageName.TRANSPORT: 0.0,
                            StageName.INSERT: 0.0,
                        },
                        "telemetry": expert_self._tele_finalize() if collect_tel else None,
                    }

                m_grasp = min(
                    1.0,
                    (10.0 - app_z_err_mm) / 10.0,
                    (max_app_disp - app_disp_mm) / max_app_disp,
                    max(0.05, (lift_rise_mm - min_lift_grasp) / 30.0),
                )

                # ---- STAGE 2: LIFT CLEARANCE & STABILITY ----
                if is_hard:
                    in_hand_slip_mm = abs((float(arm_lift.pos[2]) - grasp_pinch_z) * 1000.0 - lift_rise_mm)
                    if (
                        in_hand_slip_mm >= 6.0
                        or max_lift_vz >= 0.42
                        or lift_tilt_deg >= 8.0
                        or lift_rise_mm < 62.0
                    ):
                        m_lift = min(
                            (6.0 - in_hand_slip_mm) / 6.0,
                            (0.42 - max_lift_vz) / 0.42,
                            (8.0 - lift_tilt_deg) / 8.0,
                            (lift_rise_mm - 62.0) / 30.0,
                        )
                        return {
                            "success": False,
                            "failed_stage": StageName.LIFT,
                            "dropped": in_hand_slip_mm >= 6.0 or lift_rise_mm < 35.0,
                            "collided": lift_tilt_deg >= 8.0,
                            "max_tilt_deg": max_tilt_deg,
                            "pos_error_m": float(np_mod.linalg.norm(body_lift.pos[:2] - expert_self.tube_end_pos[:2])),
                            "stage_margins": {
                                StageName.GRASP: m_grasp,
                                StageName.LIFT: max(-1.0, min(-0.02, m_lift)),
                                StageName.TRANSPORT: 0.0,
                                StageName.INSERT: 0.0,
                            },
                            "telemetry": expert_self._tele_finalize() if collect_tel else None,
                        }
                    m_lift = min(
                        1.0,
                        (6.0 - in_hand_slip_mm) / 6.0,
                        (0.42 - max_lift_vz) / 0.42,
                        (8.0 - lift_tilt_deg) / 8.0,
                        (lift_rise_mm - 62.0) / 35.0,
                    )
                else:
                    if lift_rise_mm < 62.0 or lift_tilt_deg >= 15.0:
                        m_lift = min((lift_rise_mm - 62.0) / 30.0, (15.0 - lift_tilt_deg) / 15.0)
                        return {
                            "success": False,
                            "failed_stage": StageName.LIFT,
                            "dropped": lift_rise_mm < 35.0,
                            "collided": lift_tilt_deg >= 15.0,
                            "max_tilt_deg": max_tilt_deg,
                            "pos_error_m": float(np_mod.linalg.norm(body_lift.pos[:2] - expert_self.tube_end_pos[:2])),
                            "stage_margins": {
                                StageName.GRASP: m_grasp,
                                StageName.LIFT: max(-1.0, min(-0.02, m_lift)),
                                StageName.TRANSPORT: 0.0,
                                StageName.INSERT: 0.0,
                            },
                            "telemetry": expert_self._tele_finalize() if collect_tel else None,
                        }
                    m_lift = min(1.0, (lift_rise_mm - 62.0) / 35.0, (15.0 - lift_tilt_deg) / 15.0)

                # ---- STAGE 3: TRANSPORT ----
                if collect_tel:
                    expert_self._tele_stage = "transport"
                cur_pose = expert_self.arm.get_site_pose(expert_self.data)
                pre_end_pos = expert_self.tube_end_pos.copy()
                pre_end_pos[2] = cur_pose.pos[2]
                pre_end_pose = PoseCls(pos=pre_end_pos, quat=cur_pose.quat)
                path_trans = expert_self.interpolate(cur_pose, pre_end_pose, 20)
                expert_self._follow_with_planner(lift_planner, path_trans)

                body_trans = expert_self.object.get_body_pose(expert_self.data)
                trans_horiz_mm = float(
                    np_mod.linalg.norm(body_trans.pos[:2] - expert_self.tube_end_pos[:2]) * 1000.0
                )
                trans_z_drop_mm = (float(body_lift.pos[2]) - float(body_trans.pos[2])) * 1000.0
                trans_tilt_deg = _tilt_deg_from_quat(body_trans.quat)
                max_tilt_deg = max(max_tilt_deg, trans_tilt_deg)
                if collect_tel:
                    t_slip, t_sag = expert_self._tele_measure_slip()
                    expert_self._tele_scalars["trans_horiz_err_mm"] = trans_horiz_mm
                    expert_self._tele_scalars["trans_z_drop_mm"] = trans_z_drop_mm
                    expert_self._tele_scalars["trans_tilt_deg"] = trans_tilt_deg
                    expert_self._tele_scalars["trans_end_slip_mm"] = t_slip
                    expert_self._tele_scalars["trans_end_z_sag_mm"] = t_sag

                max_trans_h = 15.0 if is_hard else 22.0
                max_trans_drop = 12.0 if is_hard else 25.0
                max_trans_tilt = 8.0 if is_hard else 15.0
                if (
                    trans_horiz_mm >= max_trans_h
                    or trans_z_drop_mm >= max_trans_drop
                    or trans_tilt_deg >= max_trans_tilt
                ):
                    m_trans = min(
                        (max_trans_h - trans_horiz_mm) / max_trans_h,
                        (max_trans_drop - trans_z_drop_mm) / max_trans_drop,
                        (max_trans_tilt - trans_tilt_deg) / max_trans_tilt,
                    )
                    return {
                        "success": False,
                        "failed_stage": StageName.TRANSPORT,
                        "dropped": trans_z_drop_mm >= max_trans_drop,
                        "collided": trans_horiz_mm >= max_trans_h,
                        "max_tilt_deg": max_tilt_deg,
                        "pos_error_m": trans_horiz_mm / 1000.0,
                        "stage_margins": {
                            StageName.GRASP: m_grasp,
                            StageName.LIFT: m_lift,
                            StageName.TRANSPORT: max(-1.0, min(-0.02, m_trans)),
                            StageName.INSERT: 0.0,
                        },
                        "telemetry": expert_self._tele_finalize() if collect_tel else None,
                    }
                m_trans = min(
                    1.0,
                    (max_trans_h - trans_horiz_mm) / max_trans_h,
                    (max_trans_drop - trans_z_drop_mm) / max_trans_drop,
                    (max_trans_tilt - trans_tilt_deg) / max_trans_tilt,
                )

                # ---- STAGE 4: INSERT & RELEASE ----
                if collect_tel:
                    expert_self._tele_stage = "insert"
                cur_pose = expert_self.arm.get_site_pose(expert_self.data)
                end_pos = cur_pose.pos.copy()
                end_pos[2] = grasp_pinch_z + float(params.release_height)
                end_pose = PoseCls(pos=end_pos, quat=cur_pose.quat)
                path_ins = expert_self.interpolate(pre_end_pose, end_pose, 20)
                max_ins_vz = expert_self._follow_with_planner(insert_planner, path_ins, track_vz=is_hard)

                max_drop_vz = 0.0
                if is_hard:
                    if self.release_gate is not None:
                        release_allowed, correction_vz = self.release_gate(expert_self)
                        max_ins_vz = max(max_ins_vz, correction_vz)
                        if collect_tel:
                            expert_self._tele_scalars["release_gate_blocked"] = not release_allowed
                        if not release_allowed:
                            if collect_tel:
                                expert_self._tele_scalars["max_ins_vz"] = max_ins_vz
                                expert_self._tele_scalars["max_drop_vz"] = 0.0
                            body_held = expert_self.object.get_body_pose(expert_self.data)
                            return {
                                "success": False,
                                "failed_stage": StageName.INSERT,
                                "dropped": False,
                                "collided": False,
                                "max_tilt_deg": max(max_tilt_deg, _tilt_deg_from_quat(body_held.quat)),
                                "pos_error_m": float(np_mod.linalg.norm(
                                    body_held.pos[:2] - expert_self.tube_end_pos[:2]
                                )),
                                "stage_margins": {
                                    StageName.GRASP: m_grasp,
                                    StageName.LIFT: m_lift,
                                    StageName.TRANSPORT: m_trans,
                                    StageName.INSERT: -0.02,
                                },
                                "telemetry": expert_self._tele_finalize() if collect_tel else None,
                            }
                    expert_self.data.ctrl[expert_self.arm.gripper_id] = 0.0
                    for _ in range(200):
                        expert_self.step_and_log({})
                        vz = abs(float(expert_self.data.qvel[expert_self._tube_z_dof]))
                        if vz > max_drop_vz:
                            max_drop_vz = vz
                else:
                    expert_self.gripper_control(0.0)

                cur_pose = expert_self.arm.get_site_pose(expert_self.data)
                ret_pose = PoseCls(
                    pos=cur_pose.pos + np_mod.array([0.0, 0.0, 0.10]),
                    quat=cur_pose.quat,
                )
                path_ret = expert_self.interpolate(cur_pose, ret_pose, 20)
                expert_self.path_follow(path_ret)

                final_body = expert_self.object.get_body_pose(expert_self.data)
                final_horiz_mm = float(
                    np_mod.linalg.norm(final_body.pos[:2] - expert_self.tube_end_pos[:2]) * 1000.0
                )
                final_z = float(final_body.pos[2])
                final_tilt_deg = _tilt_deg_from_quat(final_body.quat)
                max_tilt_deg = max(max_tilt_deg, final_tilt_deg)

                z_dev_mm = abs(final_z - 0.830) * 1000.0
                if collect_tel:
                    expert_self._tele_scalars["final_horiz_err_mm"] = final_horiz_mm
                    expert_self._tele_scalars["final_z_dev_mm"] = z_dev_mm
                    expert_self._tele_scalars["final_tilt_deg"] = final_tilt_deg
                    expert_self._tele_scalars["max_ins_vz"] = max_ins_vz
                    expert_self._tele_scalars["max_drop_vz"] = max_drop_vz
                if is_hard:
                    passed = (
                        bool(expert_self.check())
                        and final_horiz_mm < 4.0
                        and final_tilt_deg < 3.0
                        and max_drop_vz < 0.30
                        and max_ins_vz < 0.42
                    )
                    m_ins_raw = min(
                        (4.0 - final_horiz_mm) / 4.0,
                        (1.0 - z_dev_mm) / 1.0,
                        (3.0 - final_tilt_deg) / 3.0,
                        (0.30 - max_drop_vz) / 0.30,
                        (0.42 - max_ins_vz) / 0.42,
                    )
                else:
                    passed = bool(expert_self.check()) and final_tilt_deg < 5.0
                    m_ins_raw = min(
                        (15.0 - final_horiz_mm) / 15.0,
                        (1.0 - z_dev_mm) / 1.0,
                        (5.0 - final_tilt_deg) / 5.0,
                    )

                if passed:
                    m_ins = max(0.02, min(1.0, m_ins_raw))
                    return {
                        "success": True,
                        "failed_stage": None,
                        "dropped": False,
                        "collided": False,
                        "max_tilt_deg": max_tilt_deg,
                        "pos_error_m": final_horiz_mm / 1000.0,
                        "stage_margins": {
                            StageName.GRASP: m_grasp,
                            StageName.LIFT: m_lift,
                            StageName.TRANSPORT: m_trans,
                            StageName.INSERT: m_ins,
                        },
                        "telemetry": expert_self._tele_finalize() if collect_tel else None,
                    }
                return {
                    "success": False,
                    "failed_stage": StageName.INSERT,
                    "dropped": z_dev_mm > 15.0 or (is_hard and max_drop_vz >= 0.30),
                    "collided": z_dev_mm <= 15.0 and not (is_hard and max_drop_vz >= 0.30),
                    "max_tilt_deg": max_tilt_deg,
                    "pos_error_m": final_horiz_mm / 1000.0,
                    "stage_margins": {
                        StageName.GRASP: m_grasp,
                        StageName.LIFT: m_lift,
                        StageName.TRANSPORT: m_trans,
                        StageName.INSERT: max(-1.0, min(-0.02, m_ins_raw)),
                    },
                    "telemetry": expert_self._tele_finalize() if collect_tel else None,
                }

        spec = tct.Insert.load()
        if self.scene_spec is not None:
            from webar_bbo.virtual_space import camera_basis_to_mujoco_quat

            spec.memory = max(int(getattr(spec, "memory", 0) or 0), 64 * 1024 * 1024)
            probe = tct.Insert(tct.Insert.load())
            probe.reset(seed=self.env_seed)
            sp = [float(v) for v in probe.object.get_body_pose(probe.data).pos]
            ep = [float(v) for v in probe.tube_end_pos]
            del probe
            bar_cfg = self.scene_spec.get("barrier") or {}
            tube_cfg = self.scene_spec.get("tube") or {}
            cam_cfg = self.scene_spec.get("camera") or {}

            bar_enabled = bool(bar_cfg.get("enabled", is_hard))
            bar_h = float(bar_cfg.get("height_m", 0.164 if is_hard else 0.0))
            if bar_enabled or bar_cfg.get("include_cryo_collar") or bar_cfg.get("include_target_collar"):
                _configure_cluttered_wet_spec(
                    spec,
                    mujoco,
                    wall_x=float(bar_cfg.get("x_m", 0.318 if self.env_seed == 0 else 0.300)),
                    source_xy=(sp[0], sp[1]),
                    target_xy=(ep[0], ep[1]),
                    include_target_collar=bool(bar_cfg.get("include_target_collar", self.env_seed == 0 and is_hard)),
                    include_barrier=bar_enabled,
                    barrier_y=float(bar_cfg.get("y_m", 0.0)),
                    barrier_height_m=bar_h,
                    barrier_half_x=float(bar_cfg.get("half_x_m", 0.18)),
                    barrier_half_y=float(bar_cfg.get("half_y_m", 0.012)),
                    barrier_rgba=tuple(float(v) for v in bar_cfg["rgba"]) if "rgba" in bar_cfg else None,
                    include_cryo_collar=bool(bar_cfg.get("include_cryo_collar", is_hard)),
                    barrier_mocap=True,
                )

            if cam_cfg:
                cpos = tuple(float(v) for v in cam_cfg.get("pos_m", (1.2, 0.0, 1.45)))
                clook = tuple(float(v) for v in cam_cfg.get("lookat_m", (0.318, 0.0, 0.90)))
                cam = spec.worldbody.add_camera()
                cam.name = str(cam_cfg.get("name", "webar_studio_cam"))
                cam.pos = list(cpos)
                cam.quat = list(camera_basis_to_mujoco_quat(cpos, clook))
                cam.fovy = float(cam_cfg.get("fovy_deg", 45.0))

            lab_props_cfg = self.scene_spec.get("lab_props") or []
            if lab_props_cfg:
                _attach_autobio_lab_props(spec, mujoco, self.autobio_dir, lab_props_cfg)

            self._expert = Parametric7DExpert(spec)
            self._base_tube_mass_inertia: dict[int, tuple[float, Any]] = {}
            for bname in ("2/centrifuge_50ml_screw_body", "1/centrifuge_50ml_screw_cap"):
                bid = mujoco.mj_name2id(self._expert.model, mujoco.mjtObj.mjOBJ_BODY, bname)
                if bid >= 0:
                    self._base_tube_mass_inertia[bid] = (
                        float(self._expert.model.body_mass[bid]),
                        self._expert.model.body_inertia[bid].copy(),
                    )
            mass_scale = float(tube_cfg.get("mass_scale", 6.0 if is_hard else 1.0))
            friction = float(tube_cfg.get("friction", 0.14 if is_hard else 0.80))
            if is_hard or abs(mass_scale - 1.0) > 1e-6 or abs(friction - 0.80) > 1e-6:
                self.set_tube_physics_in_place(mass_scale=mass_scale, friction=friction)
            if "body_rgba" in tube_cfg or "cap_rgba" in tube_cfg:
                for g in range(self._expert.model.ngeom):
                    bname = (
                        mujoco.mj_id2name(
                            self._expert.model,
                            mujoco.mjtObj.mjOBJ_BODY,
                            int(self._expert.model.geom_bodyid[g]),
                        )
                        or ""
                    )
                    if "body_rgba" in tube_cfg and "centrifuge_50ml_screw_body" in bname:
                        if float(self._expert.model.geom_rgba[g][3]) > 0.0:
                            self._expert.model.geom_rgba[g] = [float(v) for v in tube_cfg["body_rgba"]]
                    elif "cap_rgba" in tube_cfg and "centrifuge_50ml_screw_cap" in bname:
                        if float(self._expert.model.geom_rgba[g][3]) > 0.0:
                            self._expert.model.geom_rgba[g] = [float(v) for v in tube_cfg["cap_rgba"]]

            self.scene_geometry = {
                "table_z_m": 0.830,
                "source_pos_m": sp,
                "target_pos_m": ep,
                "barrier_top_m": (0.828 + bar_h) if bar_enabled else 0.830,
            }
        else:
            if is_hard:
                if self.env_seed == 0:
                    _configure_cluttered_wet_spec(spec, mujoco)
                else:
                    probe = tct.Insert(tct.Insert.load())
                    probe.reset(seed=self.env_seed)
                    sp = probe.object.get_body_pose(probe.data).pos
                    ep = probe.tube_end_pos
                    _configure_cluttered_wet_spec(
                        spec,
                        mujoco,
                        wall_x=0.300,
                        source_xy=(float(sp[0]), float(sp[1])),
                        target_xy=(float(ep[0]), float(ep[1])),
                        include_target_collar=False,
                    )
            self._expert = Parametric7DExpert(spec)
            self._base_tube_mass_inertia = {}
            if is_hard:
                _apply_wet_heavy_tube_physics(self._expert.model, mujoco)

    def close(self) -> None:
        """Break internal expert reference cycles and release MuJoCo resources."""
        expert = getattr(self, "_expert", None)
        if expert is not None:
            if hasattr(expert, "_outer"):
                expert._outer = None
            self._expert = None
        if hasattr(self, "_base_tube_mass_inertia"):
            self._base_tube_mass_inertia = {}
        self.last_telemetry = None
        gc.collect()

    def set_tube_physics_in_place(self, *, mass_scale: float, friction: float) -> None:
        """Update tube mass, inertia, and surface friction in-place on compiled MjModel."""
        model = self._expert.model
        mujoco_mod = self._mujoco
        for bid, (base_m, base_i) in self._base_tube_mass_inertia.items():
            model.body_mass[bid] = float(base_m) * float(mass_scale)
            model.body_inertia[bid] = base_i * float(mass_scale)
        for g in range(model.ngeom):
            bname = mujoco_mod.mj_id2name(model, mujoco_mod.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
            if bname and ("centrifuge_50ml_screw_body" in bname or "centrifuge_50ml_screw_cap" in bname):
                model.geom_priority[g] = 1
                model.geom_friction[g][0] = float(friction)
                model.geom_friction[g][1] = 0.001

    def set_mocap_pose_in_place(
        self,
        body_name: str,
        pos: list[float] | tuple[float, float, float],
        quat_wxyz: list[float] | tuple[float, float, float, float] | None = None,
    ) -> int:
        """Update a mocap body pose on live MjModel, MjData, and keyframes so reset() preserves it."""
        model = self._expert.model
        data = self._expert.data
        mujoco_mod = self._mujoco
        bid = int(mujoco_mod.mj_name2id(model, mujoco_mod.mjtObj.mjOBJ_BODY, body_name))
        if bid < 0:
            return -1
        mid = int(model.body_mocapid[bid])
        if mid < 0:
            return -1
        pos_arr = [float(pos[0]), float(pos[1]), float(pos[2])]
        model.body_pos[bid] = pos_arr
        data.mocap_pos[mid] = pos_arr
        if int(model.nkey) > 0:
            model.key_mpos[:, 3 * mid : 3 * (mid + 1)] = pos_arr
        if quat_wxyz is not None:
            q_arr = [float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])]
            model.body_quat[bid] = q_arr
            data.mocap_quat[mid] = q_arr
            if int(model.nkey) > 0:
                model.key_mquat[:, 4 * mid : 4 * (mid + 1)] = q_arr
        return bid

    def evaluate(
        self,
        ctx: TaskContext,
        params: SkillParams,
        is_verification: bool = False,
    ) -> SkillEvalResult:
        del ctx
        validate_params(params)
        self.last_telemetry = None
        t0 = time.perf_counter()
        self._expert.reset(seed=self.env_seed)

        try:
            out = self._expert.execute_7d(params)
        except Exception as exc:
            margins = {st: 0.0 for st in StageName}
            sim_ms = (time.perf_counter() - t0) * 1000.0
            if self.collect_telemetry:
                self.last_telemetry = {"runtime_error": f"{type(exc).__name__}: {exc}"}
            return SkillEvalResult(
                params=params,
                success=False,
                failed_stage=None,
                dropped=False,
                collided=False,
                max_tilt_rad=0.0,
                pos_error_m=0.0,
                exec_time_sec=float(self._expert.data.time),
                stage_margins=margins,
                objective_score=-2.0,
                sim_ms=sim_ms,
                is_verification=is_verification,
                executed_stages=[],
                runtime_error=f"{type(exc).__name__}: {exc}",
            )

        sim_ms = (time.perf_counter() - t0) * 1000.0
        exec_time_sec = float(self._expert.data.time)
        max_tilt_rad = math.radians(float(out["max_tilt_deg"]))
        pos_error_m = float(out["pos_error_m"])
        margins: dict[StageName, float] = out["stage_margins"]

        if out["success"]:
            obj = 1.0 - 0.03 * exec_time_sec - 1.8 * max_tilt_rad - 30.0 * pos_error_m
        else:
            ordered = (StageName.GRASP, StageName.LIFT, StageName.TRANSPORT, StageName.INSERT)
            fstage = out["failed_stage"]
            fail_idx = ordered.index(fstage) if fstage in ordered else 0
            n_unreached = 3 - fail_idx
            min_exec_margin = min(margins[ordered[i]] for i in range(fail_idx + 1))
            obj = -1.0 + 0.5 * min_exec_margin - 0.1 * n_unreached

        if self.collect_telemetry:
            self.last_telemetry = out.get("telemetry")

        return SkillEvalResult(
            params=params,
            success=bool(out["success"]),
            failed_stage=out["failed_stage"],
            dropped=bool(out["dropped"]),
            collided=bool(out["collided"]),
            max_tilt_rad=max_tilt_rad,
            pos_error_m=pos_error_m,
            exec_time_sec=exec_time_sec,
            stage_margins=margins,
            objective_score=float(obj),
            sim_ms=sim_ms,
            is_verification=is_verification,
            executed_stages=derive_executed_stages(out["failed_stage"]),
            runtime_error=None,
        )


class AutoBioWebARHumanOracle(HumanOracle):
    """WebAR spatial human oracle calibrated to AutoBio oblique pointing and stage-targeted clarifications."""

    def __init__(
        self,
        regime: str = "noisy_oblique",
        seed: int = 0,
        variant: str = "nominal",
    ) -> None:
        if regime not in ("noisy_oblique", "misleading"):
            raise ValueError(f"Unsupported AutoBio oracle regime: {regime}")
        if variant not in ("nominal", "cluttered_wet"):
            raise ValueError(f"Unsupported AutoBio oracle variant: {variant}")
        self.regime = regime
        self.variant = variant
        self._rng = random.Random(seed)

    def _jitter(self, val: float, std: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val + self._rng.gauss(0.0, std)))

    def initial_hints(self, ctx: TaskContext) -> tuple[list[WebARSpatialHint], int, float]:
        del ctx
        if self.variant == "cluttered_wet":
            if self.regime == "noisy_oblique":
                gh = self._jitter(0.112, 0.008, 0.098, 0.125)
                gw = self._jitter(0.017, 0.004, 0.012, 0.026)
                app = self._jitter(0.055, 0.012, 0.035, 0.085)
                lspd = self._jitter(0.16, 0.05, 0.07, 0.32)
                pre = self._jitter(0.190, 0.012, 0.165, 0.215)
                ispd = self._jitter(0.14, 0.05, 0.06, 0.28)
                rel = self._jitter(0.007, 0.003, 0.002, 0.014)
                hints = [
                    WebARSpatialHint(
                        hint_id="hint_grasp_point",
                        hint_kind=HintKind.GRASP_POINT_MARKER,
                        target_stage=StageName.GRASP,
                        target_params=["grasp_height", "grip_width", "approach_offset"],
                        prior_center={"grasp_height": gh, "grip_width": gw, "approach_offset": app},
                        prior_std={"grasp_height": 0.014, "grip_width": 0.006, "approach_offset": 0.020},
                        hard_bounds={"grasp_height": (0.095, 0.128), "grip_width": (0.012, 0.028)},
                        confidence=0.80,
                        transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                        source_utterance="Oblique WebAR click above source cryo-collar on wet heavy barrel",
                    ),
                    WebARSpatialHint(
                        hint_id="hint_lift_caution",
                        hint_kind=HintKind.SPEED_CAUTION_TAG,
                        target_stage=StageName.LIFT,
                        target_params=["lift_speed"],
                        prior_center={"lift_speed": lspd},
                        prior_std={"lift_speed": 0.08},
                        confidence=0.78,
                        transfer_scope=TransferScope.TASK_SPECIFIC,
                        source_utterance="Moderate lift speed for wet heavy centrifuge tube",
                    ),
                    WebARSpatialHint(
                        hint_id="hint_transport_clear",
                        hint_kind=HintKind.AVOID_VOLUME_BOX,
                        target_stage=StageName.TRANSPORT,
                        target_params=["pre_place_height"],
                        prior_center={"pre_place_height": pre},
                        prior_std={"pre_place_height": 0.018},
                        hard_bounds={"pre_place_height": (0.165, 0.220)},
                        confidence=0.84,
                        transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                        source_utterance="Clear tall central biosafety divider wall above 162mm",
                    ),
                    WebARSpatialHint(
                        hint_id="hint_insert_axis",
                        hint_kind=HintKind.INSERTION_AXIS_GUIDE,
                        target_stage=StageName.INSERT,
                        target_params=["insert_speed", "release_height"],
                        prior_center={"insert_speed": ispd, "release_height": rel},
                        prior_std={"insert_speed": 0.07, "release_height": 0.006},
                        hard_bounds={"release_height": (0.002, 0.018)},
                        confidence=0.84,
                        transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                        source_utterance="Slow axial descent through tight funnel collar and low release",
                    ),
                ]
                return hints, 4, 8.5

            # Misleading barrier-clearance hint in cluttered_wet while grasp/lift/insert remain helpful
            hints = [
                WebARSpatialHint(
                    hint_id="hint_grasp_point",
                    hint_kind=HintKind.GRASP_POINT_MARKER,
                    target_stage=StageName.GRASP,
                    target_params=["grasp_height", "grip_width", "approach_offset"],
                    prior_center={"grasp_height": 0.112, "grip_width": 0.016, "approach_offset": 0.055},
                    prior_std={"grasp_height": 0.012, "grip_width": 0.005, "approach_offset": 0.018},
                    hard_bounds={"grasp_height": (0.096, 0.126), "grip_width": (0.012, 0.026)},
                    confidence=0.82,
                    transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                    source_utterance="Click upper barrel above cryo-collar with firm grip",
                ),
                WebARSpatialHint(
                    hint_id="hint_lift_caution",
                    hint_kind=HintKind.SPEED_CAUTION_TAG,
                    target_stage=StageName.LIFT,
                    target_params=["lift_speed"],
                    prior_center={"lift_speed": 0.15},
                    prior_std={"lift_speed": 0.07},
                    confidence=0.80,
                    transfer_scope=TransferScope.TASK_SPECIFIC,
                    source_utterance="Controlled lift speed to avoid wet slip",
                ),
                WebARSpatialHint(
                    hint_id="hint_transport_clear",
                    hint_kind=HintKind.AVOID_VOLUME_BOX,
                    target_stage=StageName.TRANSPORT,
                    target_params=["pre_place_height"],
                    prior_center={"pre_place_height": 0.115},
                    prior_std={"pre_place_height": 0.012},
                    hard_bounds={"pre_place_height": (0.090, 0.135)},
                    confidence=0.85,
                    transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                    source_utterance="Misjudged oblique barrier height below 162mm divider top",
                ),
                WebARSpatialHint(
                    hint_id="hint_insert_axis",
                    hint_kind=HintKind.INSERTION_AXIS_GUIDE,
                    target_stage=StageName.INSERT,
                    target_params=["insert_speed", "release_height"],
                    prior_center={"insert_speed": 0.14, "release_height": 0.006},
                    prior_std={"insert_speed": 0.07, "release_height": 0.005},
                    hard_bounds={"release_height": (0.002, 0.016)},
                    confidence=0.84,
                    transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                    source_utterance="Slow straight insertion into tight target collar",
                ),
            ]
            return hints, 4, 8.5

        if self.regime == "noisy_oblique":
            gh = self._jitter(0.105, 0.010, 0.080, 0.128)
            gw = self._jitter(0.022, 0.005, 0.014, 0.032)
            app = self._jitter(0.065, 0.015, 0.040, 0.100)
            pre = self._jitter(0.110, 0.015, 0.075, 0.150)
            rel = self._jitter(0.006, 0.003, 0.002, 0.015)
            ins_sp = self._jitter(0.18, 0.05, 0.08, 0.30)
            hints = [
                WebARSpatialHint(
                    hint_id="hint_grasp_point",
                    hint_kind=HintKind.GRASP_POINT_MARKER,
                    target_stage=StageName.GRASP,
                    target_params=["grasp_height", "grip_width", "approach_offset"],
                    prior_center={"grasp_height": gh, "grip_width": gw, "approach_offset": app},
                    prior_std={"grasp_height": 0.018, "grip_width": 0.008, "approach_offset": 0.025},
                    hard_bounds={"grasp_height": (0.075, 0.130), "grip_width": (0.012, 0.034)},
                    confidence=0.80,
                    transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                    source_utterance="Oblique WebAR click along exposed barrel below screw cap",
                ),
                WebARSpatialHint(
                    hint_id="hint_transport_clear",
                    hint_kind=HintKind.AVOID_VOLUME_BOX,
                    target_stage=StageName.TRANSPORT,
                    target_params=["pre_place_height"],
                    prior_center={"pre_place_height": pre},
                    prior_std={"pre_place_height": 0.025},
                    hard_bounds={"pre_place_height": (0.070, 0.180)},
                    confidence=0.82,
                    transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                    source_utterance="Clear rack dividers during transport",
                ),
                WebARSpatialHint(
                    hint_id="hint_insert_axis",
                    hint_kind=HintKind.INSERTION_AXIS_GUIDE,
                    target_stage=StageName.INSERT,
                    target_params=["insert_speed", "release_height"],
                    prior_center={"insert_speed": ins_sp, "release_height": rel},
                    prior_std={"insert_speed": 0.08, "release_height": 0.006},
                    hard_bounds={"release_height": (0.002, 0.020)},
                    confidence=0.84,
                    transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                    source_utterance="Lower straight into rack2_r0_c4 and release near base",
                ),
            ]
            return hints, 4, 8.5

        # Misleading prior regime: cap-top click + overly loose grip bounds trap static prior BO
        hints = [
            WebARSpatialHint(
                hint_id="hint_grasp_point",
                hint_kind=HintKind.GRASP_POINT_MARKER,
                target_stage=StageName.GRASP,
                target_params=["grasp_height", "grip_width", "approach_offset"],
                prior_center={"grasp_height": 0.135, "grip_width": 0.044, "approach_offset": 0.040},
                prior_std={"grasp_height": 0.008, "grip_width": 0.006, "approach_offset": 0.015},
                hard_bounds={"grasp_height": (0.129, 0.140), "grip_width": (0.036, 0.052)},
                confidence=0.85,
                transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                source_utterance="Misleading cap-top WebAR click with wide grip offset",
            ),
            WebARSpatialHint(
                hint_id="hint_transport_clear",
                hint_kind=HintKind.AVOID_VOLUME_BOX,
                target_stage=StageName.TRANSPORT,
                target_params=["pre_place_height"],
                prior_center={"pre_place_height": 0.110},
                prior_std={"pre_place_height": 0.022},
                hard_bounds={"pre_place_height": (0.070, 0.180)},
                confidence=0.82,
                transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                source_utterance="Clear rack dividers cleanly",
            ),
            WebARSpatialHint(
                hint_id="hint_insert_axis",
                hint_kind=HintKind.INSERTION_AXIS_GUIDE,
                target_stage=StageName.INSERT,
                target_params=["insert_speed", "release_height"],
                prior_center={"insert_speed": 0.20, "release_height": 0.005},
                prior_std={"insert_speed": 0.08, "release_height": 0.005},
                hard_bounds={"release_height": (0.002, 0.020)},
                confidence=0.84,
                transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                source_utterance="Descend vertically into rack2_r0_c4",
            ),
        ]
        return hints, 4, 8.5

    def answer_query(
        self,
        ctx: TaskContext,
        stage: StageName | None,
        last_result: SkillEvalResult | None,
    ) -> tuple[WebARSpatialHint, int, float]:
        del ctx, last_result
        if self.variant == "cluttered_wet":
            if stage == StageName.GRASP:
                gh = self._jitter(0.112, 0.005, 0.100, 0.124)
                gw = self._jitter(0.015, 0.002, 0.012, 0.022)
                app = self._jitter(0.055, 0.008, 0.040, 0.075)
                return (
                    WebARSpatialHint(
                        hint_id="query_grasp_clarify",
                        hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                        target_stage=StageName.GRASP,
                        target_params=["grasp_height", "grip_width", "approach_offset"],
                        prior_center={"grasp_height": gh, "grip_width": gw, "approach_offset": app},
                        prior_std={"grasp_height": 0.010, "grip_width": 0.004, "approach_offset": 0.015},
                        hard_bounds={"grasp_height": (0.098, 0.126), "grip_width": (0.012, 0.024)},
                        confidence=0.90,
                        transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                        source_utterance="Stage-targeted clarification: grasp above 92mm cryo-collar with firm pinch",
                    ),
                    2,
                    6.0,
                )
            if stage == StageName.LIFT:
                lspd = self._jitter(0.14, 0.03, 0.07, 0.22)
                gw = self._jitter(0.015, 0.002, 0.012, 0.020)
                return (
                    WebARSpatialHint(
                        hint_id="query_lift_clarify",
                        hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                        target_stage=StageName.LIFT,
                        target_params=["lift_speed", "grip_width"],
                        prior_center={"lift_speed": lspd, "grip_width": gw},
                        prior_std={"lift_speed": 0.05, "grip_width": 0.004},
                        hard_bounds={"lift_speed": (0.06, 0.24)},
                        confidence=0.90,
                        transfer_scope=TransferScope.TASK_SPECIFIC,
                        source_utterance="Stage-targeted clarification: slow lift and tighten pinch on wet barrel",
                    ),
                    2,
                    6.0,
                )
            if stage == StageName.TRANSPORT:
                pre = self._jitter(0.192, 0.008, 0.174, 0.214)
                return (
                    WebARSpatialHint(
                        hint_id="query_transport_clarify",
                        hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                        target_stage=StageName.TRANSPORT,
                        target_params=["pre_place_height", "approach_offset"],
                        prior_center={"pre_place_height": pre, "approach_offset": 0.055},
                        prior_std={"pre_place_height": 0.015, "approach_offset": 0.015},
                        hard_bounds={"pre_place_height": (0.172, 0.220)},
                        confidence=0.92,
                        transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                        source_utterance="Stage-targeted clarification: raise transport arc above 162mm biosafety wall",
                    ),
                    2,
                    6.0,
                )
            if stage == StageName.INSERT:
                ispd = self._jitter(0.13, 0.03, 0.06, 0.22)
                rel = self._jitter(0.005, 0.002, 0.002, 0.010)
                return (
                    WebARSpatialHint(
                        hint_id="query_insert_clarify",
                        hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                        target_stage=StageName.INSERT,
                        target_params=["insert_speed", "release_height"],
                        prior_center={"insert_speed": ispd, "release_height": rel},
                        prior_std={"insert_speed": 0.05, "release_height": 0.004},
                        hard_bounds={"release_height": (0.002, 0.012)},
                        confidence=0.90,
                        transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                        source_utterance="Stage-targeted clarification: slower insertion & low release into funnel collar",
                    ),
                    2,
                    6.0,
                )

            gh = self._jitter(0.112, 0.012, 0.080, 0.130)
            gw = self._jitter(0.018, 0.006, 0.012, 0.035)
            lspd = self._jitter(0.18, 0.08, 0.05, 0.45)
            pre = self._jitter(0.185, 0.024, 0.130, 0.220)
            rel = self._jitter(0.009, 0.006, 0.002, 0.030)
            return (
                WebARSpatialHint(
                    hint_id="query_untargeted_feedback",
                    hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                    target_stage=None,
                    target_params=[
                        "grasp_height",
                        "grip_width",
                        "lift_speed",
                        "pre_place_height",
                        "release_height",
                    ],
                    prior_center={
                        "grasp_height": gh,
                        "grip_width": gw,
                        "lift_speed": lspd,
                        "pre_place_height": pre,
                        "release_height": rel,
                    },
                    prior_std={
                        "grasp_height": 0.020,
                        "grip_width": 0.009,
                        "lift_speed": 0.12,
                        "pre_place_height": 0.032,
                        "release_height": 0.010,
                    },
                    confidence=0.80,
                    transfer_scope=TransferScope.TASK_SPECIFIC,
                    source_utterance="Broad unlocalized interactive WebAR correction across full 7D vector",
                ),
                3,
                9.0,
            )

        if stage == StageName.GRASP:
            gh = self._jitter(0.105, 0.006, 0.085, 0.122)
            gw = self._jitter(0.020, 0.003, 0.014, 0.026)
            app = self._jitter(0.065, 0.008, 0.045, 0.090)
            return (
                WebARSpatialHint(
                    hint_id="query_grasp_clarify",
                    hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                    target_stage=StageName.GRASP,
                    target_params=["grasp_height", "grip_width", "approach_offset"],
                    prior_center={"grasp_height": gh, "grip_width": gw, "approach_offset": app},
                    prior_std={"grasp_height": 0.014, "grip_width": 0.005, "approach_offset": 0.018},
                    hard_bounds={"grasp_height": (0.078, 0.128), "grip_width": (0.013, 0.028)},
                    confidence=0.90,
                    transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                    source_utterance="Stage-targeted WebAR clarification: lower to tube barrel & firm pinch",
                ),
                2,
                6.0,
            )
        if stage == StageName.LIFT:
            pre = self._jitter(0.115, 0.010, 0.085, 0.150)
            return (
                WebARSpatialHint(
                    hint_id="query_lift_clarify",
                    hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                    target_stage=StageName.LIFT,
                    target_params=["pre_place_height", "lift_speed"],
                    prior_center={"pre_place_height": pre, "lift_speed": 0.28},
                    prior_std={"pre_place_height": 0.020, "lift_speed": 0.10},
                    hard_bounds={"pre_place_height": (0.075, 0.180)},
                    confidence=0.88,
                    transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                    source_utterance="Raise lift clearance above 54mm rack dividers",
                ),
                2,
                6.0,
            )
        if stage == StageName.TRANSPORT:
            pre = self._jitter(0.115, 0.010, 0.085, 0.155)
            return (
                WebARSpatialHint(
                    hint_id="query_transport_clarify",
                    hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                    target_stage=StageName.TRANSPORT,
                    target_params=["pre_place_height", "approach_offset"],
                    prior_center={"pre_place_height": pre, "approach_offset": 0.065},
                    prior_std={"pre_place_height": 0.020, "approach_offset": 0.020},
                    hard_bounds={"pre_place_height": (0.075, 0.180)},
                    confidence=0.88,
                    transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                    source_utterance="Increase transport clearance above rack",
                ),
                2,
                6.0,
            )
        if stage == StageName.INSERT:
            rel = self._jitter(0.005, 0.002, 0.002, 0.010)
            return (
                WebARSpatialHint(
                    hint_id="query_insert_clarify",
                    hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                    target_stage=StageName.INSERT,
                    target_params=["insert_speed", "release_height"],
                    prior_center={"insert_speed": 0.20, "release_height": rel},
                    prior_std={"insert_speed": 0.08, "release_height": 0.004},
                    hard_bounds={"release_height": (0.002, 0.012)},
                    confidence=0.90,
                    transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                    source_utterance="Lower closer to slot bottom before release",
                ),
                2,
                6.0,
            )

        # Untargeted query for B4 Interactive BO (broad barrel range, higher interaction burden)
        gh = self._jitter(0.105, 0.012, 0.075, 0.128)
        gw = self._jitter(0.022, 0.005, 0.014, 0.032)
        pre = self._jitter(0.110, 0.020, 0.070, 0.160)
        return (
            WebARSpatialHint(
                hint_id="query_untargeted_feedback",
                hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                target_stage=None,
                target_params=["grasp_height", "grip_width", "pre_place_height", "release_height"],
                prior_center={
                    "grasp_height": gh,
                    "grip_width": gw,
                    "pre_place_height": pre,
                    "release_height": 0.006,
                },
                prior_std={
                    "grasp_height": 0.022,
                    "grip_width": 0.008,
                    "pre_place_height": 0.030,
                    "release_height": 0.006,
                },
                confidence=0.80,
                transfer_scope=TransferScope.TASK_SPECIFIC,
                source_utterance="General unlocalized interactive WebAR correction",
            ),
            3,
            9.0,
        )
