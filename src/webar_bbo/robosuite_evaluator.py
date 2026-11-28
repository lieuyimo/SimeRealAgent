"""Real robosuite (MuJoCo 3.3.7) 7D NutAssemblyRound external benchmark evaluator & WebAR oracle.

Pure-stdlib top-level imports only so core test discovery stays lightweight when
NumPy, SciPy, or robosuite are absent from minimal Python environments.
"""

from __future__ import annotations

import copy
import math
import random
import time
from typing import Any

from webar_bbo.protocol import (
    PARAM_BOUNDS,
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
)

ROBOSUITE_ROUND_CTX = TaskContext(
    task_id="robosuite_nut_assembly_round_7d",
    tube_diameter_m=0.03175,
    tube_height_m=0.040,
    tube_mass_kg=0.10,
    com_height_m=0.010,
    surface_friction=0.60,
    rack_height_m=0.130,
    slot_clearance_mm=5.0,
    obstacle_height_m=0.130,
    obstacle_lateral_gap_m=0.040,
    rack_offset_xyz=(0.0, 0.0, 0.0),
)

ROBOSUITE_ROUND_REF_PARAMS = SkillParams(
    grasp_height=0.028,
    approach_offset=0.11,
    grip_width=0.018,
    lift_speed=0.18,
    pre_place_height=0.195,
    insert_speed=0.12,
    release_height=0.008,
)


class RobosuiteNutAssemblyEvaluator(BlackBoxEvaluator):
    """Genuine MuJoCo 3.3.7 robosuite Panda NutAssemblyRound 7D black-box evaluator."""

    def __init__(self, env_seed: int = 0, control_freq: int = 20, horizon: int = 800) -> None:
        self.env_seed = int(env_seed)
        self.control_freq = int(control_freq)
        self.horizon = int(horizon)
        self._env: Any = None
        self._np: Any = None
        self._Rotation: Any = None

    def _ensure_env(self) -> None:
        if self._env is not None:
            return
        import numpy as np
        import robosuite
        from robosuite.controllers import load_composite_controller_config
        from scipy.spatial.transform import Rotation

        cfg = load_composite_controller_config(controller="BASIC", robot="Panda")
        right = cfg["body_parts"]["right"]
        right.update(input_type="absolute", input_ref_frame="world")
        cfg["body_parts"] = {"right": right}
        self._env = robosuite.make(
            "NutAssemblyRound",
            robots="Panda",
            controller_configs=cfg,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            control_freq=self.control_freq,
            horizon=self.horizon,
            hard_reset=False,
            initialization_noise=None,
        )
        self._np = np
        self._Rotation = Rotation

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            finally:
                self._env = None

    def _jaw_width(self, gripper: Any) -> float:
        sim_data = self._env.sim.data
        return float(sum(abs(float(sim_data.get_joint_qpos(j))) for j in gripper.joints))

    def _grip_command(self, gripper: Any, target_width_m: float) -> float:
        np = self._np
        jaw_w = self._jaw_width(gripper)
        return float(np.clip((jaw_w - float(target_width_m)) / 0.006, -1.0, 1.0))

    def evaluate(
        self,
        ctx: TaskContext,
        params: SkillParams,
        is_verification: bool = False,
    ) -> SkillEvalResult:
        t0 = time.perf_counter()
        p = params.clamp()
        zero_margins = {st: 0.0 for st in StageName}
        try:
            self._ensure_env()
            np = self._np
            Rotation = self._Rotation
            env = self._env

            np.random.seed(self.env_seed)
            env.reset()

            nut_idx = env.nut_to_id["round"]
            nut = env.nuts[nut_idx]
            robot = env.robots[0]
            nut_body = env.obj_body_id[nut.name]
            peg_body = env.peg2_body_id
            grip_site = robot.eef_site_id["right"]
            gripper = robot.gripper["right"]
            sim_data = env.sim.data

            # Settle robot and nut onto tabletop
            start_pos = sim_data.site_xpos[grip_site].copy()
            start_rot = sim_data.site_xmat[grip_site].reshape(3, 3).copy()
            start_ori = Rotation.from_matrix(start_rot).as_rotvec()
            for _ in range(15):
                env.step(np.r_[start_pos, start_ori, -1.0])

            table_z = float(env.table_offset[2])
            nut_init = sim_data.body_xpos[nut_body].copy()
            handle_init = sim_data.site_xpos[env.object_site_ids[nut_idx]].copy()
            peg_pos = sim_data.body_xpos[peg_body].copy()
            peg_top_z = float(peg_pos[2]) + 0.10

            radial = handle_init - nut_init
            radial[2] = 0.0
            norm_r = float(np.linalg.norm(radial))
            radial = radial / max(1e-6, norm_r)
            tangent = np.cross(np.array([0.0, 0.0, 1.0]), radial)
            rot_a = np.column_stack([tangent, radial, [0.0, 0.0, -1.0]])
            rot_b = np.column_stack([-tangent, -radial, [0.0, 0.0, -1.0]])
            target_rot = rot_a if float(np.trace(start_rot.T @ rot_a)) >= float(np.trace(start_rot.T @ rot_b)) else rot_b
            ori = Rotation.from_matrix(target_rot).as_rotvec()

            max_tilt_rad = 0.0
            step_budget_left = self.horizon - 15

            def step_to(target_pos: Any, grip_val: float, track_tilt: bool = False) -> None:
                nonlocal max_tilt_rad, step_budget_left
                if step_budget_left <= 0:
                    return
                env.step(np.r_[target_pos, ori, float(grip_val)])
                step_budget_left -= 1
                if track_tilt:
                    z_axis = sim_data.body_xmat[nut_body].reshape(3, 3)[:, 2]
                    cos_t = float(np.clip(z_axis[2], -1.0, 1.0))
                    max_tilt_rad = max(max_tilt_rad, math.acos(cos_t))

            # ---- Stage 1: GRASP ----
            z_grasp = table_z + float(p.grasp_height) - 0.010
            z_pre = z_grasp + float(p.approach_offset)
            pre_pos = np.array([handle_init[0], handle_init[1], z_pre], dtype=float)
            grasp_pos = np.array([handle_init[0], handle_init[1], z_grasp], dtype=float)

            for _ in range(35):
                step_to(pre_pos, -1.0)
            for _ in range(40):
                step_to(grasp_pos, -1.0)
            for _ in range(25):
                step_to(grasp_pos, self._grip_command(gripper, p.grip_width))

            grasped = bool(env._check_grasp(gripper=gripper, object_geoms=nut.contact_geoms))
            nut_now = sim_data.body_xpos[nut_body].copy()
            handle_now = sim_data.site_xpos[env.object_site_ids[nut_idx]].copy()
            grip_now = sim_data.site_xpos[grip_site].copy()
            nut_xy_shift = float(np.linalg.norm(nut_now[:2] - nut_init[:2]))
            z_err = abs(float(grip_now[2]) - float(handle_now[2]))

            if grasped and nut_xy_shift < 0.05:
                m_grasp = max(0.05, min(1.0, 0.85 - 8.0 * z_err - 4.0 * nut_xy_shift))
            else:
                wide_pen = 0.20 if float(p.grip_width) >= 0.032 else 0.0
                m_grasp = -min(1.0, max(0.08, 0.25 + 6.0 * z_err + 4.0 * nut_xy_shift + wide_pen))

            stage_margins: dict[StageName, float] = {
                StageName.GRASP: float(m_grasp),
                StageName.LIFT: 0.0,
                StageName.TRANSPORT: 0.0,
                StageName.INSERT: 0.0,
            }
            if m_grasp <= 0.0:
                sim_ms = max(0.1, (time.perf_counter() - t0) * 1000.0)
                pos_err = max(0.02, float(np.linalg.norm(nut_now[:2] - peg_pos[:2])))
                return SkillEvalResult(
                    params=p,
                    success=False,
                    failed_stage=StageName.GRASP,
                    dropped=not grasped,
                    collided=grasped and nut_xy_shift >= 0.05,
                    max_tilt_rad=max_tilt_rad,
                    pos_error_m=pos_err,
                    exec_time_sec=float(sim_data.time),
                    stage_margins=stage_margins,
                    objective_score=-1.0 + 0.5 * m_grasp - 0.12 * 3,
                    sim_ms=sim_ms,
                    is_verification=is_verification,
                    executed_stages=derive_executed_stages(StageName.GRASP),
                    runtime_error=None,
                )

            # ---- Stage 2: LIFT ----
            z_lift = max(table_z + float(p.pre_place_height) + 0.008, table_z + 0.14)
            lift_target = np.array([grasp_pos[0], grasp_pos[1], z_lift], dtype=float)
            p_start = sim_data.site_xpos[grip_site].copy()
            dist_lift = float(np.linalg.norm(lift_target - p_start))
            lift_steps = max(4, min(60, int(math.ceil(dist_lift / (max(0.05, float(p.lift_speed)) / self.control_freq)))))
            for idx in range(1, lift_steps + 1):
                alpha = idx / lift_steps
                step_to((1.0 - alpha) * p_start + alpha * lift_target, self._grip_command(gripper, p.grip_width), track_tilt=True)
            for _ in range(30):
                step_to(lift_target, self._grip_command(gripper, p.grip_width), track_tilt=True)

            still_grasped = bool(env._check_grasp(gripper=gripper, object_geoms=nut.contact_geoms))
            nut_now = sim_data.body_xpos[nut_body].copy()
            rise_m = float(nut_now[2] - nut_init[2])
            if still_grasped and rise_m >= 0.06:
                m_lift = min(1.0, max(0.04, (rise_m - 0.06) * 6.0))
            else:
                drop_pen = 0.25 if not still_grasped else 0.0
                m_lift = -min(1.0, max(0.10, abs(0.06 - rise_m) * 6.0 + drop_pen))
            stage_margins[StageName.LIFT] = float(m_lift)

            if m_lift <= 0.0:
                sim_ms = max(0.1, (time.perf_counter() - t0) * 1000.0)
                pos_err = max(0.02, float(np.linalg.norm(nut_now[:2] - peg_pos[:2])))
                return SkillEvalResult(
                    params=p,
                    success=False,
                    failed_stage=StageName.LIFT,
                    dropped=not still_grasped,
                    collided=still_grasped,
                    max_tilt_rad=max_tilt_rad,
                    pos_error_m=pos_err,
                    exec_time_sec=float(sim_data.time),
                    stage_margins=stage_margins,
                    objective_score=-1.0 + 0.5 * m_lift - 0.12 * 2,
                    sim_ms=sim_ms,
                    is_verification=is_verification,
                    executed_stages=derive_executed_stages(StageName.LIFT),
                    runtime_error=None,
                )

            # ---- Stage 3: TRANSPORT ----
            offset = sim_data.site_xpos[grip_site].copy() - sim_data.body_xpos[nut_body].copy()
            hover = np.array(
                [
                    peg_pos[0] + offset[0],
                    peg_pos[1] + offset[1],
                    table_z + float(p.pre_place_height) + float(offset[2]),
                ],
                dtype=float,
            )
            min_peg_clear = 1.0
            for idx in range(1, 66):
                step_to(hover, self._grip_command(gripper, p.grip_width), track_tilt=True)
                n_cur = sim_data.body_xpos[nut_body]
                xy_peg = float(np.linalg.norm(n_cur[:2] - peg_pos[:2]))
                if xy_peg < 0.070:
                    min_peg_clear = min(min_peg_clear, float(n_cur[2]) - peg_top_z)

            still_grasped = bool(env._check_grasp(gripper=gripper, object_geoms=nut.contact_geoms))
            nut_now = sim_data.body_xpos[nut_body].copy()
            xy_err = float(np.linalg.norm(nut_now[:2] - peg_pos[:2]))
            clear_over_peg = float(nut_now[2]) - (peg_top_z - 0.015)

            if still_grasped and xy_err < 0.035 and clear_over_peg > 0.0:
                m_transport = max(0.03, min(1.0, min((0.035 - xy_err) * 15.0, clear_over_peg * 10.0)))
            else:
                miss_xy = max(0.0, xy_err - 0.035) * 8.0
                low_pen = max(0.0, -clear_over_peg) * 10.0
                drop_pen = 0.25 if not still_grasped else 0.0
                m_transport = -min(1.0, max(0.08, 0.15 + miss_xy + low_pen + drop_pen))
            stage_margins[StageName.TRANSPORT] = float(m_transport)

            if m_transport <= 0.0:
                sim_ms = max(0.1, (time.perf_counter() - t0) * 1000.0)
                return SkillEvalResult(
                    params=p,
                    success=False,
                    failed_stage=StageName.TRANSPORT,
                    dropped=not still_grasped,
                    collided=still_grasped and (clear_over_peg <= 0.0 or min_peg_clear < 0.0),
                    max_tilt_rad=max_tilt_rad,
                    pos_error_m=max(0.015, xy_err),
                    exec_time_sec=float(sim_data.time),
                    stage_margins=stage_margins,
                    objective_score=-1.0 + 0.5 * m_transport - 0.12 * 1,
                    sim_ms=sim_ms,
                    is_verification=is_verification,
                    executed_stages=derive_executed_stages(StageName.TRANSPORT),
                    runtime_error=None,
                )

            # ---- Stage 4: INSERT ----
            offset_ins = sim_data.site_xpos[grip_site].copy() - sim_data.body_xpos[nut_body].copy()
            place = np.array(
                [
                    peg_pos[0] + offset_ins[0],
                    peg_pos[1] + offset_ins[1],
                    float(nut_init[2]) + float(p.release_height) + float(offset_ins[2]),
                ],
                dtype=float,
            )
            p_start = sim_data.site_xpos[grip_site].copy()
            # Keep the command centered over the peg throughout the descent.
            # Interpolating from the lagging measured XY cuts across the peg top.
            dist_ins = abs(float(place[2] - p_start[2]))
            ins_steps = max(5, min(70, int(math.ceil(dist_ins / (max(0.05, float(p.insert_speed)) / self.control_freq)))))
            target = place.copy()
            for idx in range(1, ins_steps + 1):
                alpha = idx / ins_steps
                target[2] = (1.0 - alpha) * p_start[2] + alpha * place[2]
                step_to(target, self._grip_command(gripper, p.grip_width), track_tilt=True)
            for _ in range(45):
                step_to(place, self._grip_command(gripper, p.grip_width), track_tilt=True)
            for _ in range(20):
                step_to(place, -1.0, track_tilt=True)
            for _ in range(35):
                step_to(hover, -1.0, track_tilt=True)

            placed = bool(env._check_success())
            released = not bool(env._check_grasp(gripper=gripper, object_geoms=nut.contact_geoms))
            success = placed and released
            nut_final = sim_data.body_xpos[nut_body].copy()
            xy_final = float(np.linalg.norm(nut_final[:2] - peg_pos[:2]))
            z_final_err = abs(float(nut_final[2]) - float(nut_init[2]))
            pos_error_m = xy_final + 0.5 * z_final_err

            if success:
                m_insert = max(0.05, min(1.0, 0.85 - 10.0 * pos_error_m))
                exec_sec = float(sim_data.time)
                obj = max(0.05, 1.0 - 0.02 * exec_sec - 0.25 * max_tilt_rad - 15.0 * pos_error_m)
                failed_stage = None
            else:
                m_insert = -min(1.0, max(0.08, 0.25 + 8.0 * xy_final + 4.0 * z_final_err))
                exec_sec = float(sim_data.time)
                obj = -1.0 + 0.5 * m_insert
                failed_stage = StageName.INSERT

            stage_margins[StageName.INSERT] = float(m_insert)
            sim_ms = max(0.1, (time.perf_counter() - t0) * 1000.0)
            return SkillEvalResult(
                params=p,
                success=success,
                failed_stage=failed_stage,
                dropped=not success and released and not placed,
                collided=not success and not released,
                max_tilt_rad=max_tilt_rad,
                pos_error_m=pos_error_m,
                exec_time_sec=exec_sec,
                stage_margins=stage_margins,
                objective_score=float(obj),
                sim_ms=sim_ms,
                is_verification=is_verification,
                executed_stages=derive_executed_stages(failed_stage),
                runtime_error=None,
            )
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            sim_ms = max(0.1, (time.perf_counter() - t0) * 1000.0)
            return SkillEvalResult(
                params=p,
                success=False,
                failed_stage=StageName.GRASP,
                dropped=False,
                collided=False,
                max_tilt_rad=0.0,
                pos_error_m=0.10,
                exec_time_sec=0.0,
                stage_margins=zero_margins,
                objective_score=-2.0,
                sim_ms=sim_ms,
                is_verification=is_verification,
                executed_stages=[],
                runtime_error=f"{type(exc).__name__}: {exc}",
            )


class RobosuiteWebAROracle(HumanOracle):
    """WebAR spatial hint & interactive stage oracle for NutAssemblyRound."""

    def __init__(self, regime: str = "noisy", seed: int = 0) -> None:
        if regime not in ("noisy", "misleading"):
            raise ValueError(f"Unsupported robosuite prior regime {regime!r}")
        self.regime = regime
        self._rng = random.Random(seed)
        self._query_counter = 0

    def _jitter(self, val: float, pname: str, scale: float) -> float:
        lo, hi = PARAM_BOUNDS[pname]
        return max(lo, min(hi, float(val) + self._rng.gauss(0.0, scale * (hi - lo))))

    def initial_hints(self, ctx: TaskContext) -> tuple[list[WebARSpatialHint], int, float]:
        ref = ROBOSUITE_ROUND_REF_PARAMS
        hints: list[WebARSpatialHint] = []

        if self.regime == "noisy":
            gh_center = self._jitter(ref.grasp_height, "grasp_height", 0.08)
            gw_center = self._jitter(ref.grip_width, "grip_width", 0.06)
            pre_center = self._jitter(ref.pre_place_height, "pre_place_height", 0.08)
            ins_center = self._jitter(ref.insert_speed, "insert_speed", 0.08)
            conf = 0.80
            std_scale = 0.22
            hard_bounds: dict[str, tuple[float, float]] = {}
            grasp_uttr = "Noisy AR marker near nut handle and Panda gripper width."
        else:
            gh_center = self._jitter(0.088, "grasp_height", 0.03)
            gw_center = self._jitter(0.044, "grip_width", 0.03)
            pre_center = self._jitter(ref.pre_place_height, "pre_place_height", 0.07)
            ins_center = self._jitter(ref.insert_speed, "insert_speed", 0.07)
            conf = 0.90
            std_scale = 0.16
            hard_bounds = {"grasp_height": (0.072, 0.110)}
            grasp_uttr = "Misaligned high AR click above nut handle with wide grip hint."

        hints.append(
            WebARSpatialHint(
                hint_id="rs_hint_grasp_point",
                hint_kind=HintKind.GRASP_POINT_MARKER,
                target_stage=StageName.GRASP,
                target_params=["grasp_height", "grip_width"],
                prior_center={"grasp_height": gh_center, "grip_width": gw_center},
                prior_std={
                    "grasp_height": std_scale * (PARAM_BOUNDS["grasp_height"][1] - PARAM_BOUNDS["grasp_height"][0]),
                    "grip_width": std_scale * (PARAM_BOUNDS["grip_width"][1] - PARAM_BOUNDS["grip_width"][0]),
                },
                hard_bounds=hard_bounds,
                confidence=conf,
                transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                source_utterance=grasp_uttr,
            )
        )
        hints.append(
            WebARSpatialHint(
                hint_id="rs_hint_avoid_peg",
                hint_kind=HintKind.AVOID_VOLUME_BOX,
                target_stage=StageName.TRANSPORT,
                target_params=["pre_place_height", "approach_offset"],
                prior_center={"pre_place_height": pre_center, "approach_offset": ref.approach_offset},
                prior_std={
                    "pre_place_height": std_scale * (PARAM_BOUNDS["pre_place_height"][1] - PARAM_BOUNDS["pre_place_height"][0]),
                    "approach_offset": std_scale * (PARAM_BOUNDS["approach_offset"][1] - PARAM_BOUNDS["approach_offset"][0]),
                },
                confidence=conf,
                transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                source_utterance="AR clearance box drawn above vertical peg2.",
            )
        )
        hints.append(
            WebARSpatialHint(
                hint_id="rs_hint_insert_axis",
                hint_kind=HintKind.INSERTION_AXIS_GUIDE,
                target_stage=StageName.INSERT,
                target_params=["insert_speed", "release_height"],
                prior_center={"insert_speed": ins_center, "release_height": ref.release_height},
                prior_std={
                    "insert_speed": std_scale * (PARAM_BOUNDS["insert_speed"][1] - PARAM_BOUNDS["insert_speed"][0]),
                    "release_height": std_scale * (PARAM_BOUNDS["release_height"][1] - PARAM_BOUNDS["release_height"][0]),
                },
                confidence=conf,
                transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                source_utterance="AR insertion guide aligned along peg2 vertical axis.",
            )
        )
        return copy.deepcopy(hints), 4, 8.5

    def answer_query(
        self,
        ctx: TaskContext,
        stage: StageName | None,
        last_result: SkillEvalResult | None,
    ) -> tuple[WebARSpatialHint, int, float]:
        self._query_counter += 1
        ref = ROBOSUITE_ROUND_REF_PARAMS
        noise = 0.018

        if stage == StageName.GRASP:
            target_params = ["grasp_height", "grip_width", "approach_offset"]
            scope = TransferScope.OBJECT_GEOMETRY_DEPENDENT
            kind = HintKind.GRASP_POINT_MARKER
            clicks, sec = 2, 4.0
        elif stage == StageName.LIFT:
            target_params = ["lift_speed", "grasp_height", "grip_width"]
            scope = TransferScope.OBJECT_GEOMETRY_DEPENDENT
            kind = HintKind.SPEED_CAUTION_TAG
            clicks, sec = 1, 3.0
        elif stage == StageName.TRANSPORT:
            target_params = ["pre_place_height", "approach_offset"]
            scope = TransferScope.CLEARANCE_DEPENDENT
            kind = HintKind.AVOID_VOLUME_BOX
            clicks, sec = 2, 4.0
        elif stage == StageName.INSERT:
            target_params = ["insert_speed", "release_height", "pre_place_height"]
            scope = TransferScope.CLEARANCE_DEPENDENT
            kind = HintKind.INSERTION_AXIS_GUIDE
            clicks, sec = 2, 4.0
        else:
            target_params = ["grasp_height", "grip_width", "pre_place_height", "insert_speed"]
            scope = TransferScope.TASK_SPECIFIC
            kind = HintKind.STAGE_CORRECTION_FEEDBACK
            clicks, sec = 3, 7.5
            noise = 0.08

        center: dict[str, float] = {}
        stds: dict[str, float] = {}
        for pname in target_params:
            lo, hi = PARAM_BOUNDS[pname]
            center[pname] = self._jitter(float(getattr(ref, pname)), pname, noise)
            stds[pname] = 0.14 * (hi - lo)

        hint = WebARSpatialHint(
            hint_id=f"rs_query_{self._query_counter}_{stage.value if stage else 'global'}",
            hint_kind=kind,
            target_stage=stage,
            target_params=target_params,
            prior_center=center,
            prior_std=stds,
            confidence=0.92 if stage is not None else 0.78,
            transfer_scope=scope,
            source_utterance=f"WebAR clarification for robosuite stage={stage.value if stage else 'global'}.",
        )
        return hint, clicks, sec
