"""Seven-coordinate optimizer adapter for AutoBio thermal-cycler lid closure."""

from __future__ import annotations

from contextlib import chdir
from pathlib import Path
import random
import sys
from time import perf_counter

from webar_bbo.protocol import (
    PARAM_BOUNDS, PARAM_NAMES, STAGE_PARAM_SUBSPACE, BlackBoxEvaluator, HintKind, HumanOracle,
    SkillEvalResult, SkillParams, StageName, TaskContext, TransferScope, WebARSpatialHint, validate_params,
)


LID_CONTEXT = TaskContext("autobio_thermal_cycler_close_7d", 0.032, 0.080, 0.1, 0.040, 0.5, 0.15, 5.0, 0.08, 0.02)
LID_REFERENCE = SkillParams(0.08, 0.04, 0.018, 0.20, 0.12, 0.20, 0.024)


class AutoBioLidEvaluator(BlackBoxEvaluator):
    """Parameterized upstream Cartesian paths with observed contact and hinge outcomes.

    SkillParams is the optimizer's seven-coordinate interface. Its coordinates
    drive lever-grasp Z offset, lever approach distance, gripper close command,
    lid-swing speed, knob approach clearance, knob-turn speed, and retreat height.
    """

    def __init__(self, autobio_dir: Path, seed: int) -> None:
        self.seed = seed
        directory = autobio_dir.resolve()
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
        with chdir(directory):
            import mujoco
            import numpy as np
            from mani_thermal_cycler import Pose, ThermalCyclerManipulate, Topp

            self.expert = ThermalCyclerManipulate.Expert(ThermalCyclerManipulate.load())
        self.np = np
        self.pose = Pose
        self.planner_type = Topp
        model = self.expert.model
        self.pad_ids = [
            {model.geom(f"/ur:2f85:{side}_pad{n}").id for n in (1, 2)}
            for side in ("left", "right")
        ]
        lever_body = self.expert.instrument.name2id(mujoco.mjtObj.mjOBJ_BODY, "lid-lever")
        self.lever_ids = {
            gid for gid in range(model.ngeom)
            if model.geom_bodyid[gid] == lever_body and (model.geom_contype[gid] or model.geom_conaffinity[gid])
        }
        if not self.lever_ids:
            raise ValueError("Thermal cycler has no collision geoms on its lever")
        self.last_measurements: dict[str, float | bool] = {}

    def _pad_contact(self) -> bool:
        contacts = self.expert.data.contact
        return all(
            any((int(c.geom1) in pads and int(c.geom2) in self.lever_ids)
                or (int(c.geom2) in pads and int(c.geom1) in self.lever_ids) for c in contacts)
            for pads in self.pad_ids
        )

    def _follow_at_speed(self, path, velocity: float) -> None:
        default_planner = self.expert.planner
        self.expert.planner = self.planner_type(6, velocity, 1.0, ik=self.expert.arm.ik.solve)
        try:
            self.expert.path_follow(path)
        finally:
            self.expert.planner = default_planner

    def evaluate(self, ctx: TaskContext, params: SkillParams, is_verification: bool = False) -> SkillEvalResult:
        if ctx.task_id != LID_CONTEXT.task_id:
            raise ValueError(f"Unsupported task context {ctx.task_id}")
        validate_params(params)
        t0 = perf_counter()
        expert = self.expert
        expert.reset(self.seed)
        expert.arm.ik.initial_qpos = expert.data.qpos[expert.arm.jnt_span].copy()
        margins = {stage: 0.0 for stage in StageName}
        executed = []
        self.last_measurements = {}
        failed = StageName.GRASP
        try:
            for stage, margin in self._execute(params):
                executed.append(stage)
                margins[stage] = margin
                failed = stage if margin <= 0.0 else None
                if failed is not None:
                    break
        except RuntimeError as exc:
            return SkillEvalResult(
                params, False, None, False, False, 0.0, 0.0, float(expert.data.time),
                margins, -2.0, (perf_counter() - t0) * 1000.0,
                is_verification=is_verification, executed_stages=[], runtime_error=str(exc),
            )
        sim_sec = float(expert.data.time)
        success = failed is None and len(executed) == len(StageName)
        objective = (1.0 - 0.02 * sim_sec) if success else -1.0 + margins[failed] - 0.12 * (len(StageName) - len(executed))
        return SkillEvalResult(
            params, success, failed, False, False, 0.0, float(self.last_measurements.get("knob_approach_error_m", 0.0)),
            sim_sec, margins, objective, (perf_counter() - t0) * 1000.0,
            is_verification=is_verification, executed_stages=executed,
        )

    def _execute(self, p: SkillParams):
        expert, np = self.expert, self.np
        instrument, data = expert.instrument, expert.data
        offset_z = 0.75 * (p.grasp_height - LID_REFERENCE.grasp_height)
        detach = instrument.get_eef_pose(data, loc="lever", mode="1/detach")
        grip = instrument.get_eef_pose(data, loc="lever", mode="1/grip")
        detach_offset = (detach.pos - grip.pos) * (p.approach_offset / LID_REFERENCE.approach_offset)
        bias = np.array([0.0, 0.0, offset_z])
        knob_start_angle = float(data.qpos[instrument.lid_force_knob_qposadr])

        try:
            approach = self.pose(grip.pos + detach_offset + bias, detach.quat)
            path = expert.interpolate2(expert.arm.get_site_pose(data), approach, num_steps=10)
            expert.path_follow(path)
            target = instrument.get_eef_pose(data, loc="lever", mode="1/grip")
            expert.move_to(self.pose(target.pos + bias, target.quat), num_steps=2)
            # Wider commands close the coupled Robotiq fingers less.
            grip_control = float(np.clip(240.0 - 2250.0 * (p.grip_width - LID_REFERENCE.grip_width), 0.0, 255.0))
            expert.gripper_control(grip_control)
        except AssertionError:
            self.last_measurements["waypoint_ik_failed"] = True
            yield StageName.GRASP, -1.0
            return
        grasped = self._pad_contact()
        self.last_measurements["lever_bilateral_pad_contact"] = grasped
        yield StageName.GRASP, 0.6 if grasped else -0.6

        path = instrument.lever_path(data, mode="1/close")
        try:
            self._follow_at_speed(path[:-1], 1.5 * p.lift_speed / LID_REFERENCE.lift_speed)
            expert.gripper_control(0)
            expert.move_to(path[-1], num_steps=5)
        except AssertionError:
            self.last_measurements["waypoint_ik_failed"] = True
            yield StageName.LIFT, -1.0
            return
        lid_err = abs(float(data.qpos[instrument.lid_qposadr]) - float(instrument.lid_jntlimit[0]))
        self.last_measurements["lid_error_after_swing_rad"] = lid_err
        yield StageName.LIFT, max(-1.0, min(1.0, (0.025 - lid_err) * 25.0))

        detach = instrument.get_eef_pose(data, loc="knob", mode="detach")
        grip = instrument.get_eef_pose(data, loc="knob", mode="grip")
        clear = (detach.pos - grip.pos) * (p.pre_place_height / LID_REFERENCE.pre_place_height)
        try:
            expert.move_to(self.pose(grip.pos + clear, detach.quat), 5)
            expert.move_to(grip, 3)
        except AssertionError:
            self.last_measurements["waypoint_ik_failed"] = True
            yield StageName.TRANSPORT, -1.0
            return
        err = float(np.linalg.norm(expert.arm.get_site_pose(data).pos - grip.pos))
        self.last_measurements["knob_approach_error_m"] = err
        yield StageName.TRANSPORT, max(-1.0, min(1.0, (0.018 - err) * 35.0))

        try:
            expert.gripper_control(240)
            goal = instrument.knob_path(data, mode="tighten")[1]
            twist = expert.interpolate(expert.arm.get_site_pose(data), goal, 5)
            self._follow_at_speed(twist, 1.5 * p.insert_speed / LID_REFERENCE.insert_speed)
            expert.gripper_control(100)
            detach = instrument.get_eef_pose(data, loc="knob", mode="detach")
            up = np.array([0.0, 0.0, p.release_height - LID_REFERENCE.release_height])
            expert.move_to(self.pose(detach.pos + up, detach.quat), 5)
        except AssertionError:
            self.last_measurements["waypoint_ik_failed"] = True
            yield StageName.INSERT, -1.0
            return
        closed = bool(expert.check())
        turned = abs(float(data.qpos[instrument.lid_force_knob_qposadr]) - knob_start_angle)
        self.last_measurements.update(lid_latched=closed, knob_rotation_rad=turned)
        # Require the final knob operation as well as the upstream lid/lever check.
        yield StageName.INSERT, max(-1.0, min(1.0, turned - 1.0)) if closed else -0.5


class AutoBioLidOracle(HumanOracle):
    """Scripted priors and corrections around the shared reference control vector."""

    def __init__(self, regime: str, seed: int) -> None:
        self.regime = regime
        self.rng = random.Random(seed)
        self.query_count = 0

    def _hint(self, hint_id, stage, names, values, noise, confidence, bounds=None):
        center = {}
        std = {}
        for name in names:
            lo, hi = PARAM_BOUNDS[name]
            center[name] = max(lo, min(hi, values[name] + self.rng.gauss(0, noise * (hi - lo))))
            std[name] = 0.14 * (hi - lo)
        return WebARSpatialHint(
            hint_id=hint_id, hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK, target_stage=stage,
            target_params=list(names), prior_center=center, prior_std=std, hard_bounds=bounds or {},
            confidence=confidence, transfer_scope=TransferScope.TASK_SPECIFIC,
            source_utterance="Scripted correction to the AutoBio lid controller parameters.",
        )

    def initial_hints(self, ctx: TaskContext) -> tuple[list[WebARSpatialHint], int, float]:
        values = LID_REFERENCE.to_dict()
        bounds = {}
        confidence = 0.80
        if self.regime == "misleading":
            values.update(grasp_height=0.132, grip_width=0.048)
            bounds = {"grasp_height": (0.122, 0.14)}
            confidence = 0.90
        hint = self._hint("lid_initial", None, PARAM_NAMES, values, 0.035, confidence, bounds)
        return [hint], 4, 8.5

    def answer_query(self, ctx: TaskContext, stage: StageName | None, last_result: SkillEvalResult | None):
        self.query_count += 1
        names = STAGE_PARAM_SUBSPACE[stage] if stage is not None else PARAM_NAMES
        hint = self._hint(f"lid_query_{self.query_count}", stage, names, LID_REFERENCE.to_dict(), 0.025, 0.92)
        return hint, 2 if stage is not None else 3, 4.0 if stage is not None else 7.5
