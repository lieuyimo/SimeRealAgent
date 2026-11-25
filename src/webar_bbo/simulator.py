"""Deterministic 4-stage physics-parameterized black-box evaluator, 6 tasks, and WebAR human oracle."""

from __future__ import annotations

import math
import random
import time

from webar_bbo.protocol import (
    HintKind,
    HumanOracle,
    PARAM_BOUNDS,
    SkillEvalResult,
    SkillParams,
    StageName,
    TaskContext,
    TransferScope,
    WebARSpatialHint,
    BlackBoxEvaluator,
    derive_executed_stages,
    validate_params,
    validate_task_context,
)


BENCHMARK_TASKS: dict[str, TaskContext] = {
    "standard_transfer": TaskContext(
        task_id="standard_transfer",
        tube_diameter_m=0.024,
        tube_height_m=0.110,
        tube_mass_kg=0.045,
        com_height_m=0.050,
        surface_friction=0.55,
        rack_height_m=0.055,
        slot_clearance_mm=2.5,
        obstacle_height_m=0.080,
        obstacle_lateral_gap_m=0.090,
        rack_offset_xyz=(0.0, 0.0, 0.0),
    ),
    "fragile_slender_tube": TaskContext(
        task_id="fragile_slender_tube",
        tube_diameter_m=0.016,
        tube_height_m=0.100,
        tube_mass_kg=0.030,
        com_height_m=0.048,
        surface_friction=0.45,
        rack_height_m=0.055,
        slot_clearance_mm=2.0,
        obstacle_height_m=0.090,
        obstacle_lateral_gap_m=0.080,
        rack_offset_xyz=(0.0, 0.0, 0.0),
    ),
    "cluttered_transport": TaskContext(
        task_id="cluttered_transport",
        tube_diameter_m=0.024,
        tube_height_m=0.110,
        tube_mass_kg=0.045,
        com_height_m=0.050,
        surface_friction=0.55,
        rack_height_m=0.055,
        slot_clearance_mm=2.2,
        obstacle_height_m=0.145,
        obstacle_lateral_gap_m=0.050,
        rack_offset_xyz=(0.0, 0.0, 0.0),
    ),
    "tight_tolerance_insert": TaskContext(
        task_id="tight_tolerance_insert",
        tube_diameter_m=0.024,
        tube_height_m=0.110,
        tube_mass_kg=0.045,
        com_height_m=0.050,
        surface_friction=0.55,
        rack_height_m=0.055,
        slot_clearance_mm=0.9,
        obstacle_height_m=0.080,
        obstacle_lateral_gap_m=0.090,
        rack_offset_xyz=(0.0, 0.0, 0.0),
    ),
    "shifted_rack_transfer": TaskContext(
        task_id="shifted_rack_transfer",
        tube_diameter_m=0.024,
        tube_height_m=0.110,
        tube_mass_kg=0.045,
        com_height_m=0.050,
        surface_friction=0.55,
        rack_height_m=0.055,
        slot_clearance_mm=2.5,
        obstacle_height_m=0.080,
        obstacle_lateral_gap_m=0.090,
        rack_offset_xyz=(0.12, -0.04, 0.0),
    ),
    "heavy_wet_tube": TaskContext(
        task_id="heavy_wet_tube",
        tube_diameter_m=0.028,
        tube_height_m=0.125,
        tube_mass_kg=0.095,
        com_height_m=0.072,
        surface_friction=0.30,
        rack_height_m=0.055,
        slot_clearance_mm=1.8,
        obstacle_height_m=0.100,
        obstacle_lateral_gap_m=0.085,
        rack_offset_xyz=(0.0, 0.0, 0.0),
    ),
}


def optimal_reference_params(ctx: TaskContext) -> SkillParams:
    """Reference high-margin skill parameters used strictly by HumanOracle and unit tests (NEVER by optimizers)."""
    validate_task_context(ctx)
    clamping_target = 0.0022
    grip_w = max(
        PARAM_BOUNDS["grip_width"][0] + 0.0005,
        min(PARAM_BOUNDS["grip_width"][1] - 0.0005, ctx.tube_diameter_m - clamping_target),
    )
    grasp_h = max(0.32 * ctx.tube_height_m, min(0.75 * ctx.tube_height_m, ctx.com_height_m))
    req_fric_speed = (
        0.65
        * ctx.surface_friction
        * (clamping_target / 0.002)
        / (0.6 + 0.4 * ctx.tube_mass_kg / 0.05)
    )
    lift_v = max(PARAM_BOUNDS["lift_speed"][0] + 0.02, min(0.42, 0.72 * req_fric_speed))
    app_off = max(0.055, min(0.145, 0.055 + max(0.0, ctx.obstacle_height_m - 0.09) * 0.6))
    pre_h = max(0.09, min(0.205, ctx.obstacle_height_m + 0.045))
    max_ins_v = 0.06 + 0.11 * ctx.slot_clearance_mm
    ins_v = max(PARAM_BOUNDS["insert_speed"][0] + 0.015, min(0.35, 0.72 * max_ins_v))
    rel_h = 0.010
    return SkillParams(
        grasp_height=grasp_h,
        approach_offset=app_off,
        grip_width=grip_w,
        lift_speed=lift_v,
        pre_place_height=pre_h,
        insert_speed=ins_v,
        release_height=rel_h,
    ).clamp()


class PhysicsSkillSimulator(BlackBoxEvaluator):
    """Four-stage physics-parameterized black-box simulator with smooth margins and noise."""

    def __init__(self, noise_std: float = 0.003, seed: int = 0) -> None:
        self.noise_std = noise_std
        self._rng = random.Random(seed)

    def evaluate(
        self,
        ctx: TaskContext,
        params: SkillParams,
        is_verification: bool = False,
    ) -> SkillEvalResult:
        t0 = time.perf_counter()
        validate_task_context(ctx)
        p = params.clamp()
        validate_params(p)

        eps_h = self._rng.gauss(0.0, self.noise_std) if self.noise_std > 0 else 0.0
        eps_v = self._rng.gauss(0.0, self.noise_std * 2.0) if self.noise_std > 0 else 0.0

        # Stage 1: GRASP (grip width vs diameter, shaft grasp height, rack rim approach clearance)
        m_grip_loose = ((ctx.tube_diameter_m - 0.0004) - p.grip_width) / 0.004
        m_grip_tight = (p.grip_width - (ctx.tube_diameter_m - 0.0055)) / 0.004
        m_gh_low = (p.grasp_height + eps_h * 0.2 - 0.28 * ctx.tube_height_m) / 0.03
        m_gh_high = (0.80 * ctx.tube_height_m - (p.grasp_height + eps_h * 0.2)) / 0.03
        m_app_grasp = (p.approach_offset - 0.035) / 0.03
        m_grasp = min(m_grip_loose, m_grip_tight, m_gh_low, m_gh_high, m_app_grasp)

        # Stage 2: LIFT (CoM tilt torque + inertial slip)
        clamping = max(0.0002, ctx.tube_diameter_m - p.grip_width)
        lever = abs(p.grasp_height - ctx.com_height_m) / max(0.04, ctx.tube_height_m)
        eff_lift_speed = max(0.02, p.lift_speed + eps_v)
        max_tilt_rad = (
            0.02
            + 0.32 * lever * (eff_lift_speed / 0.30)
            + 0.12
            * (ctx.tube_mass_kg / 0.05)
            * (eff_lift_speed / max(0.15, ctx.surface_friction * 1.2))
            * (0.0018 / clamping)
        )
        tilt_limit = 0.16
        req_fric_speed = (
            0.65
            * ctx.surface_friction
            * (clamping / 0.002)
            / (0.6 + 0.4 * ctx.tube_mass_kg / 0.05)
        )
        m_lift = min(
            (tilt_limit - max_tilt_rad) / 0.16,
            (req_fric_speed - eff_lift_speed) / 0.25,
        )

        # Stage 3: TRANSPORT (obstacle vertical & approach lateral clearance)
        transport_clear = (p.pre_place_height + eps_h * 0.3) - (ctx.obstacle_height_m + 0.025)
        approach_clear = p.approach_offset - (0.030 + max(0.0, ctx.obstacle_height_m - 0.090) * 0.45)
        m_transport = min(transport_clear / 0.05, approach_clear / 0.05)

        # Stage 4: INSERT (slot tolerance speed + release height accuracy)
        max_safe_ins_v = 0.06 + 0.11 * ctx.slot_clearance_mm
        eff_ins_v = max(0.01, p.insert_speed + eps_v * 0.5)
        rel_max = 0.016 + 0.004 * ctx.slot_clearance_mm
        m_insert = min(
            (max_safe_ins_v - eff_ins_v) / 0.15,
            (p.release_height - 0.006) / 0.015,
            (rel_max - p.release_height) / 0.015,
        )

        stage_margins = {
            StageName.GRASP: m_grasp,
            StageName.LIFT: m_lift,
            StageName.TRANSPORT: m_transport,
            StageName.INSERT: m_insert,
        }

        failed_stage: StageName | None = None
        for st in (StageName.GRASP, StageName.LIFT, StageName.TRANSPORT, StageName.INSERT):
            if stage_margins[st] <= 0.0:
                failed_stage = st
                break

        dropped = False
        collided = False
        if failed_stage == StageName.GRASP:
            if m_grip_loose <= 0.0 or m_gh_high <= 0.0:
                dropped = True
            else:
                collided = True
        elif failed_stage == StageName.LIFT:
            dropped = True
        elif failed_stage in (StageName.TRANSPORT, StageName.INSERT):
            if failed_stage == StageName.INSERT and p.release_height > rel_max:
                dropped = True
            else:
                collided = True

        exec_time_sec = (
            0.40
            + 0.12 / max(0.05, p.lift_speed)
            + 0.08 / max(0.02, p.insert_speed)
            + 1.8 * p.approach_offset
            + 1.5 * p.pre_place_height
        )
        pos_error_m = (
            0.0005
            + 0.03 * max(0.0, p.release_height - 0.008)
            + 0.004 * max(0.0, p.insert_speed - 0.10)
        )
        if failed_stage is not None:
            pos_error_m += 0.015

        success = failed_stage is None
        if success:
            objective_score = 1.0 - 0.12 * exec_time_sec - 1.8 * max_tilt_rad - 30.0 * pos_error_m
        else:
            stage_order = [StageName.GRASP, StageName.LIFT, StageName.TRANSPORT, StageName.INSERT]
            unreached = 3 - stage_order.index(failed_stage)
            objective_score = -1.0 + 0.5 * stage_margins[failed_stage] - 0.12 * unreached

        sim_ms = max(0.05, (time.perf_counter() - t0) * 1000.0)
        return SkillEvalResult(
            params=p,
            success=success,
            failed_stage=failed_stage,
            dropped=dropped,
            collided=collided,
            max_tilt_rad=max_tilt_rad,
            pos_error_m=pos_error_m,
            exec_time_sec=exec_time_sec,
            stage_margins=stage_margins,
            objective_score=objective_score,
            sim_ms=sim_ms,
            is_verification=is_verification,
            executed_stages=derive_executed_stages(failed_stage),
            runtime_error=None,
        )


class SimulatedWebARHumanOracle(HumanOracle):
    """Simulated WebAR human operator under 'accurate', 'noisy', or 'misleading' hint regimes."""

    def __init__(self, regime: str = "accurate", seed: int = 0) -> None:
        if regime not in ("accurate", "noisy", "misleading"):
            raise ValueError(f"Unsupported prior regime {regime!r}")
        self.regime = regime
        self._rng = random.Random(seed)
        self._query_counter = 0

    def _jitter(self, val: float, pname: str, scale: float) -> float:
        lo, hi = PARAM_BOUNDS[pname]
        return max(lo, min(hi, val + self._rng.gauss(0.0, scale * (hi - lo))))

    def initial_hints(self, ctx: TaskContext) -> tuple[list[WebARSpatialHint], int, float]:
        ref = optimal_reference_params(ctx)
        hints: list[WebARSpatialHint] = []

        if self.regime == "accurate":
            gh_center = ref.grasp_height
            gw_center = ref.grip_width
            pre_center = ref.pre_place_height
            ins_center = ref.insert_speed
            conf = 0.90
            std_scale = 0.14
        elif self.regime == "noisy":
            gh_center = self._jitter(ref.grasp_height, "grasp_height", 0.08)
            gw_center = self._jitter(ref.grip_width, "grip_width", 0.06)
            pre_center = self._jitter(ref.pre_place_height, "pre_place_height", 0.08)
            ins_center = self._jitter(ref.insert_speed, "insert_speed", 0.08)
            conf = 0.80
            std_scale = 0.22
        else:  # misleading: grasp hint deliberately off into cap-slip / infeasible zone while transport/insert remain noisy-useful
            gh_center = min(PARAM_BOUNDS["grasp_height"][1], 0.92 * ctx.tube_height_m)
            gw_center = min(PARAM_BOUNDS["grip_width"][1], ctx.tube_diameter_m + 0.008)
            pre_center = self._jitter(ref.pre_place_height, "pre_place_height", 0.07)
            ins_center = self._jitter(ref.insert_speed, "insert_speed", 0.07)
            conf = 0.90
            std_scale = 0.16

        hints.append(
            WebARSpatialHint(
                hint_id="hint_grasp_point",
                hint_kind=HintKind.GRASP_POINT_MARKER,
                target_stage=StageName.GRASP,
                target_params=["grasp_height", "grip_width"],
                prior_center={"grasp_height": gh_center, "grip_width": gw_center},
                prior_std={
                    "grasp_height": std_scale * (PARAM_BOUNDS["grasp_height"][1] - PARAM_BOUNDS["grasp_height"][0]),
                    "grip_width": std_scale * (PARAM_BOUNDS["grip_width"][1] - PARAM_BOUNDS["grip_width"][0]),
                },
                hard_bounds={
                    "grasp_height": (
                        max(PARAM_BOUNDS["grasp_height"][0], gh_center - 0.010),
                        min(PARAM_BOUNDS["grasp_height"][1], gh_center + 0.020),
                    )
                }
                if self.regime == "misleading"
                else {},
                confidence=conf,
                transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                source_utterance="AR marker placed on tube shaft and gripper aperture.",
            )
        )
        hints.append(
            WebARSpatialHint(
                hint_id="hint_avoid_box",
                hint_kind=HintKind.AVOID_VOLUME_BOX,
                target_stage=StageName.TRANSPORT,
                target_params=["pre_place_height", "approach_offset"],
                prior_center={
                    "pre_place_height": pre_center,
                    "approach_offset": ref.approach_offset,
                },
                prior_std={
                    "pre_place_height": std_scale * (PARAM_BOUNDS["pre_place_height"][1] - PARAM_BOUNDS["pre_place_height"][0]),
                    "approach_offset": std_scale * (PARAM_BOUNDS["approach_offset"][1] - PARAM_BOUNDS["approach_offset"][0]),
                },
                confidence=conf,
                transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                source_utterance="AR avoid box drawn over intermediate workspace obstacle.",
            )
        )
        hints.append(
            WebARSpatialHint(
                hint_id="hint_insert_axis",
                hint_kind=HintKind.INSERTION_AXIS_GUIDE,
                target_stage=StageName.INSERT,
                target_params=["insert_speed", "release_height"],
                prior_center={
                    "insert_speed": ins_center,
                    "release_height": ref.release_height,
                },
                prior_std={
                    "insert_speed": std_scale * (PARAM_BOUNDS["insert_speed"][1] - PARAM_BOUNDS["insert_speed"][0]),
                    "release_height": std_scale * (PARAM_BOUNDS["release_height"][1] - PARAM_BOUNDS["release_height"][0]),
                },
                confidence=conf,
                transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                source_utterance="AR insertion guide anchored in output rack frame.",
            )
        )
        return hints, 4, 8.5

    def answer_query(
        self,
        ctx: TaskContext,
        stage: StageName | None,
        last_result: SkillEvalResult | None,
    ) -> tuple[WebARSpatialHint, int, float]:
        self._query_counter += 1
        ref = optimal_reference_params(ctx)
        noise = 0.012 if self.regime == "accurate" else 0.016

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
            # Untargeted global Interactive BO query costs more clicks/time and gives broader variance
            target_params = ["grasp_height", "lift_speed", "pre_place_height", "insert_speed"]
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
            hint_id=f"hint_query_{self._query_counter}_{stage.value if stage else 'global'}",
            hint_kind=kind,
            target_stage=stage,
            target_params=target_params,
            prior_center=center,
            prior_std=stds,
            confidence=0.92 if stage is not None else 0.78,
            transfer_scope=scope,
            source_utterance=f"WebAR interactive guidance for stage={stage.value if stage else 'global'}.",
        )
        return hint, clicks, sec
