"""Three-method 2x2 paired recovery benchmark in real AutoBio MuJoCo 3.3.0 (and simulator tests).

Compares STATIC_PRIOR_BO, FIXED_ORDER_RECOVERY ([REPICK, REALIGN]), and
DUAL_EVIDENCE_SCHEDULER (E_ground vs. E_util gated REALIGN vs. REPICK) across
4 crossed conditions (2 mapping accuracy x 2 suggestion quality) and 3 simulation
settings (nominal_s0, cluttered_wet_s0, cluttered_wet_s1) under matched Stage-GP BO,
verification interface, and finite budgets (B=12, H=2 => max 432 rollouts).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from enum import Enum
import json
import multiprocessing
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from webar_bbo import (  # noqa: E402
    AUTOBIO_7D_TASK_CONTEXT,
    AUTOBIO_HARD_7D_TASK_CONTEXT,
    AgentActionType,
    BlackBoxEvaluator,
    GaussianProcessRBF,
    HintKind,
    PARAM_BOUNDS,
    PARAM_NAMES,
    STAGE_PARAM_SUBSPACE,
    SkillEvalResult,
    SkillParams,
    StageName,
    TaskContext,
    TransferScope,
    WebARSpatialHint,
    compile_webar_hints_to_prior,
    expected_improvement,
    norm_cdf,
    prior_weight_at_point,
    sample_candidates,
    update_hint_reliabilities,
)


AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"

CONDITIONS: tuple[tuple[str, bool, bool], ...] = (
    ("C1_acc_good", False, True),
    ("C2_acc_bad", False, False),
    ("C3_drift_good", True, True),
    ("C4_drift_bad", True, False),
)

SIM_SETTINGS: tuple[dict[str, Any], ...] = (
    {"setting_id": "setting1_nominal_s0", "variant": "nominal", "env_seed": 0, "opt_seed": 0},
    {"setting_id": "setting2_cluttered_wet_s0", "variant": "cluttered_wet", "env_seed": 0, "opt_seed": 0},
    {"setting_id": "setting3_cluttered_wet_s1", "variant": "cluttered_wet", "env_seed": 0, "opt_seed": 1},
)


class RecoveryMethodId(str, Enum):
    STATIC_PRIOR_BO = "STATIC_PRIOR_BO"
    FIXED_ORDER_RECOVERY = "FIXED_ORDER_RECOVERY"
    DUAL_EVIDENCE_SCHEDULER = "DUAL_EVIDENCE_SCHEDULER"


class MappedWebARRecoveryOracle:
    """Observable-only WebAR recovery oracle separating hidden drift from observable E_ground."""

    def __init__(
        self,
        variant: str,
        is_drifted: bool,
        is_good_suggestion: bool,
        seed: int = 0,
    ) -> None:
        self.variant = variant
        self._is_drifted = is_drifted
        self._is_good_suggestion = is_good_suggestion
        self._rng = random.Random(seed)
        self._drift_active = bool(is_drifted)
        self._grounding_residual_mm = (
            round(self._rng.uniform(7.8, 11.4), 3)
            if self._drift_active
            else round(self._rng.uniform(0.9, 1.9), 3)
        )
        # Hidden oblique mapping drift: +24 mm grasp elevation + -55 mm barrier clearance
        self._grasp_drift = 0.024 if is_drifted else 0.0
        self._pre_drift = -0.055 if is_drifted else 0.0

    @property
    def observable_grounding_residual_mm(self) -> float:
        return self._grounding_residual_mm

    def _raw_intent_hints(self, calibrated_override: bool = False) -> list[WebARSpatialHint]:
        good = self._is_good_suggestion or calibrated_override
        if self.variant == "nominal":
            if good:
                return [
                    WebARSpatialHint(
                        hint_id="hint_grasp_point",
                        hint_kind=HintKind.GRASP_POINT_MARKER,
                        target_stage=StageName.GRASP,
                        target_params=["grasp_height", "grip_width", "approach_offset"],
                        prior_center={"grasp_height": 0.112, "grip_width": 0.017, "approach_offset": 0.055},
                        prior_std={"grasp_height": 0.010, "grip_width": 0.004, "approach_offset": 0.015},
                        hard_bounds={"grasp_height": (0.092, 0.128), "grip_width": (0.012, 0.026)},
                        confidence=0.88,
                        transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                    ),
                    WebARSpatialHint(
                        hint_id="hint_transport_clear",
                        hint_kind=HintKind.AVOID_VOLUME_BOX,
                        target_stage=StageName.TRANSPORT,
                        target_params=["pre_place_height"],
                        prior_center={"pre_place_height": 0.115},
                        prior_std={"pre_place_height": 0.020},
                        hard_bounds={"pre_place_height": (0.075, 0.160)},
                        confidence=0.86,
                        transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                    ),
                ]
            return [
                WebARSpatialHint(
                    hint_id="hint_grasp_point",
                    hint_kind=HintKind.GRASP_POINT_MARKER,
                    target_stage=StageName.GRASP,
                    target_params=["grasp_height", "grip_width"],
                    prior_center={"grasp_height": 0.135, "grip_width": 0.044},
                    prior_std={"grasp_height": 0.006, "grip_width": 0.006},
                    hard_bounds={"grasp_height": (0.131, 0.140), "grip_width": (0.036, 0.052)},
                    confidence=0.90,
                    transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                ),
                WebARSpatialHint(
                    hint_id="hint_transport_clear",
                    hint_kind=HintKind.AVOID_VOLUME_BOX,
                    target_stage=StageName.TRANSPORT,
                    target_params=["pre_place_height"],
                    prior_center={"pre_place_height": 0.115},
                    prior_std={"pre_place_height": 0.020},
                    hard_bounds={"pre_place_height": (0.075, 0.160)},
                    confidence=0.85,
                    transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                ),
            ]

        # cluttered_wet (or surrogate fallback)
        if good:
            return [
                WebARSpatialHint(
                    hint_id="hint_grasp_point",
                    hint_kind=HintKind.GRASP_POINT_MARKER,
                    target_stage=StageName.GRASP,
                    target_params=["grasp_height", "grip_width", "approach_offset"],
                    prior_center={"grasp_height": 0.112, "grip_width": 0.016, "approach_offset": 0.055},
                    prior_std={"grasp_height": 0.008, "grip_width": 0.004, "approach_offset": 0.012},
                    hard_bounds={"grasp_height": (0.098, 0.126), "grip_width": (0.012, 0.024)},
                    confidence=0.88,
                    transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
                ),
                WebARSpatialHint(
                    hint_id="hint_transport_clear",
                    hint_kind=HintKind.AVOID_VOLUME_BOX,
                    target_stage=StageName.TRANSPORT,
                    target_params=["pre_place_height"],
                    prior_center={"pre_place_height": 0.190},
                    prior_std={"pre_place_height": 0.014},
                    hard_bounds={"pre_place_height": (0.170, 0.215)},
                    confidence=0.90,
                    transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
                ),
                WebARSpatialHint(
                    hint_id="hint_insert_axis",
                    hint_kind=HintKind.INSERTION_AXIS_GUIDE,
                    target_stage=StageName.INSERT,
                    target_params=["insert_speed", "release_height"],
                    prior_center={"insert_speed": 0.12, "release_height": 0.006},
                    prior_std={"insert_speed": 0.05, "release_height": 0.004},
                    hard_bounds={"release_height": (0.002, 0.014)},
                    confidence=0.86,
                    transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
                ),
            ]
        # Bad suggestion in cluttered_wet: low pre-place clearance + high cap-miss grasp
        return [
            WebARSpatialHint(
                hint_id="hint_grasp_point",
                hint_kind=HintKind.GRASP_POINT_MARKER,
                target_stage=StageName.GRASP,
                target_params=["grasp_height", "grip_width"],
                prior_center={"grasp_height": 0.134, "grip_width": 0.036},
                prior_std={"grasp_height": 0.005, "grip_width": 0.006},
                hard_bounds={"grasp_height": (0.131, 0.140), "grip_width": (0.028, 0.048)},
                confidence=0.90,
                transfer_scope=TransferScope.OBJECT_GEOMETRY_DEPENDENT,
            ),
            WebARSpatialHint(
                hint_id="hint_transport_clear",
                hint_kind=HintKind.AVOID_VOLUME_BOX,
                target_stage=StageName.TRANSPORT,
                target_params=["pre_place_height"],
                prior_center={"pre_place_height": 0.115},
                prior_std={"pre_place_height": 0.012},
                hard_bounds={"pre_place_height": (0.085, 0.142)},
                confidence=0.88,
                transfer_scope=TransferScope.CLEARANCE_DEPENDENT,
            ),
            WebARSpatialHint(
                hint_id="hint_insert_axis",
                hint_kind=HintKind.INSERTION_AXIS_GUIDE,
                target_stage=StageName.INSERT,
                target_params=["insert_speed", "release_height"],
                prior_center={"insert_speed": 0.12, "release_height": 0.006},
                prior_std={"insert_speed": 0.05, "release_height": 0.004},
                hard_bounds={"release_height": (0.002, 0.014)},
                confidence=0.85,
                transfer_scope=TransferScope.FRAME_RELATIVE_INVARIANT,
            ),
        ]

    def _project_through_mapping(self, hints: list[WebARSpatialHint]) -> list[WebARSpatialHint]:
        projected = copy.deepcopy(hints)
        if not self._drift_active:
            return projected
        g_shift = self._grasp_drift
        p_shift = self._pre_drift
        for h in projected:
            if "grasp_height" in h.prior_center:
                lo_g, hi_g = PARAM_BOUNDS["grasp_height"]
                h.prior_center["grasp_height"] = max(lo_g, min(hi_g, h.prior_center["grasp_height"] + g_shift))
                h.hard_bounds["grasp_height"] = (0.131, hi_g)
            if "pre_place_height" in h.prior_center:
                lo_p, hi_p = PARAM_BOUNDS["pre_place_height"]
                h.prior_center["pre_place_height"] = max(
                    lo_p, min(hi_p, h.prior_center["pre_place_height"] + p_shift)
                )
                h.hard_bounds["pre_place_height"] = (lo_p, min(0.145, h.prior_center["pre_place_height"] + 0.030))
        return projected

    def initial_observation(self) -> tuple[list[WebARSpatialHint], int, float, float]:
        """Return (mapped_hints, init_clicks, init_sim_sec, observable_grounding_residual_mm)."""
        hints = self._project_through_mapping(self._raw_intent_hints(calibrated_override=False))
        return hints, 4, 8.5, self._grounding_residual_mm

    def realign(self) -> tuple[list[WebARSpatialHint], int, float, float]:
        """Re-calibrate camera/chessboard registration, clearing mapping drift if present."""
        self._drift_active = False
        self._grounding_residual_mm = round(self._rng.uniform(0.8, 1.8), 3)
        realigned = self._project_through_mapping(self._raw_intent_hints(calibrated_override=False))
        return realigned, 2, 4.5, self._grounding_residual_mm

    def repick(self, stage: StageName | None) -> tuple[WebARSpatialHint, int, float, float]:
        """Request revised human suggestion projected through the *current* camera mapping."""
        good_hints = {h.hint_id: h for h in self._raw_intent_hints(calibrated_override=True)}
        chosen: WebARSpatialHint
        if stage in (StageName.GRASP, StageName.LIFT):
            raw = good_hints["hint_grasp_point"]
            if self.variant != "nominal":
                raw = WebARSpatialHint(
                    hint_id="hint_repick_grasp",
                    hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                    target_stage=StageName.GRASP,
                    target_params=["grasp_height", "grip_width", "lift_speed"],
                    prior_center={"grasp_height": 0.112, "grip_width": 0.015, "lift_speed": 0.14},
                    prior_std={"grasp_height": 0.008, "grip_width": 0.004, "lift_speed": 0.06},
                    hard_bounds={"grasp_height": (0.098, 0.125), "grip_width": (0.012, 0.022)},
                    confidence=0.92,
                )
            else:
                raw = copy.deepcopy(raw)
                raw.hint_id = "hint_repick_grasp"
            chosen = raw
        elif stage == StageName.TRANSPORT:
            target_h = 0.190 if self.variant != "nominal" else 0.120
            chosen = WebARSpatialHint(
                hint_id="hint_repick_transport",
                hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                target_stage=StageName.TRANSPORT,
                target_params=["pre_place_height"],
                prior_center={"pre_place_height": target_h},
                prior_std={"pre_place_height": 0.012},
                hard_bounds={"pre_place_height": (target_h - 0.020, min(0.220, target_h + 0.025))},
                confidence=0.92,
            )
        else:
            chosen = WebARSpatialHint(
                hint_id="hint_repick_insert",
                hint_kind=HintKind.STAGE_CORRECTION_FEEDBACK,
                target_stage=StageName.INSERT,
                target_params=["pre_place_height", "insert_speed", "release_height"],
                prior_center={
                    "pre_place_height": 0.190 if self.variant != "nominal" else 0.115,
                    "insert_speed": 0.12,
                    "release_height": 0.006,
                },
                prior_std={"pre_place_height": 0.015, "insert_speed": 0.05, "release_height": 0.004},
                hard_bounds={"release_height": (0.002, 0.012)},
                confidence=0.92,
            )
        projected = self._project_through_mapping([chosen])[0]
        return projected, 2, 6.0, self._grounding_residual_mm


def _seed_center(hints: list[WebARSpatialHint]) -> list[float] | None:
    if not hints:
        return None
    u = [0.5] * len(PARAM_NAMES)
    weights = [0.0] * len(PARAM_NAMES)
    for h in hints:
        if h.confidence <= 0.1:
            continue
        for pname, cval in h.prior_center.items():
            idx = PARAM_NAMES.index(pname)
            lo, hi = PARAM_BOUNDS[pname]
            uv = max(0.0, min(1.0, (cval - lo) / (hi - lo)))
            if weights[idx] == 0.0:
                u[idx] = uv
                weights[idx] = h.confidence
            else:
                tot = weights[idx] + h.confidence
                u[idx] = (u[idx] * weights[idx] + uv * h.confidence) / tot
                weights[idx] = tot
    return u if any(w > 0 for w in weights) else None


def _identify_bottleneck(
    trial_logs: list[dict[str, Any]],
    stage_gps: dict[StageName, GaussianProcessRBF | None],
    best_feas_u: list[float] | None,
) -> StageName | None:
    recent = [r for r in trial_logs if r["runtime_error"] is None][-4:]
    counts: dict[StageName, int] = {}
    for r in recent:
        fs = r["failed_stage"]
        if fs is not None:
            st = StageName(fs)
            counts[st] = counts.get(st, 0) + 1
    if counts:
        return max(counts.items(), key=lambda kv: kv[1])[0]
    if best_feas_u is not None:
        worst_st = None
        worst_pof = 1.0
        for st, gp in stage_gps.items():
            if gp is None:
                continue
            m, s = gp.predict(best_feas_u)
            pof = norm_cdf(m / max(1e-6, s))
            if pof < worst_pof:
                worst_pof = pof
                worst_st = st
        return worst_st
    return None


def run_single_paired_recovery_episode(
    evaluator: BlackBoxEvaluator,
    ctx: TaskContext,
    variant: str,
    condition_id: str,
    is_drifted: bool,
    is_good_suggestion: bool,
    method: RecoveryMethodId,
    opt_seed: int,
    budget: int = 12,
    human_budget: int = 2,
    setting_id: str = "custom",
    recovery_policy: Callable[[dict[str, Any]], str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one controlled episode under shared Stage-GP BO, verification, and budget."""
    if recovery_policy is not None and method != RecoveryMethodId.DUAL_EVIDENCE_SCHEDULER:
        raise ValueError("A recovery policy can replace only the dual-evidence action selector.")
    rng = random.Random(opt_seed * 100 + CONDITIONS.index((condition_id, is_drifted, is_good_suggestion)))
    oracle = MappedWebARRecoveryOracle(
        variant=variant,
        is_drifted=is_drifted,
        is_good_suggestion=is_good_suggestion,
        seed=opt_seed * 1000 + (17 if is_drifted else 7),
    )
    active_hints, init_clicks, init_sec, obs_residual_mm = oracle.initial_observation()

    dim = len(PARAM_NAMES)
    X: list[list[float]] = []
    y_obj: list[float] = []
    X_stages: dict[StageName, list[list[float]]] = {st: [] for st in StageName}
    y_stages: dict[StageName, list[float]] = {st: [] for st in StageName}
    y_agg_feas: list[float] = []

    trial_logs: list[dict[str, Any]] = []
    best_feas_obj: float | None = None
    best_feas_u: list[float] | None = None
    verified_best = False
    first_succ: int | None = None
    queries_used = 0
    realign_calls = 0
    repick_calls = 0
    realign_done = False
    repick_done_stages: set[StageName] = set()
    total_human_clicks = init_clicks
    total_human_sec = init_sec
    runtime_error_count = 0

    use_revision = method != RecoveryMethodId.STATIC_PRIOR_BO

    for t in range(1, budget + 1):
        clicks = init_clicks if t == 1 else 0
        sec = init_sec if t == 1 else 0.0
        action = AgentActionType.EXPLORE
        recovery_op = "none"
        is_verify = False

        bounds, valid_hints = compile_webar_hints_to_prior(
            active_hints,
            min_confidence_for_hard_bounds=0.35 if use_revision else 0.0,
        )
        center = _seed_center(valid_hints)

        if t <= 3 or len(X) < 2:
            cands = sample_candidates(
                36,
                dim,
                rng,
                bounds_dict=bounds,
                local_centers=[center] if center else None,
            )
            u_next = max(
                cands,
                key=lambda u: prior_weight_at_point(u, valid_hints) + 0.05 * rng.random(),
            )
        else:
            gp_y = GaussianProcessRBF(lengthscale=0.36, noise_var=1e-3)
            gp_y.fit(X, y_obj)
            stage_gps: dict[StageName, GaussianProcessRBF | None] = {}
            for st in StageName:
                if len(X_stages[st]) >= 2:
                    gp_s = GaussianProcessRBF(lengthscale=0.24, noise_var=1e-3)
                    gp_s.fit(X_stages[st], y_stages[st])
                    stage_gps[st] = gp_s
                else:
                    stage_gps[st] = None

            bottleneck = _identify_bottleneck(trial_logs, stage_gps, best_feas_u)
            phys_logs = [r for r in trial_logs if r["runtime_error"] is None]
            recent_fails = sum(1 for r in phys_logs[-3:] if not r["success"])
            stagnating = (best_feas_obj is None and recent_fails >= 2) or (recent_fails == 3)

            do_realign = False
            do_repick = False
            if method != RecoveryMethodId.STATIC_PRIOR_BO and queries_used < human_budget and stagnating:
                if method == RecoveryMethodId.FIXED_ORDER_RECOVERY:
                    if queries_used == 0 and repick_calls == 0:
                        do_repick = True
                    elif not realign_done:
                        do_realign = True
                elif method == RecoveryMethodId.DUAL_EVIDENCE_SCHEDULER:
                    tgt = bottleneck or StageName.GRASP
                    if recovery_policy is not None:
                        allowed = ["EXPLORE"]
                        if not realign_done:
                            allowed.append("REALIGN")
                        if tgt not in repick_done_stages:
                            allowed.append("REPICK")
                        choice = "EXPLORE"
                        if len(allowed) > 1:
                            choice = recovery_policy(
                                {
                                    "trial_index": t,
                                    "remaining_rollouts": budget - t + 1,
                                    "remaining_queries": human_budget - queries_used,
                                    "grounding_residual_mm": obs_residual_mm,
                                    "bottleneck_stage": tgt.value,
                                    "has_feasible_candidate": best_feas_u is not None,
                                    "recent_rollouts": [
                                        {
                                            k: row[k]
                                            for k in ("success", "failed_stage", "recovery_op", "objective_score")
                                        }
                                        for row in phys_logs[-3:]
                                    ],
                                    "allowed_actions": allowed,
                                }
                            )
                        if choice not in allowed:
                            raise ValueError("Recovery policy chose an unavailable action.")
                        do_realign = choice == "REALIGN"
                        do_repick = choice == "REPICK"
                    elif obs_residual_mm > 2.5 and not realign_done:
                        do_realign = True
                    elif tgt not in repick_done_stages:
                        do_repick = True

            if do_realign:
                active_hints, q_clicks, q_sec, obs_residual_mm = oracle.realign()
                realign_done = True
                realign_calls += 1
                queries_used += 1
                clicks += q_clicks
                sec += q_sec
                total_human_clicks += q_clicks
                total_human_sec += q_sec
                action = AgentActionType.ASK_HUMAN
                recovery_op = "realign"
                bounds, valid_hints = compile_webar_hints_to_prior(
                    active_hints, min_confidence_for_hard_bounds=0.35
                )
                center = _seed_center(valid_hints)
                u_next = center if center is not None else X[-1]
            elif do_repick:
                q_stage = bottleneck or StageName.GRASP
                new_hint, q_clicks, q_sec, obs_residual_mm = oracle.repick(q_stage)
                active_hints.append(new_hint)
                repick_done_stages.add(q_stage)
                repick_calls += 1
                queries_used += 1
                clicks += q_clicks
                sec += q_sec
                total_human_clicks += q_clicks
                total_human_sec += q_sec
                action = AgentActionType.ASK_HUMAN
                recovery_op = f"repick:{q_stage.value}"
                bounds, valid_hints = compile_webar_hints_to_prior(
                    active_hints, min_confidence_for_hard_bounds=0.35
                )
                best_idx = max(range(len(y_agg_feas)), key=lambda i: y_agg_feas[i])
                base_u = list(best_feas_u) if best_feas_u is not None else list(X[best_idx])
                for pname, pval in new_hint.prior_center.items():
                    pidx = PARAM_NAMES.index(pname)
                    lo, hi = PARAM_BOUNDS[pname]
                    base_u[pidx] = max(0.0, min(1.0, (pval - lo) / (hi - lo)))
                u_next = base_u
            elif best_feas_u is not None and not verified_best and t == budget:
                u_next = list(best_feas_u)
                action = AgentActionType.VERIFY
                is_verify = True
            else:
                local_centers: list[list[float]] = []
                if best_feas_u is not None:
                    local_centers.append(best_feas_u)
                else:
                    best_inf_idx = max(range(len(y_agg_feas)), key=lambda i: y_agg_feas[i])
                    local_centers.append(X[best_inf_idx])
                if center is not None:
                    local_centers.append(center)
                sub_indices = (
                    [PARAM_NAMES.index(p) for p in STAGE_PARAM_SUBSPACE[bottleneck]]
                    if bottleneck is not None
                    else None
                )
                cands = sample_candidates(
                    84,
                    dim,
                    rng,
                    bounds_dict=bounds,
                    local_centers=local_centers or None,
                    subspace_indices=sub_indices,
                )
                best_y = best_feas_obj if best_feas_obj is not None else max(y_obj)
                best_acq = -1.0
                u_next = cands[0]
                beta_decay = 2.4 / max(1, t - 2)
                for u in cands:
                    m_y, s_y = gp_y.predict(u)
                    joint_pof = 1.0
                    for gp_s in stage_gps.values():
                        if gp_s is None:
                            joint_pof *= 0.5
                        else:
                            ms, ss = gp_s.predict(u)
                            joint_pof *= norm_cdf(ms / max(1e-6, ss))
                    pw = prior_weight_at_point(u, valid_hints) ** beta_decay if valid_hints else 1.0
                    acq = (
                        joint_pof * (0.25 + 0.75 * pw)
                        if best_feas_obj is None
                        else (expected_improvement(m_y, s_y, best_y) + 1e-4) * joint_pof * pw
                    )
                    if acq > best_acq:
                        best_acq = acq
                        u_next = u

        params = SkillParams.from_unit(u_next)
        res: SkillEvalResult = evaluator.evaluate(ctx, params, is_verification=is_verify)

        if res.runtime_error is not None:
            runtime_error_count += 1
        else:
            X.append(u_next)
            y_obj.append(res.objective_score)
            obs_stages = res.executed_stages if res.executed_stages else list(StageName)
            for st in obs_stages:
                X_stages[st].append(u_next)
                y_stages[st].append(res.stage_margins[st])
            y_agg_feas.append(min(res.stage_margins[st] for st in obs_stages))
            if use_revision and active_hints:
                active_hints = update_hint_reliabilities(active_hints, params, res)

        if res.success:
            if first_succ is None:
                first_succ = t
            if best_feas_obj is None or res.objective_score > best_feas_obj:
                best_feas_obj = res.objective_score
                best_feas_u = list(u_next)
                verified_best = is_verify
            elif is_verify:
                verified_best = True

        trial_logs.append(
            {
                "setting_id": setting_id,
                "variant": variant,
                "condition_id": condition_id,
                "is_drifted": is_drifted,
                "is_good_suggestion": is_good_suggestion,
                "method": method.value,
                "opt_seed": opt_seed,
                "trial_index": t,
                "action_taken": action.value,
                "recovery_op": recovery_op,
                "observable_grounding_residual_mm": obs_residual_mm,
                "success": bool(res.success),
                "failed_stage": res.failed_stage.value if res.failed_stage else None,
                "executed_stages": [s.value for s in res.executed_stages],
                "runtime_error": res.runtime_error,
                "objective_score": round(float(res.objective_score), 4),
                "is_verification": is_verify,
                "human_queries_used": queries_used,
                "simulated_human_sec": round(total_human_sec, 3),
                "params": params.to_dict(),
            }
        )

    run_summary = {
        "setting_id": setting_id,
        "variant": variant,
        "condition_id": condition_id,
        "is_drifted": is_drifted,
        "is_good_suggestion": is_good_suggestion,
        "method": method.value,
        "opt_seed": opt_seed,
        "final_success": best_feas_obj is not None,
        "best_feasible_objective": round(best_feas_obj, 4) if best_feas_obj is not None else None,
        "first_success_trial": first_succ,
        "verified_best": verified_best,
        "human_queries_used": queries_used,
        "realign_calls": realign_calls,
        "repick_calls": repick_calls,
        "total_human_clicks": total_human_clicks,
        "simulated_human_sec": round(total_human_sec, 2),
        "total_rollouts": len(trial_logs),
        "runtime_error_count": runtime_error_count,
    }
    return trial_logs, run_summary


_WORKER_EVALS: dict[tuple[str, int], Any] = {}


def _get_autobio_evaluator(variant: str, env_seed: int) -> Any:
    key = (variant, int(env_seed))
    if key not in _WORKER_EVALS:
        from webar_bbo import AutoBioMuJoCoEvaluator

        _WORKER_EVALS[key] = AutoBioMuJoCoEvaluator(AUTOBIO_DIR, env_seed=int(env_seed), variant=variant)
    return _WORKER_EVALS[key]


def _run_worker_job(job: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    variant = job["variant"]
    ev = _get_autobio_evaluator(variant, job["env_seed"])
    ctx = AUTOBIO_HARD_7D_TASK_CONTEXT if variant == "cluttered_wet" else AUTOBIO_7D_TASK_CONTEXT
    logs, summary = run_single_paired_recovery_episode(
        evaluator=ev,
        ctx=ctx,
        variant=variant,
        condition_id=job["condition_id"],
        is_drifted=job["is_drifted"],
        is_good_suggestion=job["is_good_suggestion"],
        method=RecoveryMethodId(job["method"]),
        opt_seed=job["opt_seed"],
        budget=job["budget"],
        human_budget=job["human_budget"],
        setting_id=job["setting_id"],
    )
    summary["wall_sec"] = round(time.perf_counter() - t0, 2)
    return logs, summary


def _aggregate_rows(runs: list[dict[str, Any]], group_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in runs:
        key = tuple(r[f] for f in group_fields)
        groups.setdefault(key, []).append(r)
    out: list[dict[str, Any]] = []
    for key in sorted(groups):
        grp = groups[key]
        succ = [r for r in grp if r["final_success"]]
        row: dict[str, Any] = {f: v for f, v in zip(group_fields, key)}
        row.update(
            {
                "runs": len(grp),
                "success_count": len(succ),
                "success_rate_pct": round(100.0 * len(succ) / len(grp), 1),
                "mean_best_feasible_obj": (
                    round(statistics.mean(float(r["best_feasible_objective"]) for r in succ), 4)
                    if succ
                    else None
                ),
                "mean_first_success_trial": (
                    round(statistics.mean(float(r["first_success_trial"]) for r in succ), 2)
                    if succ
                    else None
                ),
                "verified_count": sum(1 for r in grp if r["verified_best"]),
                "verified_rate_pct": round(100.0 * sum(1 for r in grp if r["verified_best"]) / len(grp), 1),
                "mean_human_queries": round(statistics.mean(r["human_queries_used"] for r in grp), 2),
                "mean_realign_calls": round(statistics.mean(r["realign_calls"] for r in grp), 2),
                "mean_repick_calls": round(statistics.mean(r["repick_calls"] for r in grp), 2),
                "mean_simulated_human_sec": round(statistics.mean(r["simulated_human_sec"] for r in grp), 2),
                "runtime_errors": sum(r["runtime_error_count"] for r in grp),
            }
        )
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-method 2x2 paired recovery benchmark in AutoBio MuJoCo.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=int, default=12)
    parser.add_argument("--human-budget", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "experiments" / "pilot_1130")
    parser.add_argument("--sanity-only", action="store_true")
    args = parser.parse_args()

    if args.sanity_only:
        t0 = time.perf_counter()
        ev = _get_autobio_evaluator("cluttered_wet", 0)
        good = SkillParams(
            grasp_height=0.112,
            approach_offset=0.055,
            grip_width=0.015,
            lift_speed=0.14,
            pre_place_height=0.190,
            insert_speed=0.12,
            release_height=0.005,
        )
        res = ev.evaluate(AUTOBIO_HARD_7D_TASK_CONTEXT, good)
        print(
            json.dumps(
                {
                    "sanity_success": res.success,
                    "executed_stages": [s.value for s in res.executed_stages],
                    "runtime_error": res.runtime_error,
                    "objective_score": round(res.objective_score, 4),
                    "wall_sec": round(time.perf_counter() - t0, 2),
                },
                indent=2,
            )
        )
        return

    jobs: list[dict[str, Any]] = []
    for st in SIM_SETTINGS:
        for cond_id, is_drifted, is_good in CONDITIONS:
            for m in RecoveryMethodId:
                jobs.append(
                    {
                        **st,
                        "condition_id": cond_id,
                        "is_drifted": is_drifted,
                        "is_good_suggestion": is_good,
                        "method": m.value,
                        "budget": args.budget,
                        "human_budget": args.human_budget,
                    }
                )

    t_start = time.perf_counter()
    print(f"Running {len(jobs)} 3-method 2x2 paired recovery jobs (workers={args.workers})...")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trials_path = args.out_dir / "paired_recovery_3method_trials.jsonl"
    summary_path = args.out_dir / "paired_recovery_3method_summary.json"

    all_logs: list[dict[str, Any]] = []
    all_runs: list[dict[str, Any]] = []
    ctx_mp = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx_mp) as pool:
        futs = [pool.submit(_run_worker_job, j) for j in jobs]
        for done_idx, fut in enumerate(as_completed(futs), start=1):
            logs, rsum = fut.result()
            all_logs.extend(logs)
            all_runs.append(rsum)
            print(
                f"[{done_idx}/{len(jobs)}] {rsum['setting_id']} | {rsum['condition_id']} | "
                f"{rsum['method']} -> succ={rsum['final_success']}, obj={rsum['best_feasible_objective']}, "
                f"q={rsum['human_queries_used']} (realign={rsum['realign_calls']}, repick={rsum['repick_calls']})"
            )

    all_logs.sort(key=lambda r: (r["setting_id"], r["condition_id"], r["method"], r["trial_index"]))
    with trials_path.open("w", encoding="utf-8") as fh:
        for row in all_logs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "benchmark": "paired_recovery_3method_2x2",
        "budget": args.budget,
        "human_budget": args.human_budget,
        "human_time_note": "human_time_sec reflects simulated query duration (4.5s realign, 6.0s repick, 8.5s init)",
        "total_jobs": len(jobs),
        "completed_jobs": len(all_runs),
        "total_mujoco_rollouts": len(all_logs),
        "total_runtime_errors": sum(r["runtime_error_count"] for r in all_runs),
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "by_method_condition": _aggregate_rows(all_runs, ("condition_id", "method")),
        "by_method_overall": _aggregate_rows(all_runs, ("method",)),
        "per_run_summaries": sorted(
            all_runs, key=lambda r: (r["setting_id"], r["condition_id"], r["method"])
        ),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {trials_path} and {summary_path}")


if __name__ == "__main__":
    main()
