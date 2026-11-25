"""Ground WebAR spatial hints into priors/bounds, revise reliabilities online, and filter cross-task transfer."""

from __future__ import annotations

import copy
import math

from webar_bbo.protocol import (
    PARAM_BOUNDS,
    PARAM_NAMES,
    STAGE_PARAM_SUBSPACE,
    SkillEvalResult,
    SkillParams,
    StageName,
    TaskContext,
    TransferScope,
    WebARSpatialHint,
)


def compile_webar_hints_to_prior(
    hints: list[WebARSpatialHint],
    min_confidence_for_hard_bounds: float = 0.35,
) -> tuple[dict[str, tuple[float, float]], list[WebARSpatialHint]]:
    """Compile active WebAR hints into effective search bounds and active soft Gaussian priors."""
    bounds: dict[str, tuple[float, float]] = dict(PARAM_BOUNDS)
    active_hints: list[WebARSpatialHint] = []

    for h in hints:
        if h.confidence <= 0.05:
            continue
        active_hints.append(h)
        if h.confidence >= min_confidence_for_hard_bounds:
            for pname, (h_lo, h_hi) in h.hard_bounds.items():
                cur_lo, cur_hi = bounds[pname]
                new_lo = max(cur_lo, h_lo)
                new_hi = min(cur_hi, h_hi)
                if new_lo < new_hi:
                    bounds[pname] = (new_lo, new_hi)

    return bounds, active_hints


def prior_weight_at_point(
    u: list[float],
    hints: list[WebARSpatialHint],
    stage_filter: StageName | None = None,
) -> float:
    """Compute multiplicative soft Gaussian belief weight in unit [0, 1]^7 space."""
    log_w = 0.0
    for h in hints:
        if h.confidence <= 0.05:
            continue
        if stage_filter is not None and h.target_stage not in (None, stage_filter):
            continue
        sq_dist = 0.0
        dims = 0
        for pname, center_raw in h.prior_center.items():
            idx = PARAM_NAMES.index(pname)
            lo, hi = PARAM_BOUNDS[pname]
            span = hi - lo
            u_center = (center_raw - lo) / span
            u_std = max(0.04, h.prior_std.get(pname, 0.2 * span) / span)
            diff = (u[idx] - u_center) / u_std
            sq_dist += 0.5 * diff * diff
            dims += 1
        if dims > 0:
            # Clamp exponent to avoid underflow while preserving smooth gradient
            log_w += h.confidence * max(-8.0, -sq_dist / dims)
    return math.exp(max(-12.0, log_w))


def _hint_distance_z(params: SkillParams, hint: WebARSpatialHint) -> float:
    if not hint.prior_center:
        return 999.0
    sq = 0.0
    cnt = 0
    for pname, center in hint.prior_center.items():
        val = float(getattr(params, pname))
        lo, hi = PARAM_BOUNDS[pname]
        std = max(1e-5, hint.prior_std.get(pname, 0.2 * (hi - lo)))
        z = (val - center) / std
        sq += z * z
        cnt += 1
    return math.sqrt(sq / max(1, cnt))


def update_hint_reliabilities(
    hints: list[WebARSpatialHint],
    params: SkillParams,
    result: SkillEvalResult,
) -> list[WebARSpatialHint]:
    """Revise each hint's confidence independently using stage-attributed success/failure feedback."""
    updated = copy.deepcopy(hints)
    if result.runtime_error is not None:
        return updated
    executed = set(result.executed_stages) if result.executed_stages else set(StageName)
    failed_stage = result.failed_stage
    failed_subspace = set(STAGE_PARAM_SUBSPACE[failed_stage]) if failed_stage else set()

    for h in updated:
        z_dist = _hint_distance_z(params, h)
        hint_subspace = set(h.target_params)

        # If this trial tested near hint center and failed on a stage governed by this hint: discount it!
        if failed_stage is not None and z_dist <= 1.8:
            governs_failed_stage = (
                h.target_stage == failed_stage
                if h.target_stage is not None
                else bool(hint_subspace & failed_subspace)
            )
            if governs_failed_stage:
                h.confidence = max(0.05, h.confidence * 0.45)
                continue

        # Also if hard_bounds prevented finding feasible solutions on a failing stage, discount bounds
        if failed_stage is not None and h.hard_bounds:
            governs_bounds = (
                h.target_stage == failed_stage
                if h.target_stage is not None
                else bool(set(h.hard_bounds.keys()) & failed_subspace)
            )
            if governs_bounds:
                h.confidence = max(0.05, h.confidence * 0.55)
                continue

        # If trial succeeded (or passed the executed stage this hint governs) near the hint, reinforce confidence
        if z_dist <= 1.8 and (
            result.success
            or (
                h.target_stage is not None
                and h.target_stage in executed
                and result.stage_margins.get(h.target_stage, -1.0) > 0.0
            )
        ):
            h.confidence = min(1.0, h.confidence * 1.15)

    return updated


def transfer_hints_across_tasks(
    prev_ctx: TaskContext,
    new_ctx: TaskContext,
    hints: list[WebARSpatialHint],
) -> list[WebARSpatialHint]:
    """Selectively retain, widen, or discard WebAR priors across physical task changes."""
    diam_changed = abs(new_ctx.tube_diameter_m - prev_ctx.tube_diameter_m) > 0.002
    height_changed = abs(new_ctx.tube_height_m - prev_ctx.tube_height_m) > 0.010
    clearance_tightened = new_ctx.slot_clearance_mm < prev_ctx.slot_clearance_mm - 0.4
    obstacle_raised = new_ctx.obstacle_height_m > prev_ctx.obstacle_height_m + 0.015

    transferred: list[WebARSpatialHint] = []
    for h in hints:
        if h.confidence <= 0.10:
            continue
        cloned = copy.deepcopy(h)
        if cloned.transfer_scope == TransferScope.TASK_SPECIFIC:
            continue
        if cloned.transfer_scope == TransferScope.OBJECT_GEOMETRY_DEPENDENT and (
            diam_changed or height_changed
        ):
            continue
        if cloned.transfer_scope == TransferScope.CLEARANCE_DEPENDENT and (
            clearance_tightened or obstacle_raised
        ):
            if obstacle_raised and "pre_place_height" in cloned.prior_center:
                delta_obs = new_ctx.obstacle_height_m - prev_ctx.obstacle_height_m
                lo, hi = PARAM_BOUNDS["pre_place_height"]
                cloned.prior_center["pre_place_height"] = min(
                    hi - 0.01,
                    max(lo, cloned.prior_center["pre_place_height"] + delta_obs),
                )
            cloned.prior_std = {k: v * 2.0 for k, v in cloned.prior_std.items()}
            cloned.hard_bounds = {}
            cloned.confidence *= 0.65
        transferred.append(cloned)

    return transferred
