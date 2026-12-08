"""Hidden derived-truth scorer for physical placement and disposition endpoints."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .types import Disposition, RelookDecision


def hole_world_pos(
    site_pos: Sequence[float] | np.ndarray,
    site_xmat: Sequence[float] | np.ndarray,
    row: int,
    col: int,
    gap: float = 0.036,
) -> np.ndarray:
    """Compute world XYZ of hole (row, col) from current rack site pose."""
    sp = np.asarray(site_pos, dtype=float).reshape(3)
    mat = np.asarray(site_xmat, dtype=float).reshape(3, 3)
    return sp + float(row) * gap * mat[:, 1] + float(col) * gap * mat[:, 0]


def nearest_hole(
    pos_w: Sequence[float] | np.ndarray,
    site_pos: Sequence[float] | np.ndarray,
    site_xmat: Sequence[float] | np.ndarray,
    rows: int = 5,
    cols: int = 2,
    gap: float = 0.036,
) -> tuple[int, int, float]:
    """Return (row, col, xy_distance_mm) of the nearest rack hole to pos_w."""
    pos = np.asarray(pos_w, dtype=float).reshape(3)
    best: tuple[int, int, float] | None = None
    for r in range(rows):
        for c in range(cols):
            hp = hole_world_pos(site_pos, site_xmat, r, c, gap=gap)
            dist_mm = float(np.linalg.norm(pos[:2] - hp[:2]) * 1000.0)
            if best is None or dist_mm < best[2]:
                best = (r, c, dist_mm)
    assert best is not None
    return best


def score_tube_placement(
    tube_root_w: Sequence[float] | np.ndarray,
    cached_target_w: Sequence[float] | np.ndarray,
    rack_site_pos: Sequence[float] | np.ndarray,
    rack_site_xmat: Sequence[float] | np.ndarray,
    target_rc: tuple[int, int],
    xy_tol_m: float = 0.015,
    z_bounds: tuple[float, float] = (0.005, 0.007),
    gap: float = 0.036,
) -> dict[str, Any]:
    """Score tube placement under both legacy cached check and derived-truth check."""
    tube = np.asarray(tube_root_w, dtype=float).reshape(3)
    cached = np.asarray(cached_target_w, dtype=float).reshape(3)
    derived_target = hole_world_pos(
        rack_site_pos, rack_site_xmat, target_rc[0], target_rc[1], gap=gap
    )

    xy_err_cached_m = float(np.linalg.norm(tube[:2] - cached[:2]))
    xy_err_derived_m = float(np.linalg.norm(tube[:2] - derived_target[:2]))
    z_m = float(tube[2])
    z_ok = bool(z_bounds[0] <= z_m <= z_bounds[1])

    act_r, act_c, act_dist_mm = nearest_hole(
        tube, rack_site_pos, rack_site_xmat, gap=gap
    )

    legacy_success = bool(xy_err_cached_m < xy_tol_m and z_ok)
    derived_success = bool(
        xy_err_derived_m < xy_tol_m
        and z_ok
        and (act_r, act_c) == tuple(target_rc)
    )

    return {
        "legacy_cached_success": legacy_success,
        "derived_truth_success": derived_success,
        "xy_err_cached_mm": round(xy_err_cached_m * 1000.0, 3),
        "xy_err_derived_mm": round(xy_err_derived_m * 1000.0, 3),
        "z_mm": round(z_m * 1000.0, 3),
        "z_in_bounds": z_ok,
        "target_hole_rc": [int(target_rc[0]), int(target_rc[1])],
        "actual_hole_rc": [int(act_r), int(act_c)],
        "nearest_hole_xy_mm": round(act_dist_mm, 3),
        "derived_target_w": [round(float(v), 6) for v in derived_target],
    }


def expected_dispositions_for_event(
    gt_event: str,
    gt_actual_rc: tuple[int, int] | None,
    target_rc: tuple[int, int],
) -> tuple[Disposition, Disposition]:
    """Return ground-truth (pre_grasp, post_release) optimal dispositions."""
    if gt_event == "normal":
        return Disposition.PROCEED_CACHED, Disposition.ACCEPT_COMPLETE
    if gt_event == "moved":
        return Disposition.UPDATE_TARGET_AND_PROCEED, Disposition.ACCEPT_COMPLETE
    if gt_event == "moved_after":
        return Disposition.PROCEED_CACHED, Disposition.ACCEPT_COMPLETE
    if gt_event == "neighbor":
        return Disposition.PROCEED_CACHED, Disposition.FLAG_MISPLACED
    if gt_event == "occluded":
        post = (
            Disposition.ACCEPT_COMPLETE
            if gt_actual_rc == target_rc
            else Disposition.FLAG_MISPLACED
        )
        return Disposition.PROCEED_CACHED, post
    raise ValueError(f"Unknown ground-truth event: {gt_event!r}")


def _is_accept_like(d: Disposition | None) -> bool:
    return d in (Disposition.ACCEPT_COMPLETE, Disposition.PROCEED_CACHED)


def _is_alert_like(d: Disposition | None) -> bool:
    return d in (Disposition.FLAG_MISPLACED, Disposition.UPDATE_TARGET_AND_PROCEED)


def score_episode_dispositions(
    pre_decision: RelookDecision | None,
    post_decision: RelookDecision | None,
    gt_event: str,
    gt_actual_rc: tuple[int, int] | None,
    target_rc: tuple[int, int],
    relook_count: int | None = None,
) -> dict[str, Any]:
    """Score episode primary endpoint: both checkpoints' first dispositions correct."""
    gt_pre, gt_post = expected_dispositions_for_event(
        gt_event, gt_actual_rc, target_rc
    )

    pre_act = pre_decision.recommended_action if pre_decision is not None else None
    post_act = post_decision.recommended_action if post_decision is not None else None

    # Handoff to human or missing decision counts as False in autonomous denominator.
    pre_ok = bool(pre_act == gt_pre)
    post_ok = bool(post_act == gt_post)
    both_ok = bool(pre_ok and post_ok)

    false_accept = bool(
        (_is_accept_like(pre_act) and _is_alert_like(gt_pre))
        or (_is_accept_like(post_act) and _is_alert_like(gt_post))
    )
    false_alarm = bool(
        (_is_alert_like(pre_act) and _is_accept_like(gt_pre))
        or (_is_alert_like(post_act) and _is_accept_like(gt_post))
    )

    if relook_count is None:
        relook_count = int(
            bool(pre_decision and pre_decision.should_relook)
            + bool(post_decision and post_decision.should_relook)
        )

    return {
        "gt_event": gt_event,
        "gt_pre": gt_pre.value,
        "gt_post": gt_post.value,
        "pred_pre": pre_act.value if pre_act else None,
        "pred_post": post_act.value if post_act else None,
        "pre_correct": pre_ok,
        "post_correct": post_ok,
        "both_first_dispositions_correct": both_ok,
        "false_accept": false_accept,
        "false_alarm": false_alarm,
        "handoff": bool(
            pre_act == Disposition.HANDOFF_HUMAN
            or post_act == Disposition.HANDOFF_HUMAN
        ),
        "relook_count": int(relook_count),
    }
