"""Visual RGB evidence extraction, dev-split visibility calibration, and belief updates."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .types import (
    Checkpoint,
    Disposition,
    Hypothesis,
    ObservationFeatures,
    UserOrder,
)

try:
    from PIL import Image as _PILImage
except ImportError:  # pragma: no cover
    _PILImage = None

try:
    import cv2 as _cv2
except ImportError:  # pragma: no cover
    _cv2 = None


def _load_rgb_array(img_path_or_rgb: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(img_path_or_rgb, np.ndarray):
        arr = img_path_or_rgb
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Expected HxWx3 RGB array, got {arr.shape}")
        return arr[:, :, :3].astype(np.int16)

    path = Path(img_path_or_rgb)
    if _PILImage is not None:
        return np.asarray(_PILImage.open(path).convert("RGB"), dtype=np.int16)
    if _cv2 is not None:
        bgr = _cv2.imread(str(path), _cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return bgr[:, :, ::-1].astype(np.int16)
    raise RuntimeError("Neither PIL nor cv2 is available to load RGB images")


def extract_rgb_visibility(
    img_path_or_rgb: str | Path | np.ndarray,
    view_id: str = "front",
    candidate_slots: Iterable[tuple[int, int]] = (),
    reg_p95_mm: float | None = None,
    n_pose_solutions: int = 1,
    blue_thresh: float = 0.02,
    orange_thresh: float = 0.0005,
) -> ObservationFeatures:
    """Compute calibrated blue(rack)/orange(tube) visibility and occlusion signature."""
    arr = _load_rgb_array(img_path_or_rgb)
    blue = (arr[:, :, 2] > 90) & (arr[:, :, 2] > arr[:, :, 0] + 25) & (arr[:, :, 2] > arr[:, :, 1] + 10)
    orange = (
        (arr[:, :, 0] > 150)
        & (arr[:, :, 0] > arr[:, :, 1] + 60)
        & (arr[:, :, 1] > 60)
        & (arr[:, :, 1] < 180)
        & (arr[:, :, 2] < 90)
    )
    blue_ratio = float(blue.mean())
    orange_ratio = float(orange.mean())
    rack_visible = bool(blue_ratio > blue_thresh)
    tube_visible = bool(orange_ratio > orange_thresh)
    occluded = bool(rack_visible and not tube_visible)

    return ObservationFeatures(
        view_id=view_id,
        blue_ratio=blue_ratio,
        orange_ratio=orange_ratio,
        rack_visible=rack_visible,
        tube_visible=tube_visible,
        occluded=occluded,
        candidate_slots=tuple(tuple(rc) for rc in candidate_slots),
        reg_p95_mm=reg_p95_mm,
        n_pose_solutions=n_pose_solutions,
    )


def _resolve_pilot_img(raw_path: str, img_dir: Path) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    return img_dir / p.name


def calibrate_view_visibility_from_pilot(
    pilot_csv_path: str | Path,
    split_csv_path: str | Path,
    img_dir: str | Path,
    dev_split_name: str = "dev",
) -> dict[str, dict[str, float]]:
    """Calibrate view visibility probabilities strictly on the dev split."""
    img_dir_path = Path(img_dir)
    dev_pids: set[int] = set()
    with Path(split_csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["split"].strip() == dev_split_name:
                dev_pids.add(int(row["parent_id"]))

    if not dev_pids:
        raise ValueError(f"No {dev_split_name!r} parent IDs found in {split_csv_path}")

    view_cols = (("front", "img_front"), ("back", "img_back"), ("right", "img_right"))
    counts: dict[str, dict[str, int]] = {
        v: {"total": 0, "tube_visible": 0, "both_visible": 0, "occluded": 0}
        for v, _ in view_cols
    }
    by_event: dict[str, dict[str, list[bool]]] = {}

    with Path(pilot_csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = int(row["pid"])
            if pid not in dev_pids:
                continue
            ev = row["event"].strip()
            by_event.setdefault(ev, {v: [] for v, _ in view_cols})
            for v, col in view_cols:
                img_path = _resolve_pilot_img(row[col], img_dir_path)
                feat = extract_rgb_visibility(img_path, view_id=v)
                counts[v]["total"] += 1
                counts[v]["tube_visible"] += int(feat.tube_visible)
                counts[v]["both_visible"] += int(feat.rack_visible and feat.tube_visible)
                counts[v]["occluded"] += int(feat.occluded)
                by_event[ev][v].append(feat.rack_visible and feat.tube_visible)

    summary: dict[str, dict[str, float]] = {}
    for v, c in counts.items():
        n = max(1, c["total"])
        summary[v] = {
            "n_dev": float(c["total"]),
            "p_vis": float(c["both_visible"] / n),
            "p_tube_vis": float(c["tube_visible"] / n),
            "p_occluded": float(c["occluded"] / n),
        }
    for ev, per_v in by_event.items():
        for v, flags in per_v.items():
            summary[v][f"p_vis_{ev}"] = float(sum(flags) / max(1, len(flags)))
    return summary


def _normalize_hypotheses(hyps: Sequence[Hypothesis]) -> tuple[Hypothesis, ...]:
    total = sum(max(0.0, h.prob) for h in hyps)
    if total <= 0.0:
        u = 1.0 / max(1, len(hyps))
        return tuple(
            Hypothesis(
                state_id=h.state_id,
                event_type=h.event_type,
                slot_rc=h.slot_rc,
                rack_shifted=h.rack_shifted,
                prob=u,
                optimal_disposition=h.optimal_disposition,
                target_slot_rc=h.target_slot_rc,
            )
            for h in hyps
        )
    return tuple(
        Hypothesis(
            state_id=h.state_id,
            event_type=h.event_type,
            slot_rc=h.slot_rc,
            rack_shifted=h.rack_shifted,
            prob=max(0.0, h.prob) / total,
            optimal_disposition=h.optimal_disposition,
            target_slot_rc=h.target_slot_rc,
        )
        for h in hyps
    )


def _neighbor_rc(target_rc: tuple[int, int]) -> tuple[int, int]:
    r, c = target_rc
    return (r + 1 if r + 1 < 5 else r - 1, c)


def build_candidate_belief(
    user_order: UserOrder,
    checkpoint: Checkpoint,
    front_obs: ObservationFeatures,
    rack_shift_est_mm: float = 0.0,
    detected_slot_rc: tuple[int, int] | None = None,
    ambiguous_slots: Sequence[tuple[int, int]] | None = None,
    pose_candidates: Sequence[dict] | None = None,
    shift_thresh_mm: float = 12.0,
) -> tuple[Hypothesis, ...]:
    """Build normalized candidate interpretations preserving UserOrder immutably."""
    target_rc = user_order.slot_rc
    rack_moved = abs(rack_shift_est_mm) >= shift_thresh_mm

    if checkpoint == Checkpoint.PRE_GRASP:
        if pose_candidates and len(pose_candidates) >= 2:
            hyps = []
            for idx, cand in enumerate(pose_candidates):
                shifted = bool(cand.get("rack_shifted", False))
                disp = (
                    Disposition.UPDATE_TARGET_AND_PROCEED
                    if shifted
                    else Disposition.PROCEED_CACHED
                )
                hyps.append(
                    Hypothesis(
                        state_id=str(cand.get("state_id", f"pose_{idx}")),
                        event_type="moved" if shifted else "normal",
                        slot_rc=target_rc,
                        rack_shifted=shifted,
                        prob=float(cand.get("prob", 1.0 / len(pose_candidates))),
                        optimal_disposition=disp,
                        target_slot_rc=target_rc,
                    )
                )
            return _normalize_hypotheses(hyps)

        if front_obs.occluded:
            return _normalize_hypotheses(
                [
                    Hypothesis(
                        state_id="pre_cached_valid",
                        event_type="normal",
                        slot_rc=target_rc,
                        rack_shifted=False,
                        prob=0.55,
                        optimal_disposition=Disposition.PROCEED_CACHED,
                        target_slot_rc=target_rc,
                    ),
                    Hypothesis(
                        state_id="pre_rack_moved",
                        event_type="moved",
                        slot_rc=target_rc,
                        rack_shifted=True,
                        prob=0.45,
                        optimal_disposition=Disposition.UPDATE_TARGET_AND_PROCEED,
                        target_slot_rc=target_rc,
                    ),
                ]
            )

        if rack_moved:
            return _normalize_hypotheses(
                [
                    Hypothesis(
                        state_id="pre_rack_moved",
                        event_type="moved",
                        slot_rc=target_rc,
                        rack_shifted=True,
                        prob=0.97,
                        optimal_disposition=Disposition.UPDATE_TARGET_AND_PROCEED,
                        target_slot_rc=target_rc,
                    ),
                    Hypothesis(
                        state_id="pre_cached_valid",
                        event_type="normal",
                        slot_rc=target_rc,
                        rack_shifted=False,
                        prob=0.03,
                        optimal_disposition=Disposition.PROCEED_CACHED,
                        target_slot_rc=target_rc,
                    ),
                ]
            )

        return _normalize_hypotheses(
            [
                Hypothesis(
                    state_id="pre_cached_valid",
                    event_type="normal",
                    slot_rc=target_rc,
                    rack_shifted=False,
                    prob=0.98,
                    optimal_disposition=Disposition.PROCEED_CACHED,
                    target_slot_rc=target_rc,
                ),
                Hypothesis(
                    state_id="pre_rack_moved",
                    event_type="moved",
                    slot_rc=target_rc,
                    rack_shifted=True,
                    prob=0.02,
                    optimal_disposition=Disposition.UPDATE_TARGET_AND_PROCEED,
                    target_slot_rc=target_rc,
                ),
            ]
        )

    # POST_RELEASE checkpoint
    cand_slots = list(ambiguous_slots or front_obs.candidate_slots)
    if len(cand_slots) >= 2:
        hyps = []
        n = len(cand_slots)
        for idx, rc in enumerate(cand_slots):
            rc_t = (int(rc[0]), int(rc[1]))
            is_target = rc_t == target_rc
            hyps.append(
                Hypothesis(
                    state_id=f"slot_R{rc_t[0] + 1}C{rc_t[1] + 1}_{idx}",
                    event_type="normal" if is_target else "neighbor",
                    slot_rc=rc_t,
                    rack_shifted=rack_moved,
                    prob=1.0 / n,
                    optimal_disposition=(
                        Disposition.ACCEPT_COMPLETE
                        if is_target
                        else Disposition.FLAG_MISPLACED
                    ),
                    target_slot_rc=target_rc,
                )
            )
        return _normalize_hypotheses(hyps)

    if front_obs.occluded:
        # Occluded hole is marked UNKNOWN; preserve both target and neighbor explanations.
        nb = _neighbor_rc(target_rc)
        return _normalize_hypotheses(
            [
                Hypothesis(
                    state_id="post_occluded_in_target",
                    event_type="normal",
                    slot_rc=target_rc,
                    rack_shifted=rack_moved,
                    prob=0.52,
                    optimal_disposition=Disposition.ACCEPT_COMPLETE,
                    target_slot_rc=target_rc,
                ),
                Hypothesis(
                    state_id="post_occluded_neighbor",
                    event_type="neighbor",
                    slot_rc=nb,
                    rack_shifted=rack_moved,
                    prob=0.48,
                    optimal_disposition=Disposition.FLAG_MISPLACED,
                    target_slot_rc=target_rc,
                ),
            ]
        )

    slot = detected_slot_rc if detected_slot_rc is not None else target_rc
    if slot == target_rc:
        nb = _neighbor_rc(target_rc)
        return _normalize_hypotheses(
            [
                Hypothesis(
                    state_id="post_in_target",
                    event_type="moved_after" if rack_moved else "normal",
                    slot_rc=target_rc,
                    rack_shifted=rack_moved,
                    prob=0.97,
                    optimal_disposition=Disposition.ACCEPT_COMPLETE,
                    target_slot_rc=target_rc,
                ),
                Hypothesis(
                    state_id="post_neighbor_tail",
                    event_type="neighbor",
                    slot_rc=nb,
                    rack_shifted=rack_moved,
                    prob=0.03,
                    optimal_disposition=Disposition.FLAG_MISPLACED,
                    target_slot_rc=target_rc,
                ),
            ]
        )

    return _normalize_hypotheses(
        [
            Hypothesis(
                state_id="post_misplaced_neighbor",
                event_type="neighbor",
                slot_rc=slot,
                rack_shifted=rack_moved,
                prob=0.96,
                optimal_disposition=Disposition.FLAG_MISPLACED,
                target_slot_rc=target_rc,
            ),
            Hypothesis(
                state_id="post_in_target_tail",
                event_type="normal",
                slot_rc=target_rc,
                rack_shifted=rack_moved,
                prob=0.04,
                optimal_disposition=Disposition.ACCEPT_COMPLETE,
                target_slot_rc=target_rc,
            ),
        ]
    )


def bayesian_update_belief(
    prior_hyps: Sequence[Hypothesis],
    relook_obs: ObservationFeatures,
    p_vis: float = 0.85,
    observed_slot_rc: tuple[int, int] | None = None,
    rack_shift_est_mm: float | None = None,
    shift_thresh_mm: float = 12.0,
) -> tuple[Hypothesis, ...]:
    """Update belief after auxiliary view; occlusion keeps ambiguity wide."""
    if relook_obs.occluded or not relook_obs.rack_visible:
        # Occluded view yields UNKNOWN: do not falsely collapse posterior.
        return _normalize_hypotheses(prior_hyps)

    likelihood_hit = max(0.80, min(0.99, float(p_vis)))
    likelihood_miss = max(0.01, (1.0 - likelihood_hit) / max(1, len(prior_hyps) - 1))

    updated: list[Hypothesis] = []
    for h in prior_hyps:
        matches = False
        if observed_slot_rc is not None and h.slot_rc is not None:
            matches = h.slot_rc == observed_slot_rc
        elif rack_shift_est_mm is not None:
            matches = h.rack_shifted == (abs(rack_shift_est_mm) >= shift_thresh_mm)
        elif relook_obs.tube_visible:
            # If no explicit slot detector is passed, keep mild evidence for visible tube.
            matches = True

        w = likelihood_hit if matches else likelihood_miss
        updated.append(
            Hypothesis(
                state_id=h.state_id,
                event_type=h.event_type,
                slot_rc=h.slot_rc,
                rack_shifted=h.rack_shifted,
                prob=h.prob * w,
                optimal_disposition=h.optimal_disposition,
                target_slot_rc=h.target_slot_rc,
            )
        )
    return _normalize_hypotheses(updated)
