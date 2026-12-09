"""Frozen MobileNetV3-Small per-slot occupancy/occlusion classifier and belief builders.

Replaces simulation-truth slot reading with calibrated visual classification over
the 10 slots projected from pure RGB-D CAD registration. Guarded so numpy-only
environments can import belief helpers and Baseline 1 without torchvision.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .types import Checkpoint, Disposition, Hypothesis

try:
    import cv2 as _cv2
except ImportError:  # pragma: no cover
    _cv2 = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    MobileNet_V3_Small_Weights = None  # type: ignore[assignment]
    mobilenet_v3_small = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False


SLOT_EMPTY = 0
SLOT_OCCUPIED = 1
SLOT_OCCLUDED = 2
CLASS_NAMES = ("empty", "occupied", "occluded")


def _project_point(
    p_w: np.ndarray, K: np.ndarray, cp: np.ndarray, Rc: np.ndarray
) -> tuple[float, float] | None:
    fx, fy, cx, cy = np.asarray(K, dtype=float).reshape(4)
    dv = np.asarray(Rc, dtype=float).reshape(3, 3).T @ (
        np.asarray(p_w, dtype=float).reshape(3) - np.asarray(cp, dtype=float).reshape(3)
    )
    if dv[2] >= -1e-4:
        return None
    u = float(cx + fx * dv[0] / (-dv[2]))
    v = float(cy - fy * dv[1] / (-dv[2]))
    return u, v


def _resize_crop(patch: np.ndarray, crop_size: int) -> np.ndarray:
    if patch.shape[0] == crop_size and patch.shape[1] == crop_size:
        return patch.astype(np.uint8, copy=False)
    if _cv2 is not None:
        return _cv2.resize(patch, (crop_size, crop_size), interpolation=_cv2.INTER_AREA).astype(np.uint8)
    # Pure-NumPy nearest-neighbor fallback
    yi = np.linspace(0, patch.shape[0] - 1, crop_size).astype(int)
    xi = np.linspace(0, patch.shape[1] - 1, crop_size).astype(int)
    return patch[np.ix_(yi, xi)].astype(np.uint8)


def extract_slot_crops(
    rgb: np.ndarray,
    est_holes_w: np.ndarray,
    K: np.ndarray,
    cp: np.ndarray,
    Rc: np.ndarray,
    crop_size: int = 112,
    tube_cap_height_m: float = 0.095,
) -> dict[str, Any]:
    """Project estimated hole centers into RGB and extract tight slot+cap crops.

    Also computes deterministic per-slot color/occlusion cues used by Baseline 1
    (pure geometry + color) without touching any simulation ground truth.
    """
    img = np.asarray(rgb, dtype=np.uint8)
    h_img, w_img = img.shape[:2]
    holes = np.asarray(est_holes_w, dtype=float).reshape(-1, 3)
    n_holes = len(holes)

    proj_base = [_project_point(p, K, cp, Rc) for p in holes]
    proj_cap = [
        _project_point(p + np.array([0.0, 0.0, tube_cap_height_m]), K, cp, Rc)
        for p in holes
    ]

    valid_pts = [p for p in proj_base if p is not None and -40 <= p[0] <= w_img + 40 and -40 <= p[1] <= h_img + 40]
    px_gap = 24.0
    if len(valid_pts) >= 2:
        pts_arr = np.asarray(valid_pts, dtype=float)
        dists = np.linalg.norm(pts_arr[:, None, :] - pts_arr[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        nn_dists = np.min(dists, axis=1)
        px_gap = float(np.clip(np.median(nn_dists), 16.0, 220.0))

    crops = np.zeros((n_holes, crop_size, crop_size, 3), dtype=np.uint8)
    in_frame = np.zeros((n_holes,), dtype=bool)
    orange_ratios = np.zeros((n_holes,), dtype=float)
    dark_hand_ratios = np.zeros((n_holes,), dtype=float)
    blue_ratios = np.zeros((n_holes,), dtype=float)

    for idx in range(n_holes):
        pb = proj_base[idx]
        pc = proj_cap[idx]
        if pb is None and pc is None:
            continue
        if pb is None:
            pb = pc
        if pc is None:
            pc = pb
        assert pb is not None and pc is not None

        u_mid = 0.5 * (pb[0] + pc[0])
        v_mid = 0.5 * (pb[1] + pc[1])
        span_u = abs(pc[0] - pb[0]) + 0.90 * px_gap
        span_v = abs(pc[1] - pb[1]) + 1.15 * px_gap
        side = float(np.clip(max(span_u, span_v, 1.25 * px_gap), 28.0, float(min(h_img, w_img))))
        half = 0.5 * side

        x0 = int(round(u_mid - half))
        x1 = int(round(u_mid + half))
        y0 = int(round(v_mid - half))
        y1 = int(round(v_mid + half))

        ix0, ix1 = max(0, x0), min(w_img, x1)
        iy0, iy1 = max(0, y0), min(h_img, y1)
        overlap_frac = ((ix1 - ix0) * (iy1 - iy0)) / max(1.0, float((x1 - x0) * (y1 - y0)))
        if ix1 <= ix0 + 4 or iy1 <= iy0 + 4 or overlap_frac < 0.40:
            continue

        # Edge-pad if box extends slightly past frame boundary so scale stays consistent.
        box_h = max(8, y1 - y0)
        box_w = max(8, x1 - x0)
        patch = np.zeros((box_h, box_w, 3), dtype=np.uint8)
        patch[:] = np.median(img[iy0:iy1, ix0:ix1], axis=(0, 1)).astype(np.uint8)
        patch[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = img[iy0:iy1, ix0:ix1]

        resized = _resize_crop(patch, crop_size)
        crops[idx] = resized
        in_frame[idx] = True

        arr = resized.astype(np.int16)
        r_ch, g_ch, b_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        orange = (r_ch > 145) & (r_ch > g_ch + 55) & (g_ch > 55) & (g_ch < 185) & (b_ch < 95)
        blue = (b_ch > 95) & (b_ch > r_ch + 35) & (b_ch > g_ch + 15) & (r_ch < 125)
        dark_hand = (r_ch < 60) & (g_ch < 60) & (b_ch < 60)
        orange_ratios[idx] = float(orange.mean())
        blue_ratios[idx] = float(blue.mean())
        dark_hand_ratios[idx] = float(dark_hand.mean())

    return {
        "crops": crops,
        "in_frame": in_frame,
        "px_gap": round(px_gap, 2),
        "orange_ratios": orange_ratios,
        "dark_hand_ratios": dark_hand_ratios,
        "blue_ratios": blue_ratios,
    }


if _TORCH_AVAILABLE:

    class SlotOccupancyNet(nn.Module):
        """Frozen MobileNetV3-Small feature extractor + 2-layer calibrated MLP head."""

        def __init__(self, pretrained_backbone: bool = True, hidden_dim: int = 128) -> None:
            super().__init__()
            weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
            backbone = mobilenet_v3_small(weights=weights)
            self.features = backbone.features
            self.avgpool = backbone.avgpool
            for p in self.features.parameters():
                p.requires_grad = False
            self.features.eval()

            self.head = nn.Sequential(
                nn.Linear(576, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
                nn.Linear(hidden_dim, 3),
            )
            self.register_buffer("temperature", torch.tensor([1.0], dtype=torch.float32))
            self.register_buffer(
                "img_mean",
                torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            )
            self.register_buffer(
                "img_std",
                torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            )

        def train(self, mode: bool = True) -> "SlotOccupancyNet":  # type: ignore[override]
            super().train(mode)
            # Keep BatchNorm statistics in frozen backbone permanently locked!
            self.features.eval()
            return self

        def forward(self, crops_nchw: torch.Tensor) -> torch.Tensor:
            x = (crops_nchw - self.img_mean) / self.img_std
            with torch.no_grad():
                feat = self.features(x)
                feat = torch.flatten(self.avgpool(feat), 1)
            return self.head(feat)

        @torch.no_grad()
        def predict_probs(self, crops_u8: np.ndarray) -> np.ndarray:
            """Return temperature-scaled probabilities of shape (N, 3)."""
            self.eval()
            device = next(self.head.parameters()).device
            arr = np.asarray(crops_u8, dtype=np.float32) / 255.0
            if arr.ndim == 3:
                arr = arr[None, ...]
            t = torch.from_numpy(np.transpose(arr, (0, 3, 1, 2))).to(device)
            logits = self.forward(t)
            temp = torch.clamp(self.temperature, min=0.05)
            probs = F.softmax(logits / temp, dim=-1)
            return probs.cpu().numpy().astype(float)

else:  # pragma: no cover

    class SlotOccupancyNet:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch and torchvision are required for SlotOccupancyNet")


def _slot_index_to_rc(idx: int, cols: int = 2) -> tuple[int, int]:
    return (idx // cols, idx % cols)


def _normalize_hyp_weights(hyps: Sequence[Hypothesis]) -> tuple[Hypothesis, ...]:
    total = sum(max(0.0, float(h.prob)) for h in hyps)
    if total <= 1e-12:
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
            prob=max(0.0, float(h.prob)) / total,
            optimal_disposition=h.optimal_disposition,
            target_slot_rc=h.target_slot_rc,
        )
        for h in hyps
    )


def pre_grasp_rgbd_to_belief(
    user_order: Any,
    rack_shift_est_mm: float,
    visible_ratio: float,
    n_sol: int = 1,
    pose_margin: float | None = None,
    shift_thresh_mm: float = 15.0,
    vis_occl_thresh: float = 0.55,
) -> tuple[Hypothesis, ...]:
    """Build PRE_GRASP belief strictly from pure RGB-D rack registration metrics."""
    target_rc = user_order.slot_rc
    rack_moved = abs(float(rack_shift_est_mm)) >= float(shift_thresh_mm)
    pose_ambig = (int(n_sol) > 1 and (pose_margin is None or float(pose_margin) < 1.35))
    occluded_or_ambig = (float(visible_ratio) < float(vis_occl_thresh)) or pose_ambig

    if occluded_or_ambig:
        # Uninformative occluded/ambiguous frame: avoid trusting corrupted occluded ICP shifts;
        # place belief cleanly inside the non-dominated human-handoff interval (0.533, 0.631).
        p_stay = 0.58
        p_move = 1.0 - p_stay
        return (
            Hypothesis(
                state_id="pre_cached_valid",
                event_type="normal",
                slot_rc=target_rc,
                rack_shifted=False,
                prob=p_stay,
                optimal_disposition=Disposition.PROCEED_CACHED,
                target_slot_rc=target_rc,
            ),
            Hypothesis(
                state_id="pre_rack_moved",
                event_type="moved",
                slot_rc=target_rc,
                rack_shifted=True,
                prob=p_move,
                optimal_disposition=Disposition.UPDATE_TARGET_AND_PROCEED,
                target_slot_rc=target_rc,
            ),
        )

    if rack_moved:
        return (
            Hypothesis(
                state_id="pre_rack_moved",
                event_type="moved",
                slot_rc=target_rc,
                rack_shifted=True,
                prob=0.96,
                optimal_disposition=Disposition.UPDATE_TARGET_AND_PROCEED,
                target_slot_rc=target_rc,
            ),
            Hypothesis(
                state_id="pre_cached_valid",
                event_type="normal",
                slot_rc=target_rc,
                rack_shifted=False,
                prob=0.04,
                optimal_disposition=Disposition.PROCEED_CACHED,
                target_slot_rc=target_rc,
            ),
        )

    return (
        Hypothesis(
            state_id="pre_cached_valid",
            event_type="normal",
            slot_rc=target_rc,
            rack_shifted=False,
            prob=0.97,
            optimal_disposition=Disposition.PROCEED_CACHED,
            target_slot_rc=target_rc,
        ),
        Hypothesis(
            state_id="pre_rack_moved",
            event_type="moved",
            slot_rc=target_rc,
            rack_shifted=True,
            prob=0.03,
            optimal_disposition=Disposition.UPDATE_TARGET_AND_PROCEED,
            target_slot_rc=target_rc,
        ),
    )


def slot_probs_to_post_belief(
    user_order: Any,
    slot_probs: np.ndarray,
    in_frame: np.ndarray | Sequence[bool],
    rack_shifted: bool = False,
    occl_prior_weight: float = 0.35,
    min_prob: float = 0.0,
    cols: int = 2,
    use_single_tube_invariant: bool = True,
    preserve_unknown_mass: bool = True,
) -> tuple[Hypothesis, ...]:
    """Convert calibrated (10, 3) slot probabilities into symbolic slot hypotheses.

    Respects the single-tube physical invariant: when one visible slot clearly
    contains the tube (high p_occ), occluded distant corners are attenuated so
    non-relevant occlusions do not trigger spurious relooks. Conversely, when no
    slot shows high p_occ and multiple slots are OCCLUDED, occluded slots retain
    ambiguity mass (`UNKNOWN`, never falsely collapsed to `EMPTY`).
    Default `min_prob=0.0` retains all 10 slot hypotheses for Bayesian fusion.
    """
    probs = np.asarray(slot_probs, dtype=float).reshape(-1, 3)
    vis = np.asarray(in_frame, dtype=bool).reshape(-1)
    n_slots = len(probs)
    target_rc = user_order.slot_rc

    in_frame_occ = [float(probs[i, SLOT_OCCUPIED]) for i in range(n_slots) if vis[i]]
    max_vis_occ = max(in_frame_occ) if in_frame_occ else 0.0
    if not preserve_unknown_mass:
        eff_occl_w = 0.0
    elif use_single_tube_invariant:
        # Attenuate occluded hypothesis weight only when the tube itself is already clearly visible elsewhere.
        eff_occl_w = float(occl_prior_weight) * float(np.clip(1.0 - max_vis_occ, 0.08, 1.0))
    else:
        eff_occl_w = float(occl_prior_weight)

    raw_weights = np.zeros((n_slots,), dtype=float)
    for i in range(n_slots):
        if vis[i]:
            w = float(probs[i, SLOT_OCCUPIED]) + eff_occl_w * float(probs[i, SLOT_OCCLUDED]) + 1e-4
        else:
            w = (eff_occl_w * 0.5 if preserve_unknown_mass else 0.0) + 1e-4
        raw_weights[i] = w

    norm_weights = raw_weights / max(1e-12, float(np.sum(raw_weights)))

    hyps: list[Hypothesis] = []
    for i in range(n_slots):
        rc = _slot_index_to_rc(i, cols=cols)
        p_val = float(norm_weights[i])
        if min_prob > 0.0 and p_val < min_prob and rc != target_rc:
            continue
        is_target = rc == target_rc
        hyps.append(
            Hypothesis(
                state_id=f"slot_R{rc[0] + 1}C{rc[1] + 1}",
                event_type=("moved_after" if rack_shifted else "normal") if is_target else "neighbor",
                slot_rc=rc,
                rack_shifted=bool(rack_shifted),
                prob=p_val,
                optimal_disposition=(
                    Disposition.ACCEPT_COMPLETE if is_target else Disposition.FLAG_MISPLACED
                ),
                target_slot_rc=target_rc,
            )
        )

    return _normalize_hyp_weights(hyps)


def bayesian_fuse_pre_belief(
    prior_hyps: Sequence[Hypothesis],
    relook_rack_shift_mm: float | None,
    relook_visible_ratio: float,
    shift_thresh_mm: float = 15.0,
    vis_occl_thresh: float = 0.50,
    p_vis: float = 0.90,
) -> tuple[Hypothesis, ...]:
    """Bayesian update at PRE_GRASP using auxiliary back camera pose check."""
    if relook_rack_shift_mm is None or relook_visible_ratio < vis_occl_thresh:
        return _normalize_hyp_weights(prior_hyps)

    moved_obs = abs(float(relook_rack_shift_mm)) >= float(shift_thresh_mm)
    hit_w = float(np.clip(p_vis, 0.75, 0.98))
    miss_w = 1.0 - hit_w

    updated: list[Hypothesis] = []
    for h in prior_hyps:
        w = hit_w if (h.rack_shifted == moved_obs) else miss_w
        updated.append(
            Hypothesis(
                state_id=h.state_id,
                event_type=h.event_type,
                slot_rc=h.slot_rc,
                rack_shifted=h.rack_shifted,
                prob=float(h.prob) * w,
                optimal_disposition=h.optimal_disposition,
                target_slot_rc=h.target_slot_rc,
            )
        )
    return _normalize_hyp_weights(updated)


def bayesian_fuse_post_belief(
    prior_hyps: Sequence[Hypothesis],
    relook_slot_probs: np.ndarray,
    relook_in_frame: np.ndarray | Sequence[bool],
    occl_prior_weight: float = 0.35,
    cols: int = 2,
) -> tuple[Hypothesis, ...]:
    """Bayesian update at POST_RELEASE using back camera per-slot predictions.

    Out-of-frame or heavily occluded slots in the auxiliary camera retain
    neutral likelihood (UNKNOWN) instead of falsely ruling out the slot.
    """
    probs = np.asarray(relook_slot_probs, dtype=float).reshape(-1, 3)
    vis = np.asarray(relook_in_frame, dtype=bool).reshape(-1)
    n_slots = len(probs)

    in_frame_occ = [float(probs[i, SLOT_OCCUPIED]) for i in range(n_slots) if vis[i]]
    max_vis_occ = max(in_frame_occ) if in_frame_occ else 0.0
    eff_occl_w = float(occl_prior_weight) * float(np.clip(1.0 - max_vis_occ, 0.08, 1.0))

    # Map slot_rc -> likelihood from auxiliary camera
    slot_like: dict[tuple[int, int], float] = {}
    for i in range(n_slots):
        rc = _slot_index_to_rc(i, cols=cols)
        if not vis[i]:
            slot_like[rc] = 0.35
        else:
            p_empty, p_occ, p_occl = probs[i]
            # Smooth likelihood away from 0/1 to preserve calibration under rare errors.
            like = float(p_occ) + eff_occl_w * float(p_occl) + 0.015 * (1.0 - float(p_empty))
            slot_like[rc] = max(0.01, like)

    updated: list[Hypothesis] = []
    for h in prior_hyps:
        w = slot_like.get(h.slot_rc, 0.1) if h.slot_rc is not None else 0.1
        updated.append(
            Hypothesis(
                state_id=h.state_id,
                event_type=h.event_type,
                slot_rc=h.slot_rc,
                rack_shifted=h.rack_shifted,
                prob=float(h.prob) * w,
                optimal_disposition=h.optimal_disposition,
                target_slot_rc=h.target_slot_rc,
            )
        )
    return _normalize_hyp_weights(updated)


def geometric_color_post_belief(
    user_order: Any,
    orange_ratios: np.ndarray,
    dark_hand_ratios: np.ndarray,
    in_frame: np.ndarray | Sequence[bool],
    rack_shifted: bool = False,
    orange_thresh: float = 0.025,
    hand_thresh: float = 0.18,
    occl_prior_weight: float = 0.35,
    cols: int = 2,
) -> tuple[Hypothesis, ...]:
    """Baseline 1 pure-geometry/color belief without neural slot classifier."""
    or_arr = np.asarray(orange_ratios, dtype=float).reshape(-1)
    hd_arr = np.asarray(dark_hand_ratios, dtype=float).reshape(-1)
    vis = np.asarray(in_frame, dtype=bool).reshape(-1)
    n_slots = len(or_arr)

    pseudo_probs = np.zeros((n_slots, 3), dtype=float)
    for i in range(n_slots):
        if not vis[i]:
            pseudo_probs[i] = [0.20, 0.20, 0.60]
            continue
        o_score = float(np.clip(or_arr[i] / max(1e-6, orange_thresh), 0.0, 1.5))
        h_score = float(np.clip(hd_arr[i] / max(1e-6, hand_thresh), 0.0, 1.5))
        if or_arr[i] >= orange_thresh and hd_arr[i] < hand_thresh:
            p_occ = min(0.92, 0.65 + 0.20 * o_score)
            p_occl = 0.05
            p_empty = max(0.03, 1.0 - p_occ - p_occl)
        elif hd_arr[i] >= hand_thresh:
            p_occl = min(0.88, 0.55 + 0.25 * h_score)
            p_occ = 0.08
            p_empty = max(0.04, 1.0 - p_occl - p_occ)
        else:
            p_empty = 0.88
            p_occ = 0.07
            p_occl = 0.05
        pseudo_probs[i] = [p_empty, p_occ, p_occl]

    return slot_probs_to_post_belief(
        user_order=user_order,
        slot_probs=pseudo_probs,
        in_frame=vis,
        rack_shifted=rack_shifted,
        occl_prior_weight=occl_prior_weight,
        min_prob=0.0,
        cols=cols,
    )


def hsv_cap_pseudo_probs(
    crops_rgb: np.ndarray,
    in_frame: np.ndarray | Sequence[bool],
    dark_hand_ratios: np.ndarray | None = None,
    cap_thresh: float = 0.030,
    hand_thresh: float = 0.18,
) -> np.ndarray:
    """Hue-agnostic HSV/contrast non-neural slot pseudo-probabilities for randomized cap colors.

    Detects non-rack saturated/bright caps inside the upper central portion of
    each 112x112 crop while separating dark forearm/gripper occlusions.
    """
    crops = np.asarray(crops_rgb, dtype=np.uint8)
    vis = np.asarray(in_frame, dtype=bool).reshape(-1)
    n_slots = len(crops)
    pseudo_probs = np.zeros((n_slots, 3), dtype=float)

    for i in range(n_slots):
        if not vis[i]:
            pseudo_probs[i] = [0.20, 0.20, 0.60]
            continue

        patch = crops[i].astype(np.float32) / 255.0
        # Focus upper 70% central 70% region where caps protrude above rack wells
        h, w = patch.shape[:2]
        roi = patch[int(0.08 * h) : int(0.78 * h), int(0.15 * w) : int(0.85 * w)]
        c_max = roi.max(axis=2)
        c_min = roi.min(axis=2)
        sat = np.where(c_max > 1e-6, (c_max - c_min) / np.maximum(c_max, 1e-6), 0.0)
        val = c_max
        r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]

        # Reject rack royal-blue & near-black/shadow pixels; detect chromatic OR bright non-blue caps
        is_blue_rack = (b > 0.35) & (b > r + 0.12) & (b > g + 0.05)
        is_dark = val < 0.24
        is_cap = (~is_blue_rack) & (~is_dark) & (
            ((sat > 0.38) & (val > 0.32)) | ((r > 0.55) & (g > 0.32) & (r > b + 0.15))
        )
        cap_ratio = float(is_cap.mean())
        hand_ratio = (
            float(dark_hand_ratios[i])
            if dark_hand_ratios is not None
            else float(is_dark.mean())
        )

        if cap_ratio >= cap_thresh and hand_ratio < hand_thresh:
            score = min(1.5, cap_ratio / max(1e-6, cap_thresh))
            p_occ = min(0.92, 0.65 + 0.18 * score)
            p_occl = 0.05
            p_empty = max(0.03, 1.0 - p_occ - p_occl)
        elif hand_ratio >= hand_thresh:
            score = min(1.5, hand_ratio / max(1e-6, hand_thresh))
            p_occl = min(0.88, 0.55 + 0.22 * score)
            p_occ = 0.08
            p_empty = max(0.04, 1.0 - p_occl - p_occ)
        else:
            p_empty = 0.88
            p_occ = 0.07
            p_occl = 0.05
        pseudo_probs[i] = [p_empty, p_occ, p_occl]

    return pseudo_probs


def heuristic_hsv_cap_post_belief(
    user_order: Any,
    crops_rgb: np.ndarray,
    in_frame: np.ndarray | Sequence[bool],
    dark_hand_ratios: np.ndarray | None = None,
    rack_shifted: bool = False,
    cap_thresh: float = 0.030,
    hand_thresh: float = 0.18,
    occl_prior_weight: float = 0.35,
    cols: int = 2,
) -> tuple[Hypothesis, ...]:
    """Non-neural hue-agnostic HSV cap-contrast baseline belief builder."""
    pseudo = hsv_cap_pseudo_probs(
        crops_rgb=crops_rgb,
        in_frame=in_frame,
        dark_hand_ratios=dark_hand_ratios,
        cap_thresh=cap_thresh,
        hand_thresh=hand_thresh,
    )
    return slot_probs_to_post_belief(
        user_order=user_order,
        slot_probs=pseudo,
        in_frame=in_frame,
        rack_shifted=rack_shifted,
        occl_prior_weight=occl_prior_weight,
        min_prob=0.0,
        cols=cols,
    )
