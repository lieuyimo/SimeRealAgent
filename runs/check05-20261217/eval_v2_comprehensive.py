#!/usr/bin/env python3
"""Comprehensive v2 evaluation on 360-episode benchmark (CPU-only, leak-free).

Generates:
1. classifier_calibration_v2.json  (val/test pre- & post-temperature scaling breakdown)
2. frozen_config_v2.json           (strictly tuned & frozen on val BEFORE touching test)
3. val60_v2_summary.json           (transparent validation-split performance)
4. test120_v2_summary.json         (locked 7-method test evaluation + CIs + causal audit)
5. causal_log_test120_v2.jsonl     (B=1 causal log) + causal_log_always_v2.jsonl (B=2)
6. pareto_and_cost_v2.json         (full Pareto curves + Total Cost vs c_move sensitivity)
7. ablations_v2.json               (6-component ablation study on test)
8. noisy_wrist_stress_v2.json      (20-seed stress test across 1-p_vis in {0, 0.1, 0.2, 0.3})
9. rgbd_robustness_v2.json         (360 pose_source breakdown + 20-seed noise/dropout/timing)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

_THIS_FILE = Path(__file__).resolve()
for _cand in (_THIS_FILE.parents[2] / "src", _THIS_FILE.parent / "src", Path("/data/webar_check05/p1_run/src")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from webar_agent.evoi import (
    DEFAULT_LOSS,
    ActionMarginalEntropyRelookPolicy,
    EVOIAgentPolicy,
    EntropyRelookPolicy,
    FixedRelookPolicy,
    NoRelookPolicy,
    NormalizedEntropyRelookPolicy,
)
from webar_agent.gateway import ObservationGateway, audit_causal_jsonl
from webar_agent.realsense_frontend import (
    build_default_10slot_template,
    fast_register_points_se2,
    project_world_to_cv_uv,
    register_rack_cv_rgbd,
)
from webar_agent.rgbd_detector import register_rack_se2
from webar_agent.scorer import score_episode_dispositions
from webar_agent.slot_classifier import (
    CLASS_NAMES,
    SlotOccupancyNet,
    bayesian_fuse_post_belief,
    bayesian_fuse_pre_belief,
    extract_slot_crops,
    heuristic_hsv_cap_post_belief,
    hsv_cap_pseudo_probs,
    pre_grasp_rgbd_to_belief,
    slot_probs_to_post_belief,
)
from webar_agent.types import Checkpoint, ObservationFeatures, UserOrder, ViewSpec


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(edges[:-1], edges[1:]):
        mask = (confs >= b0) & (confs <= b1 if b1 == 1.0 else confs < b1)
        if mask.sum() > 0:
            ece += float(mask.mean()) * abs(float(acc[mask].mean()) - float(confs[mask].mean()))
    return round(float(ece), 5)


def _compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return round(float(-np.mean(np.log(p))), 5)


def _classification_metrics(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    preds = probs.argmax(axis=1)
    overall_acc = float((preds == labels).mean())
    per_class: dict[str, Any] = {}
    f1s: list[float] = []
    for c_idx, cname in enumerate(CLASS_NAMES):
        tp = int(((preds == c_idx) & (labels == c_idx)).sum())
        fp = int(((preds == c_idx) & (labels != c_idx)).sum())
        fn = int(((preds != c_idx) & (labels == c_idx)).sum())
        sup = int((labels == c_idx).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec) / max(1e-9, prec + rec)
        if sup > 0:
            f1s.append(f1)
        per_class[cname] = {
            "support": sup,
            "accuracy": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
        }
    return {
        "n_crops": int(len(labels)),
        "accuracy": round(overall_acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "nll": _compute_nll(probs, labels),
        "ece": _compute_ece(probs, labels),
        "per_class": per_class,
    }


def _extract_cache(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cache: list[dict[str, Any]] = []
    for ep in episodes:
        pr = ep["post_release"]
        hd = ep["hidden"]
        pb = hd["post_back"]
        front_rgb = _load_rgb(pr["front_img"])
        back_rgb = _load_rgb(pb["back_img"])
        fc = extract_slot_crops(
            front_rgb,
            np.asarray(pr["est_holes_w"], dtype=float),
            np.asarray(pr["K_front"], dtype=float),
            np.asarray(pr["cp_front"], dtype=float),
            np.asarray(pr["Rc_front"], dtype=float),
            crop_size=112,
        )
        bc = extract_slot_crops(
            back_rgb,
            np.asarray(pb["est_holes_w"], dtype=float),
            np.asarray(pb["K_back"], dtype=float),
            np.asarray(pb["cp_back"], dtype=float),
            np.asarray(pb["Rc_back"], dtype=float),
            crop_size=112,
        )
        cache.append({"ep": ep, "front_crops": fc, "back_crops": bc})
    return cache


@torch.no_grad()
def _forward_logits(model: SlotOccupancyNet, crops_u8: np.ndarray, device: torch.device) -> np.ndarray:
    arr = np.asarray(crops_u8, dtype=np.float32) / 255.0
    if arr.ndim == 3:
        arr = arr[None, ...]
    t = torch.from_numpy(np.transpose(arr, (0, 3, 1, 2))).to(device)
    chunks = []
    for i in range(0, len(t), 256):
        chunks.append(model(t[i : i + 256]).cpu().numpy())
    return np.vstack(chunks).astype(float)


def _softmax_with_temp(logits: np.ndarray, temp: float) -> np.ndarray:
    z = logits / max(0.05, float(temp))
    z = z - z.max(axis=1, keepdims=True)
    ez = np.exp(z)
    return ez / np.sum(ez, axis=1, keepdims=True)


def _attach_split_logits_and_probs(
    cache: list[dict[str, Any]],
    model: SlotOccupancyNet,
    device: torch.device,
    temp_front: float,
    temp_back: float | None = None,
) -> dict[str, Any]:
    t_f = float(temp_front)
    t_b = t_f if temp_back is None else float(temp_back)
    front_logits_all, front_labels_all = [], []
    back_logits_all, back_labels_all = [], []
    for item in cache:
        fl = item["front_logits"] if "front_logits" in item else _forward_logits(model, item["front_crops"]["crops"], device)
        bl = item["back_logits"] if "back_logits" in item else _forward_logits(model, item["back_crops"]["crops"], device)
        item["front_logits"] = fl
        item["back_logits"] = bl
        item["front_probs_uncal"] = _softmax_with_temp(fl, 1.0)
        item["back_probs_uncal"] = _softmax_with_temp(bl, 1.0)
        item["front_probs"] = _softmax_with_temp(fl, t_f)
        item["back_probs"] = _softmax_with_temp(bl, t_b)

        hd = item["ep"]["hidden"]
        f_mask = item["front_crops"]["in_frame"]
        b_mask = item["back_crops"]["in_frame"]
        if np.any(f_mask):
            front_logits_all.append(fl[f_mask])
            front_labels_all.append(np.asarray(hd["gt_front_slot_labels"], dtype=np.int64)[f_mask])
        if np.any(b_mask):
            back_logits_all.append(bl[b_mask])
            back_labels_all.append(np.asarray(hd["gt_back_slot_labels"], dtype=np.int64)[b_mask])

    fl_cat = np.vstack(front_logits_all)
    fy_cat = np.concatenate(front_labels_all)
    bl_cat = np.vstack(back_logits_all)
    by_cat = np.concatenate(back_labels_all)
    cl_cat = np.vstack([fl_cat, bl_cat])
    cy_cat = np.concatenate([fy_cat, by_cat])
    fp_cal = _softmax_with_temp(fl_cat, t_f)
    bp_cal = _softmax_with_temp(bl_cat, t_b)
    cp_cal = np.vstack([fp_cal, bp_cal])

    return {
        "combined_before": _classification_metrics(_softmax_with_temp(cl_cat, 1.0), cy_cat),
        "combined_after": _classification_metrics(cp_cal, cy_cat),
        "front_before": _classification_metrics(_softmax_with_temp(fl_cat, 1.0), fy_cat),
        "front_after": _classification_metrics(fp_cal, fy_cat),
        "back_before": _classification_metrics(_softmax_with_temp(bl_cat, 1.0), by_cat),
        "back_after": _classification_metrics(bp_cal, by_cat),
    }


def _fit_temp_1d(logits: np.ndarray, labels: np.ndarray) -> float:
    lt = torch.tensor(logits, dtype=torch.float32)
    ly = torch.tensor(labels, dtype=torch.int64)
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)

    def _cl():
        opt.zero_grad()
        t_v = torch.clamp(torch.exp(log_t), min=0.2, max=5.0)
        loss = F.cross_entropy(lt / t_v, ly)
        loss.backward()
        return loss

    opt.step(_cl)
    return round(float(torch.clamp(torch.exp(log_t.detach()), min=0.2, max=5.0).item()), 5)


# ---------------------------------------------------------------------------
# Per-episode, policy-independent dump for offline conformal calibration.
# One record per episode_id regardless of how many policies evaluate it, so the
# belief/score inputs are never duplicated across methods. Written to JSONL.
# ---------------------------------------------------------------------------
EPISODE_DUMP: dict[str, dict[str, Any]] = {}
_DUMP_RESIDUAL_IDX = 10  # joint label space = 10 slots + residual("no specific slot")


def _joint_probs_from_hyps(hyps: Any) -> list[float]:
    """Map a slot-space hypothesis set onto the 11-dim joint label space."""
    vec = [0.0] * (_DUMP_RESIDUAL_IDX + 1)
    for h in hyps:
        rc = getattr(h, "slot_rc", None)
        if rc is None:
            vec[_DUMP_RESIDUAL_IDX] += float(h.prob)
            continue
        idx = int(rc[0]) * 2 + int(rc[1])
        vec[idx if 0 <= idx < 10 else _DUMP_RESIDUAL_IDX] += float(h.prob)
    tot = float(sum(vec))
    if tot <= 0.0:
        return vec
    return [round(v / tot, 6) for v in vec]


def _as_list(x: Any) -> Any:
    return np.asarray(x).tolist()


def _record_episode_dump(item: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Capture raw scoring inputs once per episode (write-only; never feeds a decision)."""
    ep = item["ep"]
    eid = str(ep["episode_id"])
    if eid in EPISODE_DUMP:
        return

    hd = ep["hidden"]
    pre = ep["pre_grasp"]
    post = ep["post_release"]
    fc = item["front_crops"]
    bc = item["back_crops"]
    target_rc = (int(ep["target_rc"][0]), int(ep["target_rc"][1]))
    order = UserOrder("centrifuge_10slot_2", target_rc[0], target_rc[1])

    shift_thresh = float(cfg["shift_thresh_mm"])
    occl_w = float(cfg["occl_prior_weight"])

    pre_hyps = pre_grasp_rgbd_to_belief(
        user_order=order,
        rack_shift_est_mm=float(pre["rack_shift_est_mm"]),
        visible_ratio=float(pre["visible_ratio"]),
        n_sol=int(pre["n_sol_mod180"]),
        pose_margin=pre.get("margin"),
        shift_thresh_mm=shift_thresh,
        vis_occl_thresh=float(cfg["vis_occl_thresh"]),
    )

    est_shifted = abs(float(post["rack_shift_est_mm"])) >= shift_thresh
    post_raw = slot_probs_to_post_belief(
        user_order=order,
        slot_probs=item["front_probs_uncal"],
        in_frame=fc["in_frame"],
        rack_shifted=est_shifted,
        occl_prior_weight=occl_w,
    )
    post_fused = bayesian_fuse_post_belief(
        post_raw,
        item["back_probs_uncal"],
        bc["in_frame"],
        occl_prior_weight=occl_w,
    )

    tgt_idx = target_rc[0] * 2 + target_rc[1]
    gt_slot = hd.get("gt_actual_rc")
    gt_slot_idx = None if gt_slot is None else int(gt_slot[0]) * 2 + int(gt_slot[1])
    pre_back = hd.get("pre_back", {}) or {}

    EPISODE_DUMP[eid] = {
        "episode_id": eid,
        "pid": int(ep["pid"]),
        "split": str(ep["split"]),
        "regime": str(ep["regime"]),
        "event": str(ep["event"]),
        "target_rc": [int(target_rc[0]), int(target_rc[1])],
        "target_actually_occluded": bool(int(hd["gt_front_slot_labels"][tgt_idx]) == 2),
        "gt_event": str(hd["gt_event"]),
        "gt_pre": (
            "proceed_cached"
            if str(hd["gt_event"]) in ("normal", "moved_after", "neighbor", "occluded")
            else "update_target_and_proceed"
        ),
        "gt_post_slot_index": gt_slot_idx,
        "gt_slot_states": _as_list(hd["gt_front_slot_labels"]),
        "pre_grasp": {
            "front_shift_est_mm": float(pre["rack_shift_est_mm"]),
            "front_visible_ratio": float(pre["visible_ratio"]),
            "front_n_sol_mod180": int(pre["n_sol_mod180"]),
            "front_margin": None if pre.get("margin") is None else float(pre["margin"]),
            "front_belief_handcrafted": [round(float(h.prob), 6) for h in pre_hyps],
            "front_belief_state_ids": [str(h.state_id) for h in pre_hyps],
            "back_shift_est_mm": None
            if pre_back.get("rack_shift_est_mm") is None
            else float(pre_back["rack_shift_est_mm"]),
            "back_visible_ratio": None
            if pre_back.get("visible_ratio") is None
            else float(pre_back["visible_ratio"]),
            "back_n_sol_mod180": None
            if pre_back.get("n_sol_mod180") is None
            else int(pre_back["n_sol_mod180"]),
        },
        "post_release": {
            "in_frame_front": _as_list(fc["in_frame"]),
            "in_frame_back": _as_list(bc["in_frame"]),
            "front_logits": _as_list(item["front_logits"]),
            "back_logits": _as_list(item["back_logits"]),
            "front_probs_cal": _as_list(item["front_probs"]),
            "back_probs_cal": _as_list(item["back_probs"]),
            "joint_probs_front_raw": _joint_probs_from_hyps(post_raw),
            "joint_probs_fused_raw": _joint_probs_from_hyps(post_fused),
        },
    }


def _refresh_dump_derived(item: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Recompute cfg-DEPENDENT derived fields with the final frozen config.

    Raw observations are captured once per episode, but the derived belief fields
    depend on shift_thresh_mm / vis_occl_thresh / occl_prior_weight. During
    _tune_on_val those keys are swept, so whicheover config happened to be live on
    the first call would otherwise be baked in permanently. This pass makes the
    dumped beliefs agree with the locked frozen_config_v2 for all 360 episodes.
    """
    ep = item["ep"]
    rec = EPISODE_DUMP.get(str(ep["episode_id"]))
    if rec is None:
        return
    hd = ep["hidden"]
    pre = ep["pre_grasp"]
    post = ep["post_release"]
    fc = item["front_crops"]
    bc = item["back_crops"]
    target_rc = (int(ep["target_rc"][0]), int(ep["target_rc"][1]))
    order = UserOrder("centrifuge_10slot_2", target_rc[0], target_rc[1])
    shift_thresh = float(cfg["shift_thresh_mm"])
    vis_thresh = float(cfg["vis_occl_thresh"])
    occl_w = float(cfg["occl_prior_weight"])

    pre_hyps = pre_grasp_rgbd_to_belief(
        user_order=order,
        rack_shift_est_mm=float(pre["rack_shift_est_mm"]),
        visible_ratio=float(pre["visible_ratio"]),
        n_sol=int(pre["n_sol_mod180"]),
        pose_margin=pre.get("margin"),
        shift_thresh_mm=shift_thresh,
        vis_occl_thresh=vis_thresh,
    )
    est_shifted = abs(float(post["rack_shift_est_mm"])) >= shift_thresh
    post_raw = slot_probs_to_post_belief(
        user_order=order,
        slot_probs=item["front_probs_uncal"],
        in_frame=fc["in_frame"],
        rack_shifted=est_shifted,
        occl_prior_weight=occl_w,
    )
    post_fused = bayesian_fuse_post_belief(
        post_raw, item["back_probs_uncal"], bc["in_frame"], occl_prior_weight=occl_w
    )
    rec["pre_grasp"]["front_belief_handcrafted"] = [round(float(h.prob), 6) for h in pre_hyps]
    rec["pre_grasp"]["front_belief_state_ids"] = [str(h.state_id) for h in pre_hyps]
    rec["post_release"]["joint_probs_front_raw"] = _joint_probs_from_hyps(post_raw)
    rec["post_release"]["joint_probs_fused_raw"] = _joint_probs_from_hyps(post_fused)
    rec["derived_cfg"] = {
        "shift_thresh_mm": shift_thresh,
        "vis_occl_thresh": vis_thresh,
        "occl_prior_weight": occl_w,
    }


def _write_episode_dump(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for eid in sorted(EPISODE_DUMP):
            fh.write(json.dumps(EPISODE_DUMP[eid], ensure_ascii=False) + "\n")
    return len(EPISODE_DUMP)


def _episode_loss(sc: dict[str, Any], loss_cfg: dict[str, float]) -> float:
    total = 0.0
    if not sc["pre_correct"]:
        if sc["pred_pre"] == "handoff_human":
            total += float(loss_cfg["handoff_human"])
        elif sc["pred_pre"] == "proceed_cached":
            total += float(loss_cfg["wrong_slot"])
        else:
            total += float(loss_cfg["false_alarm"])
    if not sc["post_correct"]:
        if sc["false_accept"] and sc["pred_post"] == "accept_complete":
            total += float(loss_cfg["false_accept"])
        elif sc["pred_post"] == "handoff_human":
            total += float(loss_cfg["handoff_human"])
        else:
            total += float(loss_cfg["false_alarm"])
    return float(total)


def _run_episode(
    item: dict[str, Any],
    method_name: str,
    cfg: dict[str, Any],
    loss_cfg: dict[str, float],
    *,
    log_path: Path | None = None,
    use_single_tube_invariant: bool = True,
    preserve_unknown_mass: bool = True,
    use_temperature: bool = True,
    min_prob_prune: float = 0.0,
    use_plausible_gate: bool = False,
    plausible_thresh: float = 0.0,
    wrist_occluded_override: bool = False,
    obs_error_rate: float = 0.0,
) -> dict[str, Any]:
    ep = item["ep"]
    fc = item["front_crops"]
    bc = item["back_crops"]
    front_probs = item["front_probs"] if use_temperature else item["front_probs_uncal"]
    back_probs = item["back_probs"] if use_temperature else item["back_probs_uncal"]

    target_rc = (int(ep["target_rc"][0]), int(ep["target_rc"][1]))
    order = UserOrder("centrifuge_10slot_2", target_rc[0], target_rc[1])
    pre = ep["pre_grasp"]
    post = ep["post_release"]
    hd = ep["hidden"]

    # Offline calibration dump: policy-independent, deduped by episode_id.
    _record_episode_dump(item, cfg)

    p_vis_back = float(cfg["p_vis_back"])
    c_move_back = float(cfg["c_move_back"])
    view_specs = [
        ViewSpec("back", p_vis=p_vis_back, c_move=c_move_back, reachable=True),
        ViewSpec("right", p_vis=0.0, c_move=0.14, reachable=False),
    ]

    front_obs = ObservationFeatures(
        view_id="front",
        blue_ratio=float(np.mean(fc["blue_ratios"])),
        orange_ratio=float(np.max(fc["orange_ratios"])),
        rack_visible=bool(post["visible_ratio"] > 0.10),
        tube_visible=bool(np.max(fc["orange_ratios"]) > 0.015),
        occluded=bool(pre["visible_ratio"] < float(cfg["vis_occl_thresh"]) or post["visible_ratio"] < float(cfg["vis_occl_thresh"])),
        n_pose_solutions=int(pre["n_sol_mod180"]),
    )
    back_obs = ObservationFeatures(
        view_id="back",
        blue_ratio=float(np.mean(bc["blue_ratios"])),
        orange_ratio=float(np.max(bc["orange_ratios"])),
        rack_visible=not wrist_occluded_override,
        tube_visible=(not wrist_occluded_override) and bool(np.max(bc["orange_ratios"]) > 0.015),
        occluded=wrist_occluded_override,
    )
    budget = 2 if method_name == "always_relook" else 1
    gw = ObservationGateway(
        episode_id=str(ep["episode_id"]),
        user_order=order,
        initial_obs=front_obs,
        hidden_views={"back": lambda: back_obs},
        budget=budget,
        log_path=log_path,
    )
    _ = gw.observe_initial()

    shift_thresh = float(cfg["shift_thresh_mm"])
    occl_w = float(cfg["occl_prior_weight"])
    vis_occl_th = float(cfg["vis_occl_thresh"])

    obs_err = float(cfg.get("obs_error_rate_val", 0.0)) if obs_error_rate <= 0.0 else float(obs_error_rate)
    kw = dict(plausible_thresh=plausible_thresh, use_plausible_gate=use_plausible_gate, obs_error_rate=obs_err)
    if method_name == "no_relook":
        pol_pre = NoRelookPolicy(loss_cfg, **kw)
        pol_post = NoRelookPolicy(loss_cfg, **kw)
    elif method_name == "fixed_back":
        pol_pre = FixedRelookPolicy("back", loss_cfg, **kw) if cfg["fixed_checkpoint"] == "pre_grasp" else NoRelookPolicy(loss_cfg, **kw)
        pol_post = FixedRelookPolicy("back", loss_cfg, **kw) if cfg["fixed_checkpoint"] == "post_release" else NoRelookPolicy(loss_cfg, **kw)
    elif method_name == "always_relook":
        pol_pre = FixedRelookPolicy("back", loss_cfg, **kw)
        pol_post = FixedRelookPolicy("back", loss_cfg, **kw)
    elif method_name == "entropy_relook":
        pol_pre = EntropyRelookPolicy(float(cfg["entropy_thresh"]), loss_cfg, **kw)
        pol_post = EntropyRelookPolicy(float(cfg["entropy_thresh"]), loss_cfg, **kw)
    elif method_name == "norm_entropy_relook":
        pol_pre = NormalizedEntropyRelookPolicy(float(cfg["norm_entropy_thresh"]), loss_cfg, **kw)
        pol_post = NormalizedEntropyRelookPolicy(float(cfg["norm_entropy_thresh"]), loss_cfg, **kw)
    elif method_name == "action_entropy_relook":
        pol_pre = ActionMarginalEntropyRelookPolicy(float(cfg["action_entropy_thresh"]), loss_cfg, **kw)
        pol_post = ActionMarginalEntropyRelookPolicy(float(cfg["action_entropy_thresh"]), loss_cfg, **kw)
    elif method_name == "heuristic_hsv_relook":
        pol_pre = NormalizedEntropyRelookPolicy(float(cfg["hsv_norm_entropy_thresh"]), loss_cfg, **kw)
        pol_post = NormalizedEntropyRelookPolicy(float(cfg["hsv_norm_entropy_thresh"]), loss_cfg, **kw)
    else:
        pol_pre = EVOIAgentPolicy(loss_cfg, **kw)
        pol_post = EVOIAgentPolicy(loss_cfg, **kw)

    pol_pre.policy_name = method_name
    pol_post.policy_name = method_name

    # ---- Checkpoint 1: PRE_GRASP ----
    pre_hyps = pre_grasp_rgbd_to_belief(
        user_order=order,
        rack_shift_est_mm=float(pre["rack_shift_est_mm"]),
        visible_ratio=float(pre["visible_ratio"]),
        n_sol=int(pre["n_sol_mod180"]),
        pose_margin=pre["margin"],
        shift_thresh_mm=shift_thresh,
        vis_occl_thresh=vis_occl_th,
    )
    pre_dec = pol_pre.decide(Checkpoint.PRE_GRASP, pre_hyps, view_specs, gw.budget)
    gw.log_decision_before_reveal(pre_dec)

    est_shifted = abs(float(post["rack_shift_est_mm"])) >= shift_thresh
    if pre_dec.should_relook and pre_dec.chosen_view is not None:
        _ = gw.request_relook(pre_dec.chosen_view, pre_dec)
        relook_shift = None if wrist_occluded_override else hd["pre_back"]["rack_shift_est_mm"]
        relook_vis = 0.20 if wrist_occluded_override else float(hd["pre_back"]["visible_ratio"])
        post_pre_hyps = bayesian_fuse_pre_belief(
            pre_hyps,
            relook_rack_shift_mm=relook_shift,
            relook_visible_ratio=relook_vis,
            shift_thresh_mm=shift_thresh,
            p_vis=p_vis_back,
        )
        final_pre = NoRelookPolicy(loss_cfg, **kw).decide(Checkpoint.PRE_GRASP, post_pre_hyps, view_specs, gw.budget)
        pre_dec = pre_dec.__class__(
            checkpoint=Checkpoint.PRE_GRASP,
            should_relook=True,
            chosen_view=pre_dec.chosen_view,
            r_now=final_pre.r_now,
            r_after_by_view=pre_dec.r_after_by_view,
            c_move_by_view=pre_dec.c_move_by_view,
            net_gain_by_view=pre_dec.net_gain_by_view,
            divergent_actions=pre_dec.divergent_actions,
            plausible_hypotheses=post_pre_hyps,
            recommended_action=final_pre.recommended_action,
            reason=f"{pre_dec.reason}->post(back)",
            policy_name=method_name,
        )
        if (not wrist_occluded_override) and hd["pre_back"]["rack_shift_est_mm"] is not None:
            est_shifted = abs(float(hd["pre_back"]["rack_shift_est_mm"])) >= shift_thresh

    # ---- Checkpoint 2: POST_RELEASE ----
    if method_name == "heuristic_hsv_relook":
        post_hyps = heuristic_hsv_cap_post_belief(
            user_order=order,
            crops_rgb=fc["crops"],
            in_frame=fc["in_frame"],
            dark_hand_ratios=fc["dark_hand_ratios"],
            rack_shifted=est_shifted,
            cap_thresh=float(cfg["hsv_cap_thresh"]),
            hand_thresh=float(cfg["hsv_hand_thresh"]),
            occl_prior_weight=occl_w,
        )
    else:
        post_hyps = slot_probs_to_post_belief(
            user_order=order,
            slot_probs=front_probs,
            in_frame=fc["in_frame"],
            rack_shifted=est_shifted,
            occl_prior_weight=occl_w,
            min_prob=min_prob_prune,
            use_single_tube_invariant=use_single_tube_invariant,
            preserve_unknown_mass=preserve_unknown_mass,
        )

    post_dec = pol_post.decide(Checkpoint.POST_RELEASE, post_hyps, view_specs, gw.budget)
    gw.log_decision_before_reveal(post_dec)

    if post_dec.should_relook and post_dec.chosen_view is not None:
        _ = gw.request_relook(post_dec.chosen_view, post_dec)
        if wrist_occluded_override:
            # Simulates arm/object still occluding the wrist view -> neutral/occluded evidence
            back_used = np.tile([0.04, 0.04, 0.92], (10, 1))
            in_frame_back = np.ones(10, dtype=bool)
        elif method_name == "heuristic_hsv_relook":
            back_used = hsv_cap_pseudo_probs(
                crops_rgb=bc["crops"],
                in_frame=bc["in_frame"],
                dark_hand_ratios=bc["dark_hand_ratios"],
                cap_thresh=float(cfg["hsv_cap_thresh"]),
                hand_thresh=float(cfg["hsv_hand_thresh"]),
            )
            in_frame_back = bc["in_frame"]
        else:
            back_used = back_probs
            in_frame_back = bc["in_frame"]

        post_post_hyps = bayesian_fuse_post_belief(
            post_hyps, back_used, in_frame_back, occl_prior_weight=occl_w
        )
        final_post = NoRelookPolicy(loss_cfg, **kw).decide(Checkpoint.POST_RELEASE, post_post_hyps, view_specs, gw.budget)
        post_dec = post_dec.__class__(
            checkpoint=Checkpoint.POST_RELEASE,
            should_relook=True,
            chosen_view=post_dec.chosen_view,
            r_now=final_post.r_now,
            r_after_by_view=post_dec.r_after_by_view,
            c_move_by_view=post_dec.c_move_by_view,
            net_gain_by_view=post_dec.net_gain_by_view,
            divergent_actions=post_dec.divergent_actions,
            plausible_hypotheses=post_post_hyps,
            recommended_action=final_post.recommended_action,
            reason=f"{post_dec.reason}->post(back)",
            policy_name=method_name,
        )

    gt_actual_rc = (int(hd["gt_actual_rc"][0]), int(hd["gt_actual_rc"][1]))
    sc = score_episode_dispositions(
        pre_decision=pre_dec,
        post_decision=post_dec,
        gt_event=str(hd["gt_event"]),
        gt_actual_rc=gt_actual_rc,
        target_rc=target_rc,
        relook_count=gw.relooks_used,
    )
    tgt_idx = target_rc[0] * 2 + target_rc[1]
    target_actually_occluded = int(hd["gt_front_slot_labels"][tgt_idx]) == 2
    dec_loss = _episode_loss(sc, loss_cfg)
    handoff_triggered = int(sc["handoff"])

    return {
        "episode_id": ep["episode_id"],
        "pid": int(ep["pid"]),
        "split": ep["split"],
        "event": ep["event"],
        "regime": ep["regime"],
        "target_actually_occluded": bool(target_actually_occluded),
        "method": method_name,
        "decision_loss": round(dec_loss, 4),
        "handoff_triggered": handoff_triggered,
        "total_cost_at_c04": round(dec_loss + 0.04 * sc["relook_count"], 4),
        "total_cost_at_c10": round(dec_loss + 0.10 * sc["relook_count"], 4),
        **sc,
    }


def _summarize_rows(rows: list[dict[str, Any]], methods: list[str], c_eval: float = 0.04) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mname in methods:
        sub = [r for r in rows if r["method"] == mname]
        n = max(1, len(sub))
        mean_dec = float(np.mean([r["decision_loss"] for r in sub]))
        mean_rel = float(np.mean([r["relook_count"] for r in sub]))
        by_regime: dict[str, Any] = {}
        for reg in ("clear", "pre_occluded", "post_target_occluded", "post_nontarget_occluded"):
            sr = [r for r in sub if r["regime"] == reg]
            nr = max(1, len(sr))
            by_regime[reg] = {
                "n": len(sr),
                "first_disp_acc": round(sum(r["both_first_dispositions_correct"] for r in sr) / nr, 4),
                "false_accept_rate": round(sum(r["false_accept"] for r in sr) / nr, 4),
                "relook_rate": round(sum(r["relook_count"] for r in sr) / nr, 4),
            }
        # Also stratify post_release by actual front target-slot ray occlusion
        by_actual_occl: dict[str, Any] = {}
        for key, flag in (("target_actually_occluded", True), ("target_visible", False)):
            sa = [r for r in sub if bool(r["target_actually_occluded"]) == flag]
            na = max(1, len(sa))
            by_actual_occl[key] = {
                "n": len(sa),
                "first_disp_acc": round(sum(r["both_first_dispositions_correct"] for r in sa) / na, 4),
                "relook_rate": round(sum(r["relook_count"] for r in sa) / na, 4),
            }
        out[mname] = {
            "n": len(sub),
            "first_disp_acc": round(sum(r["both_first_dispositions_correct"] for r in sub) / n, 4),
            "pre_acc": round(sum(r["pre_correct"] for r in sub) / n, 4),
            "post_acc": round(sum(r["post_correct"] for r in sub) / n, 4),
            "false_accept_rate": round(sum(r["false_accept"] for r in sub) / n, 4),
            "false_alarm_rate": round(sum(r["false_alarm"] for r in sub) / n, 4),
            "handoff_rate": round(sum(r["handoff_triggered"] for r in sub) / n, 4),
            "relook_rate": round(mean_rel, 4),
            "total_relooks": int(sum(r["relook_count"] for r in sub)),
            "mean_decision_loss": round(mean_dec, 4),
            "total_cost_at_cfg_c": round(mean_dec + c_eval * mean_rel, 4),
            "total_cost_at_c10": round(mean_dec + 0.10 * mean_rel, 4),
            "by_regime": by_regime,
            "by_actual_target_occl": by_actual_occl,
        }
    return out


def _eval_split(
    cache: list[dict[str, Any]],
    methods: list[str],
    cfg: dict[str, Any],
    loss_cfg: dict[str, float],
    **kwargs: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    lp = kwargs.pop("log_path", None)
    lp_always = kwargs.pop("log_path_always", None)
    for it in cache:
        for m in methods:
            use_lp = lp_always if m == "always_relook" else lp
            rows.append(_run_episode(it, m, cfg, loss_cfg, log_path=use_lp, **kwargs))
    return _summarize_rows(rows, methods, c_eval=float(cfg["c_move_back"])), rows


def _paired_bootstrap(rows: list[dict[str, Any]], ours: str, baselines: list[str], n_resamples: int = 10000) -> dict[str, Any]:
    pids = sorted({int(r["pid"]) for r in rows})
    by_mp: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for r in rows:
        by_mp.setdefault(r["method"], {}).setdefault(int(r["pid"]), []).append(r)

    rng = np.random.default_rng(20261217)
    boot_idx = rng.integers(0, len(pids), size=(n_resamples, len(pids)))
    metrics = (
        ("both_first_dispositions_correct", "delta_first_disp_acc"),
        ("false_accept", "delta_false_accept_rate"),
        ("relook_count", "delta_relook_rate"),
        ("total_cost_at_c04", "delta_total_cost_c04"),
        ("total_cost_at_c10", "delta_total_cost_c10"),
    )
    out: dict[str, Any] = {}
    for base in baselines:
        comp: dict[str, Any] = {}
        for mkey, label in metrics:
            op = np.array([np.mean([r[mkey] for r in by_mp[ours][p]]) for p in pids], dtype=float)
            bp = np.array([np.mean([r[mkey] for r in by_mp[base][p]]) for p in pids], dtype=float)
            dp = op - bp
            samp = np.mean(dp[boot_idx], axis=1)
            lo, hi = np.percentile(samp, [2.5, 97.5])
            comp[label] = {"mean_diff": round(float(np.mean(dp)), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
        out[f"{ours}_vs_{base}"] = comp
    return out


def _tune_on_val(val_cache: list[dict[str, Any]], p_vis_back: float, loss_cfg: dict[str, float]) -> dict[str, Any]:
    base = {
        "p_vis_back": p_vis_back,
        "obs_error_rate_val": 0.0,
        "shift_thresh_mm": 18.0,
        "plausible_thresh": 0.0,
        "vis_occl_thresh": 0.72,
        "occl_prior_weight": 0.35,
        "c_move_back": 0.04,
        "entropy_thresh": 0.45,
        "norm_entropy_thresh": 0.35,
        "action_entropy_thresh": 0.35,
        "fixed_checkpoint": "post_release",
        "hsv_cap_thresh": 0.030,
        "hsv_hand_thresh": 0.18,
        "hsv_norm_entropy_thresh": 0.35,
    }

    # Tune EVOI (using exact Eq. (2) without buggy plausible gate)
    best_sc, best_ev = -1e9, (0.04, 0.35, 0.72)
    for c_mv in (0.04, 0.06, 0.08, 0.10):
        for oc_w in (0.20, 0.35, 0.50):
            for v_th in (0.60, 0.72, 0.82):
                cand = {**base, "c_move_back": c_mv, "occl_prior_weight": oc_w, "vis_occl_thresh": v_th}
                sm, _ = _eval_split(val_cache, ["evoi_agent"], cand, loss_cfg)
                m = sm["evoi_agent"]
                obj = m["first_disp_acc"] - 0.15 * m["relook_rate"] - 0.50 * m["false_accept_rate"]
                if obj > best_sc:
                    best_sc, best_ev = obj, (c_mv, oc_w, v_th)
    base["c_move_back"], base["occl_prior_weight"], base["vis_occl_thresh"] = best_ev

    # Fair wide search for unnormalized entropy [0.25 .. 2.75]
    best_sc, best_ent = -1e9, 0.45
    for th in (0.25, 0.40, 0.55, 0.75, 1.00, 1.30, 1.65, 2.00, 2.40, 2.75):
        sm, _ = _eval_split(val_cache, ["entropy_relook"], {**base, "entropy_thresh": th}, loss_cfg)
        m = sm["entropy_relook"]
        obj = m["first_disp_acc"] - 0.15 * m["relook_rate"] - 0.50 * m["false_accept_rate"]
        if obj > best_sc:
            best_sc, best_ent = obj, th
    base["entropy_thresh"] = best_ent

    # Fair wide search for scale-invariant normalized entropy [0.15 .. 0.90]
    best_sc, best_nent = -1e9, 0.35
    for th in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.90):
        sm, _ = _eval_split(val_cache, ["norm_entropy_relook"], {**base, "norm_entropy_thresh": th}, loss_cfg)
        m = sm["norm_entropy_relook"]
        obj = m["first_disp_acc"] - 0.15 * m["relook_rate"] - 0.50 * m["false_accept_rate"]
        if obj > best_sc:
            best_sc, best_nent = obj, th
    base["norm_entropy_thresh"] = best_nent

    # Action-marginal entropy
    best_sc, best_aent = -1e9, 0.35
    for th in (0.10, 0.20, 0.30, 0.40, 0.55, 0.70, 0.85):
        sm, _ = _eval_split(val_cache, ["action_entropy_relook"], {**base, "action_entropy_thresh": th}, loss_cfg)
        m = sm["action_entropy_relook"]
        obj = m["first_disp_acc"] - 0.15 * m["relook_rate"] - 0.50 * m["false_accept_rate"]
        if obj > best_sc:
            best_sc, best_aent = obj, th
    base["action_entropy_thresh"] = best_aent

    # Fixed checkpoint
    best_cp = "post_release"
    best_facc = -1.0
    for cp in ("pre_grasp", "post_release"):
        sm, _ = _eval_split(val_cache, ["fixed_back"], {**base, "fixed_checkpoint": cp}, loss_cfg)
        if sm["fixed_back"]["first_disp_acc"] > best_facc:
            best_facc, best_cp = sm["fixed_back"]["first_disp_acc"], cp
    base["fixed_checkpoint"] = best_cp

    # Hue-agnostic HSV heuristic baseline
    best_sc, best_hsv = -1e9, (0.030, 0.18, 0.35)
    for c_th in (0.015, 0.025, 0.040, 0.060):
        for h_th in (0.14, 0.22):
            for n_th in (0.25, 0.45, 0.65):
                cand = {**base, "hsv_cap_thresh": c_th, "hsv_hand_thresh": h_th, "hsv_norm_entropy_thresh": n_th}
                sm, _ = _eval_split(val_cache, ["heuristic_hsv_relook"], cand, loss_cfg)
                m = sm["heuristic_hsv_relook"]
                obj = m["first_disp_acc"] - 0.15 * m["relook_rate"] - 0.50 * m["false_accept_rate"]
                if obj > best_sc:
                    best_sc, best_hsv = obj, (c_th, h_th, n_th)
    base["hsv_cap_thresh"], base["hsv_hand_thresh"], base["hsv_norm_entropy_thresh"] = best_hsv

    all_methods = [
        "heuristic_hsv_relook",
        "no_relook",
        "fixed_back",
        "always_relook",
        "entropy_relook",
        "norm_entropy_relook",
        "action_entropy_relook",
        "evoi_agent",
    ]
    val_summary, _ = _eval_split(val_cache, all_methods, base, loss_cfg)
    return {"frozen_params": base, "val_method_summary": val_summary}


def _run_rgbd_robustness_and_timing() -> dict[str, Any]:
    tmpl = build_default_10slot_template(site_z_world=0.006, spacing_m=0.006)
    h_img, w_img = 480, 640
    K_cv = np.array([610.0, 610.0, 320.0, 240.0], dtype=float)
    cos_t, sin_t = math.cos(math.radians(55.0)), math.sin(math.radians(55.0))
    T_wc = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -sin_t, cos_t, -0.30],
            [0.0, -cos_t, -sin_t, 0.56],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    yaws_deg = [0, 45, 90, 135, 180, 225, 270, 315]
    noise_levels = [0.0, 0.001, 0.002, 0.003, 0.005]
    dropout_levels = [0.0, 0.15, 0.30, 0.45, 0.60]
    n_seeds = 20

    # Precompute clean visible cloud per yaw using ray-AABB intersections (or front+top surface sampling)
    rng = np.random.default_rng(20261217)
    noise_sweep: list[dict[str, Any]] = []
    for sig_m in noise_levels:
        p95s: list[float] = []
        per_yaw_vals: dict[str, list[float]] = {str(y): [] for y in yaws_deg}
        flips = 0
        for y_deg in yaws_deg:
            y_rad = math.radians(y_deg)
            c, s = math.cos(y_rad), math.sin(y_rad)
            R_r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            t_r = np.array([-0.02, 0.03, 0.006])
            pts_w = tmpl.pts_local @ R_r.T + t_r
            norms_w = tmpl.normals_local @ R_r.T
            # Visible from tilted camera + top surface
            view_dir = (T_wc[:3, 3][None, :] - pts_w)
            vis_mask = np.sum(view_dir * norms_w, axis=1) > 0.05
            base_obs = pts_w[vis_mask]
            holes_gt = tmpl.holes_local @ R_r.T + t_r

            for _sd in range(n_seeds):
                noisy = base_obs.copy()
                if sig_m > 0.0:
                    noisy = noisy + rng.normal(0.0, sig_m, size=noisy.shape)
                prior = y_rad + math.radians(15.0)
                reg = fast_register_points_se2(noisy, tmpl, prior_yaw_rad=prior, yaw_search_half_window_deg=35.0)
                err_mm = float(np.percentile(np.linalg.norm(reg["est_holes_w"] - holes_gt, axis=1) * 1000.0, 95))
                if err_mm > 50.0:
                    flips += 1
                p95s.append(err_mm)
                per_yaw_vals[str(y_deg)].append(err_mm)
        noise_sweep.append(
            {
                "sigma_mm": round(sig_m * 1000.0, 1),
                "mean_p95_mm": round(float(np.mean(p95s)), 3),
                "std_p95_mm": round(float(np.std(p95s)), 3),
                "median_p95_mm": round(float(np.median(p95s)), 3),
                "p95_of_p95_mm": round(float(np.percentile(p95s, 95)), 3),
                "max_p95_mm": round(float(np.max(p95s)), 3),
                "c2_flips": flips,
                "by_yaw_mean_std": {
                    y: {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v)), 3)}
                    for y, v in per_yaw_vals.items()
                },
            }
        )

    dropout_sweep: list[dict[str, Any]] = []
    for dr in dropout_levels:
        p95s = []
        flips = 0
        for y_deg in yaws_deg:
            y_rad = math.radians(y_deg)
            c, s = math.cos(y_rad), math.sin(y_rad)
            R_r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            t_r = np.array([-0.02, 0.03, 0.006])
            pts_w = tmpl.pts_local @ R_r.T + t_r
            norms_w = tmpl.normals_local @ R_r.T
            base_obs = pts_w[np.sum((T_wc[:3, 3][None, :] - pts_w) * norms_w, axis=1) > 0.05]
            holes_gt = tmpl.holes_local @ R_r.T + t_r
            for _sd in range(n_seeds):
                keep = rng.random(len(base_obs)) >= dr
                sub = base_obs[keep] + rng.normal(0.0, 0.002, size=(int(keep.sum()), 3))
                reg = fast_register_points_se2(sub, tmpl, prior_yaw_rad=y_rad + math.radians(15.0), yaw_search_half_window_deg=35.0)
                err_mm = float(np.percentile(np.linalg.norm(reg["est_holes_w"] - holes_gt, axis=1) * 1000.0, 95))
                if err_mm > 50.0:
                    flips += 1
                p95s.append(err_mm)
        dropout_sweep.append(
            {
                "dropout_frac": dr,
                "sigma_mm": 2.0,
                "mean_p95_mm": round(float(np.mean(p95s)), 3),
                "std_p95_mm": round(float(np.std(p95s)), 3),
                "max_p95_mm": round(float(np.max(p95s)), 3),
                "c2_flips": flips,
            }
        )

    # Frame timing benchmark: legacy 36-angle scan vs fast 2-PCA vectorized RealSense pipeline
    uu, vv = np.meshgrid(np.arange(w_img), np.arange(h_img))
    rays_c = np.stack([(uu - K_cv[2]) / K_cv[0], (vv - K_cv[3]) / K_cv[1], np.ones_like(uu)], axis=-1)
    rays_w = rays_c @ T_wc[:3, :3].T
    t_table = -T_wc[2, 3] / np.where(rays_w[:, :, 2] < -1e-3, rays_w[:, :, 2], -1e-3)
    depth_m = np.where((t_table > 0.2) & (t_table < 2.0), t_table * rays_c[:, :, 2], 0.8).astype(np.float32)
    rgb = np.full((h_img, w_img, 3), 210, dtype=np.uint8)
    y_rad = math.radians(12.0)
    R_r = np.array([[math.cos(y_rad), -math.sin(y_rad), 0.0], [math.sin(y_rad), math.cos(y_rad), 0.0], [0.0, 0.0, 1.0]])
    t_r = np.array([-0.02, 0.03, 0.006])
    cam_o_r = R_r.T @ (T_wc[:3, 3] - t_r)
    rays_r = rays_w @ R_r
    bmin, bmax = np.array([-0.026, -0.027, 0.0]), np.array([0.062, 0.171, 0.048])
    invd = 1.0 / np.where(np.abs(rays_r) > 1e-8, rays_r, 1e-8)
    t0_box = (bmin - cam_o_r) * invd
    t1_box = (bmax - cam_o_r) * invd
    tmin = np.max(np.minimum(t0_box, t1_box), axis=2)
    tmax = np.min(np.maximum(t0_box, t1_box), axis=2)
    hit = tmax >= np.maximum(0.05, tmin)
    depth_m[hit] = (tmin[hit] * rays_c[hit, 2]).astype(np.float32)
    rgb[hit] = [30, 68, 155]

    # Warm-up KD-tree cache + capture plane_cache
    r0 = register_rack_cv_rgbd(rgb, depth_m, K_cv, T_wc, tmpl, prior_yaw_rad=y_rad, stride=2)
    pc = r0["plane_cache"]
    cv_per_frame_times, cv_cached_times, cv_errs, cv_2d_errs = [], [], [], []
    holes_gt = tmpl.holes_local @ R_r.T + t_r
    gt_uv = project_world_to_cv_uv(holes_gt, K_cv, T_wc)
    for _ in range(30):
        ts = time.perf_counter()
        res_cv = register_rack_cv_rgbd(rgb, depth_m, K_cv, T_wc, tmpl, prior_yaw_rad=y_rad, stride=2)
        cv_per_frame_times.append((time.perf_counter() - ts) * 1000.0)
        ts2 = time.perf_counter()
        res_cached = register_rack_cv_rgbd(rgb, depth_m, K_cv, T_wc, tmpl, prior_yaw_rad=y_rad, cached_plane=pc, stride=2)
        cv_cached_times.append((time.perf_counter() - ts2) * 1000.0)
        cv_errs.append(float(np.percentile(np.linalg.norm(res_cached["est_holes_w"] - holes_gt, axis=1) * 1000.0, 95)))
        est_uv = project_world_to_cv_uv(res_cached["est_holes_w"], K_cv, T_wc)
        cv_2d_errs.append(float(np.mean(np.linalg.norm(est_uv - gt_uv, axis=1))))

    legacy_times = []
    obs_pts_sample = res_cv["obs_pts_w"]
    for _ in range(5):
        ts = time.perf_counter()
        _ = register_rack_se2(obs_pts_sample, tmpl, T_wc[:3, 3], prior_yaw_rad=y_rad, yaw_search_half_window_deg=35.0)
        legacy_times.append((time.perf_counter() - ts) * 1000.0)

    pf_ms = float(np.mean(cv_per_frame_times))
    cp_ms = float(np.mean(cv_cached_times))
    leg_ms = float(np.mean(legacy_times))
    return {
        "noise_sweep_20seeds_x_8yaws": noise_sweep,
        "dropout_sweep_20seeds_x_8yaws_2mm": dropout_sweep,
        "timing_benchmark": {
            "fast_cv_rgbd_per_frame_ransac_mean_ms": round(pf_ms, 2),
            "fast_cv_rgbd_cached_plane_mean_ms": round(cp_ms, 2),
            "fast_cv_rgbd_hole_p95_mm": round(float(np.mean(cv_errs)), 2),
            "fast_cv_rgbd_2d_reproj_err_px": round(float(np.mean(cv_2d_errs)), 3),
            "legacy_se2_scan_mean_ms": round(leg_ms, 2),
            "speedup_per_frame_ransac": round(leg_ms / max(1e-3, pf_ms), 1),
            "speedup_cached_plane": round(leg_ms / max(1e-3, cp_ms), 1),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run comprehensive v2 benchmarks on CPU.")
    parser.add_argument("--manifest", default="/data/webar_check05/out/dataset_360/episodes_manifest.jsonl")
    parser.add_argument("--ckpt", default="/data/webar_check05/out/slot_classifier_frozen.pt")
    parser.add_argument("--out-dir", default="/data/webar_check05/out/v2_vr_sprint")
    parser.add_argument("--remediate-only", action="store_true", help="Refresh pareto_and_cost_v2, rgbd_robustness_v2, and find clear skip sample")
    parser.add_argument(
        "--dump-episodes",
        default="",
        help="Write the policy-independent per-episode JSONL used for offline conformal "
        "calibration (defaults to <out-dir>/episode_dump_v2.jsonl when the flag is given "
        "without a value, pass '-' to disable).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    t0 = time.time()

    all_eps = _load_manifest(Path(args.manifest))
    dev_eps = [e for e in all_eps if e["split"] == "dev"]
    val_eps = [e for e in all_eps if e["split"] == "val"]
    test_eps = [e for e in all_eps if e["split"] == "test"]

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SlotOccupancyNet(pretrained_backbone=False, hidden_dim=128).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    ckpt_temp = float(ckpt["temperature"])

    print("[1/6] Extracting crops & fitting view-specific Val-60 calibration...", flush=True)
    test_cache = _extract_cache(test_eps)

    if args.remediate_only:
        frozen_cfg = json.loads((out_dir / "frozen_config_v2.json").read_text(encoding="utf-8"))
        frozen_params = frozen_cfg["frozen_params"]
        t_f_cfg = float(frozen_cfg.get("val_front_only_temperature", ckpt_temp))
        t_b_cfg = float(frozen_cfg.get("val_back_only_temperature", ckpt_temp))
        val_cache = _extract_cache(val_eps)
        _ = _attach_split_logits_and_probs(val_cache, model, device, t_f_cfg, t_b_cfg)
        test_cal = _attach_split_logits_and_probs(test_cache, model, device, t_f_cfg, t_b_cfg)
        print("[remediate 1/3] Finding held-out clear moved test episode where EVOI skips at c=0.04...", flush=True)
        for it in test_cache:
            ep = it["ep"]
            if ep["regime"] == "clear" and ep["event"] == "moved":
                sm_clr, row_clr = _eval_split([it], ["evoi_agent"], frozen_params, DEFAULT_LOSS)
                r0 = row_clr[0]
                if int(r0["relook_count"]) == 0 and bool(r0["both_first_dispositions_correct"]):
                    import shutil
                    pr = ep["post_release"]
                    pb = ep["hidden"]["post_back"]
                    f_src = pr["front_img"]
                    b_src = pb["back_img"]
                    shutil.copy2(f_src, out_dir / "p_clear_skip_front.png")
                    if b_src and Path(b_src).exists():
                        shutil.copy2(b_src, out_dir / "p_clear_skip_back.png")

                    def _proj_gl(pts_w: Any, K: Any, cp: Any, Rc: Any) -> list[list[float]]:
                        fx, fy, cx, cy = [float(x) for x in K]
                        out: list[list[float]] = []
                        for pt in np.asarray(pts_w, float):
                            pc = np.asarray(Rc, float).T @ (pt - np.asarray(cp, float))
                            z = max(1e-5, -float(pc[2]))
                            out.append([round(cx + fx * float(pc[0]) / z, 2), round(cy - fy * float(pc[1]) / z, 2)])
                        return out

                    demo_rec = {
                        "episode_id": ep["episode_id"],
                        "regime": ep["regime"],
                        "event": ep["event"],
                        "target_rc": ep["target_rc"],
                        "gt_actual_rc": ep["hidden"]["gt_actual_rc"],
                        "front_img": "p_clear_skip_front.png",
                        "back_img": "p_clear_skip_back.png",
                        "front_holes_uv": _proj_gl(pr["est_holes_w"], pr["K_front"], pr["cp_front"], pr["Rc_front"]),
                        "back_holes_uv": _proj_gl(pb["est_holes_w"], pb["K_back"], pb["cp_back"], pb["Rc_back"]),
                        "front_probs": [[round(float(x), 6) for x in pr_] for pr_ in it["front_probs"]],
                        "back_probs": [[round(float(x), 6) for x in pr_] for pr_ in it["back_probs"]],
                        "r_now": float(sm_clr["evoi_agent"]["mean_decision_loss"]),
                    }
                    (out_dir / "clear_skip_demo_sample.json").write_text(json.dumps(demo_rec, indent=2), encoding="utf-8")
                    print(f"Found clear skip sample: {ep['episode_id']} img={f_src}", flush=True)
                    break
    else:
        dev_cache = _extract_cache(dev_eps)
        val_cache = _extract_cache(val_eps)

        # Calibrate P_vis(back) and Laplace-smoothed channel confusion eps_back on Val-60 ONLY
        p_vis_hits = 0
        for it in dev_cache:
            ep = it["ep"]
            hd = ep["hidden"]
            act_idx = int(hd["gt_actual_rc"][0]) * 2 + int(hd["gt_actual_rc"][1])
            if bool(it["back_crops"]["in_frame"][act_idx]) and int(hd["gt_back_slot_labels"][act_idx]) != 2:
                p_vis_hits += 1
        p_vis_back = round(float(p_vis_hits / max(1, len(dev_cache))), 4)

        _ = _attach_split_logits_and_probs(val_cache, model, device, 1.0, 1.0)
        val_front_logits = np.vstack([it["front_logits"][it["front_crops"]["in_frame"]] for it in val_cache])
        val_front_labels = np.concatenate([np.asarray(it["ep"]["hidden"]["gt_front_slot_labels"], dtype=np.int64)[it["front_crops"]["in_frame"]] for it in val_cache])
        val_back_logits = np.vstack([it["back_logits"][it["back_crops"]["in_frame"]] for it in val_cache])
        val_back_labels = np.concatenate([np.asarray(it["ep"]["hidden"]["gt_back_slot_labels"], dtype=np.int64)[it["back_crops"]["in_frame"]] for it in val_cache])
        t_front_val = _fit_temp_1d(val_front_logits, val_front_labels)
        t_back_val = _fit_temp_1d(val_back_logits, val_back_labels)

        val_cal = _attach_split_logits_and_probs(val_cache, model, device, t_front_val, t_back_val)
        test_cal = _attach_split_logits_and_probs(test_cache, model, device, t_front_val, t_back_val)

        val_post_correct = 0
        for it in val_cache:
            hd = it["ep"]["hidden"]
            gt_idx = int(hd["gt_actual_rc"][0]) * 2 + int(hd["gt_actual_rc"][1])
            pred_idx = int(np.argmax(it["back_probs"][:, 1]))
            val_post_correct += int(pred_idx == gt_idx)
        eps_back_val = round(float((len(val_cache) - val_post_correct + 1.0) / (len(val_cache) + 2.0)), 4)

        cal_payload = {
            "ckpt_file": str(ckpt_path),
            "ckpt_sha256": _sha256_file(ckpt_path),
            "fitted_temperature_combined_ckpt": round(ckpt_temp, 5),
            "fitted_temperature": round(t_front_val, 5),
            "val_front_only_temperature": t_front_val,
            "val_back_only_temperature": t_back_val,
            "dev_p_vis_back": p_vis_back,
            "val_obs_error_rate_laplace": eps_back_val,
            "val": val_cal,
            "test": test_cal,
        }
        (out_dir / "classifier_calibration_v2.json").write_text(json.dumps(cal_payload, indent=2), encoding="utf-8")

        print("[2/6] Tuning strictly on val & locking frozen_config_v2.json...", flush=True)
        tuned = _tune_on_val(val_cache, p_vis_back, DEFAULT_LOSS)
        tuned["frozen_params"]["obs_error_rate_val"] = eps_back_val
        tuned["val_method_summary"], _ = _eval_split(val_cache, list(tuned["val_method_summary"].keys()), tuned["frozen_params"], DEFAULT_LOSS)
        frozen_params = tuned["frozen_params"]
        frozen_payload = {
            "ckpt_sha256": cal_payload["ckpt_sha256"],
            "fitted_temperature": cal_payload["fitted_temperature"],
            "val_front_only_temperature": t_front_val,
            "val_back_only_temperature": t_back_val,
            "loss_cfg": DEFAULT_LOSS,
            **tuned,
        }
        (out_dir / "frozen_config_v2.json").write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")
        (out_dir / "val60_v2_summary.json").write_text(
            json.dumps({"loss_cfg": DEFAULT_LOSS, "val_method_summary": tuned["val_method_summary"]}, indent=2),
            encoding="utf-8",
        )

        print("[3/6] Evaluating locked 8 methods on held-out Test-120 + Causal Audit + Bootstraps...", flush=True)
        log_b1 = out_dir / "causal_log_test120_v2.jsonl"
        log_b2 = out_dir / "causal_log_always_v2.jsonl"
        for p in (log_b1, log_b2):
            if p.exists():
                p.unlink()

        all_methods = [
            "heuristic_hsv_relook",
            "no_relook",
            "fixed_back",
            "always_relook",
            "entropy_relook",
            "norm_entropy_relook",
            "action_entropy_relook",
            "evoi_agent",
        ]
        test_summary, test_rows = _eval_split(
            test_cache, all_methods, frozen_params, DEFAULT_LOSS, log_path=log_b1, log_path_always=log_b2
        )
        audit_b1 = audit_causal_jsonl(log_b1, max_budget=1)
        audit_b2 = audit_causal_jsonl(log_b2, max_budget=2)
        boot_ci = _paired_bootstrap(
            test_rows,
            ours="evoi_agent",
            baselines=[
                "heuristic_hsv_relook",
                "no_relook",
                "fixed_back",
                "always_relook",
                "entropy_relook",
                "norm_entropy_relook",
                "action_entropy_relook",
            ],
        )
        with (out_dir / "test120_v2_episodes.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(test_rows[0].keys()))
            w.writeheader()
            w.writerows(test_rows)

        if args.dump_episodes != "-":
            # Policy-independent dump for offline conformal calibration. Write-only;
            # never consulted by any decision, and never allowed to break the eval.
            try:
                _ = _attach_split_logits_and_probs(dev_cache, model, device, 1.0, 1.0)
                for it in dev_cache:
                    _record_episode_dump(it, frozen_params)
                # Derived beliefs are cfg-dependent: recompute all 360 with the LOCKED config.
                for it in list(dev_cache) + list(val_cache) + list(test_cache):
                    _refresh_dump_derived(it, frozen_params)
                dump_path = (
                    out_dir / "episode_dump_v2.jsonl"
                    if args.dump_episodes in ("", "default")
                    else Path(args.dump_episodes)
                )
                n_dump = _write_episode_dump(dump_path)
                by_split: dict[str, int] = {}
                for rec in EPISODE_DUMP.values():
                    s = str(rec["split"])
                    by_split[s] = by_split.get(s, 0) + 1
                print(f"[dump] {n_dump} episodes -> {dump_path} {by_split}", flush=True)
            except Exception as exc:  # noqa: BLE001 - dump must never fail the benchmark
                print(f"[dump] SKIPPED ({type(exc).__name__}: {exc})", flush=True)

        (out_dir / "test120_v2_summary.json").write_text(
            json.dumps(
                {
                    "n_val": len(val_cache),
                    "n_test": len(test_cache),
                    "frozen_params": frozen_params,
                    "test_methods": test_summary,
                    "paired_parent_bootstrap_95ci": boot_ci,
                    "causal_audit_budget1": audit_b1,
                    "causal_audit_budget2": audit_b2,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print("[4/6] Sweeping True Pareto curves & Total Cost sensitivity...", flush=True)
    evoi_curve = []
    for cm in [0.001, 0.003, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.35]:
        sm, _ = _eval_split(test_cache, ["evoi_agent"], {**frozen_params, "c_move_back": cm}, DEFAULT_LOSS)
        evoi_curve.append({"param": cm, **sm["evoi_agent"]})

    ent_curve = []
    for th in [0.05, 0.15, 0.25, 0.35, 0.45, 0.60, 0.75, 0.90, 1.05, 1.25, 1.50, 1.80, 2.10, 2.40, 2.70, 2.95, 3.15, 3.30]:
        sm, _ = _eval_split(test_cache, ["entropy_relook"], {**frozen_params, "entropy_thresh": th}, DEFAULT_LOSS)
        ent_curve.append({"param": th, **sm["entropy_relook"]})

    norm_curve = []
    for th in [0.05, 0.10, 0.15, 0.22, 0.30, 0.35, 0.42, 0.50, 0.58, 0.65, 0.72, 0.78, 0.84, 0.90, 0.94, 0.98]:
        sm, _ = _eval_split(test_cache, ["norm_entropy_relook"], {**frozen_params, "norm_entropy_thresh": th}, DEFAULT_LOSS)
        norm_curve.append({"param": th, **sm["norm_entropy_relook"]})

    act_curve = []
    for th in [0.02, 0.05, 0.10, 0.15, 0.22, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.98]:
        sm, _ = _eval_split(test_cache, ["action_entropy_relook"], {**frozen_params, "action_entropy_thresh": th}, DEFAULT_LOSS)
        act_curve.append({"param": th, **sm["action_entropy_relook"]})

    # Total expected cost vs physical move cost c_move (evaluating zero-retuning EVOI vs fixed AND fair Val-retuned baselines)
    ent_retune_grid = [0.05, 0.15, 0.25, 0.40, 0.55, 0.75, 1.00, 1.30, 1.65, 2.00, 2.40, 2.75, 3.10, 9.99]
    norm_retune_grid = [0.05, 0.10, 0.15, 0.22, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 0.98, 1.01]
    act_retune_grid = [0.02, 0.05, 0.10, 0.15, 0.22, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.98, 1.01]
    cost_sensitivity = []
    for cm in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]:
        sm_c, _ = _eval_split(
            test_cache,
            ["evoi_agent", "action_entropy_relook", "norm_entropy_relook", "entropy_relook", "fixed_back", "always_relook", "no_relook"],
            {**frozen_params, "c_move_back": cm},
            DEFAULT_LOSS,
        )
        row_c: dict[str, Any] = {"c_move": cm}
        for k, v in sm_c.items():
            row_c[k] = {
                "first_disp_acc": v["first_disp_acc"],
                "relook_rate": v["relook_rate"],
                "mean_decision_loss": v["mean_decision_loss"],
                "total_expected_cost": round(v["mean_decision_loss"] + cm * v["relook_rate"], 4),
            }
        # Fair per-c_move Val-60-retuned entropy baselines (minimizing Val-60 expected total cost at each c_move)
        for ret_key, mname, kparam, grid in [
            ("action_entropy_retuned", "action_entropy_relook", "action_entropy_thresh", act_retune_grid),
            ("norm_entropy_retuned", "norm_entropy_relook", "norm_entropy_thresh", norm_retune_grid),
            ("entropy_retuned", "entropy_relook", "entropy_thresh", ent_retune_grid),
        ]:
            bc_val, bt_val = 1e9, grid[0]
            for th in grid:
                smv, _ = _eval_split(val_cache, [mname], {**frozen_params, "c_move_back": cm, kparam: th}, DEFAULT_LOSS)
                c_val = smv[mname]["mean_decision_loss"] + cm * smv[mname]["relook_rate"]
                if c_val < bc_val - 1e-9:
                    bc_val, bt_val = c_val, th
            smt, _ = _eval_split(test_cache, [mname], {**frozen_params, "c_move_back": cm, kparam: bt_val}, DEFAULT_LOSS)
            vt = smt[mname]
            row_c[ret_key] = {
                "val_best_thresh": float(bt_val),
                "first_disp_acc": vt["first_disp_acc"],
                "relook_rate": vt["relook_rate"],
                "mean_decision_loss": vt["mean_decision_loss"],
                "total_expected_cost": round(vt["mean_decision_loss"] + cm * vt["relook_rate"], 4),
            }
        cost_sensitivity.append(row_c)

    (out_dir / "pareto_and_cost_v2.json").write_text(
        json.dumps(
            {
                "evoi_curve": evoi_curve,
                "entropy_curve": ent_curve,
                "norm_entropy_curve": norm_curve,
                "action_entropy_curve": act_curve,
                "cost_sensitivity": cost_sensitivity,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if not args.remediate_only:
        print("[5/6] Running 6-component Ablations & 20-seed Imperfect-Wrist Stress Test...", flush=True)
        ablation_specs = [
            ("full_evoi_agent", {}),
            ("wo_single_tube_invariant", {"use_single_tube_invariant": False}),
            ("wo_unknown_occlusion_mass", {"preserve_unknown_mass": False}),
            ("wo_temperature_scaling", {"use_temperature": False}),
            ("w_legacy_irreversible_pruning_001", {"min_prob_prune": 0.01}),
            ("w_legacy_plausible_gate_010", {"use_plausible_gate": True, "plausible_thresh": 0.10}),
            ("w_legacy_dominated_handoff_050", {"loss_override": {**DEFAULT_LOSS, "handoff_human": 0.50}}),
        ]
        ablations: dict[str, Any] = {}
        for name, opts in ablation_specs:
            kw = dict(opts)
            lcfg = kw.pop("loss_override", DEFAULT_LOSS)
            sm, _ = _eval_split(test_cache, ["evoi_agent"], frozen_params, lcfg, **kw)
            ablations[name] = sm["evoi_agent"]
        (out_dir / "ablations_v2.json").write_text(json.dumps(ablations, indent=2), encoding="utf-8")

        # Noisy wrist view stress test (1 - p_vis = 0, 10%, 20%, 30%, 20 deterministic seeds each)
        stress_methods = ["no_relook", "fixed_back", "norm_entropy_relook", "action_entropy_relook", "evoi_agent"]
        stress_results: list[dict[str, Any]] = []
        base_obs_err = float(frozen_params.get("obs_error_rate_val", 0.0))
        for fail_rate in [0.0, 0.10, 0.20, 0.30]:
            p_vis_eff = round(1.0 - fail_rate, 2)
            seed_metrics: dict[str, list[dict[str, float]]] = {m: [] for m in stress_methods}
            n_mc = 1 if fail_rate == 0.0 else 20
            for sd in range(n_mc):
                rng_s = np.random.default_rng(7000 + sd + int(fail_rate * 1000))
                rows_s: list[dict[str, Any]] = []
                cfg_s = {**frozen_params, "p_vis_back": p_vis_eff}
                for it in test_cache:
                    wrist_occl = bool(rng_s.random() < fail_rate)
                    for m in stress_methods:
                        rows_s.append(
                            _run_episode(
                                it,
                                m,
                                cfg_s,
                                DEFAULT_LOSS,
                                wrist_occluded_override=wrist_occl,
                                obs_error_rate=max(base_obs_err, 0.01 if fail_rate > 0 else 0.0),
                            )
                        )
                sm_s = _summarize_rows(rows_s, stress_methods, c_eval=float(cfg_s["c_move_back"]))
                for m in stress_methods:
                    seed_metrics[m].append(
                        {
                            "acc": sm_s[m]["first_disp_acc"],
                            "fa": sm_s[m]["false_accept_rate"],
                            "handoff": sm_s[m]["handoff_rate"],
                            "relook": sm_s[m]["relook_rate"],
                            "cost": sm_s[m]["total_cost_at_cfg_c"],
                        }
                    )
            agg = {"wrist_fail_rate": fail_rate, "p_vis_effective": p_vis_eff}
            for m in stress_methods:
                arr = seed_metrics[m]
                agg[m] = {
                    "acc_mean": round(float(np.mean([x["acc"] for x in arr])), 4),
                    "acc_std": round(float(np.std([x["acc"] for x in arr])), 4),
                    "false_accept_mean": round(float(np.mean([x["fa"] for x in arr])), 4),
                    "handoff_mean": round(float(np.mean([x["handoff"] for x in arr])), 4),
                    "relook_mean": round(float(np.mean([x["relook"] for x in arr])), 4),
                    "cost_mean": round(float(np.mean([x["cost"] for x in arr])), 4),
                }
            stress_results.append(agg)
        (out_dir / "noisy_wrist_stress_v2.json").write_text(json.dumps(stress_results, indent=2), encoding="utf-8")

    print("[6/6] Computing 360-ep pre/post RGB-D stats + 20-seed robustness & timing...", flush=True)
    # 360-episode manifest pose_source & pre/post summary
    manifest_stats: dict[str, Any] = {}
    for reg_name in ("clear", "pre_occluded", "post_target_occluded", "post_nontarget_occluded"):
        sub_e = [e for e in all_eps if e["regime"] == reg_name]
        p95s = [float(e["post_release"]["reg_p95_mm_debug"]) for e in sub_e]
        pre_res = [float(e["pre_grasp"]["res_mm"]) for e in sub_e]
        src_counts: dict[str, int] = {}
        for e in sub_e:
            ps = str(e["post_release"]["pose_source"])
            src_counts[ps] = src_counts.get(ps, 0) + 1
        manifest_stats[reg_name] = {
            "n": len(sub_e),
            "post_p95_median_mm": round(float(np.median(p95s)), 3),
            "post_p95_p95_mm": round(float(np.percentile(p95s, 95)), 3),
            "post_p95_max_mm": round(float(np.max(p95s)), 3),
            "pre_surface_res_median_mm": round(float(np.median(pre_res)), 3),
            "pre_surface_res_max_mm": round(float(np.max(pre_res)), 3),
            "pre_vis_median": round(float(np.median([float(e["pre_grasp"]["visible_ratio"]) for e in sub_e])), 3),
            "post_vis_median": round(float(np.median([float(e["post_release"]["visible_ratio"]) for e in sub_e])), 3),
            "pose_source_counts": src_counts,
        }

    rob = _run_rgbd_robustness_and_timing()
    rob["dataset360_manifest_stats"] = manifest_stats
    rob["elapsed_total_s"] = round(time.time() - t0, 2)
    (out_dir / "rgbd_robustness_v2.json").write_text(json.dumps(rob, indent=2), encoding="utf-8")

    print("ALL V2 BENCHMARKS DONE in %.1fs" % (time.time() - t0))
    if not args.remediate_only:
        print("VAL60:", {k: (v["first_disp_acc"], v["relook_rate"]) for k, v in tuned["val_method_summary"].items()})
        print("TEST120:", {k: (v["first_disp_acc"], v["relook_rate"], v["false_accept_rate"], v["handoff_rate"]) for k, v in test_summary.items()})
        print("ABLATIONS:", {k: (v["first_disp_acc"], v["relook_rate"], v["false_accept_rate"], v["handoff_rate"]) for k, v in ablations.items()})
    print("TIMING:", rob["timing_benchmark"])


if __name__ == "__main__":
    main()
