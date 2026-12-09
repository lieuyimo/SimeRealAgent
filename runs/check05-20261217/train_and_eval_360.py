#!/usr/bin/env python3
"""Train SlotOccupancyNet on dev, freeze thresholds on val, evaluate 5 methods on held-out test.

Strict split hygiene:
- dev (pid 0..59, 180 ep): train frozen MobileNetV3-Small head + calibrate P_vis(back).
- val (pid 60..79, 60 ep): fit temperature scaling T + grid-search frozen policy thresholds.
- Save slot_classifier_frozen.pt & frozen_config.json BEFORE evaluating test.
- test (pid 80..119, 120 ep): single-pass locked evaluation of all 5 methods via
  ObservationGateway(budget=1) with causal JSONL audit and paired parent bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

_THIS_FILE = Path(__file__).resolve()
for _cand in (_THIS_FILE.parents[2] / "src", _THIS_FILE.parent / "src", Path("/tmp/p1_run/src")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from webar_agent.evoi import (
    DEFAULT_LOSS,
    EVOIAgentPolicy,
    EntropyRelookPolicy,
    FixedRelookPolicy,
    NoRelookPolicy,
)
from webar_agent.gateway import ObservationGateway, audit_causal_jsonl
from webar_agent.scorer import score_episode_dispositions
from webar_agent.slot_classifier import (
    CLASS_NAMES,
    SlotOccupancyNet,
    bayesian_fuse_post_belief,
    bayesian_fuse_pre_belief,
    extract_slot_crops,
    geometric_color_post_belief,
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
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _extract_crops_for_episodes(
    episodes: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Extract estimated-pose slot crops, labels, and view tags for dev/val/test."""
    crops_list: list[np.ndarray] = []
    labels_list: list[int] = []
    views_list: list[int] = []  # 0 = front, 1 = back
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
        for i in range(10):
            if fc["in_frame"][i]:
                crops_list.append(fc["crops"][i])
                labels_list.append(int(hd["gt_front_slot_labels"][i]))
                views_list.append(0)
            if bc["in_frame"][i]:
                crops_list.append(bc["crops"][i])
                labels_list.append(int(hd["gt_back_slot_labels"][i]))
                views_list.append(1)

        cache.append(
            {
                "ep": ep,
                "front_crops": fc,
                "back_crops": bc,
            }
        )

    return (
        np.asarray(crops_list, dtype=np.uint8),
        np.asarray(labels_list, dtype=np.int64),
        np.asarray(views_list, dtype=np.int64),
        cache,
    )


def _augment_batch(x_bchw: torch.Tensor) -> torch.Tensor:
    # Mild geometric + photometric augmentation on dev training crops
    if torch.rand(1, device=x_bchw.device).item() < 0.5:
        x_bchw = torch.flip(x_bchw, dims=[3])
    gain = 0.90 + 0.20 * torch.rand((x_bchw.shape[0], 1, 1, 1), device=x_bchw.device)
    bias = -0.05 + 0.10 * torch.rand((x_bchw.shape[0], 1, 1, 1), device=x_bchw.device)
    return torch.clamp(x_bchw * gain + bias, 0.0, 1.0)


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
        "macro_f1": round(float(np.mean(f1s)), 4),
        "ece": _compute_ece(probs, labels),
        "per_class": per_class,
    }


def _train_dev_classifier(
    dev_crops: np.ndarray,
    dev_labels: np.ndarray,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 128,
) -> tuple[SlotOccupancyNet, dict[str, Any]]:
    torch.manual_seed(20261217)
    np.random.seed(20261217)
    model = SlotOccupancyNet(pretrained_backbone=True, hidden_dim=128).to(device)

    counts = np.bincount(dev_labels, minlength=3).astype(float)
    raw_w = (len(dev_labels) / (3.0 * np.maximum(counts, 1.0))) ** 0.7
    raw_w = raw_w / np.mean(raw_w)
    weight_t = torch.tensor(raw_w, dtype=torch.float32, device=device)

    x_tensor = torch.from_numpy(np.transpose(dev_crops.astype(np.float32) / 255.0, (0, 3, 1, 2)))
    y_tensor = torch.from_numpy(dev_labels)
    loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=batch_size, shuffle=True)

    opt = torch.optim.AdamW(model.head.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(weight=weight_t)

    last_loss = 0.0
    for _ep in range(epochs):
        model.train(True)
        ep_loss = 0.0
        n_seen = 0
        for bx, by in loader:
            bx = _augment_batch(bx.to(device))
            by = by.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item()) * len(by)
            n_seen += len(by)
        sched.step()
        last_loss = ep_loss / max(1, n_seen)

    model.eval()
    return model, {
        "n_dev_crops": int(len(dev_labels)),
        "dev_class_counts": {CLASS_NAMES[i]: int(counts[i]) for i in range(3)},
        "class_weights": [round(float(v), 4) for v in raw_w],
        "epochs": epochs,
        "final_dev_loss": round(last_loss, 5),
    }


def _fit_temperature_on_val(
    model: SlotOccupancyNet,
    val_crops: np.ndarray,
    val_labels: np.ndarray,
    val_views: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    x_val = torch.from_numpy(np.transpose(val_crops.astype(np.float32) / 255.0, (0, 3, 1, 2))).to(device)
    y_val = torch.from_numpy(val_labels).to(device)

    logits_chunks = []
    with torch.no_grad():
        for i in range(0, len(x_val), 256):
            logits_chunks.append(model(x_val[i : i + 256]))
    logits_all = torch.cat(logits_chunks, dim=0)

    probs_before = F.softmax(logits_all, dim=-1).cpu().numpy()
    metrics_before = _classification_metrics(probs_before, val_labels)
    nll_before = float(F.cross_entropy(logits_all, y_val).item())

    log_t = nn.Parameter(torch.zeros(1, device=device))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        t_val = torch.clamp(torch.exp(log_t), min=0.2, max=5.0)
        loss = F.cross_entropy(logits_all / t_val, y_val)
        loss.backward()
        return loss

    opt.step(_closure)
    fitted_t = float(torch.clamp(torch.exp(log_t.detach()), min=0.2, max=5.0).item())
    with torch.no_grad():
        model.temperature.fill_(fitted_t)
        probs_after = F.softmax(logits_all / fitted_t, dim=-1).cpu().numpy()
    nll_after = float(F.cross_entropy(logits_all / fitted_t, y_val).item())
    metrics_after = _classification_metrics(probs_after, val_labels)
    front_mask = val_views == 0
    back_mask = val_views == 1
    metrics_front = _classification_metrics(probs_after[front_mask], val_labels[front_mask])
    metrics_back = _classification_metrics(probs_after[back_mask], val_labels[back_mask])

    return {
        "fitted_temperature": round(fitted_t, 5),
        "nll_before": round(nll_before, 5),
        "nll_after": round(nll_after, 5),
        "val_metrics_before": metrics_before,
        "val_metrics_after": metrics_after,
        "val_metrics_front": metrics_front,
        "val_metrics_back": metrics_back,
    }


def _attach_predictions(
    cache: list[dict[str, Any]], model: SlotOccupancyNet
) -> None:
    for item in cache:
        item["front_probs"] = model.predict_probs(item["front_crops"]["crops"])
        item["back_probs"] = model.predict_probs(item["back_crops"]["crops"])


def _run_method_on_episode(
    item: dict[str, Any],
    method_name: str,
    cfg: dict[str, Any],
    loss_cfg: dict[str, float],
    log_path: Path | None = None,
) -> dict[str, Any]:
    ep = item["ep"]
    fc = item["front_crops"]
    bc = item["back_crops"]
    front_probs = item["front_probs"]
    back_probs = item["back_probs"]

    target_rc = (int(ep["target_rc"][0]), int(ep["target_rc"][1]))
    order = UserOrder("centrifuge_10slot_2", target_rc[0], target_rc[1])
    pre = ep["pre_grasp"]
    post = ep["post_release"]
    hd = ep["hidden"]

    view_specs = [
        ViewSpec("back", p_vis=float(cfg["p_vis_back"]), c_move=float(cfg["c_move_back"]), reachable=True),
        ViewSpec("right", p_vis=0.0, c_move=0.14, reachable=False),
    ]

    front_obs = ObservationFeatures(
        view_id="front",
        blue_ratio=float(np.mean(fc["blue_ratios"])),
        orange_ratio=float(np.max(fc["orange_ratios"])),
        rack_visible=bool(post["visible_ratio"] > 0.10),
        tube_visible=bool(np.max(fc["orange_ratios"]) > 0.015),
        occluded=bool(
            pre["visible_ratio"] < float(cfg["vis_occl_thresh"])
            or post["visible_ratio"] < float(cfg["vis_occl_thresh"])
        ),
        n_pose_solutions=int(pre["n_sol_mod180"]),
    )
    back_obs = ObservationFeatures(
        view_id="back",
        blue_ratio=float(np.mean(bc["blue_ratios"])),
        orange_ratio=float(np.max(bc["orange_ratios"])),
        rack_visible=bool(hd["pre_back"]["visible_ratio"] > 0.15 or np.any(bc["in_frame"])),
        tube_visible=bool(np.max(bc["orange_ratios"]) > 0.015),
        occluded=bool(hd["pre_back"]["visible_ratio"] < 0.15 and not np.any(bc["in_frame"])),
    )
    gw = ObservationGateway(
        episode_id=f"{ep['episode_id']}_{method_name}",
        user_order=order,
        initial_obs=front_obs,
        hidden_views={"back": back_obs},
        budget=1,
        log_path=log_path,
    )
    _ = gw.observe_initial()

    shift_thresh = float(cfg["shift_thresh_mm"])
    occl_w = float(cfg["occl_prior_weight"])
    plaus_th = float(cfg["plausible_thresh"])

    # ---- Build policy object cleanly for pre_grasp & post_release ----
    if method_name == "no_relook":
        pol_pre = NoRelookPolicy(loss_cfg, plaus_th)
        pol_post = NoRelookPolicy(loss_cfg, plaus_th)
    elif method_name == "fixed_back":
        fixed_cp = cfg["fixed_checkpoint"]
        pol_pre = (
            FixedRelookPolicy("back", loss_cfg, plaus_th)
            if fixed_cp == "pre_grasp"
            else NoRelookPolicy(loss_cfg, plaus_th)
        )
        pol_post = (
            FixedRelookPolicy("back", loss_cfg, plaus_th)
            if fixed_cp == "post_release"
            else NoRelookPolicy(loss_cfg, plaus_th)
        )
    elif method_name == "entropy_relook":
        pol_pre = EntropyRelookPolicy(float(cfg["entropy_thresh"]), loss_cfg, plaus_th)
        pol_post = EntropyRelookPolicy(float(cfg["entropy_thresh"]), loss_cfg, plaus_th)
    elif method_name == "geom_memory_relook":
        pol_pre = EntropyRelookPolicy(float(cfg["geom_entropy_thresh"]), loss_cfg, plaus_th)
        pol_post = EntropyRelookPolicy(float(cfg["geom_entropy_thresh"]), loss_cfg, plaus_th)
    else:
        pol_pre = EVOIAgentPolicy(loss_cfg, plaus_th)
        pol_post = EVOIAgentPolicy(loss_cfg, plaus_th)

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
        vis_occl_thresh=float(cfg["vis_occl_thresh"]),
    )
    pre_dec = pol_pre.decide(Checkpoint.PRE_GRASP, pre_hyps, view_specs, gw.budget)
    gw.log_decision_before_reveal(pre_dec)

    est_shifted = abs(float(post["rack_shift_est_mm"])) >= shift_thresh
    if pre_dec.should_relook and pre_dec.chosen_view is not None:
        _ = gw.request_relook(pre_dec.chosen_view, pre_dec)
        post_pre_hyps = bayesian_fuse_pre_belief(
            pre_hyps,
            relook_rack_shift_mm=hd["pre_back"]["rack_shift_est_mm"],
            relook_visible_ratio=float(hd["pre_back"]["visible_ratio"]),
            shift_thresh_mm=shift_thresh,
            p_vis=float(cfg["p_vis_back"]),
        )
        final_pre = NoRelookPolicy(loss_cfg, plaus_th).decide(
            Checkpoint.PRE_GRASP, post_pre_hyps, view_specs, gw.budget
        )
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
        if hd["pre_back"]["rack_shift_est_mm"] is not None:
            est_shifted = abs(float(hd["pre_back"]["rack_shift_est_mm"])) >= shift_thresh

    # ---- Checkpoint 2: POST_RELEASE ----
    if method_name == "geom_memory_relook":
        post_hyps = geometric_color_post_belief(
            user_order=order,
            orange_ratios=fc["orange_ratios"],
            dark_hand_ratios=fc["dark_hand_ratios"],
            in_frame=fc["in_frame"],
            rack_shifted=est_shifted,
            orange_thresh=float(cfg["geom_orange_thresh"]),
            hand_thresh=float(cfg["geom_hand_thresh"]),
            occl_prior_weight=occl_w,
        )
    else:
        post_hyps = slot_probs_to_post_belief(
            user_order=order,
            slot_probs=front_probs,
            in_frame=fc["in_frame"],
            rack_shifted=est_shifted,
            occl_prior_weight=occl_w,
        )

    post_dec = pol_post.decide(Checkpoint.POST_RELEASE, post_hyps, view_specs, gw.budget)
    gw.log_decision_before_reveal(post_dec)

    if post_dec.should_relook and post_dec.chosen_view is not None:
        _ = gw.request_relook(post_dec.chosen_view, post_dec)
        if method_name == "geom_memory_relook":
            relook_pseudo = np.zeros((10, 3), dtype=float)
            for s_i in range(10):
                if not bc["in_frame"][s_i]:
                    relook_pseudo[s_i] = [0.20, 0.20, 0.60]
                elif bc["orange_ratios"][s_i] >= float(cfg["geom_orange_thresh"]):
                    relook_pseudo[s_i] = [0.05, 0.90, 0.05]
                elif bc["dark_hand_ratios"][s_i] >= float(cfg["geom_hand_thresh"]):
                    relook_pseudo[s_i] = [0.08, 0.12, 0.80]
                else:
                    relook_pseudo[s_i] = [0.90, 0.05, 0.05]
            post_post_hyps = bayesian_fuse_post_belief(
                post_hyps, relook_pseudo, bc["in_frame"], occl_prior_weight=occl_w
            )
        else:
            post_post_hyps = bayesian_fuse_post_belief(
                post_hyps, back_probs, bc["in_frame"], occl_prior_weight=occl_w
            )
        final_post = NoRelookPolicy(loss_cfg, plaus_th).decide(
            Checkpoint.POST_RELEASE, post_post_hyps, view_specs, gw.budget
        )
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
    return {
        "episode_id": ep["episode_id"],
        "pid": int(ep["pid"]),
        "split": ep["split"],
        "event": ep["event"],
        "regime": ep["regime"],
        "method": method_name,
        **sc,
    }


def _evaluate_split(
    cache: list[dict[str, Any]],
    methods: list[str],
    cfg: dict[str, Any],
    loss_cfg: dict[str, float],
    log_path: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for item in cache:
        for mname in methods:
            rows.append(_run_method_on_episode(item, mname, cfg, loss_cfg, log_path=log_path))

    summary: dict[str, Any] = {}
    for mname in methods:
        sub = [r for r in rows if r["method"] == mname]
        n = len(sub)
        summary[mname] = {
            "n": n,
            "first_disp_acc": round(sum(r["both_first_dispositions_correct"] for r in sub) / max(1, n), 4),
            "pre_acc": round(sum(r["pre_correct"] for r in sub) / max(1, n), 4),
            "post_acc": round(sum(r["post_correct"] for r in sub) / max(1, n), 4),
            "false_accept_rate": round(sum(r["false_accept"] for r in sub) / max(1, n), 4),
            "false_alarm_rate": round(sum(r["false_alarm"] for r in sub) / max(1, n), 4),
            "relook_rate": round(sum(r["relook_count"] for r in sub) / max(1, n), 4),
            "total_relooks": int(sum(r["relook_count"] for r in sub)),
            "by_event": {},
            "by_regime": {},
        }
        for ev in ("normal", "moved", "neighbor"):
            s_ev = [r for r in sub if r["event"] == ev]
            summary[mname]["by_event"][ev] = {
                "n": len(s_ev),
                "first_disp_acc": round(
                    sum(r["both_first_dispositions_correct"] for r in s_ev) / max(1, len(s_ev)), 4
                ),
                "false_accept_rate": round(sum(r["false_accept"] for r in s_ev) / max(1, len(s_ev)), 4),
                "relook_rate": round(sum(r["relook_count"] for r in s_ev) / max(1, len(s_ev)), 4),
            }
        for reg in ("clear", "pre_occluded", "post_target_occluded", "post_nontarget_occluded"):
            s_rg = [r for r in sub if r["regime"] == reg]
            summary[mname]["by_regime"][reg] = {
                "n": len(s_rg),
                "first_disp_acc": round(
                    sum(r["both_first_dispositions_correct"] for r in s_rg) / max(1, len(s_rg)), 4
                ),
                "false_accept_rate": round(sum(r["false_accept"] for r in s_rg) / max(1, len(s_rg)), 4),
                "relook_rate": round(sum(r["relook_count"] for r in s_rg) / max(1, len(s_rg)), 4),
            }
    return summary, rows


def _paired_parent_bootstrap(
    rows: list[dict[str, Any]],
    ours: str,
    baselines: list[str],
    n_resamples: int = 10000,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Paired parent-level bootstrap 95% CI (resampling independent parents with replacement)."""
    pids = sorted({int(r["pid"]) for r in rows})
    by_method_pid: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for r in rows:
        by_method_pid.setdefault(r["method"], {}).setdefault(int(r["pid"]), []).append(r)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(pids), size=(n_resamples, len(pids)))

    out: dict[str, Any] = {}
    metrics = ("both_first_dispositions_correct", "false_accept", "relook_count")
    metric_labels = {
        "both_first_dispositions_correct": "delta_first_disp_acc",
        "false_accept": "delta_false_accept_rate",
        "relook_count": "delta_relook_rate",
    }

    for base in baselines:
        comp: dict[str, Any] = {}
        for mkey in metrics:
            ours_p = np.array(
                [np.mean([r[mkey] for r in by_method_pid[ours][p]]) for p in pids], dtype=float
            )
            base_p = np.array(
                [np.mean([r[mkey] for r in by_method_pid[base][p]]) for p in pids], dtype=float
            )
            diff_p = ours_p - base_p
            mean_diff = float(np.mean(diff_p))
            samples = np.mean(diff_p[boot_idx], axis=1)
            ci_lo, ci_hi = np.percentile(samples, [2.5, 97.5])
            comp[metric_labels[mkey]] = {
                "mean_diff": round(mean_diff, 4),
                "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
            }
        out[f"{ours}_vs_{base}"] = comp
    return out


def _tune_frozen_config_on_val(
    val_cache: list[dict[str, Any]], p_vis_back: float, loss_cfg: dict[str, float]
) -> dict[str, Any]:
    """Strictly select all policy parameters on val ONLY before touching test."""
    base = {
        "p_vis_back": p_vis_back,
        "shift_thresh_mm": 18.0,
        "plausible_thresh": 0.10,
        "vis_occl_thresh": 0.72,
        "occl_prior_weight": 0.35,
        "c_move_back": 0.08,
        "entropy_thresh": 0.45,
        "fixed_checkpoint": "post_release",
        "geom_orange_thresh": 0.015,
        "geom_hand_thresh": 0.18,
        "geom_entropy_thresh": 0.45,
    }

    # 1. Tune EVOI parameters
    best_evoi_score = -1e9
    best_evoi = (0.08, 0.35, 0.72)
    for c_mv in (0.04, 0.06, 0.08):
        for oc_w in (0.25, 0.35, 0.50):
            for v_th in (0.60, 0.72, 0.82):
                cand = {**base, "c_move_back": c_mv, "occl_prior_weight": oc_w, "vis_occl_thresh": v_th}
                sm, _ = _evaluate_split(val_cache, ["evoi_agent"], cand, loss_cfg)
                m = sm["evoi_agent"]
                obj = m["first_disp_acc"] - 0.15 * m["relook_rate"] - 0.50 * m["false_accept_rate"]
                if obj > best_evoi_score:
                    best_evoi_score = obj
                    best_evoi = (c_mv, oc_w, v_th)
    base["c_move_back"], base["occl_prior_weight"], base["vis_occl_thresh"] = best_evoi

    # 2. Tune Entropy baseline threshold
    best_ent_score = -1e9
    best_ent_th = 0.45
    for e_th in (0.35, 0.45, 0.55, 0.65, 0.75):
        cand = {**base, "entropy_thresh": e_th}
        sm, _ = _evaluate_split(val_cache, ["entropy_relook"], cand, loss_cfg)
        m = sm["entropy_relook"]
        obj = m["first_disp_acc"] - 0.15 * m["relook_rate"] - 0.50 * m["false_accept_rate"]
        if obj > best_ent_score:
            best_ent_score = obj
            best_ent_th = e_th
    base["entropy_thresh"] = best_ent_th

    # 3. Pick best fixed checkpoint for Baseline 3
    best_fix_cp = "post_release"
    best_fix_acc = -1.0
    for cp in ("pre_grasp", "post_release"):
        cand = {**base, "fixed_checkpoint": cp}
        sm, _ = _evaluate_split(val_cache, ["fixed_back"], cand, loss_cfg)
        acc = sm["fixed_back"]["first_disp_acc"]
        if acc > best_fix_acc:
            best_fix_acc = acc
            best_fix_cp = cp
    base["fixed_checkpoint"] = best_fix_cp

    # 4. Tune Baseline 1 geometric/color frontend thresholds
    best_g_score = -1e9
    best_g = (0.015, 0.18, 0.45)
    for o_th in (0.010, 0.016, 0.025):
        for h_th in (0.12, 0.18, 0.25):
            for ge_th in (0.40, 0.55):
                cand = {
                    **base,
                    "geom_orange_thresh": o_th,
                    "geom_hand_thresh": h_th,
                    "geom_entropy_thresh": ge_th,
                }
                sm, _ = _evaluate_split(val_cache, ["geom_memory_relook"], cand, loss_cfg)
                m = sm["geom_memory_relook"]
                obj = m["first_disp_acc"] - 0.15 * m["relook_rate"] - 0.50 * m["false_accept_rate"]
                if obj > best_g_score:
                    best_g_score = obj
                    best_g = (o_th, h_th, ge_th)
    base["geom_orange_thresh"], base["geom_hand_thresh"], base["geom_entropy_thresh"] = best_g

    val_all, _ = _evaluate_split(
        val_cache,
        ["geom_memory_relook", "entropy_relook", "fixed_back", "no_relook", "evoi_agent"],
        base,
        loss_cfg,
    )
    return {"frozen_params": base, "val_method_summary": val_all}


def _write_report(
    out_dir: Path,
    dev_stats: dict[str, Any],
    temp_cal: dict[str, Any],
    frozen_cfg: dict[str, Any],
    test_summary: dict[str, Any],
    boot_ci: dict[str, Any],
    audit: dict[str, Any],
) -> None:
    lines = [
        "# Check 05 & 07 全量 360 试次实验报告（零真值泄漏 + MobileNetV3-Small）",
        "",
        "## 一、数据划分与 Dev 标定（严格防泄漏）",
        "",
        f"- 总规模：120 个独立父布局 × 3 事件 = 360 试次（`dev=60/180`, `val=20/60`, `test=40/120`）",
        f"- Dev 裁剪块数：{dev_stats['n_dev_crops']}（类别统计：`{dev_stats['dev_class_counts']}`）",
        f"- Dev 标定 `P_vis(back)`：**{frozen_cfg['frozen_params']['p_vis_back']:.4f}**",
        f"- Val 温度缩放校准：`T = {temp_cal['fitted_temperature']:.4f}`，NLL `{temp_cal['nll_before']:.4f} -> {temp_cal['nll_after']:.4f}`，ECE `{temp_cal['val_metrics_before']['ece']:.4f} -> {temp_cal['val_metrics_after']['ece']:.4f}`",
        f"- Val 槽位三分类准确率：**{temp_cal['val_metrics_after']['accuracy']*100:.2f}%**（Macro-F1 `{temp_cal['val_metrics_after']['macro_f1']:.4f}`），其中 `occupied={temp_cal['val_metrics_after']['per_class']['occupied']['accuracy']*100:.1f}%`, `occluded={temp_cal['val_metrics_after']['per_class']['occluded']['accuracy']*100:.1f}%`",
        "",
        "## 二、留出 Test 集（40 父布局 × 3 = 120 试次）五方法对比",
        "",
        "| 方法 | 首次处置准确率 | 误放行率 | 误报率 | 补看率 | 目标区遮挡准确率 | 非目标遮挡(准确率/补看) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mname in ("geom_memory_relook", "entropy_relook", "fixed_back", "no_relook", "evoi_agent"):
        m = test_summary[mname]
        to = m["by_regime"]["post_target_occluded"]
        nto = m["by_regime"]["post_nontarget_occluded"]
        lines.append(
            f"| `{mname}` | {m['first_disp_acc']*100:.1f}% | {m['false_accept_rate']*100:.1f}% | "
            f"{m['false_alarm_rate']*100:.1f}% | {m['relook_rate']*100:.1f}% ({m['total_relooks']}/{m['n']}) | "
            f"{to['first_disp_acc']*100:.1f}% | {nto['first_disp_acc']*100:.1f}% / {nto['relook_rate']*100:.1f}% |"
        )

    lines += [
        "",
        "## 三、配对父布局 Bootstrap 95% 置信区间（N=40 父布局, 10,000 次重采样）",
        "",
        "| 对比 | Δ准确率 [95% CI] | Δ误放行率 [95% CI] | Δ补看率 [95% CI] |",
        "|---|---|---|---|",
    ]
    for cname, vals in boot_ci.items():
        da = vals["delta_first_disp_acc"]
        dfa = vals["delta_false_accept_rate"]
        dr = vals["delta_relook_rate"]
        lines.append(
            f"| `{cname}` | {da['mean_diff']*100:+.1f}% [{da['ci95'][0]*100:+.1f}%, {da['ci95'][1]*100:+.1f}%] | "
            f"{dfa['mean_diff']*100:+.1f}% [{dfa['ci95'][0]*100:+.1f}%, {dfa['ci95'][1]*100:+.1f}%] | "
            f"{dr['mean_diff']*100:+.1f}% [{dr['ci95'][0]*100:+.1f}%, {dr['ci95'][1]*100:+.1f}%] |"
        )

    lines += [
        "",
        "## 四、因果日志审计",
        "",
        f"- `n_pre_reveal`: {audit['n_pre_reveal']} | `n_post_reveal`: {audit['n_post_reveal']} | `violations`: {audit['n_violations']} (`audit_passed={audit['audit_passed']}`)",
    ]
    (out_dir / "REPORT-CHECK05-07.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train dev classifier, freeze on val, evaluate test.")
    parser.add_argument("--manifest", default="/home/user/tmpwork/check05/dataset_360/episodes_manifest.jsonl")
    parser.add_argument("--out-dir", default="/home/user/tmpwork/check05")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    all_eps = _load_manifest(Path(args.manifest))
    dev_eps = [e for e in all_eps if e["split"] == "dev"]
    val_eps = [e for e in all_eps if e["split"] == "val"]
    test_eps = [e for e in all_eps if e["split"] == "test"]
    print(f"Loaded episodes: dev={len(dev_eps)}, val={len(val_eps)}, test={len(test_eps)}", flush=True)

    # ---- Stage A: Dev training & P_vis calibration ----
    dev_crops, dev_labels, _dev_views, dev_cache = _extract_crops_for_episodes(dev_eps)
    model, dev_train_stats = _train_dev_classifier(dev_crops, dev_labels, device, epochs=args.epochs)

    # Calibrate P_vis(back) on dev ONLY: fraction of dev episodes where true slot is visible (not occluded & in frame)
    p_vis_hits = 0
    for item in dev_cache:
        ep = item["ep"]
        hd = ep["hidden"]
        act_idx = int(hd["gt_actual_rc"][0]) * 2 + int(hd["gt_actual_rc"][1])
        is_ok = (
            bool(item["back_crops"]["in_frame"][act_idx])
            and int(hd["gt_back_slot_labels"][act_idx]) != 2
        )
        p_vis_hits += int(is_ok)
    p_vis_back = round(float(p_vis_hits / max(1, len(dev_cache))), 4)
    print(f"[DEV] Trained {args.epochs} ep; P_vis(back) = {p_vis_back:.4f}", flush=True)

    # ---- Stage B: Val calibration & threshold freeze ----
    val_crops, val_labels, val_views, val_cache = _extract_crops_for_episodes(val_eps)
    temp_cal = _fit_temperature_on_val(model, val_crops, val_labels, val_views, device)
    _attach_predictions(val_cache, model)
    tuned = _tune_frozen_config_on_val(val_cache, p_vis_back, DEFAULT_LOSS)
    print(
        f"[VAL] acc={temp_cal['val_metrics_after']['accuracy']*100:.2f}% "
        f"(front={temp_cal['val_metrics_front']['accuracy']*100:.2f}%, "
        f"back={temp_cal['val_metrics_back']['accuracy']*100:.2f}%) "
        f"T={temp_cal['fitted_temperature']:.3f} frozen={tuned['frozen_params']}",
        flush=True,
    )

    ckpt_path = out_dir / "slot_classifier_frozen.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "temperature": temp_cal["fitted_temperature"],
            "dev_train_stats": dev_train_stats,
            "val_calibration": temp_cal,
        },
        ckpt_path,
    )
    frozen_cfg = {
        "ckpt_file": str(ckpt_path),
        "ckpt_sha256": _sha256_file(ckpt_path),
        "loss_cfg": DEFAULT_LOSS,
        "dev_train_stats": dev_train_stats,
        "val_calibration": temp_cal,
        **tuned,
    }
    (out_dir / "frozen_config.json").write_text(
        json.dumps(frozen_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ---- Stage C: Held-out Test Evaluation (SINGLE PASS) ----
    _tcrops, _tlabels, _tviews, test_cache = _extract_crops_for_episodes(test_eps)
    _attach_predictions(test_cache, model)
    test_slot_probs = np.vstack(
        [
            it["front_probs"][it["front_crops"]["in_frame"]]
            for it in test_cache
            if np.any(it["front_crops"]["in_frame"])
        ]
    )
    test_slot_gt = np.concatenate(
        [
            np.asarray(it["ep"]["hidden"]["gt_front_slot_labels"], dtype=np.int64)[
                it["front_crops"]["in_frame"]
            ]
            for it in test_cache
            if np.any(it["front_crops"]["in_frame"])
        ]
    )
    test_front_slot_metrics = _classification_metrics(test_slot_probs, test_slot_gt)

    causal_log_path = out_dir / "causal_log_test120.jsonl"
    if causal_log_path.exists():
        causal_log_path.unlink()

    methods = ["geom_memory_relook", "entropy_relook", "fixed_back", "no_relook", "evoi_agent"]
    test_summary, test_rows = _evaluate_split(
        test_cache, methods, tuned["frozen_params"], DEFAULT_LOSS, log_path=causal_log_path
    )
    boot_ci = _paired_parent_bootstrap(
        test_rows,
        ours="evoi_agent",
        baselines=["geom_memory_relook", "entropy_relook", "fixed_back", "no_relook"],
        n_resamples=10000,
    )
    audit = audit_causal_jsonl(causal_log_path)

    episodes_csv = out_dir / "test120_episodes.csv"
    with episodes_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(test_rows[0].keys()))
        w.writeheader()
        w.writerows(test_rows)

    summary_payload = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_dev": len(dev_eps),
        "n_val": len(val_eps),
        "n_test": len(test_eps),
        "dev_p_vis_back": p_vis_back,
        "val_calibration": temp_cal,
        "test_front_slot_classifier": test_front_slot_metrics,
        "test_methods": test_summary,
        "paired_parent_bootstrap_95ci": boot_ci,
        "causal_audit": audit,
    }
    (out_dir / "test120_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_report(out_dir, dev_train_stats, temp_cal, frozen_cfg, test_summary, boot_ci, audit)

    print("TEST EVOI:", test_summary["evoi_agent"])
    print("TEST ENTROPY:", test_summary["entropy_relook"])
    print("TEST FIXED:", test_summary["fixed_back"])
    print("TEST GEOM:", test_summary["geom_memory_relook"])
    print("CAUSAL AUDIT:", audit)


if __name__ == "__main__":
    main()
