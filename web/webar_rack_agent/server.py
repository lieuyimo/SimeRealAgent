#!/usr/bin/env python3
"""Offline-capable Three.js 10-Slot WebAR Workbench Backend (Replay + Live RealSense).

Usage:
  Replay mode (default, uses held-out 3DGS test scenes + live Python backend):
    python server.py --port 8765

  Live Intel RealSense D435i mode tomorrow morning:
    python server.py --mode realsense --port 8765
"""

from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

WEB_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEB_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "paper" / "latex_neuro_symbolic" / "assets"
# Human-study trial frames live beside the workbench, not in the manuscript repo.
STUDY_ASSETS_DIR = Path(__file__).resolve().parent / "study_assets"
# Williams design from docs/HUMAN-STUDY-PROTOCOL-IRB.md §2 (A=baseline, B=uniform, C=selective).
WILLIAMS_SEQUENCES = ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"]
PRACTICE_PER_BLOCK = 2
SPRINT_DIR = REPO_ROOT / "runs" / "check05-20261217" / "v2_vr_sprint"
LOGS_DIR = WEB_DIR / "logs"

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from webar_agent.evoi import (
    DEFAULT_LOSS,
    EVOIAgentPolicy,
    EntropyRelookPolicy,
    FixedRelookPolicy,
    NoRelookPolicy,
    NormalizedEntropyRelookPolicy,
    shannon_entropy,
)
from webar_agent.gateway import ObservationGateway
from webar_agent.realsense_frontend import (
    AuxCameraCapture,
    RealSenseCapture,
    build_default_10slot_template,
    filter_flying_pixels_z,
    project_world_to_cv_uv,
    register_rack_cv_rgbd,
    segment_rack_hsv_mask,
)
from webar_agent.slot_classifier import (
    SlotOccupancyNet,
    bayesian_fuse_post_belief,
    bayesian_fuse_pre_belief,
    extract_slot_crops,
    hsv_cap_pseudo_probs,
    pre_grasp_rgbd_to_belief,
    slot_probs_to_post_belief,
)
from webar_agent.types import Checkpoint, ObservationFeatures, UserOrder, ViewSpec


# ---------------------------------------------------------------------------
# Study conditions
# ---------------------------------------------------------------------------
# no_relook      : front view + Tier-0 WebAR overlay, never relooks (Baseline A)
# always_relook  : force a wrist relook at EVERY checkpoint (Uniform B), budget 2
# neuro_evoi     : observation-marginalized EVOI gate (Selective C)
# naive_entropy  : normalized-entropy gate, kept as a legacy comparison arm
# separated_2d   : no relook AND no spatial overlay (legacy C1, NOT the Baseline;
#                  it confounds overlay with relook policy and must not be used
#                  as the control condition in the human study)
CONDITIONS = ("neuro_evoi", "no_relook", "always_relook", "naive_entropy", "separated_2d")


def relook_budget_for(condition: str) -> int:
    return 2 if condition == "always_relook" else 1


def make_relook_policy(condition: str, loss_cfg=DEFAULT_LOSS, obs_error_rate: float = 0.0):
    """Return (policy, budget) for a study condition."""
    if condition in ("no_relook", "separated_2d"):
        return NoRelookPolicy(loss_cfg), relook_budget_for(condition)
    if condition == "naive_entropy":
        return NormalizedEntropyRelookPolicy(0.25, loss_cfg), relook_budget_for(condition)
    if condition == "always_relook":
        return FixedRelookPolicy("back", loss_cfg), relook_budget_for(condition)
    return EVOIAgentPolicy(loss_cfg, obs_error_rate=obs_error_rate), relook_budget_for(condition)


PRE_SHIFT_THRESH_MM = 18.0
PRE_VIS_OCCL_THRESH = 0.6


def pre_grasp_block(
    ep: dict[str, Any],
    ep_key: str,
    order: "UserOrder",
    views: list,
    front_obs: "ObservationFeatures",
    condition: str,
    loss_cfg=DEFAULT_LOSS,
    obs_error_rate: float = 0.0,
) -> dict[str, Any]:
    """Run the PRE_GRASP checkpoint for one episode and return its payload.

    The pre-grasp event is fully determined by pure RGB-D registration metrics
    (shift estimate, visible ratio, symmetry multiplicity); it needs no image.
    If the episode metadata carries no pre-grasp record the block reports
    available=False instead of silently reusing post-release data.
    """
    pre = ep.get("pre_grasp")
    if not pre:
        return {
            "available": False,
            "reason": "pre_grasp metadata missing for this episode",
            "front_img_url": None,
            "back_img_url": None,
        }

    hyps = pre_grasp_rgbd_to_belief(
        user_order=order,
        rack_shift_est_mm=float(pre["rack_shift_est_mm"]),
        visible_ratio=float(pre["visible_ratio"]),
        n_sol=int(pre.get("n_sol_mod180", pre.get("n_sol", 1)) or 1),
        pose_margin=pre.get("margin"),
        shift_thresh_mm=PRE_SHIFT_THRESH_MM,
        vis_occl_thresh=PRE_VIS_OCCL_THRESH,
    )
    pol, budget = make_relook_policy(condition, loss_cfg, obs_error_rate)
    gw = ObservationGateway(
        f"{ep_key}:pre_grasp",
        order,
        front_obs,
        {"back": ObservationFeatures("back", 0.3, 0.05, True, True, False)},
        budget=budget,
    )
    dec = pol.decide(Checkpoint.PRE_GRASP, hyps, views, gw.budget)
    gw.log_decision_before_reveal(dec)

    final_hyps, final_dec = hyps, dec
    if dec.should_relook and dec.chosen_view == "back" and condition != "separated_2d":
        _ = gw.request_relook("back", dec)
        pb = ep.get("pre_back") or {}
        if pb.get("rack_shift_est_mm") is not None:
            final_hyps = bayesian_fuse_pre_belief(
                hyps,
                relook_rack_shift_mm=float(pb["rack_shift_est_mm"]),
                relook_visible_ratio=float(pb.get("visible_ratio", 0.0)),
                shift_thresh_mm=PRE_SHIFT_THRESH_MM,
                p_vis=1.0,
            )
        final_dec = NoRelookPolicy(loss_cfg).decide(Checkpoint.PRE_GRASP, final_hyps, views, gw.budget)

    gains = dec.net_gain_by_view or {}
    return {
        "available": True,
        "checkpoint": "pre_grasp",
        "shift_est_mm": round(float(pre["rack_shift_est_mm"]), 3),
        "visible_ratio": round(float(pre["visible_ratio"]), 4),
        "n_sol_mod180": int(pre.get("n_sol_mod180", pre.get("n_sol", 1)) or 1),
        "prior": [round(float(h.prob), 4) for h in hyps],
        "r_now": round(float(dec.r_now), 4),
        "evoi_net_gain": round(float(gains.get("back", float("nan"))), 4) if gains else None,
        "should_relook": bool(dec.should_relook),
        "budget_after": int(gw.budget),
        "initial_action": dec.recommended_action.value,
        "final_action": final_dec.recommended_action.value,
        "reason": dec.reason,
        # No pre-grasp camera frame exists in the current dataset (all rendered
        # assets are post-placement). Reported as null rather than faked.
        "front_img_url": None,
        "back_img_url": None,
    }


DEFAULT_OBS_ERROR_RATE = 0.0161

SCENE_ALIASES = {
    "clear": "p080_test_moved",
    "target_occl": "p081_test_normal",
    "nontarget_occl": "p088_test_neighbor",
}


class WorkbenchState:
    def __init__(self, mode: str = "replay", trial_pool: str | None = None) -> None:
        self.mode = mode
        self.obs_error_rate = DEFAULT_OBS_ERROR_RATE
        frozen_p = SPRINT_DIR / "frozen_config_v2.json"
        if frozen_p.is_file():
            try:
                fc_json = json.loads(frozen_p.read_text(encoding="utf-8"))
                val_eps = fc_json.get("frozen_params", {}).get("obs_error_rate_val")
                if val_eps is not None:
                    self.obs_error_rate = float(val_eps)
            except Exception:
                pass
        meta_path = ASSETS_DIR / "qualitative_meta.json"
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        clear_demo = SPRINT_DIR / "clear_skip_demo_sample.json"
        if clear_demo.is_file():
            cd = json.loads(clear_demo.read_text(encoding="utf-8"))
            ep_id = str(cd["episode_id"])
            self.meta[ep_id] = cd
            SCENE_ALIASES["clear"] = ep_id
        # P8: merge the locked trial pool so /api/frame can serve any of its 36 episodes.
        self.trial_pool: dict[str, Any] | None = None
        if trial_pool:
            tp = json.loads(Path(trial_pool).read_text(encoding="utf-8"))
            self.trial_pool = tp
            for block in tp["blocks"]:
                for t in block["trials"]:
                    self.meta[t["episode_id"]] = {
                        "regime": t["regime"],
                        "event": t["event"],
                        "target_rc": t["target_rc"],
                        "gt_actual_rc": t["gt_actual_rc"],
                        "front_img": t["front_img"],
                        "back_img": t["back_img"],
                        "pre_front_img": t.get("pre_front_img"),
                        "pre_back_img": t.get("pre_back_img"),
                        "front_holes_uv": t["front_holes_uv"],
                        "front_probs": t["front_probs"],
                        "back_probs": t["back_probs"],
                        "pre_grasp": t.get("pre_grasp"),
                        "pre_back": t.get("pre_back"),
                    }
            print(f"[trial-pool] loaded {tp['n_trials']} trials in {tp['n_blocks']} blocks, "
                  f"lock={tp['lock_sha256'][:12]}", flush=True)
        self.template = build_default_10slot_template(site_z_world=0.006, spacing_m=0.006)
        self.realsense = RealSenseCapture(width=640, height=480, fps=30)
        self.rs_connected, self.rs_msg = RealSenseCapture.probe_device()
        self._rs_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._latest_frame: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None
        self.live_started = False
        self.live_connected = False
        self.cached_plane: dict[str, Any] | None = None
        self._last_valid_pose: dict[str, Any] | None = None
        self._last_valid_ts: float = 0.0
        self.last_rgb: np.ndarray | None = None
        self.last_rgb_jpg: bytes | None = None
        self.aux_cam = AuxCameraCapture(width=640, height=480, fps=30)
        self._aux_lock = threading.Lock()
        self._aux_thread: threading.Thread | None = None
        self.aux_connected = False
        self.aux_msg = "Aux Cam: Unplugged"
        self.last_aux_jpg: bytes | None = None
        self.cls_model: SlotOccupancyNet | None = None
        if self.mode == "realsense":
            ckpt_p = REPO_ROOT / "runs" / "check05-20261217" / "slot_classifier_frozen.pt"
            if ckpt_p.is_file():
                try:
                    import torch

                    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                    mdl = SlotOccupancyNet(pretrained_backbone=False, hidden_dim=128)
                    mdl.load_state_dict(ck["state_dict"])
                    mdl.eval()
                    if torch.cuda.is_available():
                        mdl = mdl.cuda()
                    self.cls_model = mdl
                except Exception:
                    self.cls_model = None
            if self.rs_connected:
                self.live_started = self.realsense.start()
                self.live_connected = self.live_started
                if self.live_started:
                    for _ in range(3):
                        try:
                            warm = self.realsense.read(timeout_ms=1500)
                        except Exception:
                            warm = None
                        if warm is not None:
                            rgb_w, depth_w, k_w = warm
                            self._latest_frame = (rgb_w, depth_w, k_w, time.perf_counter())
                            ok_w, buf_w = cv2.imencode(".jpg", cv2.cvtColor(rgb_w, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                            if ok_w:
                                self.last_rgb_jpg = buf_w.tobytes()
            if not self.live_connected:
                self.last_rgb_jpg = self._make_disconnected_jpg(self.rs_msg)
            self._capture_thread = threading.Thread(target=self._capture_loop, name="realsense-capture", daemon=True)
            self._capture_thread.start()

            self.aux_connected = False
            self.aux_msg = "Aux Cam: Searching..."
            self._aux_thread = threading.Thread(target=self._aux_capture_loop, name="aux-cam-capture", daemon=True)
            self._aux_thread.start()

    @staticmethod
    def _make_disconnected_jpg(msg: str) -> bytes | None:
        canvas = np.full((480, 640, 3), (30, 23, 15), dtype=np.uint8)
        cv2.putText(canvas, "RealSense D435i Disconnected", (125, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (147, 197, 253), 2, cv2.LINE_AA)
        cv2.putText(canvas, str(msg)[:58], (115, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (203, 213, 225), 1, cv2.LINE_AA)
        cv2.putText(canvas, "Plug USB cable in to auto-reconnect...", (140, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (110, 231, 183), 1, cv2.LINE_AA)
        ok_j, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return buf.tobytes() if ok_j else None

    def _capture_loop(self) -> None:
        consec_fail = 0
        while not self._stop_evt.is_set():
            with self._rs_lock:
                connected = self.live_connected
            if connected:
                try:
                    frame = self.realsense.read(timeout_ms=1000)
                except Exception:
                    frame = None
                if frame is not None:
                    consec_fail = 0
                    rgb_u8, depth_m, k_cv = frame
                    with self._rs_lock:
                        self._latest_frame = (rgb_u8, depth_m, k_cv, time.perf_counter())
                else:
                    consec_fail += 1
                    if consec_fail >= 2:
                        self.realsense.stop()
                        consec_fail = 0
                        disc_msg = "Disconnected — waiting for USB reconnect"
                        disc_jpg = self._make_disconnected_jpg(disc_msg)
                        with self._rs_lock:
                            self._latest_frame = None
                            self.cached_plane = None
                            self._last_valid_pose = None
                            self._last_valid_ts = 0.0
                            self.live_connected = False
                            self.rs_connected = False
                            self.rs_msg = disc_msg
                            self.last_rgb_jpg = disc_jpg
                        print("[RealSense] Stream lost; waiting for USB reconnect...", flush=True)
            else:
                if self._stop_evt.wait(1.0):
                    break
                ok, dev_msg = RealSenseCapture.probe_device()
                if not ok:
                    with self._rs_lock:
                        self.rs_connected = False
                        self.rs_msg = dev_msg
                    continue
                if self._stop_evt.wait(0.5):
                    break
                started = self.realsense.start()
                if started:
                    last_warm = None
                    last_jpg = None
                    for _ in range(3):
                        try:
                            w = self.realsense.read(timeout_ms=1500)
                        except Exception:
                            w = None
                        if w is not None:
                            rgb_w, depth_w, k_w = w
                            last_warm = (rgb_w, depth_w, k_w, time.perf_counter())
                            ok_w, buf_w = cv2.imencode(".jpg", cv2.cvtColor(rgb_w, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                            if ok_w:
                                last_jpg = buf_w.tobytes()
                    consec_fail = 0
                    with self._rs_lock:
                        self._latest_frame = last_warm
                        if last_jpg is not None:
                            self.last_rgb_jpg = last_jpg
                        self.live_started = True
                        self.live_connected = True
                        self.rs_connected = True
                        self.rs_msg = dev_msg
                    print(f"[RealSense] Reconnected: {dev_msg}", flush=True)

    def _aux_capture_loop(self) -> None:
        consec_fail = 0
        first_attempt = True
        while not self._stop_evt.is_set():
            with self._aux_lock:
                connected = self.aux_connected
            if connected:
                frame_bgr = self.aux_cam.read()
                if frame_bgr is not None:
                    consec_fail = 0
                    ok_a, buf_a = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if ok_a:
                        with self._aux_lock:
                            self.last_aux_jpg = buf_a.tobytes()
                    time.sleep(0.01)
                else:
                    consec_fail += 1
                    if consec_fail >= 5:
                        self.aux_cam.stop()
                        consec_fail = 0
                        with self._aux_lock:
                            self.aux_connected = False
                            self.aux_msg = "Aux Cam: Disconnected"
                            self.last_aux_jpg = None
                        print("[AuxCam] Stream lost; waiting for USB reconnect...", flush=True)
                    else:
                        time.sleep(0.05)
            else:
                if first_attempt:
                    first_attempt = False
                elif self._stop_evt.wait(3.0):
                    break
                if self.aux_cam.start():
                    consec_fail = 0
                    warm = self.aux_cam.read()
                    jpg_b = None
                    if warm is not None:
                        ok_a, buf_a = cv2.imencode(".jpg", warm, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        if ok_a:
                            jpg_b = buf_a.tobytes()
                    with self._aux_lock:
                        self.aux_connected = True
                        self.aux_msg = self.aux_cam.device_name
                        if jpg_b is not None:
                            self.last_aux_jpg = jpg_b
                    print(f"[AuxCam] Connected: {self.aux_cam.device_name}", flush=True)
                else:
                    with self._aux_lock:
                        if self.aux_msg == "Aux Cam: Searching...":
                            self.aux_msg = "Aux Cam: Unplugged / Waiting"

    def reset_plane_cache(self) -> None:
        with self._rs_lock:
            self.cached_plane = None
            self._last_valid_pose = None
            self._last_valid_ts = 0.0

    def stop(self) -> None:
        self._stop_evt.set()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=1.5)
        if self._aux_thread is not None and self._aux_thread.is_alive():
            self._aux_thread.join(timeout=1.5)
        self.realsense.stop()
        self.aux_cam.stop()

    def _render_debug_jpg(
        self,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        debug_view: str,
        inlier_ratio: float,
    ) -> bytes | None:
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        h_img, w_img = bgr.shape[:2]

        def _draw_footer(img: np.ndarray, label: str, color: tuple[int, int, int]) -> None:
            cv2.rectangle(img, (0, h_img - 30), (w_img, h_img), (15, 23, 42), -1)
            cv2.putText(img, label, (12, h_img - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)

        if debug_view == "mask":
            bmask = segment_rack_hsv_mask(rgb_u8)
            vis = (bgr.astype(np.float32) * 0.55).astype(np.uint8)
            vis[bmask] = np.clip(vis[bmask].astype(np.int32) + np.array([160, 120, 0]), 0, 255).astype(np.uint8)
            cnts, _ = cv2.findContours(bmask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 255), 1)
            _draw_footer(vis, f"Blue HSV px: {int(bmask.sum())} | Table inliers: {inlier_ratio * 100:.1f}%", (0, 255, 255))
            out_img = vis
        elif debug_view == "depth":
            valid = filter_flying_pixels_z(depth_m)
            clipped = np.clip((depth_m - 0.15) / 1.35, 0.0, 1.0)
            u8_d = (clipped * 255.0).astype(np.uint8)
            cmap = cv2.applyColorMap(u8_d, cv2.COLORMAP_TURBO)
            cmap[~valid] = 20
            out_img = cv2.addWeighted(bgr, 0.25, cmap, 0.75, 0.0)
            _draw_footer(out_img, f"Depth [0.15-1.50m] valid: {valid.mean() * 100:.1f}% | Plane inliers: {inlier_ratio * 100:.1f}%", (255, 255, 255))
        else:
            out_img = bgr
        ok_jpg, buf = cv2.imencode(".jpg", out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return buf.tobytes() if ok_jpg else None

    def _evaluate_live_realsense(
        self,
        condition: str = "neuro_evoi",
        target_rc: tuple[int, int] | None = None,
        c_move: float = 0.04,
        debug_view: str = "rgb",
    ) -> dict[str, Any]:
        with self._rs_lock:
            frame = self._latest_frame
            plane_cache_local = self.cached_plane
            prev_pose = self._last_valid_pose
            prev_ts = self._last_valid_ts
            live_ok = self.live_connected
            rs_msg_local = self.rs_msg
        with self._aux_lock:
            aux_ok = self.aux_connected and (self.last_aux_jpg is not None)
            aux_msg_local = self.aux_msg
        aux_url = f"/api/aux_rgb.jpg?t={time.time_ns()}" if aux_ok else None
        now_t = time.perf_counter()
        rc_tgt = tuple(target_rc) if target_rc is not None else (0, 0)
        tgt_idx = rc_tgt[0] * 2 + rc_tgt[1]
        camera_connected = bool(live_ok and frame is not None and (now_t - frame[3]) <= 3.0)
        if not camera_connected:
            empty_holes = []
            for idx in range(10):
                r, c = divmod(idx, 2)
                empty_holes.append({
                    "index": idx,
                    "label": f"R{r + 1}C{c + 1}",
                    "rc": [r, c],
                    "local_xyz": self.template.holes_local[idx].tolist(),
                    "uv": [320.0, 240.0],
                    "front_probs": [1.0, 0.0, 0.0],
                    "back_probs": [1.0, 0.0, 0.0],
                    "front_class": "empty",
                    "belief_prob": 0.1,
                    "is_target": idx == tgt_idx,
                })
            return {
                "mode": "realsense_live",
                "scene_key": "live",
                "debug_view": debug_view,
                "camera_connected": False,
                "realsense_msg": rs_msg_local,
                "aux_connected": aux_ok,
                "aux_msg": aux_msg_local,
                "rack_detected": False,
                "temporal_gate_active": False,
                "plane_cached": False,
                "table_inlier_ratio": 0.0,
                "res_mm": None,
                "episode_id": "realsense_live",
                "regime": "live",
                "event": "live",
                "condition": condition,
                "target_rc": list(rc_tgt),
                "target_label": f"R{rc_tgt[0] + 1}C{rc_tgt[1] + 1}",
                "gt_actual_rc": list(rc_tgt),
                "front_img_url": f"/api/live_rgb.jpg?t={time.time_ns()}",
                "back_img_url": aux_url,
                "intrinsics_cv": [604.0, 604.0, 320.0, 240.0],
                "image_size": [640, 480],
                "pose_gl": {"R": np.eye(3).tolist(), "t": [0.0, 0.0, -0.85]},
                "reprojection_err_px": 0.0,
                "holes": empty_holes,
                "metrics": {
                    "entropy_bits": 0.0,
                    "norm_entropy": 0.0,
                    "r_now": 0.0,
                    "c_move": float(c_move),
                    "evoi_net_gain": -float(c_move),
                    "should_relook": False,
                    "budget_after": 1,
                    "initial_action": "handoff_human",
                    "final_action": "handoff_human",
                    "reason": "realsense_disconnected",
                    "suppressed_nontarget_occl": False,
                },
                "timing_ms": {"pose_solve_ms": 0.0, "evoi_gateway_ms": 0.0, "api_total_ms": 0.0},
            }
        assert frame is not None
        rgb_u8, depth_m, k_cv, _ = frame
        t0 = time.perf_counter()
        h_img, w_img = rgb_u8.shape[:2]

        prior_centroid_xy = None
        prior_yaw_rad = None
        if prev_pose is not None and (t0 - prev_ts) <= 5.0:
            prior_centroid_xy = prev_pose["centroid_xy"]
            prior_yaw_rad = prev_pose["best_yaw_rad"]

        t_icp0 = time.perf_counter()
        reg = register_rack_cv_rgbd(
            rgb_u8,
            depth_m,
            k_cv,
            np.eye(4, dtype=float),
            self.template,
            prior_centroid_xy=prior_centroid_xy,
            prior_yaw_rad=prior_yaw_rad,
            cached_plane=plane_cache_local,
            stride=3,
        )
        inlier_ratio = float(reg.get("table_inlier_ratio", 0.0))
        plane_was_cached = plane_cache_local is not None
        if plane_cache_local is None and reg.get("plane_cache") is not None and reg.get("table_ransac_valid") and inlier_ratio >= 0.15:
            with self._rs_lock:
                self.cached_plane = reg["plane_cache"]
            plane_cache_local = reg["plane_cache"]
        pose_ms = (time.perf_counter() - t_icp0) * 1000.0

        jpg_bytes = self._render_debug_jpg(rgb_u8, depth_m, debug_view, inlier_ratio)
        if jpg_bytes is not None:
            with self._rs_lock:
                self.last_rgb_jpg = jpg_bytes

        est_holes = np.asarray(reg["est_holes_w"], dtype=np.float64).reshape(10, 3)
        raw_locked = bool(reg.get("valid", False) and float(reg.get("res_mm", 999.0)) <= 12.0 and int(reg.get("n_obs", 0)) >= 60)
        vis_ratio = float(reg.get("visible_ratio", 0.0))

        # Temporal Gating: update pose when cleanly visible; hold validated lock up to 5 s under occlusion
        temporal_gate_active = False
        if raw_locked and vis_ratio >= 0.60:
            T_w = np.asarray(reg["best_T"], dtype=np.float64)
            locked_res_mm = float(reg.get("res_mm", 0.0))
            plane_info = reg.get("plane_cache") or plane_cache_local
            rack_detected = True
            with self._rs_lock:
                self._last_valid_pose = {
                    "est_holes": est_holes.copy(),
                    "best_T": T_w.copy(),
                    "best_yaw_rad": float(reg.get("best_yaw_rad", 0.0)),
                    "centroid_xy": est_holes[:, :2].mean(axis=0).copy(),
                    "res_mm": locked_res_mm,
                    "visible_ratio": vis_ratio,
                    "plane_cache": plane_info,
                }
                self._last_valid_ts = time.perf_counter()
        elif prev_pose is not None and (time.perf_counter() - prev_ts) <= 5.0:
            est_holes = np.asarray(prev_pose["est_holes"], dtype=np.float64)
            T_w = np.asarray(prev_pose["best_T"], dtype=np.float64)
            locked_res_mm = float(prev_pose["res_mm"])
            plane_info = prev_pose.get("plane_cache") or plane_cache_local
            rack_detected = True
            temporal_gate_active = True
        elif raw_locked:
            T_w = np.asarray(reg["best_T"], dtype=np.float64)
            locked_res_mm = float(reg.get("res_mm", 0.0))
            plane_info = reg.get("plane_cache") or plane_cache_local
            rack_detected = True
        else:
            T_w = np.eye(4, dtype=np.float64)
            locked_res_mm = 0.0
            plane_info = plane_cache_local
            rack_detected = False

        t_dec0 = time.perf_counter()
        rc_tgt = tuple(target_rc) if target_rc is not None else (0, 0)
        if rack_detected:
            uv_arr = project_world_to_cv_uv(est_holes, k_cv, np.eye(4, dtype=float))
            cv_to_gl = np.diag([1.0, -1.0, -1.0])
            r_gl = cv_to_gl @ T_w[:3, :3]
            t_gl = cv_to_gl @ T_w[:3, 3]
            T_tw = np.asarray(plane_info.get("T_table_world", np.eye(4, dtype=float)), dtype=float) if isinstance(plane_info, dict) else np.eye(4, dtype=float)
            est_holes_table = est_holes @ T_tw[:3, :3].T + T_tw[:3, 3]
            cp_table = T_tw[:3, 3]
            Rc_table = T_tw[:3, :3] @ cv_to_gl
            fc = extract_slot_crops(rgb_u8, est_holes_table, k_cv, cp_table, Rc_table, crop_size=112)
            if self.cls_model is not None:
                front_probs = self.cls_model.predict_probs(fc["crops"])
            else:
                front_probs = hsv_cap_pseudo_probs(fc["crops"], fc["in_frame"], dark_hand_ratios=fc["dark_hand_ratios"])
            in_frame_arr = fc["in_frame"]
            mean_blue = float(fc["blue_ratios"].mean())
            max_orange = float(fc["orange_ratios"].max())
            reproj_px = round(locked_res_mm, 3)
        else:
            uv_arr = np.full((10, 2), [w_img * 0.5, h_img * 0.5], dtype=np.float64)
            r_gl = np.eye(3)
            t_gl = np.array([0.0, 0.0, -0.85])
            front_probs = np.tile(np.array([1.0, 0.0, 0.0], dtype=float), (10, 1))
            in_frame_arr = np.zeros((10,), dtype=bool)
            mean_blue = 0.0
            max_orange = 0.0
            reproj_px = 0.0

        order = UserOrder("centrifuge_10slot_2", rc_tgt[0], rc_tgt[1])
        post_hyps = slot_probs_to_post_belief(order, front_probs, in_frame_arr, rack_shifted=True, occl_prior_weight=0.20)
        views = [ViewSpec("back", p_vis=1.0, c_move=float(c_move), reachable=True)]
        front_obs = ObservationFeatures("front", mean_blue, max_orange, rack_detected, True, bool(rack_detected and (temporal_gate_active or vis_ratio < 0.6)))
        pol, budget_live = make_relook_policy(condition, DEFAULT_LOSS, self.obs_error_rate)
        gw = ObservationGateway("realsense_live", order, front_obs, {}, budget=budget_live)
        dec = pol.decide(Checkpoint.POST_RELEASE, post_hyps, views, gw.budget)
        gw.log_decision_before_reveal(dec)
        evoi_ms = (time.perf_counter() - t_dec0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        tgt_idx = rc_tgt[0] * 2 + rc_tgt[1]
        belief_map = {h.state_id: round(float(h.prob), 4) for h in post_hyps}
        holes_payload = []
        for idx in range(10):
            r, c = divmod(idx, 2)
            sid = f"slot_R{r + 1}C{c + 1}"
            pf = front_probs[idx]
            holes_payload.append({
                "index": idx,
                "label": f"R{r + 1}C{c + 1}",
                "rc": [r, c],
                "local_xyz": self.template.holes_local[idx].tolist(),
                "uv": [round(float(x), 2) for x in uv_arr[idx]],
                "front_probs": [round(float(x), 4) for x in pf],
                "back_probs": [round(float(x), 4) for x in pf],
                "front_class": ("empty", "occupied", "occluded")[int(np.argmax(pf))],
                "belief_prob": belief_map.get(sid, 0.0),
                "is_target": idx == tgt_idx,
            })
        return {
            "mode": "realsense_live",
            "scene_key": "live",
            "debug_view": debug_view,
            "camera_connected": True,
            "realsense_msg": rs_msg_local,
            "aux_connected": aux_ok,
            "aux_msg": aux_msg_local,
            "rack_detected": rack_detected,
            "temporal_gate_active": temporal_gate_active,
            "plane_cached": plane_was_cached,
            "table_inlier_ratio": round(inlier_ratio, 4),
            "res_mm": round(locked_res_mm, 2) if rack_detected else None,
            "episode_id": "realsense_live",
            "regime": "live",
            "event": "live",
            "condition": condition,
            "target_rc": list(rc_tgt),
            "target_label": f"R{rc_tgt[0] + 1}C{rc_tgt[1] + 1}",
            "gt_actual_rc": list(rc_tgt),
            "front_img_url": f"/api/live_rgb.jpg?t={time.time_ns()}",
            "back_img_url": aux_url,
            "intrinsics_cv": k_cv.tolist(),
            "image_size": [w_img, h_img],
            "pose_gl": {"R": np.round(r_gl, 6).tolist(), "t": np.round(t_gl, 6).tolist()},
            "reprojection_err_px": reproj_px,
            "holes": holes_payload,
            "metrics": {
                "entropy_bits": round(float(shannon_entropy(post_hyps)), 3),
                "norm_entropy": round(float(shannon_entropy(post_hyps) / math.log2(max(2, len(post_hyps)))), 3),
                "r_now": round(float(dec.r_now), 4),
                "c_move": float(c_move),
                "evoi_net_gain": round(float(dec.net_gain_by_view.get("back", -c_move)), 4),
                "should_relook": bool(dec.should_relook),
                "budget_after": int(gw.budget),
                "initial_action": dec.recommended_action.value,
                "final_action": dec.recommended_action.value,
                "reason": dec.reason,
                "suppressed_nontarget_occl": False,
            },
            "timing_ms": {"pose_solve_ms": round(pose_ms, 3), "evoi_gateway_ms": round(evoi_ms, 3), "api_total_ms": round(total_ms, 3)},
        }

    def evaluate_scene(
        self,
        scene_key: str = "target_occl",
        condition: str = "neuro_evoi",
        target_rc: tuple[int, int] | None = None,
        c_move: float = 0.04,
        debug_view: str = "rgb",
        stage: str = "post",
    ) -> dict[str, Any]:
        if self.mode == "realsense" and scene_key == "live":
            return self._evaluate_live_realsense(condition=condition, target_rc=target_rc, c_move=c_move, debug_view=debug_view)
        t0 = time.perf_counter()
        ep_key = SCENE_ALIASES.get(scene_key, scene_key)
        if ep_key not in self.meta:
            ep_key = "p081_test_normal"
        ep = self.meta[ep_key]

        rc_tgt = tuple(target_rc) if target_rc is not None else (int(ep["target_rc"][0]), int(ep["target_rc"][1]))
        uv_arr = np.asarray(ep["front_holes_uv"], dtype=np.float64).reshape(10, 2)

        # Solve 3D CAD pose in OpenCV camera frame via solvePnP so Three.js camera aligns pixel-for-pixel
        t_icp0 = time.perf_counter()
        k_cv = np.array([607.0, 607.0, 320.0, 240.0], dtype=np.float64)
        k_mat = np.array([[k_cv[0], 0.0, k_cv[2]], [0.0, k_cv[1], k_cv[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
        obj_pts = self.template.holes_local.astype(np.float64)
        ok_pnp, rvec, tvec = cv2.solvePnP(obj_pts, uv_arr, k_mat, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok_pnp:
            r_cv, _ = cv2.Rodrigues(rvec)
            proj_uv, _ = cv2.projectPoints(obj_pts, rvec, tvec, k_mat, None)
            reproj_px = float(np.mean(np.linalg.norm(proj_uv.reshape(10, 2) - uv_arr, axis=1)))
            # Flip X/Y camera axes? No: OpenCV (+X right, +Y down, +Z forward) -> Three.js (+X right, +Y up, -Z forward)
            cv_to_gl = np.diag([1.0, -1.0, -1.0])
            r_gl = cv_to_gl @ r_cv
            t_gl = cv_to_gl @ tvec.reshape(3)
        else:
            r_gl = np.eye(3)
            t_gl = np.array([0.0, 0.0, -0.85])
            reproj_px = 0.0
        pose_ms = (time.perf_counter() - t_icp0) * 1000.0

        t_dec0 = time.perf_counter()
        front_probs = np.asarray(ep["front_probs"], dtype=float).reshape(10, 3)
        back_probs = np.asarray(ep["back_probs"], dtype=float).reshape(10, 3)
        in_frame = np.ones(10, dtype=bool)
        order = UserOrder("centrifuge_10slot_2", rc_tgt[0], rc_tgt[1])

        post_hyps = slot_probs_to_post_belief(
            order, front_probs, in_frame, rack_shifted=(ep["event"] == "moved"), occl_prior_weight=0.20
        )
        views = [ViewSpec("back", p_vis=1.0, c_move=float(c_move), reachable=True)]
        front_obs = ObservationFeatures("front", 0.25, 0.02, True, True, ep["regime"] != "clear")
        pol_post, budget_post = make_relook_policy(condition, DEFAULT_LOSS, self.obs_error_rate)
        gw = ObservationGateway(
            ep_key,
            order,
            front_obs,
            {"back": ObservationFeatures("back", 0.3, 0.05, True, True, False)},
            budget=budget_post,
        )

        dec = pol_post.decide(Checkpoint.POST_RELEASE, post_hyps, views, gw.budget)
        gw.log_decision_before_reveal(dec)

        final_hyps = post_hyps
        final_dec = dec
        if dec.should_relook and dec.chosen_view == "back" and condition != "separated_2d":
            _ = gw.request_relook("back", dec)
            final_hyps = bayesian_fuse_post_belief(post_hyps, back_probs, in_frame, occl_prior_weight=0.20)
            final_dec = NoRelookPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, final_hyps, views, gw.budget)

        pre_payload = None
        if stage == "pre":
            pre_payload = pre_grasp_block(
                ep, ep_key, order, views, front_obs, condition, DEFAULT_LOSS, self.obs_error_rate
            )

        evoi_ms = (time.perf_counter() - t_dec0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        tgt_idx = rc_tgt[0] * 2 + rc_tgt[1]
        belief_map = {h.state_id: round(float(h.prob), 4) for h in final_hyps}

        holes_payload = []
        for idx in range(10):
            r, c = divmod(idx, 2)
            sid = f"slot_R{r + 1}C{c + 1}"
            pf = front_probs[idx]
            pb = back_probs[idx]
            cls_idx = int(np.argmax(pf))
            holes_payload.append(
                {
                    "index": idx,
                    "label": f"R{r + 1}C{c + 1}",
                    "rc": [r, c],
                    "local_xyz": self.template.holes_local[idx].tolist(),
                    "uv": uv_arr[idx].tolist(),
                    "front_probs": [round(float(x), 4) for x in pf],
                    "back_probs": [round(float(x), 4) for x in pb],
                    "front_class": ("empty", "occupied", "occluded")[cls_idx],
                    "belief_prob": belief_map.get(sid, 0.0),
                    "is_target": idx == tgt_idx,
                }
            )

        if stage == "pre" and ep.get("pre_back_img"):
            front_img_name = ep.get("pre_front_img") or ep["front_img"]
            back_img_name = ep["pre_back_img"]
        else:
            front_img_name = ep["front_img"]
            back_img_name = ep["back_img"]
        back_img_path = ASSETS_DIR / back_img_name
        if not back_img_path.is_file():
            back_img_path = STUDY_ASSETS_DIR / back_img_name
        back_url = f"/assets/{back_img_name}" if back_img_path.exists() else None
        if back_url is None and dec.should_relook:
            back_url = "/assets/p081_test_normal_post_back.png"

        return {
            "mode": "replay",
            "scene_key": scene_key,
            "rack_detected": True,
            "episode_id": ep_key,
            "regime": ep["regime"],
            "event": ep["event"],
            "condition": condition,
            "stage": stage,
            "pre": pre_payload,
            "target_rc": list(rc_tgt),
            "target_label": f"R{rc_tgt[0] + 1}C{rc_tgt[1] + 1}",
            "gt_actual_rc": ep["gt_actual_rc"],
            "front_img_url": f"/assets/{front_img_name}",
            "back_img_url": back_url,
            "intrinsics_cv": k_cv.tolist(),
            "image_size": [640, 480],
            "pose_gl": {"R": np.round(r_gl, 6).tolist(), "t": np.round(t_gl, 6).tolist()},
            "reprojection_err_px": round(reproj_px, 3),
            "holes": holes_payload,
            "metrics": {
                "entropy_bits": round(float(shannon_entropy(post_hyps)), 3),
                "norm_entropy": round(float(shannon_entropy(post_hyps) / math.log2(max(2, len(post_hyps)))), 3),
                "r_now": round(float(dec.r_now), 4),
                "c_move": float(c_move),
                "evoi_net_gain": round(float(dec.net_gain_by_view["back"]), 4),
                "should_relook": bool(dec.should_relook),
                "budget_after": int(gw.budget),
                "initial_action": dec.recommended_action.value,
                "final_action": final_dec.recommended_action.value,
                "reason": dec.reason,
                "suppressed_nontarget_occl": bool((not dec.should_relook) and ep["regime"] == "post_nontarget_occluded"),
            },
            "timing_ms": {
                "pose_solve_ms": round(pose_ms, 3),
                "evoi_gateway_ms": round(evoi_ms, 3),
                "api_total_ms": round(total_ms, 3),
            },
        }

    def run_benchmark(self, n_iters: int = 50) -> dict[str, Any]:
        # Benchmark real backend WebAR + pure OpenCV Z-depth ICP pipeline timing & reprojection
        reproj_errs, pose_times, evoi_times = [], [], []
        for idx in range(n_iters):
            sc = ("clear", "target_occl", "nontarget_occl")[idx % 3]
            res = self.evaluate_scene(sc, "neuro_evoi")
            reproj_errs.append(res["reprojection_err_px"])
            pose_times.append(res["timing_ms"]["pose_solve_ms"])
            evoi_times.append(res["timing_ms"]["evoi_gateway_ms"])

        # Synthetic 640x480 Z-depth frame benchmark on this host (NumPy or SciPy)
        h_img, w_img = 480, 640
        k_cv = np.array([610.0, 610.0, 320.0, 240.0], dtype=float)
        cos_t, sin_t = math.cos(math.radians(55.0)), math.sin(math.radians(55.0))
        T_wc = np.array([[1, 0, 0, 0], [0, -sin_t, cos_t, -0.30], [0, -cos_t, -sin_t, 0.56], [0, 0, 0, 1]], float)
        uu, vv = np.meshgrid(np.arange(w_img), np.arange(h_img))
        rays_c = np.stack([(uu - k_cv[2]) / k_cv[0], (vv - k_cv[3]) / k_cv[1], np.ones_like(uu)], axis=-1)
        rays_w = rays_c @ T_wc[:3, :3].T
        t_table = -T_wc[2, 3] / np.where(rays_w[:, :, 2] < -1e-3, rays_w[:, :, 2], -1e-3)
        depth_m = np.where((t_table > 0.2) & (t_table < 2.0), t_table * rays_c[:, :, 2], 0.8).astype(np.float32)
        rgb = np.full((h_img, w_img, 3), 210, dtype=np.uint8)
        y_rad = math.radians(12.0)
        R_r = np.array([[math.cos(y_rad), -math.sin(y_rad), 0], [math.sin(y_rad), math.cos(y_rad), 0], [0, 0, 1]], float)
        t_r = np.array([-0.02, 0.03, 0.006])
        cam_o_r = R_r.T @ (T_wc[:3, 3] - t_r)
        rays_r = rays_w @ R_r
        invd = 1.0 / np.where(np.abs(rays_r) > 1e-8, rays_r, 1e-8)
        t0b, t1b = (np.array([-0.026, -0.027, 0.0]) - cam_o_r) * invd, (np.array([0.062, 0.171, 0.048]) - cam_o_r) * invd
        tmin, tmax = np.max(np.minimum(t0b, t1b), axis=2), np.min(np.maximum(t0b, t1b), axis=2)
        hit = tmax >= np.maximum(0.05, tmin)
        depth_m[hit] = (tmin[hit] * rays_c[hit, 2]).astype(np.float32)
        rgb[hit] = [30, 68, 155]
        r0 = register_rack_cv_rgbd(rgb, depth_m, k_cv, T_wc, self.template, prior_yaw_rad=y_rad, stride=2)
        pc = r0["plane_cache"]
        icp_ms, rgbd_2d_errs = [], []
        holes_gt = self.template.holes_local @ R_r.T + t_r
        gt_uv = project_world_to_cv_uv(holes_gt, k_cv, T_wc)
        for _ in range(10):
            ts = time.perf_counter()
            reg_cur = register_rack_cv_rgbd(rgb, depth_m, k_cv, T_wc, self.template, prior_yaw_rad=y_rad, cached_plane=pc, stride=2)
            icp_ms.append((time.perf_counter() - ts) * 1000.0)
            est_uv = project_world_to_cv_uv(reg_cur["est_holes_w"], k_cv, T_wc)
            rgbd_2d_errs.append(float(np.mean(np.linalg.norm(est_uv - gt_uv, axis=1))))

        try:
            import scipy  # noqa: F401
            has_scipy = True
        except Exception:
            has_scipy = False

        payload = {
            "n_api_iters": n_iters,
            "pnp_projection_sync_err_px": round(float(np.mean(reproj_errs)), 3),
            "end_to_end_rgbd_2d_reproj_err_px": round(float(np.mean(rgbd_2d_errs)), 3),
            "mean_pose_solve_ms": round(float(np.mean(pose_times)), 3),
            "mean_evoi_gateway_ms": round(float(np.mean(evoi_times)), 3),
            "local_host_cv_rgbd_mean_ms": round(float(np.mean(icp_ms)), 2),
            "local_host_has_scipy": has_scipy,
            "realsense_hardware_connected": self.rs_connected,
            "realsense_probe_msg": self.rs_msg,
        }
        SPRINT_DIR.mkdir(parents=True, exist_ok=True)
        (SPRINT_DIR / "webar_system_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload


STATE: WorkbenchState | None = None


class WebARHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(WEB_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _write_bytes(self, data: bytes) -> None:
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self._write_bytes(raw)

    def do_GET(self) -> None:  # noqa: N802
        assert STATE is not None
        parsed = urlparse(self.path)
        if parsed.path.startswith("/assets/"):
            rel = parsed.path[len("/assets/") :].replace("..", "")
            fpath = ASSETS_DIR / rel
            if not fpath.is_file():
                fpath = STUDY_ASSETS_DIR / rel
            if fpath.is_file():
                data = fpath.read_bytes()
                ctype = "image/png" if fpath.suffix == ".png" else "application/json"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self._write_bytes(data)
                return
            self.send_error(404)
            return

        if parsed.path == "/api/live_rgb.jpg":
            with STATE._rs_lock:
                jpg_data = STATE.last_rgb_jpg
            if jpg_data is not None:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg_data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self._write_bytes(jpg_data)
                return
            self.send_error(404)
            return

        if parsed.path == "/api/aux_rgb.jpg":
            with STATE._aux_lock:
                aux_data = STATE.last_aux_jpg
            if aux_data is not None:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(aux_data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self._write_bytes(aux_data)
                return
            self.send_error(404)
            return

        if parsed.path == "/api/status":
            with STATE._rs_lock:
                rs_conn = STATE.rs_connected
                rs_msg = STATE.rs_msg
                live_conn = STATE.live_connected
                live_start = STATE.live_started
            with STATE._aux_lock:
                aux_conn = STATE.aux_connected
                aux_msg = STATE.aux_msg
            self._send_json(
                {
                    "ok": True,
                    "mode": STATE.mode,
                    "realsense_connected": rs_conn,
                    "realsense_msg": rs_msg,
                    "live_started": live_start,
                    "live_connected": live_conn,
                    "aux_connected": aux_conn,
                    "aux_msg": aux_msg,
                }
            )
            return

        if parsed.path == "/api/episodes":
            items = []
            for sk, ek in SCENE_ALIASES.items():
                ep = STATE.meta[ek]
                items.append(
                    {
                        "scene_key": sk,
                        "episode_id": ek,
                        "regime": ep["regime"],
                        "event": ep["event"],
                        "target_rc": ep["target_rc"],
                    }
                )
            self._send_json({"scenes": items})
            return

        if parsed.path == "/api/frame":
            qs = parse_qs(parsed.query)
            default_scene = "live" if STATE.mode == "realsense" else "target_occl"
            scene = qs.get("scene", [default_scene])[0]
            cond = qs.get("condition", ["neuro_evoi"])[0]
            c_move = float(qs.get("c_move", ["0.04"])[0])
            debug_view = qs.get("debug_view", ["rgb"])[0]
            stage = qs.get("stage", ["post"])[0]
            if stage not in ("pre", "post"):
                stage = "post"
            tgt = qs.get("target", [None])[0]
            tgt_rc = None
            if tgt and "_" in tgt:
                parts = tgt.split("_")
                tgt_rc = (int(parts[0]), int(parts[1]))
            self._send_json(
                STATE.evaluate_scene(scene, cond, tgt_rc, c_move, debug_view=debug_view, stage=stage)
            )
            return

        if parsed.path == "/api/schedule":
            qs = parse_qs(parsed.query)
            try:
                seq = int(qs.get("sequence", ["0"])[0])
            except ValueError:
                seq = 0
            if STATE.trial_pool is None:
                self._send_json({"error": "no trial pool loaded; start with --trial-pool"})
                return
            if not 0 <= seq < len(WILLIAMS_SEQUENCES):
                self._send_json({"error": f"sequence must be 0..{len(WILLIAMS_SEQUENCES) - 1}"})
                return
            order = WILLIAMS_SEQUENCES[seq]
            names = {"A": "baseline_no_relook", "B": "uniform_relook", "C": "selective_agent"}
            trials = []
            for pos, cond in enumerate(order):
                block = STATE.trial_pool["blocks"][pos]
                for idx, tr in enumerate(block["trials"]):
                    trials.append(
                        {
                            "sequence_id": seq,
                            "sequence": order,
                            "block": block["block"],
                            "condition": cond,
                            "condition_name": names[cond],
                            "trial_index_in_block": idx,
                            "scored": idx >= PRACTICE_PER_BLOCK,
                            "episode_id": tr["episode_id"],
                            "regime": tr["regime"],
                            "target_rc": tr["target_rc"],
                            "front_img": tr["front_img"],
                            "back_img": tr["back_img"],
                            "pre_front_img": tr.get("pre_front_img"),
                            "pre_back_img": tr.get("pre_back_img"),
                        }
                    )
            self._send_json(
                {
                    "sequence_id": seq,
                    "sequence": order,
                    "n_trials": len(trials),
                    "n_scored": sum(1 for x in trials if x["scored"]),
                    "lock_sha256": STATE.trial_pool["lock_sha256"],
                    "order_sha256": STATE.trial_pool.get("order_sha256"),
                    "trials": trials,
                }
            )
            return

        if parsed.path == "/api/benchmark":
            self._send_json(STATE.run_benchmark(50))
            return

        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/reset_plane":
            STATE.reset_plane_cache()
            self._send_json({"reset": True})
            return
        if parsed.path == "/api/trial":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            is_demo = bool(body.get("is_demo", True))
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            fname = "demo_trials.jsonl" if is_demo else "hardware_study_trials.jsonl"
            with (LOGS_DIR / fname).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(body, ensure_ascii=False) + "\n")
            self._send_json({"saved": True, "file": fname})
            return
        self.send_error(404)


def main() -> None:
    global STATE
    parser = argparse.ArgumentParser(description="10-Slot Three.js WebAR Workbench Server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--mode", choices=["replay", "realsense"], default="replay")
    parser.add_argument("--trial-pool", default="",
                        help="trial_pool.json from runs/check06-20261218 (enables P8 scheduling)")
    args = parser.parse_args()

    STATE = WorkbenchState(mode=args.mode, trial_pool=args.trial_pool or None)
    srv = ThreadingHTTPServer((args.host, args.port), WebARHandler)
    print(f"WebAR Workbench listening at http://{args.host}:{args.port} (mode={args.mode}, realsense={STATE.rs_connected})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        STATE.stop()
        srv.server_close()


if __name__ == "__main__":
    main()
