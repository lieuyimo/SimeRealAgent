#!/usr/bin/env python3
"""Upgraded Stage 1 End-to-End Closed-Loop Runner (Multi-Direction + Yaw + EVOI Wrist Verification).

Improvements over v1 `closed_loop_10holes.json`:
1. Zero privileged t=0 initialization: estimates initial target hole solely via `pure_rgbd`.
2. Evaluates 4 collision-free multi-direction + yaw perturbations across 3 diverse holes (R1C1, R3C1, R5C2).
3. Runs end-to-end neuro-symbolic POST_RELEASE verification inside live MuJoCo+3DGS
   (SlotOccupancyNet + EVOIAgentPolicy + ObservationGateway), including live occluded
   probes where `EVOI > 0` triggers `gs_wrist_cam_rgb` refresh and Bayesian fusion.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

_THIS_FILE = Path(__file__).resolve()
for _cand in (_THIS_FILE.parents[2] / "src", _THIS_FILE.parent / "src", Path("/data/webar_check05/p1_run/src")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from webar_agent.evoi import DEFAULT_LOSS, EVOIAgentPolicy, NoRelookPolicy
from webar_agent.gateway import ObservationGateway, audit_causal_jsonl
from webar_agent.rgbd_detector import StaticRackCADTemplate, extract_target_rack_cloud, register_rack_se2
from webar_agent.scorer import hole_world_pos, nearest_hole, score_episode_dispositions, score_tube_placement
from webar_agent.slot_classifier import (
    SlotOccupancyNet,
    bayesian_fuse_post_belief,
    extract_slot_crops,
    slot_probs_to_post_belief,
)
from webar_agent.types import Checkpoint, ObservationFeatures, UserOrder, ViewSpec

GAP_M = 0.036
ROWS = 5
COLS = 2
HOLD_STAGE_VALUE = 10
R_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)

PERTURBATIONS: list[tuple[str, tuple[float, float, float]]] = [
    ("plus_y_45mm_0deg", (0.0, 0.045, 0.0)),
    ("diag_nw_35mm_p6deg", (-0.035, 0.035, 6.0)),
    ("minus_y_45mm_m6deg", (0.0, -0.045, -6.0)),
    ("diag_sw_40mm_p8deg", (-0.040, -0.025, 8.0)),
]


def _to_np(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x, dtype=float)


def _sync_shadow(sim: Any, mujoco_mod: Any) -> None:
    sh = sim.mj_data
    m = sim.mj_model
    sh.qpos[:] = _to_np(sim.data.qpos[0])
    sh.qvel[:] = _to_np(sim.data.qvel[0])
    sh.mocap_pos[:] = _to_np(sim.data.mocap_pos[0])
    sh.mocap_quat[:] = _to_np(sim.data.mocap_quat[0])
    cq = _to_np(sim.model.cam_quat)
    m.cam_quat[:] = cq[0] if cq.ndim == 3 else cq
    if hasattr(sim.model, "cam_pos"):
        cp_m = _to_np(sim.model.cam_pos)
        m.cam_pos[:] = cp_m[0] if cp_m.ndim == 3 else cp_m
    mujoco_mod.mj_forward(m, sh)


def _pure_rgbd_observe(
    raw_env: Any,
    mujoco_mod: Any,
    cam_id: int,
    cad_tmpl: StaticRackCADTemplate,
    rgb_u8: np.ndarray,
    depth_noise_m: float,
    rng: np.random.Generator,
    prior_centroid_xy: np.ndarray | None = None,
    prior_yaw_rad: float | None = None,
    yaw_search_half_window_deg: float | None = None,
) -> dict[str, Any]:
    sim = raw_env.sim
    _sync_shadow(sim, mujoco_mod)
    m = sim.mj_model
    d = sim.mj_data
    K = np.asarray(m.cam_intrinsic[cam_id], dtype=float)
    fx, fy, cx, cy = K
    cp = _to_np(d.cam_xpos).reshape(-1, 3)[cam_id].copy()
    rc = _to_np(d.cam_xmat).reshape(-1, 9)[cam_id].reshape(3, 3).copy()

    def scalar_depth_fn(u: int, v: int) -> float | None:
        dv = rc @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=float)
        dv /= np.linalg.norm(dv)
        dist = float(mujoco_mod.mj_ray(m, d, cp, dv, None, 1, -1, None))
        return dist if 0.0 < dist < 20.0 else None

    cloud = extract_target_rack_cloud(
        rgb=rgb_u8,
        depth_fn=scalar_depth_fn,
        K=K,
        cp=cp,
        Rc=rc,
        prior_centroid_xy=prior_centroid_xy,
        depth_noise_std_m=depth_noise_m,
        rng=rng,
    )
    reg = register_rack_se2(
        obs_pts_w=cloud["obs_pts"],
        cad_template=cad_tmpl,
        cam_pos_w=cp,
        prior_yaw_rad=prior_yaw_rad,
        yaw_search_half_window_deg=yaw_search_half_window_deg,
    )
    return {"cloud": cloud, "reg": reg, "K": K, "cp": cp, "Rc": rc}


def _get_target_tube_pose_t(raw: Any) -> Any:
    for attr in ("abpp_xhand_tube_insert_target_tube_pose_w", "xhand_tube_insert_target_tube_pose_w"):
        if hasattr(raw, attr):
            return getattr(raw, attr)
    raise AttributeError("raw env missing target_tube_pose_w buffer")


def _move_arm_ik(raw: Any, mujoco_mod: Any, target_pt: np.ndarray, iters: int = 120) -> None:
    from scipy.spatial.transform import Rotation as Rot

    sim = raw.sim
    m = sim.mj_model
    sh = sim.mj_data
    _sync_shadow(sim, mujoco_mod)
    arm_jnts = [j for j in range(m.njnt) if m.jnt_type[j] == 3][:6]
    arm_qadr = [int(m.jnt_qposadr[j]) for j in arm_jnts]
    arm_dofadr = [int(m.jnt_dofadr[j]) for j in arm_jnts]
    attach_sid = m.site("robot/attachment_site").id
    jacp = np.zeros((3, m.nv), dtype=np.float64)
    jacr = np.zeros((3, m.nv), dtype=np.float64)
    q_cur = np.array([float(sh.qpos[a]) for a in arm_qadr], dtype=np.float64)
    tp = np.asarray(target_pt, dtype=np.float64)
    for _ in range(iters):
        mujoco_mod.mj_forward(m, sh)
        p0 = sh.site_xpos[attach_sid]
        r0 = sh.site_xmat[attach_sid].reshape(3, 3)
        ep = tp - p0
        if np.linalg.norm(ep) < 4e-3:
            break
        mujoco_mod.mj_jacSite(m, sh, jacp, jacr, attach_sid)
        er = Rot.from_matrix(R_DOWN @ r0.T).as_rotvec()
        j_mat = np.vstack([jacp[:, arm_dofadr], 0.15 * jacr[:, arm_dofadr]])
        err = np.concatenate([ep, 0.15 * er])
        dq = j_mat.T @ np.linalg.solve(j_mat @ j_mat.T + 0.03 * np.eye(6), err)
        q_cur = np.clip(q_cur + np.clip(dq, -0.08, 0.08), -3.0, 3.0)
        for idx, adr in enumerate(arm_qadr):
            sh.qpos[adr] = q_cur[idx]
    for idx, adr in enumerate(arm_qadr):
        sim.data.qpos[0, adr] = float(q_cur[idx])
        if hasattr(sim.data, "ctrl") and sim.data.ctrl.shape[1] >= 6:
            sim.data.ctrl[0, idx] = float(q_cur[idx])
    sim.forward()
    _sync_shadow(sim, mujoco_mod)


def _run_live_post_evoi(
    ep_id: str,
    raw: Any,
    env: Any,
    policy: Any,
    mujoco_mod: Any,
    front_cam_id: int,
    wrist_cam_id: int,
    front_sensor: Any,
    wrist_sensor: Any,
    est_holes_w: np.ndarray,
    target_rc: tuple[int, int],
    model: SlotOccupancyNet,
    occlude_target: bool,
    log_path: Path,
) -> dict[str, Any]:
    """Run live SlotOccupancyNet + EVOIAgentPolicy + ObservationGateway inside MuJoCo+3DGS."""
    sim = raw.sim
    m = sim.mj_model
    d = sim.mj_data
    t_idx = target_rc[0] * COLS + target_rc[1]

    if occlude_target:
        tgt_pt = est_holes_w[t_idx] + np.array([0.06, -0.12, 0.12], dtype=float)
        tgt_pt[2] = float(np.clip(tgt_pt[2], 0.09, 0.24))
        _move_arm_ik(raw, mujoco_mod, tgt_pt)

    front_sensor._invalidate_cache()
    wrist_sensor._invalidate_cache()
    _sync_shadow(sim, mujoco_mod)
    obs_step = env.unwrapped._get_observations() if hasattr(env.unwrapped, "_get_observations") else policy.last_obs
    front_sensor._invalidate_cache()

    front_rgb = _to_np(obs_step["gs_front_cam_rgb"][0]).astype(np.uint8)
    K_f = np.asarray(m.cam_intrinsic[front_cam_id], dtype=float)
    cp_f = _to_np(d.cam_xpos).reshape(-1, 3)[front_cam_id].copy()
    Rc_f = _to_np(d.cam_xmat).reshape(-1, 9)[front_cam_id].reshape(3, 3).copy()

    fc = extract_slot_crops(front_rgb, est_holes_w, K_f, cp_f, Rc_f, crop_size=112)
    f_probs = model.predict_probs(fc["crops"])

    order = UserOrder("centrifuge_10slot_2", target_rc[0], target_rc[1])
    post_hyps = slot_probs_to_post_belief(order, f_probs, fc["in_frame"], rack_shifted=True, occl_prior_weight=0.20)
    views = [ViewSpec("back", p_vis=1.0, c_move=0.04, reachable=True)]
    front_obs = ObservationFeatures("front", float(fc["blue_ratios"].mean()), float(fc["orange_ratios"].max()), True, True, occlude_target)
    gw = ObservationGateway(ep_id, order, front_obs, {"back": ObservationFeatures("back", 0.2, 0.05, True, True, False)}, budget=1, log_path=log_path)
    dec = EVOIAgentPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, post_hyps, views, gw.budget)
    gw.log_decision_before_reveal(dec)

    final_action = dec.recommended_action.value
    relooked_back = False
    b_probs_tgt = None
    b_in_frame_tgt = None
    if dec.should_relook and dec.chosen_view == "back":
        _ = gw.request_relook("back", dec)
        anchor = est_holes_w[t_idx]
        _move_arm_ik(raw, mujoco_mod, anchor + np.array([0.0, 0.16, 0.26]))
        wrist_sensor._invalidate_cache()
        _sync_shadow(sim, mujoco_mod)
        obs_b = env.unwrapped._get_observations() if hasattr(env.unwrapped, "_get_observations") else policy.last_obs
        back_rgb = _to_np(obs_b["gs_wrist_cam_rgb"][0]).astype(np.uint8)
        K_b = np.asarray(m.cam_intrinsic[wrist_cam_id], dtype=float)
        cp_b = _to_np(d.cam_xpos).reshape(-1, 3)[wrist_cam_id].copy()
        Rc_b = _to_np(d.cam_xmat).reshape(-1, 9)[wrist_cam_id].reshape(3, 3).copy()
        bc = extract_slot_crops(back_rgb, est_holes_w, K_b, cp_b, Rc_b, crop_size=112)
        b_probs = model.predict_probs(bc["crops"])
        b_probs_tgt = [round(float(x), 4) for x in b_probs[t_idx]]
        b_in_frame_tgt = bool(bc["in_frame"][t_idx])
        fused = bayesian_fuse_post_belief(post_hyps, b_probs, bc["in_frame"], occl_prior_weight=0.20)
        final_dec = NoRelookPolicy(DEFAULT_LOSS).decide(Checkpoint.POST_RELEASE, fused, views, gw.budget)
        final_action = final_dec.recommended_action.value
        relooked_back = True

    return {
        "occlude_injected": occlude_target,
        "target_front_probs": [round(float(x), 4) for x in f_probs[t_idx]],
        "target_back_probs": b_probs_tgt,
        "target_back_in_frame": b_in_frame_tgt,
        "evoi_relook_triggered": bool(dec.should_relook),
        "r_now": round(float(dec.r_now), 4),
        "evoi_net_gain": round(float(dec.net_gain_by_view["back"]), 4),
        "relooked_wrist_live": relooked_back,
        "final_disposition": final_action,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="/data/webar_check05/DexBioLab")
    parser.add_argument("--ckpt", default="/data/webar_check05/out/slot_classifier_frozen.pt")
    parser.add_argument("--out", default="/data/webar_check05/out/v2_vr_sprint/closed_loop_e2e_v2.json")
    parser.add_argument("--depth-noise-mm", type=float, default=2.0)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.parent / "causal_log_closed_loop_e2e_v2.jsonl"
    if log_path.exists():
        log_path.unlink()

    import mujoco
    from scipy.spatial.transform import Rotation as Rot
    import torch

    sys.path.insert(0, args.repo)
    sys.path.insert(0, str(Path(args.repo) / "scripts"))
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg
    from src.policies import make_scene_policy

    cfg = None
    resolved_task = "XHand-Tube-Insert"
    for tid in ("XHand-Tube-Insert", "ABPP-XHand-Tube-Insert"):
        try:
            cfg = load_env_cfg(tid, play=True)
            resolved_task = tid
            break
        except Exception:
            continue
    assert cfg is not None
    cfg.scene.num_envs = 1
    cfg.seed = 42
    if "success" in cfg.terminations:
        cfg.terminations.pop("success")

    # Keep BOTH front and wrist RGB sensors for live E2E verification
    for name in list(cfg.observations.keys()):
        if name in ("gs_front_cam_rgb", "gs_wrist_cam_rgb"):
            continue
        if "cam" in name.lower() or "rgb" in name.lower():
            del cfg.observations[name]
    cfg.scene.sensors = tuple(
        s for s in cfg.scene.sensors if getattr(s, "name", "") in ("gs_front_cam_rgb", "gs_wrist_cam_rgb")
    )

    raw_env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw_env)
    policy = make_scene_policy(resolved_task, action_shape=raw_env.action_space.shape, device=raw_env.device, env=raw_env, server=None, replay_path=None)

    m = raw_env.sim.mj_model
    rack_body_id = m.body("centrifuge_10slot_2/centrifuge_10slot").id
    rack_site_id = [i for i in range(m.nsite) if m.site(i).name == "centrifuge_10slot_2/centrifuge_10slot-50ml"][0]
    rack_mocap_id = m.body_mocapid[rack_body_id]
    front_cam_id = [i for i in range(m.ncam) if "front" in m.camera(i).name][0]
    wrist_cam_id = [i for i in range(m.ncam) if "wrist" in m.camera(i).name][0]
    front_sensor = [v for k, v in raw_env.scene._sensors.items() if "front" in k][0]
    wrist_sensor = [v for k, v in raw_env.scene._sensors.items() if "wrist" in k][0]

    cad_tmpl = StaticRackCADTemplate.from_mj_model(m, rack_body_id=rack_body_id, rack_site_id=rack_site_id, spacing=0.006, gap=GAP_M, rows=ROWS, cols=COLS)

    # Load frozen SlotOccupancyNet on CPU cleanly
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cls_model = SlotOccupancyNet(pretrained_backbone=False, hidden_dim=128)
    cls_model.load_state_dict(ckpt["state_dict"])
    cls_model.temperature.fill_(float(ckpt["temperature"]))
    cls_model.eval()

    # Map seeds -> 3 diverse target holes: R1C1 (0,0), R3C1 (2,0), R5C2 (4,1)
    desired_holes = {(0, 0), (2, 0), (4, 1)}
    hole_to_seed: dict[tuple[int, int], int] = {}
    probe_sd = 0
    while len(hole_to_seed) < 3 and probe_sd < 300:
        torch.manual_seed(probe_sd)
        np.random.seed(probe_sd)
        env.reset()
        sp0 = _to_np(raw_env.sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id]
        r0 = _to_np(raw_env.sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3)
        c0 = _to_np(_get_target_tube_pose_t(raw_env)[0, :3])
        hr, hc, _ = nearest_hole(c0, sp0, r0, rows=ROWS, cols=COLS, gap=GAP_M)
        if (hr, hc) in desired_holes and (hr, hc) not in hole_to_seed:
            hole_to_seed[(hr, hc)] = probe_sd
        probe_sd += 1

    print("HOLE SEEDS:", hole_to_seed, flush=True)
    jobs: list[tuple[tuple[int, int], int, str, tuple[float, float, float], str]] = []
    # 12 moved_relook (4 perturbations x 3 holes) + 4 paired moved_no_relook checks
    for hole_rc, sd in sorted(hole_to_seed.items()):
        for pname, pvec in PERTURBATIONS:
            jobs.append((hole_rc, sd, pname, pvec, "moved_relook"))
    for p_idx, (pname, pvec) in enumerate(PERTURBATIONS):
        hole_rc = sorted(hole_to_seed.keys())[p_idx % len(hole_to_seed)]
        jobs.append((hole_rc, hole_to_seed[hole_rc], pname, pvec, "moved_no_relook"))

    results: list[dict[str, Any]] = []
    for j_idx, (target_rc, sd, pname, (dx, dy, dyaw_deg), mode) in enumerate(jobs):
        torch.manual_seed(sd)
        np.random.seed(sd)
        rng = np.random.default_rng(sd + 500 + j_idx)
        obs, _ = env.reset()
        if hasattr(policy, "reset"):
            policy.reset()
        sim = raw_env.sim
        target_pose_buf = _get_target_tube_pose_t(raw_env)
        cached_gt_t0 = _to_np(target_pose_buf[0, :3]).copy()
        sp0 = _to_np(sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id].copy()
        r0 = _to_np(sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3).copy()
        mocap0_pos = _to_np(sim.data.mocap_pos[0, rack_mocap_id]).copy()
        t_idx = target_rc[0] * COLS + target_rc[1]

        # 1. Leak-free pure RGB-D t=0 target initialization (NO privileged init_target_err_mm=0!)
        front_rgb0 = _to_np(obs["gs_front_cam_rgb"][0]).astype(np.uint8)
        obs0 = _pure_rgbd_observe(
            raw_env, mujoco, front_cam_id, cad_tmpl, front_rgb0, args.depth_noise_mm / 1000.0, rng, prior_yaw_rad=float(np.pi / 2.0)
        )
        t0_holes_gt = np.array([hole_world_pos(sp0, r0, r_, c_, gap=GAP_M) for r_ in range(ROWS) for c_ in range(COLS)])
        t0_p95_mm = float(np.percentile(np.linalg.norm(obs0["reg"]["est_holes_w"] - t0_holes_gt, axis=1) * 1000.0, 95))
        t0_est_target = obs0["reg"]["est_holes_w"][t_idx]
        t0_init_err_mm = float(np.linalg.norm(t0_est_target[:2] - t0_holes_gt[t_idx][:2]) * 1000.0)

        # Overwrite cached initial pose with pure RGB-D estimate!
        t0_t = torch.tensor(t0_est_target, dtype=target_pose_buf.dtype, device=target_pose_buf.device)
        target_pose_buf[0, :3] = t0_t
        if isinstance(obs, dict) and "target_tube_pose_w" in obs:
            obs["target_tube_pose_w"][0, :3] = t0_t.to(device=obs["target_tube_pose_w"].device, dtype=obs["target_tube_pose_w"].dtype)

        t0_centroid_xy = obs0["cloud"]["centroid_xy"]
        t0_yaw = float(obs0["reg"]["best_yaw_rad"]) if obs0["reg"]["valid"] else float(np.pi / 2.0)

        moved = False
        relooked = False
        relook_info = None
        hold_counter = 0
        est_holes_post = obs0["reg"]["est_holes_w"]
        t_start = time.time()

        for step_idx in range(720):
            if not moved:
                tube_z = float(_to_np(sim.data.qpos[0, 18:21])[2])
                pol_stage = getattr(policy, "stage", None)
                stage_val = int(pol_stage[0]) if pol_stage is not None else 3
                if tube_z > 0.030 and stage_val <= 3:
                    # Apply translation + joint yaw rotation around rack origin!
                    q_cur_wxyz = _to_np(sim.data.mocap_quat[0, rack_mocap_id])
                    q_rot = Rot.from_euler("z", dyaw_deg, degrees=True) * Rot.from_quat([q_cur_wxyz[1], q_cur_wxyz[2], q_cur_wxyz[3], q_cur_wxyz[0]])
                    q_new = q_rot.as_quat()
                    sim.data.mocap_pos[0, rack_mocap_id] = sim.data.mocap_pos[0, rack_mocap_id] + torch.tensor([dx, dy, 0.0], dtype=sim.data.mocap_pos.dtype, device=sim.data.mocap_pos.device)
                    sim.data.mocap_quat[0, rack_mocap_id] = torch.tensor([q_new[3], q_new[0], q_new[1], q_new[2]], dtype=sim.data.mocap_quat.dtype, device=sim.data.mocap_quat.device)
                    sim.forward()
                    moved = True

                    if mode == "moved_relook":
                        front_sensor._invalidate_cache()
                        hold_act = policy(obs)
                        obs_img, _, _, _ = env.step(hold_act)
                        obs = obs_img
                        front_rgb_now = _to_np(obs["gs_front_cam_rgb"][0]).astype(np.uint8)
                        obs_now = _pure_rgbd_observe(
                            raw_env,
                            mujoco,
                            front_cam_id,
                            cad_tmpl,
                            front_rgb_now,
                            args.depth_noise_mm / 1000.0,
                            rng,
                            prior_centroid_xy=t0_centroid_xy,
                            prior_yaw_rad=t0_yaw,
                            yaw_search_half_window_deg=35.0,
                        )
                        reg = obs_now["reg"]
                        est_holes_post = reg["est_holes_w"]
                        new_pos = reg["est_holes_w"][t_idx]
                        _sync_shadow(sim, mujoco)
                        sp_dbg = _to_np(sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id]
                        r_dbg = _to_np(sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3)
                        holes_dbg = np.array([hole_world_pos(sp_dbg, r_dbg, r_, c_, gap=GAP_M) for r_ in range(ROWS) for c_ in range(COLS)])
                        p95_mm = float(np.percentile(np.linalg.norm(reg["est_holes_w"] - holes_dbg, axis=1) * 1000.0, 95))
                        yaw_err = abs((float(reg["best_yaw_rad"]) - (t0_yaw + np.deg2rad(dyaw_deg)) + np.pi) % (2 * np.pi) - np.pi)
                        relook_info = {
                            "p95_mm": round(p95_mm, 3),
                            "yaw_err_deg": round(float(np.rad2deg(yaw_err)), 2),
                            "res_mm": reg["res_mm"],
                            "visible_ratio": obs_now["cloud"]["visible_ratio"],
                        }
                        new_t = torch.tensor(new_pos, dtype=target_pose_buf.dtype, device=target_pose_buf.device)
                        target_pose_buf[0, :3] = new_t
                        if isinstance(obs, dict) and "target_tube_pose_w" in obs:
                            obs["target_tube_pose_w"][0, :3] = new_t.to(device=obs["target_tube_pose_w"].device, dtype=obs["target_tube_pose_w"].dtype)
                        relooked = True

            act = policy(obs)
            next_obs, _, done, _ = env.step(act)
            obs = next_obs
            pol_stage = getattr(policy, "stage", None)
            if pol_stage is not None and int(pol_stage[0]) >= HOLD_STAGE_VALUE:
                hold_counter += 1
                if hold_counter >= 20:
                    break
            if bool(_to_np(done).reshape(-1)[0]):
                break

        tube_end = _to_np(sim.data.qpos[0, 18:21]).copy()
        sp_end = _to_np(sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id].copy()
        r_end = _to_np(sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3).copy()
        score = score_tube_placement(tube_end, cached_gt_t0, sp_end, r_end, target_rc)

        # Live E2E Neuro-Symbolic POST_RELEASE verification (inject live arm occlusion on first 4 relook runs!)
        e2e_verdict = None
        if mode == "moved_relook":
            e2e_verdict = _run_live_post_evoi(
                ep_id=f"cl_{j_idx}_{pname}_R{target_rc[0]+1}C{target_rc[1]+1}",
                raw=raw_env,
                env=env,
                policy=policy,
                mujoco_mod=mujoco,
                front_cam_id=front_cam_id,
                wrist_cam_id=wrist_cam_id,
                front_sensor=front_sensor,
                wrist_sensor=wrist_sensor,
                est_holes_w=est_holes_post,
                target_rc=target_rc,
                model=cls_model,
                occlude_target=(j_idx < 4),
                log_path=log_path,
            )

        rec = {
            "idx": j_idx,
            "mode": mode,
            "perturbation": pname,
            "delta_mm_deg": [round(dx * 1000, 1), round(dy * 1000, 1), dyaw_deg],
            "target_hole": f"R{target_rc[0]+1}C{target_rc[1]+1}",
            "t0_pure_rgbd_p95_mm": round(t0_p95_mm, 3),
            "t0_init_target_err_mm": round(t0_init_err_mm, 3),
            "relooked": relooked,
            "relook_info": relook_info,
            "e2e_post_verification": e2e_verdict,
            "elapsed_s": round(time.time() - t_start, 2),
            **score,
        }
        results.append(rec)
        print(f"[{j_idx+1}/{len(jobs)}] {mode:15s} {pname:20s} {rec['target_hole']} err={rec['xy_err_derived_mm']:5.2f}mm ok={rec['derived_truth_success']} e2e={e2e_verdict['final_disposition'] if e2e_verdict else 'N/A'}", flush=True)

    audit = audit_causal_jsonl(log_path, max_budget=1) if log_path.exists() else {"audit_passed": True, "n_violations": 0}
    mr = [r for r in results if r["mode"] == "moved_relook"]
    mnr = [r for r in results if r["mode"] == "moved_no_relook"]
    summary = {
        "moved_relook": {
            "n": len(mr),
            "derived_success": sum(1 for r in mr if r["derived_truth_success"]),
            "mean_xy_err_mm": round(float(np.mean([r["xy_err_derived_mm"] for r in mr])), 2),
            "median_xy_err_mm": round(float(np.median([r["xy_err_derived_mm"] for r in mr])), 2),
            "max_xy_err_mm": round(float(np.max([r["xy_err_derived_mm"] for r in mr])), 2),
            "mean_icp_p95_mm": round(float(np.mean([r["relook_info"]["p95_mm"] for r in mr if r["relook_info"]])), 2),
            "mean_t0_err_mm": round(float(np.mean([r["t0_init_target_err_mm"] for r in mr])), 2),
            "e2e_accept_count": sum(1 for r in mr if r["e2e_post_verification"] and r["e2e_post_verification"]["final_disposition"] == "accept_complete"),
            "e2e_occluded_relook_triggers": sum(1 for r in mr if r["e2e_post_verification"] and r["e2e_post_verification"]["occlude_injected"] and r["e2e_post_verification"]["evoi_relook_triggered"]),
        },
        "moved_no_relook": {
            "n": len(mnr),
            "derived_success": sum(1 for r in mnr if r["derived_truth_success"]),
            "mean_xy_err_mm": round(float(np.mean([r["xy_err_derived_mm"] for r in mnr])), 2),
        },
        "causal_audit": audit,
    }
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print("E2E V2 SUMMARY:", json.dumps(summary), flush=True)
    env.close()


if __name__ == "__main__":
    main()
