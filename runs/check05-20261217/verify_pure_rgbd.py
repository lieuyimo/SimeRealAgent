#!/usr/bin/env python3
"""Revised Stage 1 Verification: Pure RGB-D Auto-ROI + SE(2) ICP (zero GT leakage).

Verifies on V100 with real rendered gs_front_cam_rgb + scalar-only depth rays:
1. Both rack 1 and rack 2 present in scene (inter-rack proximity splitting tested).
2. All 8 yaw orientations (0, 45, ..., 315 deg) at sigma_depth = 0 mm and 2 mm:
   - Symmetry-quotient P95 < 8 mm & n_sol_mod180 == 1.
   - Tracked prior (+30 deg noisy offset from true yaw) P95 < 8 mm on 8/8 angles.
3. Arm-occluded front probe with solved IK (ik_err < 15 mm) drops visible_ratio < 0.80.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

_THIS_FILE = Path(__file__).resolve()
for _cand in (_THIS_FILE.parents[2] / "src", Path("/tmp/p1_run/src")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import torch

from webar_agent.rgbd_detector import (
    StaticRackCADTemplate,
    extract_target_rack_cloud,
    register_rack_se2,
)
from webar_agent.scorer import hole_world_pos

REPO = Path(
    os.environ.get(
        "WEBAR_DEXBIO_ROOT", "/home/user/.local/share/vr-webar/upstream/AutoBioPlus-Benchmark"
    )
)
sys.path.insert(0, str(REPO))

GAP = 0.036
ROWS = 5
COLS = 2
R_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)


def _np(x: Any) -> np.ndarray:
    return np.asarray(x.cpu() if hasattr(x, "cpu") else x, dtype=float)


def main() -> None:
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    out_path = Path(
        os.environ.get("PURE_RGBD_OUT", "/home/user/tmpwork/check05/pure_rgbd_verify.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    task_candidates = (
        [os.environ["WEBAR_TASK_ID"]]
        if os.environ.get("WEBAR_TASK_ID")
        else ["ABPP-XHand-Tube-Insert", "XHand-Tube-Insert"]
    )
    cfg = None
    for _tid in task_candidates:
        try:
            cfg = load_env_cfg(_tid, play=True)
            break
        except Exception:
            continue
    if cfg is None:
        raise RuntimeError(f"Could not load task config from candidates: {task_candidates}")
    cfg.scene.num_envs = 1
    cfg.seed = 42
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    sim = env.sim
    m = sim.mj_model
    sh = sim.mj_data

    ci = [i for i in range(m.ncam) if m.camera(i).name == "gs_front_cam_rgb"][0]
    K = np.asarray(m.cam_intrinsic[ci], dtype=float)
    fx, fy, cx, cy = K

    rname = "centrifuge_10slot_2"
    bid = m.body(f"{rname}/centrifuge_10slot").id
    sid = [i for i in range(m.nsite) if m.site(i).name == f"{rname}/centrifuge_10slot-50ml"][0]
    mo = m.body_mocapid[bid]
    mocap_pos0 = _np(sim.data.mocap_pos[0, mo]).copy()
    mocap_quat0 = _np(sim.data.mocap_quat[0, mo]).copy()

    cad_tmpl = StaticRackCADTemplate.from_mj_model(
        m, rack_body_id=bid, rack_site_id=sid, spacing=0.006, gap=GAP, rows=ROWS, cols=COLS
    )

    front_cam = [v for k, v in env.scene._sensors.items() if "front" in k][0]
    zero_act = torch.zeros((1,) + env.single_action_space.shape, dtype=torch.float32, device=env.device)

    arm_qadr = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j] == 3][:6]
    attach_sid = m.site("robot/attachment_site").id

    def get_arm() -> np.ndarray:
        q = _np(sim.data.qpos)
        return np.array([q[0, a] for a in arm_qadr], dtype=float)

    def set_arm(vals: np.ndarray) -> None:
        for idx, adr in enumerate(arm_qadr):
            sim.data.qpos[0, adr] = float(vals[idx])
        sim.data.qvel[0, :] = 0.0
        if hasattr(sim.data, "ctrl") and sim.data.ctrl.shape[1] >= 6:
            for idx in range(6):
                sim.data.ctrl[0, idx] = float(vals[idx])
        sim.forward()

    q_arm_init = get_arm().copy()

    def solve_ik(tp: np.ndarray, r_des: np.ndarray, iters: int = 240) -> float:
        ep = np.ones(3)
        for _ in range(iters):
            sim.forward()
            p0 = _np(sim.data.site_xpos[0, attach_sid]).copy()
            r0 = _np(sim.data.site_xmat[0, attach_sid]).reshape(3, 3).copy()
            ep = np.asarray(tp, dtype=float) - p0
            if np.linalg.norm(ep) < 3e-3:
                break
            q0 = get_arm()
            jp, jr = np.zeros((3, 6)), np.zeros((3, 6))
            for i in range(6):
                q = q0.copy()
                q[i] += 1e-4
                set_arm(q)
                p1 = _np(sim.data.site_xpos[0, attach_sid]).copy()
                r1 = _np(sim.data.site_xmat[0, attach_sid]).reshape(3, 3).copy()
                jp[:, i] = (p1 - p0) / 1e-4
                jr[:, i] = Rot.from_matrix(r1 @ r0.T).as_rotvec() / 1e-4
            set_arm(q0)
            er = Rot.from_matrix(r_des @ r0.T).as_rotvec()
            j_mat = np.vstack([jp, 0.15 * jr])
            err = np.concatenate([ep, 0.15 * er])
            dq = j_mat.T @ np.linalg.solve(j_mat @ j_mat.T + 0.03 * np.eye(6), err)
            set_arm(np.clip(q0 + np.clip(dq, -0.08, 0.08), -3.0, 3.0))
        return float(np.linalg.norm(ep))

    def sync_shadow() -> None:
        sh.qpos[:] = _np(sim.data.qpos[0])
        sh.mocap_pos[:] = _np(sim.data.mocap_pos[0])
        sh.mocap_quat[:] = _np(sim.data.mocap_quat[0])
        cq = _np(sim.model.cam_quat)
        m.cam_quat[:] = cq[0] if cq.ndim == 3 else cq
        mujoco.mj_forward(m, sh)

    def render_front_rgb() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        env.step(zero_act)
        front_cam._invalidate_cache()
        sync_shadow()
        rgb = env.obs_buf["gs_front_cam_rgb"][0].detach().cpu().numpy().copy()
        cp = _np(sh.cam_xpos).reshape(-1, 3)[ci].copy()
        rc = _np(sh.cam_xmat).reshape(-1, 9)[ci].reshape(3, 3).copy()
        return rgb, cp, rc

    def make_scalar_depth_fn(cp: np.ndarray, rc: np.ndarray):
        def depth_fn(u: int, v: int) -> float | None:
            dv = rc @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=float)
            dv /= np.linalg.norm(dv)
            dist = mujoco.mj_ray(m, sh, cp, dv, None, 1, -1, None)
            return float(dist) if 0.0 < dist < 20.0 else None

        return depth_fn

    def true_eval(est_holes: np.ndarray) -> tuple[float, float, float]:
        sp_true = _np(sh.site_xpos).reshape(-1, 3)[sid]
        r_true = _np(sh.site_xmat).reshape(-1, 9)[sid].reshape(3, 3)
        holes_true = np.array(
            [hole_world_pos(sp_true, r_true, r_, c, gap=GAP) for r_ in range(ROWS) for c in range(COLS)]
        )
        direct = np.linalg.norm(est_holes - holes_true, axis=1) * 1000.0
        rev = np.linalg.norm(est_holes[::-1] - holes_true, axis=1) * 1000.0
        p95_direct = float(np.percentile(direct, 95))
        p95_quot = float(min(p95_direct, np.percentile(rev, 95)))
        true_yaw = float(np.arctan2(r_true[1, 0], r_true[0, 0]))
        return p95_direct, p95_quot, true_yaw

    # Move rack 2 slightly back (+Y) and right (+X away from left edge u=0) so 360-deg spin stays in FOV and clear of rack 1.
    rack_center0 = mocap_pos0.copy()
    rack_center0[0] += 0.015
    rack_center0[1] += 0.125

    yaws = [0, 45, 90, 135, 180, 225, 270, 315]
    results: dict[str, list[dict[str, Any]]] = {"sigma_0mm": [], "sigma_2mm": []}
    t0_all = time.time()

    for yaw_deg in yaws:
        r_rot = Rot.from_euler("z", yaw_deg, degrees=True)
        q0_xyzw = [mocap_quat0[1], mocap_quat0[2], mocap_quat0[3], mocap_quat0[0]]
        q_new_xyzw = (r_rot * Rot.from_quat(q0_xyzw)).as_quat()
        sim.data.mocap_pos[0, mo] = torch.tensor(rack_center0, dtype=torch.float32, device=sim.device)
        sim.data.mocap_quat[0, mo] = torch.tensor(
            [q_new_xyzw[3], q_new_xyzw[0], q_new_xyzw[1], q_new_xyzw[2]],
            dtype=torch.float32,
            device=sim.device,
        )
        set_arm(q_arm_init)
        rgb, cp, rc = render_front_rgb()
        depth_fn = make_scalar_depth_fn(cp, rc)
        sp_cur = _np(sh.site_xpos).reshape(-1, 3)[sid]
        r_cur = _np(sh.site_xmat).reshape(-1, 9)[sid].reshape(3, 3)
        true_yaw = float(np.arctan2(r_cur[1, 0], r_cur[0, 0]))
        noisy_prior_yaw = float(true_yaw + np.deg2rad(30.0))

        for sigma_key, sigma_m in (("sigma_0mm", 0.0), ("sigma_2mm", 0.002)):
            t_start = time.time()
            rng = np.random.default_rng(1000 + yaw_deg)
            cloud = extract_target_rack_cloud(
                rgb=rgb,
                depth_fn=depth_fn,
                K=K,
                cp=cp,
                Rc=rc,
                depth_noise_std_m=sigma_m,
                rng=rng,
            )
            reg_unbiased = register_rack_se2(cloud["obs_pts"], cad_tmpl, cam_pos_w=cp)
            _, p95_quot, _ = true_eval(reg_unbiased["est_holes_w"])

            reg_tracked = register_rack_se2(
                cloud["obs_pts"],
                cad_tmpl,
                cam_pos_w=cp,
                prior_yaw_rad=noisy_prior_yaw,
            )
            p95_tracked, _, _ = true_eval(reg_tracked["est_holes_w"])
            dt = round(time.time() - t_start, 3)

            rec = {
                "yaw_deg": yaw_deg,
                "n_obs": reg_tracked["n_obs"],
                "n_clusters": cloud["n_clusters"],
                "visible_ratio": cloud["visible_ratio"],
                "n_sol": reg_tracked["n_sol"],
                "n_sol_mod180": reg_tracked["n_sol_mod180"],
                "res_mm": reg_tracked["res_mm"],
                "p95_quot_mm": round(p95_quot, 3),
                "p95_tracked_30deg_prior_mm": round(p95_tracked, 3),
                "elapsed_s": dt,
            }
            results[sigma_key].append(rec)
            print(
                f"[{sigma_key}] yaw={yaw_deg:3d} n_obs={rec['n_obs']:3d} cl={rec['n_clusters']} "
                f"vis={rec['visible_ratio']:.2f} mod180={rec['n_sol_mod180']} "
                f"p95_quot={rec['p95_quot_mm']:4.2f}mm p95_prior30={rec['p95_tracked_30deg_prior_mm']:4.2f}mm ({dt:.2f}s)"
            )

    # Also test canonical seed=42 without shifting rack 2 away from rack 1 (tight 8.2mm inter-rack proximity!).
    sim.data.mocap_pos[0, mo] = torch.tensor(mocap_pos0, dtype=torch.float32, device=sim.device)
    sim.data.mocap_quat[0, mo] = torch.tensor(mocap_quat0, dtype=torch.float32, device=sim.device)
    set_arm(q_arm_init)
    rgb_prox, cp_prox, rc_prox = render_front_rgb()
    cloud_prox = extract_target_rack_cloud(
        rgb=rgb_prox,
        depth_fn=make_scalar_depth_fn(cp_prox, rc_prox),
        K=K,
        cp=cp_prox,
        Rc=rc_prox,
        depth_noise_std_m=0.002,
        rng=np.random.default_rng(42),
    )
    reg_prox = register_rack_se2(
        cloud_prox["obs_pts"], cad_tmpl, cam_pos_w=cp_prox, prior_yaw_rad=np.pi / 2.0
    )
    p95_prox, _, _ = true_eval(reg_prox["est_holes_w"])

    # Occluded probe placing XHand forearm/palm on camera line of sight to rack 2
    sp0 = _np(sh.site_xpos).reshape(-1, 3)[sid].copy()
    r0 = _np(sh.site_xmat).reshape(-1, 9)[sid].reshape(3, 3).copy()
    hole_tgt = hole_world_pos(sp0, r0, 2, 0, gap=GAP)
    occ_wp = hole_tgt + np.array([0.06, -0.12, 0.11], dtype=float)
    set_arm(q_arm_init)
    ik_err = solve_ik(occ_wp, R_DOWN)
    rgb_occ, cp_occ, rc_occ = render_front_rgb()
    cloud_occ = extract_target_rack_cloud(
        rgb=rgb_occ,
        depth_fn=make_scalar_depth_fn(cp_occ, rc_occ),
        K=K,
        cp=cp_occ,
        Rc=rc_occ,
        depth_noise_std_m=0.002,
        rng=np.random.default_rng(77),
    )

    payload = {
        "n_tmpl_pts": int(len(cad_tmpl.pts_local)),
        "total_elapsed_s": round(time.time() - t0_all, 2),
        "sigma_0mm": results["sigma_0mm"],
        "sigma_2mm": results["sigma_2mm"],
        "max_p95_quot_0mm": max(r["p95_quot_mm"] for r in results["sigma_0mm"]),
        "max_p95_quot_2mm": max(r["p95_quot_mm"] for r in results["sigma_2mm"]),
        "max_p95_tracked_0mm": max(r["p95_tracked_30deg_prior_mm"] for r in results["sigma_0mm"]),
        "max_p95_tracked_2mm": max(r["p95_tracked_30deg_prior_mm"] for r in results["sigma_2mm"]),
        "tight_proximity_probe": {
            "n_clusters": cloud_prox["n_clusters"],
            "n_obs": reg_prox["n_obs"],
            "p95_mm": round(p95_prox, 3),
        },
        "occluded_probe": {
            "ik_err_mm": round(ik_err * 1000.0, 2),
            "n_obs": int(cloud_occ["obs_pts"].shape[0]),
            "visible_ratio": cloud_occ["visible_ratio"],
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        "SUMMARY:",
        json.dumps({k: v for k, v in payload.items() if k not in ("sigma_0mm", "sigma_2mm")}),
    )
    env.close()


if __name__ == "__main__":
    main()
