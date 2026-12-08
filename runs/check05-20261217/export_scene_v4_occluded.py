#!/usr/bin/env python3
"""Export WebAR scene-data.json v4: retains top-K pose candidates + real occluded front/back views."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
import torch

REPO = Path("/home/user/.local/share/vr-webar/upstream/AutoBioPlus-Benchmark")
sys.path.insert(0, str(REPO))
import src.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

OUT = Path("/home/user/tmpwork/check05/scene_v4")
OUT.mkdir(parents=True, exist_ok=True)

GAP, ROWS, COLS = 0.036, 5, 2
TUBE_H, MOUTH_Z = 0.115, 0.060
W, H = 640, 480
R_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], float)


def _np(x) -> np.ndarray:
    return np.asarray(x.cpu() if hasattr(x, "cpu") else x, dtype=float)


def main() -> None:
    cfg = load_env_cfg("ABPP-XHand-Tube-Insert", play=True)
    cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    sim = env.sim
    m = sim.mj_model
    sh = sim.mj_data

    ci = [i for i in range(m.ncam) if m.camera(i).name == "gs_front_cam_rgb"][0]
    K = np.asarray(m.cam_intrinsic[ci], dtype=float)
    fx, fy, cx, cy = K

    rname = "centrifuge_10slot_2"
    bid = m.body(rname + "/centrifuge_10slot").id
    sid = [i for i in range(m.nsite) if m.site(i).name == rname + "/centrifuge_10slot-50ml"][0]
    mo = m.body_mocapid[bid]
    tq = 18
    tb = [
        i
        for i in range(m.nbody)
        if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith("centrifuge_50ml/")
    ][0]
    rack_geoms = {
        g
        for g in range(m.ngeom)
        if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g])
    }
    box_geoms = [g for g in rack_geoms if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    mocap0 = _np(sim.data.mocap_pos[0, mo]).copy()

    sensors = env.scene._sensors
    front_cam = [v for k, v in sensors.items() if "front" in k][0]
    wrist_cam = [v for k, v in sensors.items() if "wrist" in k][0]
    zero_act = torch.zeros((1,) + env.single_action_space.shape, dtype=torch.float32, device=env.device)

    # Arm IK setup (matching Check 03 pilot36.py)
    arm_qadr = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j] == 3][:6]
    attach_sid = m.site("robot/attachment_site").id

    def get_arm() -> np.ndarray:
        q = _np(sim.data.qpos)
        return np.array([q[0, a] if q.ndim == 2 else q[a] for a in arm_qadr], float)

    def set_arm(vals: np.ndarray) -> None:
        q = sim.data.qpos
        for idx, adr in enumerate(arm_qadr):
            if q.ndim == 2:
                q[0, adr] = float(vals[idx])
            else:
                q[adr] = float(vals[idx])
        sim.forward()

    q_arm_init = get_arm().copy()

    def site_pose() -> tuple[np.ndarray, np.ndarray]:
        sp_all, sm_all = _np(sim.data.site_xpos), _np(sim.data.site_xmat)
        p = sp_all[0, attach_sid] if sp_all.ndim == 3 else sp_all[attach_sid]
        rmat = (sm_all[0, attach_sid] if sm_all.ndim == 4 else sm_all[attach_sid]).reshape(3, 3)
        return p.copy(), rmat.copy()

    def solve_ik(tp: np.ndarray, r_des: np.ndarray, iters: int = 250) -> float:
        ep = np.ones(3)
        for _ in range(iters):
            sim.forward()
            p0, r0 = site_pose()
            ep = np.asarray(tp, float) - p0
            if np.linalg.norm(ep) < 3e-3:
                break
            q0 = get_arm()
            jp = np.zeros((3, 6))
            jr = np.zeros((3, 6))
            for i in range(6):
                q = q0.copy()
                q[i] += 1e-4
                set_arm(q)
                p1, r1 = site_pose()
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
        mujoco.mj_forward(m, sh)

    cp = Rc = sp_true = R_true = holes_true = holes_local = None

    def refresh() -> None:
        nonlocal cp, Rc, sp_true, R_true, holes_true, holes_local
        cp = _np(sh.cam_xpos).reshape(-1, 3)[ci]
        Rc = _np(sh.cam_xmat).reshape(-1, 9)[ci].reshape(3, 3)
        sp_true = _np(sh.site_xpos).reshape(-1, 3)[sid]
        R_true = _np(sh.site_xmat).reshape(-1, 9)[sid].reshape(3, 3)
        holes_true = np.array(
            [sp_true + r_ * GAP * R_true[:, 1] + c * GAP * R_true[:, 0] for r_ in range(ROWS) for c in range(COLS)]
        )
        holes_local = np.array([R_true.T @ (p - sp_true) for p in holes_true])

    sync_shadow()
    refresh()

    def proj(p: np.ndarray):
        dv = Rc.T @ (np.asarray(p) - cp)
        return None if dv[2] >= -1e-9 else (fx * dv[0] / (-dv[2]) + cx, cy - fy * dv[1] / (-dv[2]))

    def ray(u: int, v: int):
        dv = Rc @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
        dv /= np.linalg.norm(dv)
        gid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(m, sh, cp, dv, None, 1, -1, gid)
        return (None, None) if (dist <= 0 or dist > 20) else (cp + dv * dist, int(gid[0]))

    def observe() -> np.ndarray:
        uvs = [proj(p) for p in holes_true]
        uvs = [u for u in uvs if u]
        u0 = max(0, int(min(u for u, _ in uvs)) - 30)
        u1 = min(W, int(max(u for u, _ in uvs)) + 30)
        v0 = max(0, int(min(v for _, v in uvs)) - 25)
        v1 = min(H, int(max(v for _, v in uvs)) + 25)
        pts = []
        for v in range(v0, v1, 2):
            for u in range(u0, u1, 2):
                p, gid = ray(u, v)
                if p is not None and gid in rack_geoms:
                    pts.append(p)
        return np.array(pts)

    def grid_template(spacing: float = 0.006) -> np.ndarray:
        pts = []
        for g in box_geoms:
            xp = _np(sh.geom_xpos).reshape(-1, 3)[g]
            sz = np.asarray(m.geom_size[g], float)
            rg = _np(sh.geom_xmat).reshape(-1, 9)[g].reshape(3, 3)
            for axis in range(3):
                a1, a2 = [i for i in range(3) if i != axis]
                n1 = max(2, int(round(2 * sz[a1] / spacing)) + 1)
                n2 = max(2, int(round(2 * sz[a2] / spacing)) + 1)
                for sgn in (-1.0, 1.0):
                    for i1 in range(n1):
                        for i2 in range(n2):
                            pl = np.zeros(3)
                            pl[axis] = sgn * sz[axis]
                            pl[a1] = -sz[a1] + 2 * sz[a1] * i1 / (n1 - 1)
                            pl[a2] = -sz[a2] + 2 * sz[a2] * i2 / (n2 - 1)
                            pw = rg @ pl + xp
                            dvec = pw - cp
                            dist = np.linalg.norm(dvec)
                            gid = np.zeros(1, dtype=np.int32)
                            hit = mujoco.mj_ray(m, sh, cp, dvec / dist, None, 1, -1, gid)
                            if hit <= 0 or abs(hit - dist) > 0.0015:
                                continue
                            pts.append(R_true.T @ (pw - sp_true))
        return np.array(pts)

    def icp(obs_pts, tmpl_pts, t0, iters, gate):
        t = t0.copy()
        res = 1e3
        for _ in range(iters):
            q = tmpl_pts @ t[:3, :3].T + t[:3, 3]
            dd, ii = cKDTree(q).query(obs_pts)
            mm = dd < gate
            if mm.sum() < 10:
                return t, 1e3
            a_pts = tmpl_pts[ii[mm]]
            b_pts = obs_pts[mm]
            ca, cb = a_pts.mean(0), b_pts.mean(0)
            hm = (a_pts - ca).T @ (b_pts - cb)
            u_m, _, vt = np.linalg.svd(hm)
            rd = vt.T @ u_m.T
            if np.linalg.det(rd) < 0:
                vt[-1] *= -1
                rd = vt.T @ u_m.T
            td = cb - rd @ ca
            tn = np.eye(4)
            tn[:3, :3] = rd
            tn[:3, 3] = td
            t = tn
            res = float(dd[mm].mean())
            if np.abs(td).max() < 1e-7 and Rot.from_matrix(rd).magnitude() < 1e-7:
                break
        return t, res

    def holes_of(t):
        return holes_local @ t[:3, :3].T + t[:3, 3]

    def register_topk(obs_pts, tmpl_pts, top_k: int = 3):
        ct, co = tmpl_pts.mean(0), obs_pts.mean(0)
        cands = []
        for yaw in np.arange(0.0, 360.0, 5.0):
            rz = Rot.from_euler("z", yaw, degrees=True).as_matrix()
            t0 = np.eye(4)
            t0[:3, :3] = rz
            t0[:3, 3] = co - rz @ ct
            t, _ = icp(obs_pts, tmpl_pts, t0, 8, 0.10)
            t, _ = icp(obs_pts, tmpl_pts, t, 8, 0.05)
            t, r = icp(obs_pts, tmpl_pts, t, 10, 0.02)
            cands.append((r, t))
        cands.sort(key=lambda x: x[0])
        refined = []
        for _, t in cands[:12]:
            t2, r2 = icp(obs_pts, tmpl_pts, t.copy(), 80, 0.02)
            refined.append((r2, t2))
        refined.sort(key=lambda x: x[0])
        uniq = []
        for r, t in refined:
            h_pts = holes_of(t)
            if all(
                max(float(np.min(np.linalg.norm(holes_of(t2) - h_pts[j], axis=1))) for j in range(len(h_pts))) > 0.010
                for _, t2 in uniq
            ):
                uniq.append((r, t))
        br, bt = uniq[0]
        sr = uniq[1][0] if len(uniq) > 1 else np.nan
        pose_candidates = []
        for idx, (cand_r, cand_t) in enumerate(uniq[:top_k]):
            pose_candidates.append(
                {
                    "rank": idx,
                    "res_mm": round(float(cand_r * 1000.0), 3),
                    "rot_deg": round(float(Rot.from_matrix(cand_t[:3, :3] @ R_true.T).magnitude() * 180.0 / np.pi), 3),
                    "p95_mm": round(float(np.percentile(np.linalg.norm(holes_of(cand_t) - holes_true, axis=1) * 1000.0, 95)), 3),
                }
            )
        return bt, {
            "res_mm": round(br * 1000.0, 3),
            "n_sol": len(uniq),
            "second_mm": round(sr * 1000.0, 3) if sr == sr else None,
            "margin": round(sr / br, 3) if sr == sr else None,
            "p95_mm": round(float(np.percentile(np.linalg.norm(holes_of(bt) - holes_true, axis=1) * 1000.0, 95)), 3),
            "rot_deg": round(float(Rot.from_matrix(bt[:3, :3] @ R_true.T).magnitude() * 180.0 / np.pi), 3),
            "pose_candidates": pose_candidates,
        }

    def apply_state(rack_dxy, tube_pos, tube_axis) -> None:
        mp = mocap0 + np.array([rack_dxy[0], rack_dxy[1], 0.0])
        z = np.asarray(tube_axis, float)
        z /= np.linalg.norm(z)
        ax = np.cross([0, 0, 1], z)
        n = np.linalg.norm(ax)
        rmat = Rot.identity() if n < 1e-9 else Rot.from_rotvec(ax / n * np.arccos(np.clip(z[2], -1, 1)))
        q = rmat.as_quat()
        qw = [q[3], q[0], q[1], q[2]]
        sim.data.mocap_pos[0, mo] = torch.tensor(mp, dtype=torch.float32, device=sim.device)
        sim.data.qpos[0, tq : tq + 3] = torch.tensor(np.asarray(tube_pos, float), dtype=torch.float32, device=sim.device)
        sim.data.qpos[0, tq + 3 : tq + 7] = torch.tensor(qw, dtype=torch.float32, device=sim.device)
        sim.forward()
        sync_shadow()
        refresh()

    def step_once() -> None:
        env.step(zero_act)
        front_cam._invalidate_cache()
        wrist_cam._invalidate_cache()
        sync_shadow()
        refresh()

    def hole_pos(r: int, c: int) -> np.ndarray:
        return sp_true + r * GAP * R_true[:, 1] + c * GAP * R_true[:, 0]

    # Render front-occluded + back-relook event:
    # Place tube in neighbor hole (R4C1), move wrist between front cam and tube to occlude it,
    # render gs_front_cam_rgb, then move wrist to Check-03 back view (+y 0.16, +z 0.26) and render gs_wrist_cam_rgb.
    tgt = (2, 0)
    nb = (3, 0)
    set_arm(q_arm_init)
    apply_state((0.0, 0.0), hole_pos(*nb), R_true[:, 2])
    nb_p = hole_pos(*nb)
    occ_ik_err = solve_ik(nb_p + np.array([0.04, -0.22, 0.16]), R_DOWN)
    step_once()
    rgb_occ_front = env.obs_buf["gs_front_cam_rgb"][0].detach().cpu().numpy().copy()
    Image.fromarray(rgb_occ_front).save(OUT / "bg_occluded_front.png")

    # Now relook from Check 03 back observation pose
    set_arm(q_arm_init)
    back_ik_err = solve_ik(nb_p + np.array([0.0, 0.16, 0.26]), R_DOWN)
    step_once()
    rgb_occ_back = env.obs_buf["gs_wrist_cam_rgb"][0].detach().cpu().numpy().copy()
    Image.fromarray(rgb_occ_back).save(OUT / "bg_occluded_back.png")

    set_arm(q_arm_init)
    obs_base = observe()
    tmpl_base = grid_template()
    _, reg_base = register_topk(obs_base, tmpl_base, top_k=3)

    meta = {
        "occ_front_ik_mm": round(occ_ik_err * 1000.0, 2),
        "occ_back_ik_mm": round(back_ik_err * 1000.0, 2),
        "occ_front_md5": hashlib.md5(rgb_occ_front.tobytes()).hexdigest()[:12],
        "occ_back_md5": hashlib.md5(rgb_occ_back.tobytes()).hexdigest()[:12],
        "reg_topk": reg_base,
    }
    (OUT / "occluded_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("RES occluded export:", json.dumps(meta))
    env.close()


if __name__ == "__main__":
    main()
