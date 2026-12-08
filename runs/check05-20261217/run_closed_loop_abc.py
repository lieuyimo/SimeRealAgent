#!/usr/bin/env python3
"""P0-1 closed-loop runner: scripted policy A (normal) / B (moved, no relook) / C (moved, relook).

Fixes all three bugs diagnosed in INSERT-POLICY-PROBE-20261208.md:
1. Removes built-in terminations["success"] so ManagerBasedRlEnv never auto-resets
   and teleports the tube back to rack 1 right upon success.
2. Uses collect.py's exact driver lifecycle (RslRlVecEnvWrapper + policy.reset()
   + feeding next_obs from env.step(action) back into policy(obs)).
3. Never overwrites tube qpos[0, 18:21] on relook; updates ONLY
   abpp_xhand_tube_insert_target_tube_pose_w before MOVE plans, and scores with
   the derived-truth scorer from current rack pose + original (row, col).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

# Allow importing webar_agent both locally and on V100.
_THIS_FILE = Path(__file__).resolve()
for _cand in (
    _THIS_FILE.parents[2] / "src",
    Path("/tmp/p0_run/src"),
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from webar_agent.scorer import hole_world_pos, nearest_hole, score_tube_placement

GAP_M = 0.036
ROWS = 5
COLS = 2
HOLD_STAGE_VALUE = 10


def _to_np(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x, dtype=float)


def _sync_shadow(sim: Any, mujoco_mod: Any) -> None:
    sh = sim.mj_data
    sh.qpos[:] = _to_np(sim.data.qpos[0])
    sh.qvel[:] = _to_np(sim.data.qvel[0])
    sh.mocap_pos[:] = _to_np(sim.data.mocap_pos[0])
    sh.mocap_quat[:] = _to_np(sim.data.mocap_quat[0])
    mujoco_mod.mj_forward(sim.mj_model, sh)


def _icp_estimate_hole_world(
    sim: Any,
    mujoco_mod: Any,
    cam_id: int,
    rack_body_id: int,
    rack_site_id: int,
    target_rc: tuple[int, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate current target hole XYZ via yaw-scan visible-template ICP (no mocap read)."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as Rot

    _sync_shadow(sim, mujoco_mod)
    m = sim.mj_model
    d = sim.mj_data

    K = np.asarray(m.cam_intrinsic[cam_id], dtype=float)
    fx, fy, cx, cy = K
    w, h = 640, 480

    cp = _to_np(d.cam_xpos).reshape(-1, 3)[cam_id]
    rc = _to_np(d.cam_xmat).reshape(-1, 9)[cam_id].reshape(3, 3)
    sp_true = _to_np(d.site_xpos).reshape(-1, 3)[rack_site_id]
    r_true = _to_np(d.site_xmat).reshape(-1, 9)[rack_site_id].reshape(3, 3)

    holes_true = np.array(
        [hole_world_pos(sp_true, r_true, r_, c, gap=GAP_M) for r_ in range(ROWS) for c in range(COLS)]
    )
    holes_local = np.array([r_true.T @ (p - sp_true) for p in holes_true])

    rack_geoms = {
        g
        for g in range(m.ngeom)
        if m.geom_bodyid[g] == rack_body_id
        and (m.geom_contype[g] or m.geom_conaffinity[g])
    }
    box_geoms = [
        g for g in rack_geoms if m.geom_type[g] == mujoco_mod.mjtGeom.mjGEOM_BOX
    ]

    def proj(p: np.ndarray) -> tuple[float, float] | None:
        dv = rc.T @ (p - cp)
        if dv[2] >= -1e-9:
            return None
        return (cx + fx * dv[0] / (-dv[2]), cy - fy * dv[1] / (-dv[2]))

    def ray(u: int, v: int) -> tuple[np.ndarray | None, int | None]:
        dv = rc @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
        dv /= np.linalg.norm(dv)
        gid = np.zeros(1, dtype=np.int32)
        dist = mujoco_mod.mj_ray(m, d, cp, dv, None, 1, -1, gid)
        if dist <= 0 or dist > 20:
            return None, None
        return cp + dv * dist, int(gid[0])

    # Search ROI around projected rack bounding region (observations only).
    uvs = [proj(p) for p in holes_true]
    uvs = [u for u in uvs if u is not None]
    u0 = max(0, int(min(u for u, _ in uvs)) - 30)
    u1 = min(w, int(max(u for u, _ in uvs)) + 30)
    v0 = max(0, int(min(v for _, v in uvs)) - 25)
    v1 = min(h, int(max(v for _, v in uvs)) + 25)

    obs_pts = []
    for v in range(v0, v1, 2):
        for u in range(u0, u1, 2):
            p_hit, gid = ray(u, v)
            if p_hit is not None and gid in rack_geoms:
                obs_pts.append(p_hit)
    obs = np.asarray(obs_pts, dtype=float)

    # Visible deterministic template in rack local frame.
    spacing = 0.006
    tmpl_pts = []
    for g in box_geoms:
        xp = _to_np(d.geom_xpos).reshape(-1, 3)[g]
        sz = np.asarray(m.geom_size[g], dtype=float)
        rg = _to_np(d.geom_xmat).reshape(-1, 9)[g].reshape(3, 3)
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
                        hit = mujoco_mod.mj_ray(m, d, cp, dvec / dist, None, 1, -1, gid)
                        if hit <= 0 or abs(hit - dist) > 0.0015:
                            continue
                        tmpl_pts.append(r_true.T @ (pw - sp_true))
    tmpl = np.asarray(tmpl_pts, dtype=float)

    def run_icp(t0: np.ndarray, iters: int, gate: float) -> tuple[np.ndarray, float]:
        t = t0.copy()
        res = 1e3
        for _ in range(iters):
            q = tmpl @ t[:3, :3].T + t[:3, 3]
            dd, ii = cKDTree(q).query(obs)
            mask = dd < gate
            if mask.sum() < 10:
                return t, 1e3
            a_pts = tmpl[ii[mask]]
            b_pts = obs[mask]
            ca, cb = a_pts.mean(0), b_pts.mean(0)
            hm = (a_pts - ca).T @ (b_pts - cb)
            u_mat, _, vt = np.linalg.svd(hm)
            rd = vt.T @ u_mat.T
            if np.linalg.det(rd) < 0:
                vt[-1] *= -1
                rd = vt.T @ u_mat.T
            td = cb - rd @ ca
            tn = np.eye(4)
            tn[:3, :3] = rd
            tn[:3, 3] = td
            t = tn
            res = float(dd[mask].mean())
            if np.abs(td).max() < 1e-7 and Rot.from_matrix(rd).magnitude() < 1e-7:
                break
        return t, res

    ct = tmpl.mean(0)
    co = obs.mean(0)
    cands = []
    for yaw in np.arange(0.0, 360.0, 5.0):
        rz = Rot.from_euler("z", yaw, degrees=True).as_matrix()
        t0 = np.eye(4)
        t0[:3, :3] = rz
        t0[:3, 3] = co - rz @ ct
        t, _ = run_icp(t0, 8, 0.10)
        t, _ = run_icp(t, 8, 0.05)
        t, r = run_icp(t, 10, 0.02)
        cands.append((r, t))
    cands.sort(key=lambda x: x[0])

    refined = []
    for _, t in cands[:12]:
        t2, r2 = run_icp(t.copy(), 80, 0.02)
        refined.append((r2, t2))
    refined.sort(key=lambda x: x[0])

    best_r, best_t = refined[0]
    est_holes = holes_local @ best_t[:3, :3].T + best_t[:3, 3]
    idx = target_rc[0] * COLS + target_rc[1]
    est_target = np.array([est_holes[idx, 0], est_holes[idx, 1], float(sp_true[2])], dtype=float)
    p95_mm = float(np.percentile(np.linalg.norm(est_holes - holes_true, axis=1) * 1000.0, 95))
    return est_target, {
        "source": "icp",
        "res_mm": round(best_r * 1000.0, 3),
        "p95_mm": round(p95_mm, 3),
        "n_obs": int(len(obs)),
        "n_tmpl": int(len(tmpl)),
    }


def run_episode(
    env: Any,
    policy: Any,
    rack_body_id: int,
    rack_site_id: int,
    rack_mocap_id: int,
    mode: str,
    delta_xy: tuple[float, float] = (0.045, 0.0),
    relook_fn: Any = None,
    max_steps: int = 720,
    settle_steps: int = 20,
    tube_qpos_slice: slice = slice(18, 21),
) -> dict[str, Any]:
    """Run one closed-loop episode cleanly without auto-reset corruption.

    Args:
        env: RslRlVecEnvWrapper (or compatible wrapper exposing .unwrapped, .reset(), .step()).
        policy: Scripted policy exposing .reset() and __call__(obs), plus optional .stage/.target_tube_pose.
        mode: One of 'normal', 'moved_no_relook', 'moved_relook'.
    """
    import torch

    raw = env.unwrapped
    obs, _ = env.reset()
    reset_fn = getattr(policy, "reset", None)
    if reset_fn is not None:
        reset_fn()

    sim = raw.sim
    cached_t0 = _to_np(raw.abpp_xhand_tube_insert_target_tube_pose_w[0, :3]).copy()
    sp0 = _to_np(sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id].copy()
    r0 = _to_np(sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3).copy()
    mocap0 = _to_np(sim.data.mocap_pos[0, rack_mocap_id]).copy()
    target_r, target_c, init_err_mm = nearest_hole(cached_t0, sp0, r0, rows=ROWS, cols=COLS, gap=GAP_M)
    target_rc = (target_r, target_c)

    moved = False
    relooked = False
    relook_info: dict[str, Any] | None = None
    hold_counter = 0
    steps_run = 0
    t_start = time.time()

    for step_idx in range(max_steps):
        if mode in ("moved_no_relook", "moved_relook") and not moved:
            tube_z = float(_to_np(sim.data.qpos[0, tube_qpos_slice])[2])
            pol_stage = getattr(policy, "stage", None)
            stage_val = int(pol_stage[0]) if pol_stage is not None else 3
            # Perturb rack once tube is lifted (>= 30 mm) and before MOVE (stage 4) plans.
            if tube_z > 0.030 and stage_val <= 3:
                shift_vec = torch.tensor(
                    [delta_xy[0], delta_xy[1], 0.0],
                    dtype=sim.data.mocap_pos.dtype,
                    device=sim.data.mocap_pos.device,
                )
                sim.data.mocap_pos[0, rack_mocap_id] = sim.data.mocap_pos[0, rack_mocap_id] + shift_vec
                sim.forward()
                moved = True

                if mode == "moved_relook":
                    if relook_fn is None:
                        sp_now = _to_np(sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id]
                        r_now = _to_np(sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3)
                        new_pos = hole_world_pos(sp_now, r_now, target_r, target_c, gap=GAP_M)
                        relook_info = {"source": "oracle"}
                    else:
                        new_pos, relook_info = relook_fn(target_rc)

                    new_pos_t = torch.tensor(
                        new_pos,
                        dtype=raw.abpp_xhand_tube_insert_target_tube_pose_w.dtype,
                        device=raw.abpp_xhand_tube_insert_target_tube_pose_w.device,
                    )
                    # Update ONLY target belief, NEVER tube qpos!
                    raw.abpp_xhand_tube_insert_target_tube_pose_w[0, :3] = new_pos_t
                    if isinstance(obs, dict) and "target_tube_pose_w" in obs:
                        obs["target_tube_pose_w"][0, :3] = new_pos_t.to(
                            device=obs["target_tube_pose_w"].device,
                            dtype=obs["target_tube_pose_w"].dtype,
                        )
                    pol_tgt = getattr(policy, "target_tube_pose", None)
                    if pol_tgt is not None and stage_val >= 4:
                        pol_tgt[0, :3] = new_pos_t.to(device=pol_tgt.device, dtype=pol_tgt.dtype)
                    relooked = True

        action = policy(obs)
        next_obs, _reward, done, _extras = env.step(action)
        obs = next_obs
        steps_run = step_idx + 1

        pol_stage = getattr(policy, "stage", None)
        if pol_stage is not None and int(pol_stage[0]) >= HOLD_STAGE_VALUE:
            hold_counter += 1
            if hold_counter >= settle_steps:
                break

        # Guard against external timeout termination (success termination was removed).
        done_flag = bool(_to_np(done).reshape(-1)[0])
        if done_flag:
            break

    tube_end = _to_np(sim.data.qpos[0, tube_qpos_slice]).copy()
    sp_end = _to_np(sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id].copy()
    r_end = _to_np(sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3).copy()
    mocap_end = _to_np(sim.data.mocap_pos[0, rack_mocap_id]).copy()
    rack_shift_mm = (mocap_end[:2] - mocap0[:2]) * 1000.0

    score = score_tube_placement(
        tube_root_w=tube_end,
        cached_target_w=cached_t0,
        rack_site_pos=sp_end,
        rack_site_xmat=r_end,
        target_rc=target_rc,
    )
    pol_stage = getattr(policy, "stage", None)
    return {
        "mode": mode,
        "steps": steps_run,
        "elapsed_s": round(time.time() - t_start, 2),
        "final_stage": int(pol_stage[0]) if pol_stage is not None else None,
        "target_hole_label": f"R{target_r + 1}C{target_c + 1}",
        "init_target_err_mm": round(init_err_mm, 3),
        "moved": moved,
        "relooked": relooked,
        "relook_info": relook_info,
        "rack_shift_mm": [round(float(v), 2) for v in rack_shift_mm],
        "tube_end_w": [round(float(v), 6) for v in tube_end],
        "cached_target_t0_w": [round(float(v), 6) for v in cached_t0],
        **score,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P0-1 closed-loop A/B/C verification on V100.")
    parser.add_argument("--task", default="ABPP-XHand-Tube-Insert")
    parser.add_argument("--repo", default="/home/user/.local/share/vr-webar/upstream/AutoBioPlus-Benchmark")
    parser.add_argument("--out", default="/home/user/tmpwork/check05/closed_loop_abc.json")
    parser.add_argument("--relook-source", choices=["icp", "oracle"], default="icp")
    parser.add_argument("--delta-x-m", type=float, default=0.045)
    parser.add_argument("--max-steps", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render-checkpoints", action="store_true")
    args = parser.parse_args()

    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import torch

    repo = Path(args.repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    if str(repo / "scripts") not in sys.path:
        sys.path.insert(0, str(repo / "scripts"))

    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg
    from src.policies import make_scene_policy

    cfg = load_env_cfg(args.task, play=True)
    cfg.scene.num_envs = 1
    cfg.seed = int(args.seed)

    # CRITICAL FIX #1: remove built-in success termination so env.step() never auto-resets
    # right when the tube reaches the target hole.
    if "success" in cfg.terminations:
        cfg.terminations.pop("success")

    # Speed up physics stepping by dropping heavy camera observation computation unless requested.
    if not args.render_checkpoints:
        for name in list(cfg.observations.keys()):
            if "cam" in name.lower() or "rgb" in name.lower():
                del cfg.observations[name]
        # Keep gs_front_cam_rgb in scene.sensors so cam_intrinsic/cam_xpos remain valid for mj_ray ICP.
        cfg.scene.sensors = tuple(
            s for s in cfg.scene.sensors if getattr(s, "name", "") == "gs_front_cam_rgb"
        )

    raw_env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw_env)
    policy = make_scene_policy(
        args.task,
        action_shape=raw_env.action_space.shape,
        device=raw_env.device,
        env=raw_env,
        server=None,
        replay_path=None,
    )

    m = raw_env.sim.mj_model
    rack_body_id = m.body("centrifuge_10slot_2/centrifuge_10slot").id
    rack_site_id = [
        i for i in range(m.nsite) if m.site(i).name == "centrifuge_10slot_2/centrifuge_10slot-50ml"
    ][0]
    rack_mocap_id = m.body_mocapid[rack_body_id]
    front_cams = [i for i in range(m.ncam) if m.camera(i).name == "gs_front_cam_rgb"]
    cam_id = front_cams[0] if front_cams else 0

    def icp_relook(target_rc: tuple[int, int]) -> tuple[np.ndarray, dict[str, Any]]:
        return _icp_estimate_hole_world(
            raw_env.sim,
            mujoco,
            cam_id=cam_id,
            rack_body_id=rack_body_id,
            rack_site_id=rack_site_id,
            target_rc=target_rc,
        )

    relook_fn = icp_relook if args.relook_source == "icp" else None

    results = []
    for mode in ("normal", "moved_no_relook", "moved_relook"):
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        res = run_episode(
            env=env,
            policy=policy,
            rack_body_id=rack_body_id,
            rack_site_id=rack_site_id,
            rack_mocap_id=rack_mocap_id,
            mode=mode,
            delta_xy=(args.delta_x_m, 0.0),
            relook_fn=relook_fn,
            max_steps=args.max_steps,
        )
        results.append(res)
        print(
            f"RES mode={mode:16s} target={res['target_hole_label']} actual=R{res['actual_hole_rc'][0]+1}C{res['actual_hole_rc'][1]+1} "
            f"derived_err={res['xy_err_derived_mm']:5.2f}mm cached_err={res['xy_err_cached_mm']:5.2f}mm "
            f"z={res['z_mm']:5.2f}mm legacy_ok={res['legacy_cached_success']} derived_ok={res['derived_truth_success']} "
            f"steps={res['steps']}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": args.task,
        "relook_source": args.relook_source,
        "delta_x_m": args.delta_x_m,
        "seed": args.seed,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"RES wrote {out_path}")
    env.close()


if __name__ == "__main__":
    main()
