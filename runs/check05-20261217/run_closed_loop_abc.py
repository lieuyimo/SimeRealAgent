#!/usr/bin/env python3
"""Closed-loop runner: scripted policy A (normal) / B (moved, no relook) / C (moved, relook).

Upgraded to leak-free pure RGB-D registration (`--relook-source pure_rgbd` default):
- Renders real gs_front_cam_rgb + scalar-only depth rays (sigma=2 mm noise, zero gid/mocap/site reads).
- Tracks target rack 2 from t=0 estimated centroid & yaw using StaticRackCADTemplate + register_rack_se2.
- Default perturbation delta_xy=(0.0, 0.045) avoids rack-1 collisions.
- Supports `--sweep-10holes --shard-id k --num-shards 4` across all 10 rack holes (30 episodes).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_THIS_FILE = Path(__file__).resolve()
for _cand in (_THIS_FILE.parents[2] / "src", _THIS_FILE.parent / "src", Path("/tmp/p1_run/src")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from webar_agent.rgbd_detector import (
    StaticRackCADTemplate,
    extract_target_rack_cloud,
    register_rack_se2,
)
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
    """Run leak-free pure RGB-D detection and registration from current camera image."""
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
    return {"cloud": cloud, "reg": reg}


def _icp_estimate_hole_world(
    sim: Any,
    mujoco_mod: Any,
    cam_id: int,
    rack_body_id: int,
    rack_site_id: int,
    target_rc: tuple[int, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Legacy Stage-0 geometric ICP relook (retained for regression compatibility)."""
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
        if m.geom_bodyid[g] == rack_body_id and (m.geom_contype[g] or m.geom_conaffinity[g])
    }
    box_geoms = [g for g in rack_geoms if m.geom_type[g] == mujoco_mod.mjtGeom.mjGEOM_BOX]

    def proj(p: np.ndarray) -> tuple[float, float] | None:
        dv = rc.T @ (p - cp)
        return None if dv[2] >= -1e-9 else (cx + fx * dv[0] / (-dv[2]), cy - fy * dv[1] / (-dv[2]))

    def ray(u: int, v: int) -> tuple[np.ndarray | None, int | None]:
        dv = rc @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
        dv /= np.linalg.norm(dv)
        gid = np.zeros(1, dtype=np.int32)
        dist = mujoco_mod.mj_ray(m, d, cp, dv, None, 1, -1, gid)
        return (None, None) if (dist <= 0 or dist > 20) else (cp + dv * dist, int(gid[0]))

    uvs = [u for u in (proj(p) for p in holes_true) if u is not None]
    u0, u1 = max(0, int(min(u for u, _ in uvs)) - 30), min(w, int(max(u for u, _ in uvs)) + 30)
    v0, v1 = max(0, int(min(v for _, v in uvs)) - 25), min(h, int(max(v for _, v in uvs)) + 25)
    obs = np.asarray(
        [p_hit for v in range(v0, v1, 2) for u in range(u0, u1, 2) for p_hit, gid in [ray(u, v)] if p_hit is not None and gid in rack_geoms],
        dtype=float,
    )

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
                        if hit > 0 and abs(hit - dist) <= 0.0015:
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
            a_pts, b_pts = tmpl[ii[mask]], obs[mask]
            ca, cb = a_pts.mean(0), b_pts.mean(0)
            u_mat, _, vt = np.linalg.svd((a_pts - ca).T @ (b_pts - cb))
            rd = vt.T @ u_mat.T
            if np.linalg.det(rd) < 0:
                vt[-1] *= -1
                rd = vt.T @ u_mat.T
            tn = np.eye(4)
            tn[:3, :3] = rd
            tn[:3, 3] = cb - rd @ ca
            t = tn
            res = float(dd[mask].mean())
        return t, res

    ct, co = tmpl.mean(0), obs.mean(0)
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
    refined = sorted([(run_icp(t.copy(), 80, 0.02)[::-1]) for _, t in cands[:12]], key=lambda x: x[0])
    best_r, best_t = refined[0]
    est_holes = holes_local @ best_t[:3, :3].T + best_t[:3, 3]
    idx = target_rc[0] * COLS + target_rc[1]
    est_target = np.array([est_holes[idx, 0], est_holes[idx, 1], float(sp_true[2])], dtype=float)
    p95_mm = float(np.percentile(np.linalg.norm(est_holes - holes_true, axis=1) * 1000.0, 95))
    return est_target, {"source": "icp", "res_mm": round(best_r * 1000.0, 3), "p95_mm": round(p95_mm, 3)}


def _get_target_tube_pose_t(raw: Any) -> Any:
    for attr in ("abpp_xhand_tube_insert_target_tube_pose_w", "xhand_tube_insert_target_tube_pose_w"):
        if hasattr(raw, attr):
            return getattr(raw, attr)
    raise AttributeError("raw env missing target_tube_pose_w buffer")


def run_episode(
    env: Any,
    policy: Any,
    rack_body_id: int,
    rack_site_id: int,
    rack_mocap_id: int,
    mode: str,
    delta_xy: tuple[float, float] = (0.0, 0.045),
    relook_fn: Any = None,
    pure_rgbd_ctx: dict[str, Any] | None = None,
    max_steps: int = 720,
    settle_steps: int = 20,
    tube_qpos_slice: slice = slice(18, 21),
) -> dict[str, Any]:
    """Run one closed-loop episode cleanly without auto-reset corruption."""
    import torch

    raw = env.unwrapped
    obs, _ = env.reset()
    reset_fn = getattr(policy, "reset", None)
    if reset_fn is not None:
        reset_fn()

    sim = raw.sim
    target_pose_buf = _get_target_tube_pose_t(raw)
    cached_t0 = _to_np(target_pose_buf[0, :3]).copy()
    sp0 = _to_np(sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id].copy()
    r0 = _to_np(sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3).copy()
    mocap0 = _to_np(sim.data.mocap_pos[0, rack_mocap_id]).copy()
    target_r, target_c, init_err_mm = nearest_hole(cached_t0, sp0, r0, rows=ROWS, cols=COLS, gap=GAP_M)
    target_rc = (target_r, target_c)

    t0_centroid_xy = None
    t0_yaw_rad = float(np.pi / 2.0)
    if pure_rgbd_ctx is not None:
        front_rgb0 = _to_np(obs["gs_front_cam_rgb"][0]).astype(np.uint8)
        obs0_res = _pure_rgbd_observe(
            raw_env=raw,
            mujoco_mod=pure_rgbd_ctx["mujoco"],
            cam_id=pure_rgbd_ctx["cam_id"],
            cad_tmpl=pure_rgbd_ctx["cad_tmpl"],
            rgb_u8=front_rgb0,
            depth_noise_m=pure_rgbd_ctx["depth_noise_m"],
            rng=pure_rgbd_ctx["rng"],
            prior_centroid_xy=None,
            prior_yaw_rad=float(np.pi / 2.0),
        )
        t0_centroid_xy = obs0_res["cloud"]["centroid_xy"]
        if obs0_res["reg"]["valid"]:
            t0_yaw_rad = float(obs0_res["reg"]["best_yaw_rad"])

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
                    if pure_rgbd_ctx is not None:
                        front_cam = pure_rgbd_ctx["front_cam"]
                        front_cam._invalidate_cache()
                        # Step one valid policy(obs) frame (never zero_act, which opens XHand and snaps IK to origin!)
                        hold_action = policy(obs)
                        obs_img, _, _, _ = env.step(hold_action)
                        obs = obs_img
                        front_rgb_now = _to_np(obs["gs_front_cam_rgb"][0]).astype(np.uint8)
                        obs_now = _pure_rgbd_observe(
                            raw_env=raw,
                            mujoco_mod=pure_rgbd_ctx["mujoco"],
                            cam_id=pure_rgbd_ctx["cam_id"],
                            cad_tmpl=pure_rgbd_ctx["cad_tmpl"],
                            rgb_u8=front_rgb_now,
                            depth_noise_m=pure_rgbd_ctx["depth_noise_m"],
                            rng=pure_rgbd_ctx["rng"],
                            prior_centroid_xy=t0_centroid_xy,
                            prior_yaw_rad=t0_yaw_rad,
                            yaw_search_half_window_deg=35.0,
                        )
                        reg = obs_now["reg"]
                        idx = target_rc[0] * COLS + target_rc[1]
                        new_pos = reg["est_holes_w"][idx]
                        _sync_shadow(sim, pure_rgbd_ctx["mujoco"])
                        sp_dbg = _to_np(sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id]
                        r_dbg = _to_np(sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3)
                        holes_dbg = np.array(
                            [hole_world_pos(sp_dbg, r_dbg, r_, c, gap=GAP_M) for r_ in range(ROWS) for c in range(COLS)]
                        )
                        p95_mm = float(np.percentile(np.linalg.norm(reg["est_holes_w"] - holes_dbg, axis=1) * 1000.0, 95))
                        relook_info = {
                            "source": "pure_rgbd",
                            "res_mm": reg["res_mm"],
                            "p95_mm": round(p95_mm, 3),
                            "n_obs": reg["n_obs"],
                            "visible_ratio": obs_now["cloud"]["visible_ratio"],
                        }
                    elif relook_fn is None:
                        sp_now = _to_np(sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id]
                        r_now = _to_np(sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3)
                        new_pos = hole_world_pos(sp_now, r_now, target_r, target_c, gap=GAP_M)
                        relook_info = {"source": "oracle"}
                    else:
                        new_pos, relook_info = relook_fn(target_rc)

                    new_pos_t = torch.tensor(
                        new_pos,
                        dtype=target_pose_buf.dtype,
                        device=target_pose_buf.device,
                    )
                    target_pose_buf[0, :3] = new_pos_t
                    if isinstance(obs, dict) and "target_tube_pose_w" in obs:
                        obs["target_tube_pose_w"][0, :3] = new_pos_t.to(
                            device=obs["target_tube_pose_w"].device,
                            dtype=obs["target_tube_pose_w"].dtype,
                        )
                    cur_stage = int(pol_stage[0]) if pol_stage is not None else stage_val
                    pol_tgt = getattr(policy, "target_tube_pose", None)
                    if pol_tgt is not None and cur_stage >= 4:
                        pol_tgt[0, :3] = new_pos_t.to(device=pol_tgt.device, dtype=pol_tgt.dtype)
                        if hasattr(policy, "traj_len"):
                            policy.traj_len[0] = 0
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

        if bool(_to_np(done).reshape(-1)[0]):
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
    parser = argparse.ArgumentParser(description="Closed-loop A/B/C verification & 10-hole sweep on V100.")
    parser.add_argument("--task", default="ABPP-XHand-Tube-Insert")
    parser.add_argument("--repo", default="/home/user/.local/share/vr-webar/upstream/AutoBioPlus-Benchmark")
    parser.add_argument("--out", default="/home/user/tmpwork/check05/closed_loop_abc.json")
    parser.add_argument("--relook-source", choices=["pure_rgbd", "icp", "oracle"], default="pure_rgbd")
    parser.add_argument("--delta-x-m", type=float, default=0.0)
    parser.add_argument("--delta-y-m", type=float, default=0.045)
    parser.add_argument("--depth-noise-mm", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=720)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sweep-10holes", action="store_true")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.merge_only:
        all_res: list[dict[str, Any]] = []
        for s_idx in range(args.num_shards):
            sp = out_path.parent / f"closed_loop_10holes_shard_{s_idx}.json"
            if not sp.exists():
                raise FileNotFoundError(f"Missing closed-loop shard: {sp}")
            all_res.extend(json.loads(sp.read_text(encoding="utf-8"))["results"])
        summary: dict[str, Any] = {}
        for mode in ("normal", "moved_no_relook", "moved_relook"):
            sub = [r for r in all_res if r["mode"] == mode]
            ok = sum(1 for r in sub if r["derived_truth_success"])
            summary[mode] = {
                "n": len(sub),
                "derived_success": ok,
                "derived_pass_rate": round(ok / max(1, len(sub)), 4),
                "mean_xy_err_mm": round(float(np.mean([r["xy_err_derived_mm"] for r in sub])), 2),
                "mean_icp_p95_mm": round(
                    float(np.mean([r["relook_info"]["p95_mm"] for r in sub if r.get("relook_info") and "p95_mm" in r["relook_info"]])),
                    2,
                )
                if mode == "moved_relook"
                else None,
            }
        merged = {
            "task": args.task,
            "relook_source": args.relook_source,
            "delta_xy_m": [args.delta_x_m, args.delta_y_m],
            "depth_noise_mm": args.depth_noise_mm,
            "summary": summary,
            "results": all_res,
        }
        out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
        print("MERGED SUMMARY:", json.dumps(summary))
        return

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

    resolved_task = args.task
    cfg = None
    for _tid in (resolved_task, "XHand-Tube-Insert", "ABPP-XHand-Tube-Insert"):
        try:
            cfg = load_env_cfg(_tid, play=True)
            resolved_task = _tid
            break
        except Exception:
            continue
    if cfg is None:
        raise RuntimeError(f"Could not load task config for {args.task!r}")
    cfg.scene.num_envs = 1
    cfg.seed = int(args.seed)

    if "success" in cfg.terminations:
        cfg.terminations.pop("success")

    keep_front_rgb = args.relook_source == "pure_rgbd"
    for name in list(cfg.observations.keys()):
        if keep_front_rgb and name == "gs_front_cam_rgb":
            continue
        if "cam" in name.lower() or "rgb" in name.lower():
            del cfg.observations[name]
    cfg.scene.sensors = tuple(
        s for s in cfg.scene.sensors if getattr(s, "name", "") == "gs_front_cam_rgb"
    )

    raw_env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw_env)
    policy = make_scene_policy(
        resolved_task,
        action_shape=raw_env.action_space.shape,
        device=raw_env.device,
        env=raw_env,
        server=None,
        replay_path=None,
    )

    m = raw_env.sim.mj_model
    rack_body_id = m.body("centrifuge_10slot_2/centrifuge_10slot").id
    rack_site_id = [i for i in range(m.nsite) if m.site(i).name == "centrifuge_10slot_2/centrifuge_10slot-50ml"][0]
    rack_mocap_id = m.body_mocapid[rack_body_id]
    front_cams = [i for i in range(m.ncam) if m.camera(i).name == "gs_front_cam_rgb"]
    cam_id = front_cams[0] if front_cams else 0

    cad_tmpl = StaticRackCADTemplate.from_mj_model(
        m, rack_body_id=rack_body_id, rack_site_id=rack_site_id, spacing=0.006, gap=GAP_M, rows=ROWS, cols=COLS
    )
    front_cam_sensor = (
        [v for k, v in raw_env.scene._sensors.items() if "front" in k][0]
        if keep_front_rgb
        else None
    )

    def icp_relook(target_rc: tuple[int, int]) -> tuple[np.ndarray, dict[str, Any]]:
        return _icp_estimate_hole_world(
            raw_env.sim, mujoco, cam_id=cam_id, rack_body_id=rack_body_id, rack_site_id=rack_site_id, target_rc=target_rc
        )

    # Determine seeds to run
    if args.sweep_10holes:
        hole_to_seed: dict[tuple[int, int], int] = {}
        probe_seed = 0
        while len(hole_to_seed) < 10 and probe_seed < 500:
            torch.manual_seed(probe_seed)
            np.random.seed(probe_seed)
            env.reset()
            sp0 = _to_np(raw_env.sim.data.site_xpos[0]).reshape(-1, 3)[rack_site_id]
            r0 = _to_np(raw_env.sim.data.site_xmat[0]).reshape(-1, 9)[rack_site_id].reshape(3, 3)
            c0 = _to_np(_get_target_tube_pose_t(raw_env)[0, :3])
            hr, hc, _ = nearest_hole(c0, sp0, r0, rows=ROWS, cols=COLS, gap=GAP_M)
            if (hr, hc) not in hole_to_seed:
                hole_to_seed[(hr, hc)] = probe_seed
            probe_seed += 1
        ordered_holes = sorted(hole_to_seed.items(), key=lambda kv: kv[0])
        seed_jobs = [
            {"hole_idx": h_idx, "hole_rc": rc, "seed": sd}
            for h_idx, (rc, sd) in enumerate(ordered_holes)
            if (h_idx % args.num_shards) == args.shard_id
        ]
        target_out = out_path.parent / f"closed_loop_10holes_shard_{args.shard_id}.json"
    else:
        seed_jobs = [{"hole_idx": 0, "hole_rc": None, "seed": args.seed}]
        target_out = out_path

    results = []
    for job in seed_jobs:
        sd = int(job["seed"])
        for mode in ("normal", "moved_no_relook", "moved_relook"):
            torch.manual_seed(sd)
            np.random.seed(sd)
            pure_ctx = (
                {
                    "mujoco": mujoco,
                    "cam_id": cam_id,
                    "cad_tmpl": cad_tmpl,
                    "front_cam": front_cam_sensor,
                    "depth_noise_m": float(args.depth_noise_mm) / 1000.0,
                    "rng": np.random.default_rng(sd + 999),
                }
                if args.relook_source == "pure_rgbd"
                else None
            )
            relook_fn = icp_relook if args.relook_source == "icp" else None
            res = run_episode(
                env=env,
                policy=policy,
                rack_body_id=rack_body_id,
                rack_site_id=rack_site_id,
                rack_mocap_id=rack_mocap_id,
                mode=mode,
                delta_xy=(args.delta_x_m, args.delta_y_m),
                relook_fn=relook_fn,
                pure_rgbd_ctx=pure_ctx,
                max_steps=args.max_steps,
            )
            res["seed"] = sd
            results.append(res)
            print(
                f"[shard {args.shard_id}] seed={sd} mode={mode:16s} target={res['target_hole_label']} "
                f"actual=R{res['actual_hole_rc'][0]+1}C{res['actual_hole_rc'][1]+1} "
                f"err={res['xy_err_derived_mm']:5.2f}mm derived_ok={res['derived_truth_success']} steps={res['steps']}",
                flush=True,
            )

    payload = {
        "task": args.task,
        "relook_source": args.relook_source,
        "delta_xy_m": [args.delta_x_m, args.delta_y_m],
        "depth_noise_mm": args.depth_noise_mm,
        "results": results,
    }
    target_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"RES wrote {target_out}")
    env.close()


if __name__ == "__main__":
    main()
