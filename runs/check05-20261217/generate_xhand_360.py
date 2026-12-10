#!/usr/bin/env python3
"""Generate the 360-episode paired XHand benchmark across 4 V100 GPUs.

120 independent parent layouts x 3 events (normal, moved, neighbor) = 360 episodes.
Splits balanced across all 10 holes: dev=60 (180 ep), val=20 (60 ep), test=40 (120 ep).
Balanced occlusion regimes per split: 45% clear, 15% pre_occluded,
25% post_target_occluded, 15% post_nontarget_occluded.

All front-view observations use leak-free pure RGB-D registration with sigma=2mm
depth noise and scalar-only depth rays (ZERO geom IDs read by perception).
Ground-truth states and back-wrist observations are stored strictly inside
"hidden" for dev training and held-out test scoring.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

_THIS_FILE = Path(__file__).resolve()
for _cand in (_THIS_FILE.parents[2] / "src", _THIS_FILE.parent / "src", Path("/tmp/p1_run/src")):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as Rot
import torch

from webar_agent.rgbd_detector import (
    StaticRackCADTemplate,
    extract_target_rack_cloud,
    register_rack_se2,
)
from webar_agent.scorer import hole_world_pos
from webar_agent.slot_classifier import SLOT_EMPTY, SLOT_OCCLUDED, SLOT_OCCUPIED

REPO = Path(
    os.environ.get(
        "WEBAR_DEXBIO_ROOT", "/home/user/.local/share/vr-webar/upstream/AutoBioPlus-Benchmark"
    )
)
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

GAP = 0.036
ROWS = 5
COLS = 2
R_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
REGIME_BLOCK_20 = (
    ["clear"] * 9
    + ["pre_occluded"] * 3
    + ["post_target_occluded"] * 5
    + ["post_nontarget_occluded"] * 3
)


def _np(x: Any) -> np.ndarray:
    return np.asarray(x.cpu() if hasattr(x, "cpu") else x, dtype=float)


def build_parent_schedule() -> list[dict[str, Any]]:
    """Create deterministic 120-parent schedule balanced across splits, holes, and regimes."""
    parents: list[dict[str, Any]] = []
    split_specs = (
        ("dev", 0, 60, 101),
        ("val", 60, 20, 202),
        ("test", 80, 40, 303),
    )
    for split_name, pid_start, count, seed in split_specs:
        rng = random.Random(seed)
        regimes: list[str] = []
        for _ in range(count // 20):
            blk = list(REGIME_BLOCK_20)
            rng.shuffle(blk)
            regimes.extend(blk)

        for k in range(count):
            pid = pid_start + k
            hole_idx = k % 10
            r, c = hole_idx // COLS, hole_idx % COLS
            parents.append(
                {
                    "pid": pid,
                    "split": split_name,
                    "row": r,
                    "col": c,
                    "hole_label": f"R{r + 1}C{c + 1}",
                    "regime": regimes[k],
                }
            )
    return parents


def _neighbor_rc(rc: tuple[int, int]) -> tuple[int, int]:
    r, c = rc
    return (r + 1 if r + 1 < ROWS else r - 1, c)


def _distant_rc(target_rc: tuple[int, int]) -> tuple[int, int]:
    opp_r = ROWS - 1 if target_rc[0] <= 1 else 0
    opp_c = 1 - target_rc[1]
    return (opp_r, opp_c)


def _hidden_slot_labels(
    m: Any,
    sh: Any,
    cam_pos: np.ndarray,
    holes_true: np.ndarray,
    actual_idx: int,
    robot_body_ids: set[int],
) -> list[int]:
    """Compute ground-truth slot classes (EMPTY=0, OCCUPIED=1, OCCLUDED=2) via hidden ray check."""
    labels: list[int] = []
    for idx in range(len(holes_true)):
        # Probe tube-cap level if occupied, or slightly above rim (5.5 cm) if empty.
        z_off = 0.088 if idx == actual_idx else 0.055
        probe_pt = holes_true[idx] + np.array([0.0, 0.0, z_off], dtype=float)
        vec = probe_pt - cam_pos
        dist_target = float(np.linalg.norm(vec))
        dv = vec / max(1e-9, dist_target)
        gid = np.zeros(1, dtype=np.int32)
        hit_dist = float(mujoco.mj_ray(m, sh, cam_pos, dv, None, 1, -1, gid))
        hit_body = int(m.geom_bodyid[int(gid[0])]) if gid[0] >= 0 else -1
        occluded = bool(0.0 < hit_dist < (dist_target - 0.015) and hit_body in robot_body_ids)
        if occluded:
            labels.append(SLOT_OCCLUDED)
        elif idx == actual_idx:
            labels.append(SLOT_OCCUPIED)
        else:
            labels.append(SLOT_EMPTY)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 360-episode XHand benchmark shard.")
    parser.add_argument("--out-dir", default="/home/user/tmpwork/check05/dataset_360")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    # Depth-probe hook: rasterise the full front-camera depth map for the first N
    # post-release episodes, then exit. Off by default so the canonical 360-episode
    # dataset is unaffected. Depth is computed with mj_ray (NOT mujoco.Renderer,
    # whose depth scale in this env is off: true = 5.11*depth - 2.63, RMS 374 mm).
    parser.add_argument("--dump-depth-n", type=int, default=0)
    parser.add_argument("--dump-depth-dir", default="")
    parser.add_argument("--dump-depth-skip", type=int, default=0,
                        help="Skip the first N episodes before dumping (dev=180, val=60).")
    # Second reachable wrist branch. The Guideline requires two reachable wrist
    # viewpoints at the SAME static state so that "which side to look" can be
    # tested at all; the dataset currently carries only one wrist render. Here the
    # arm is re-solved by IK to the same radius and height but a rotated azimuth
    # about the rack centre, which is a genuinely reachable second branch.
    parser.add_argument("--second-wrist-n", type=int, default=0)
    parser.add_argument("--second-wrist-azimuth-deg", type=float, default=90.0)
    parser.add_argument("--second-wrist-dir", default="")
    # Domain-transfer switch (Guideline check 08). The Shadow tasks share the same
    # racks, tube, site names, camera names and UR5e arm joints as XHand; they differ
    # in task id, sensor resolution (320x240 vs 640x480) and an extra LEFT camera that
    # the method must never read.
    parser.add_argument("--task", choices=["xhand", "shadow-tube"], default="xhand")
    parser.add_argument("--pid-range", type=int, nargs=2, default=None,
                        help="Restrict to parent ids [MIN, MAX] inclusive (Guideline check 08 "
                             "uses the 20 reserved parents 60-79 for the Shadow transfer).")
    # --- Shadow domain-transfer calibration hooks (Guideline check 08 rerun) ---
    # Both flags are OFF by default: the canonical XHand/Shadow runs are unaffected.
    # (1) The Shadow robot MJCF ships a FACTORY wrist camera on hand:rh_palm whose quat
    #     points 48 deg above the tool axis / 59 deg to the side (it renders the scanned
    #     kitchen). XHand's task instead overrides its wrist camera with a measured D405
    #     eye-in-hand calibration; Shadow never had one. This flag applies the analogous
    #     palm-frame mount quat. Because CameraSensor wraps the existing MJCF camera, the
    #     sensor cfg's pos/quat are dead parameters; patching sim.model.cam_quat is the
    #     effective route and sync_shadow() propagates it to the ray-cast shadow model.
    parser.add_argument("--shadow-wrist-mount", default="",
                        help="w,x,y,z palm-frame mount quat for robot/wrist_cam (Shadow rerun).")
    # (2) The UR5e arm action is a DifferentialIK absolute site/body pose whose IK is
    #     re-seeded from default_joint_pos every step: a ZERO action commands
    #     "palm -> world origin", so the single env.step before each render swings the
    #     Shadow arm 0.3-1 m off the IK anchor. XHand drifts only ~1-3 cm/step
    #     (its occluder still blocks; its wrist view still frames the rack), but in the
    #     Shadow domain the swing emptied every pre_occluded front view (hidden gt
    #     labels: 0 occluded slots in 9/9 records) and blew the wrist camera into the
    #     room. The frozen flow is step -> invalidate -> read, but obs_buf does NOT
    #     refresh on read (the invalidation only affects the next step), so re-pinning
    #     alone is not enough: the render must be taken directly from the sensor at
    #     the re-pinned state (sensor._compute_data()), which is exactly the call the
    #     obs manager makes during a step.
    parser.add_argument("--repin-render-pose", action="store_true",
                        help="Re-pin the arm and re-render via sensor._compute_data (Shadow rerun only).")
    # P7 of the human-study protocol: the trial pool needs a PRE_GRASP camera frame per episode,
    # and the dataset currently saves only the POST_RELEASE pair. The pre frames are already
    # rendered during generation, so this only writes them to disk. It consumes no RNG, so the
    # manifest for the same parents must come out byte-identical - verified on each run.
    parser.add_argument("--save-pre-frames", action="store_true",
                        help="Also write {ep}_pre_front.png and {ep}_pre_back.png.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    schedule = build_parent_schedule()
    split_csv = out_dir / "split_120.csv"
    if args.shard_id == 0 or not split_csv.exists():
        with split_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["pid", "split", "row", "col", "hole_label", "regime"]
            )
            writer.writeheader()
            writer.writerows(schedule)

    if args.merge_only:
        all_rows: list[str] = []
        for s_idx in range(args.num_shards):
            p = out_dir / f"episodes_shard_{s_idx}.jsonl"
            if not p.exists():
                raise FileNotFoundError(f"Missing shard manifest: {p}")
            all_rows.extend([ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()])
        merged_path = out_dir / "episodes_manifest.jsonl"
        merged_path.write_text("\n".join(all_rows) + "\n", encoding="utf-8")
        print(f"MERGED {len(all_rows)} episodes -> {merged_path}")
        return

    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    task_candidates = (
        [os.environ["WEBAR_TASK_ID"]]
        if os.environ.get("WEBAR_TASK_ID")
        else (
            ["Shadow-Tube-Insert", "ABPP-Shadow-Tube-Insert"]
            if args.task == "shadow-tube"
            else ["ABPP-XHand-Tube-Insert", "XHand-Tube-Insert"]
        )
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
    cfg.seed = 42 + int(args.shard_id)
    cfg.terminations.pop("success", None)
    cfg.terminations.pop("time_out", None)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    sim = env.sim
    m = sim.mj_model
    sh = sim.mj_data

    # Sensor handles are needed before the intrinsics check (cfg.width/height fallback).
    front_cam = [v for k, v in env.scene._sensors.items() if "front" in k][0]
    wrist_cam = [v for k, v in env.scene._sensors.items() if "wrist" in k][0]
    ci_front = [i for i in range(m.ncam) if m.camera(i).name == "gs_front_cam_rgb"][0]
    ci_wrist = [i for i in range(m.ncam) if m.camera(i).name == "robot/wrist_cam"][0]
    k_front = np.asarray(m.cam_intrinsic[ci_front], dtype=float)
    if k_front[0] <= 1.0:
        # The Shadow tasks declare cameras without sensorsize/focal, so cam_intrinsic
        # stays at its degenerate default and intrinsics must be derived from fovy.
        # Verified against XHand, where the same formula reproduces the declared
        # intrinsics exactly: 240/tan(21.59 deg) = 606.2 vs m.cam_intrinsic 606.44.
        _h = int(getattr(getattr(front_cam, "cfg", None), "height", 0) or 0)
        _w = int(getattr(getattr(front_cam, "cfg", None), "width", 0) or 0)
        if _h <= 0 or _w <= 0:
            _h, _w = (240, 320) if args.task == "shadow-tube" else (480, 640)
        _f = (_h / 2.0) / np.tan(np.deg2rad(float(m.cam_fovy[ci_front])) / 2.0)
        k_front = np.array([_f, _f, _w / 2.0, _h / 2.0], dtype=float)
        print(f"[intrinsics] {args.task}: cam_intrinsic degenerate -> fovy-derived "
              f"fx=fy={_f:.2f} cx={_w/2:.0f} cy={_h/2:.0f} (image {_w}x{_h})", flush=True)
    k_wrist = np.asarray(m.cam_intrinsic[ci_wrist], dtype=float)
    if k_wrist[0] <= 1.0:
        _h = int(getattr(getattr(wrist_cam, "cfg", None), "height", 0) or 0) or (240 if args.task == "shadow-tube" else 480)
        _w = int(getattr(getattr(wrist_cam, "cfg", None), "width", 0) or 0) or (320 if args.task == "shadow-tube" else 640)
        _f = (_h / 2.0) / np.tan(np.deg2rad(float(m.cam_fovy[ci_wrist])) / 2.0)
        k_wrist = np.array([_f, _f, _w / 2.0, _h / 2.0], dtype=float)

    bid2 = m.body("centrifuge_10slot_2/centrifuge_10slot").id
    sid2 = [i for i in range(m.nsite) if m.site(i).name == "centrifuge_10slot_2/centrifuge_10slot-50ml"][0]
    mo2 = m.body_mocapid[bid2]
    tq = 18

    if args.task != "xhand":
        _left = [i for i in range(m.ncam) if m.camera(i).name == "gs_left_cam_rgb"]
        print(f"[task] {args.task}: left camera present={bool(_left)} -> never read", flush=True)
    cad_tmpl = StaticRackCADTemplate.from_mj_model(
        m, rack_body_id=bid2, rack_site_id=sid2, spacing=0.006, gap=GAP, rows=ROWS, cols=COLS
    )

    # Identify all robot/hand body IDs for hidden ground-truth occlusion ray verification.
    robot_body_ids: set[int] = set()
    for b in range(m.nbody):
        bname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
        if "robot" in bname or "xhand" in bname or "wrist" in bname or "ur5" in bname or "hand" in bname:
            robot_body_ids.add(int(b))

    zero_act = torch.zeros((1,) + env.single_action_space.shape, dtype=torch.float32, device=env.device)

    arm_jnts = [j for j in range(m.njnt) if m.jnt_type[j] == 3][:6]
    arm_qadr = [int(m.jnt_qposadr[j]) for j in arm_jnts]
    arm_dofadr = [int(m.jnt_dofadr[j]) for j in arm_jnts]
    attach_sid = m.site("robot/attachment_site").id
    jacp_buf = np.zeros((3, m.nv), dtype=np.float64)
    jacr_buf = np.zeros((3, m.nv), dtype=np.float64)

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

    # Shadow rerun calibration hooks (see argparse help for the full rationale).
    palm_bi = int(m.cam_bodyid[ci_wrist])  # robot/hand:rh_palm: action frame AND camera parent
    if args.shadow_wrist_mount:
        _qw = [float(v) for v in args.shadow_wrist_mount.split(",")]
        if len(_qw) != 4:
            raise ValueError(f"--shadow-wrist-mount expects w,x,y,z, got {args.shadow_wrist_mount!r}")
        sim.model.cam_quat[:, ci_wrist] = torch.tensor(
            _qw, dtype=sim.model.cam_quat.dtype, device=sim.model.cam_quat.device)
        print(f"[calib] shadow wrist mount quat overridden (palm frame, wxyz): {_qw}", flush=True)

    def sync_shadow() -> None:
        sh.qpos[:] = _np(sim.data.qpos[0])
        sh.mocap_pos[:] = _np(sim.data.mocap_pos[0])
        sh.mocap_quat[:] = _np(sim.data.mocap_quat[0])
        # Propagate domain-randomized GPU camera extrinsics to shadow mj_model before mj_forward!
        cq = _np(sim.model.cam_quat)
        m.cam_quat[:] = cq[0] if cq.ndim == 3 else cq
        if hasattr(sim.model, "cam_pos"):
            cp_m = _np(sim.model.cam_pos)
            m.cam_pos[:] = cp_m[0] if cp_m.ndim == 3 else cp_m
        mujoco.mj_forward(m, sh)

    def solve_ik(tp: np.ndarray, r_des: np.ndarray, iters: int = 120) -> float:
        """Fast CPU analytic-Jacobian IK on shadow mj_data (single GPU sync at exit)."""
        sync_shadow()
        ep = np.ones(3)
        q_cur = np.array([float(sh.qpos[a]) for a in arm_qadr], dtype=np.float64)
        tp_f = np.asarray(tp, dtype=np.float64)
        for _ in range(iters):
            mujoco.mj_forward(m, sh)
            p0 = sh.site_xpos[attach_sid]
            r0 = sh.site_xmat[attach_sid].reshape(3, 3)
            ep = tp_f - p0
            if np.linalg.norm(ep) < 3e-3:
                break
            mujoco.mj_jacSite(m, sh, jacp_buf, jacr_buf, attach_sid)
            jp = jacp_buf[:, arm_dofadr]
            jr = jacr_buf[:, arm_dofadr]
            er = Rot.from_matrix(r_des @ r0.T).as_rotvec()
            j_mat = np.vstack([jp, 0.15 * jr])
            err = np.concatenate([ep, 0.15 * er])
            dq = j_mat.T @ np.linalg.solve(j_mat @ j_mat.T + 0.03 * np.eye(6), err)
            q_cur = np.clip(q_cur + np.clip(dq, -0.08, 0.08), -3.0, 3.0)
            for idx, adr in enumerate(arm_qadr):
                sh.qpos[adr] = q_cur[idx]
        set_arm(q_cur)
        return float(np.linalg.norm(ep))

    def render_cam(which: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if args.repin_render_pose:
            q_pre = get_arm().copy()
        env.step(zero_act)
        if args.repin_render_pose:
            # The zero-action DifferentialIK transient moves the Shadow arm 0.3-1 m
            # off the IK anchor, and obs_buf (rendered during the step) does NOT
            # refresh on read. Re-pin the arm, then render the intended state
            # directly from the sensor, which is the same call the obs manager makes.
            set_arm(q_pre)
        front_cam._invalidate_cache()
        wrist_cam._invalidate_cache()
        sync_shadow()
        if args.repin_render_pose:
            src = front_cam if which == "front" else wrist_cam
            rgb = src._compute_data().rgb[0].detach().cpu().numpy().copy()
        elif which == "front":
            _ALLOWED_OBS = ("gs_front_cam_rgb", "gs_wrist_cam_rgb")
            _read = [k for k in env.obs_buf.keys() if "cam" in k.lower() and k not in _ALLOWED_OBS]
            for _k in _read:  # the LEFT camera exists in the Shadow domain and is off-limits
                _ = env.obs_buf.pop(_k)
            rgb = env.obs_buf["gs_front_cam_rgb"][0].detach().cpu().numpy().copy()
        else:
            rgb = env.obs_buf["gs_wrist_cam_rgb"][0].detach().cpu().numpy().copy()
        if which == "front":
            cp = _np(sh.cam_xpos).reshape(-1, 3)[ci_front].copy()
            rc = _np(sh.cam_xmat).reshape(-1, 9)[ci_front].reshape(3, 3).copy()
        else:
            cp = _np(sh.cam_xpos).reshape(-1, 3)[ci_wrist].copy()
            rc = _np(sh.cam_xmat).reshape(-1, 9)[ci_wrist].reshape(3, 3).copy()
        return rgb, cp, rc

    def scalar_depth_fn(cp: np.ndarray, rc: np.ndarray, k_mat: np.ndarray):
        fx, fy, cx, cy = k_mat

        def depth_fn(u: int, v: int) -> float | None:
            dv = rc @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=float)
            dv /= np.linalg.norm(dv)
            dist = mujoco.mj_ray(m, sh, cp, dv, None, 1, -1, None)
            return float(dist) if 0.0 < dist < 20.0 else None

        return depth_fn

    def set_tube_in_hole(rc_hole: tuple[int, int]) -> None:
        sync_shadow()
        sp = _np(sh.site_xpos).reshape(-1, 3)[sid2].copy()
        rm = _np(sh.site_xmat).reshape(-1, 9)[sid2].reshape(3, 3).copy()
        p = hole_world_pos(sp, rm, rc_hole[0], rc_hole[1], gap=GAP)
        q_xyzw = Rot.from_matrix(rm).as_quat()
        sim.data.qpos[0, tq : tq + 3] = torch.tensor(p, dtype=torch.float32, device=sim.device)
        sim.data.qpos[0, tq + 3 : tq + 7] = torch.tensor(
            [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=torch.float32, device=sim.device
        )
        sim.forward()
        sync_shadow()

    def set_rack2_pose(pos_w: np.ndarray, quat_wxyz: np.ndarray) -> None:
        sim.data.mocap_pos[0, mo2] = torch.tensor(pos_w, dtype=torch.float32, device=sim.device)
        sim.data.mocap_quat[0, mo2] = torch.tensor(quat_wxyz, dtype=torch.float32, device=sim.device)
        sim.forward()
        sync_shadow()

    def occlude_along_los(
        target_pt: np.ndarray, offset: tuple[float, float, float] = (0.06, -0.12, 0.11)
    ) -> float:
        # Calibrated UR5e-reachable offset blocking front camera line-of-sight over target_pt.
        wp = np.asarray(target_pt, dtype=float) + np.asarray(offset, dtype=float)
        wp[2] = float(np.clip(wp[2], 0.085, 0.24))
        set_arm(q_arm_init)
        return solve_ik(wp, R_DOWN)

    shard_parents = [p for p in schedule if (p["pid"] % args.num_shards) == args.shard_id]
    if args.pid_range:
        _lo, _hi = int(args.pid_range[0]), int(args.pid_range[1])
        shard_parents = [p for p in shard_parents if _lo <= int(p["pid"]) <= _hi]
        print(f"[task] pid range {_lo}-{_hi} -> {len(shard_parents)} parents", flush=True)
    depth_dumps = [0]
    _ep_seen = [0]
    _sw = [0]
    manifest_path = out_dir / f"episodes_shard_{args.shard_id}.jsonl"
    records: list[str] = []
    t_start = time.time()

    for idx_p, par in enumerate(shard_parents):
        pid = int(par["pid"])
        split = par["split"]
        target_rc = (int(par["row"]), int(par["col"]))
        nb_rc = _neighbor_rc(target_rc)
        regime = par["regime"]

        torch.manual_seed(10000 + pid)
        np_rng = np.random.default_rng(10000 + pid)
        env.reset()
        qpos0_base = _np(sim.data.qpos[0]).copy()
        mpos0_base = _np(sim.data.mocap_pos[0]).copy()
        mquat0_base = _np(sim.data.mocap_quat[0]).copy()

        # Add +-8 deg rack2 yaw jitter at t=0.
        yaw0_jitter = float(np_rng.uniform(-8.0, 8.0))
        q_cur = mquat0_base[mo2]
        q_rot = Rot.from_euler("z", yaw0_jitter, degrees=True) * Rot.from_quat(
            [q_cur[1], q_cur[2], q_cur[3], q_cur[0]]
        )
        q_wxyz = q_rot.as_quat()
        mquat0_base[mo2] = np.array([q_wxyz[3], q_wxyz[0], q_wxyz[1], q_wxyz[2]], dtype=float)
        set_rack2_pose(mpos0_base[mo2], mquat0_base[mo2])
        set_arm(q_arm_init)

        # Render t=0 clean front view (user reference click happens here).
        rgb_t0, cp_t0, rc_t0 = render_cam("front")
        cloud_t0 = extract_target_rack_cloud(
            rgb_t0,
            scalar_depth_fn(cp_t0, rc_t0, k_front),
            k_front,
            cp_t0,
            rc_t0,
            depth_noise_std_m=0.002,
            rng=np_rng,
        )
        reg_t0 = register_rack_se2(
            cloud_t0["obs_pts"], cad_tmpl, cp_t0, prior_yaw_rad=np.pi / 2.0
        )
        t0_centroid_xy = cloud_t0["centroid_xy"]
        t0_yaw = reg_t0["best_yaw_rad"] if reg_t0["valid"] else float(np.pi / 2.0)
        t0_holes_est = reg_t0["est_holes_w"]

        # Collision-free rack shift along +-Y away from rack 1 and left image border.
        dy_sign = 1.0 if (pid % 2 == 0) else -1.0
        move_dx = 0.0
        move_dy = float(dy_sign * np_rng.uniform(0.038, 0.050))
        move_dyaw = float(np_rng.uniform(-4.5, 4.5))
        moved_pos = mpos0_base[mo2] + np.array([move_dx, move_dy, 0.0], dtype=float)
        q_mv = Rot.from_euler("z", move_dyaw, degrees=True) * Rot.from_quat(
            [mquat0_base[mo2][1], mquat0_base[mo2][2], mquat0_base[mo2][3], mquat0_base[mo2][0]]
        )
        q_mv_xyzw = q_mv.as_quat()
        moved_quat = np.array([q_mv_xyzw[3], q_mv_xyzw[0], q_mv_xyzw[1], q_mv_xyzw[2]], dtype=float)

        for ev in ("normal", "moved", "neighbor"):
            ep_id = f"p{pid:03d}_{split}_{ev}"
            sim.data.qpos[0] = torch.tensor(qpos0_base, dtype=torch.float32, device=sim.device)
            set_rack2_pose(mpos0_base[mo2], mquat0_base[mo2])
            if ev == "moved":
                set_rack2_pose(moved_pos, moved_quat)

            # ---- PRE_GRASP checkpoint ----
            if regime == "pre_occluded":
                sync_shadow()
                sp_now = _np(sh.site_xpos).reshape(-1, 3)[sid2]
                rm_now = _np(sh.site_xmat).reshape(-1, 9)[sid2].reshape(3, 3)
                rack_mid_true = hole_world_pos(sp_now, rm_now, 2, 0, gap=GAP) + np.array([0.0, 0.0, 0.04])
                occlude_along_los(rack_mid_true, offset=(0.05, -0.15, 0.13))
            else:
                set_arm(q_arm_init)

            rgb_pre_f, cp_pre_f, rc_pre_f = render_cam("front")
            if args.save_pre_frames:
                Image.fromarray(rgb_pre_f).save(img_dir / f"{ep_id}_pre_front.png")
            cloud_pre_f = extract_target_rack_cloud(
                rgb_pre_f,
                scalar_depth_fn(cp_pre_f, rc_pre_f, k_front),
                k_front,
                cp_pre_f,
                rc_pre_f,
                prior_centroid_xy=t0_centroid_xy,
                depth_noise_std_m=0.002,
                rng=np_rng,
            )
            reg_pre_f = register_rack_se2(
                cloud_pre_f["obs_pts"],
                cad_tmpl,
                cp_pre_f,
                prior_yaw_rad=t0_yaw,
                yaw_search_half_window_deg=35.0,
            )
            if reg_pre_f["valid"] and reg_t0["valid"]:
                pre_shift_est_mm = float(
                    np.linalg.norm(
                        reg_pre_f["est_holes_w"].mean(axis=0)[:2] - t0_holes_est.mean(axis=0)[:2]
                    )
                    * 1000.0
                )
            else:
                pre_shift_est_mm = 0.0

            # Pre-grasp hidden back wrist view
            back_tgt_approx = (
                t0_holes_est[target_rc[0] * COLS + target_rc[1]]
                if reg_t0["valid"]
                else np.array([-0.18, -0.71, 0.006])
            )
            set_arm(q_arm_init)
            solve_ik(back_tgt_approx + np.array([0.0, 0.16, 0.26]), R_DOWN)
            rgb_pre_b, cp_pre_b, rc_pre_b = render_cam("wrist")
            if args.save_pre_frames:
                Image.fromarray(rgb_pre_b).save(img_dir / f"{ep_id}_pre_back.png")
            cloud_pre_b = extract_target_rack_cloud(
                rgb_pre_b,
                scalar_depth_fn(cp_pre_b, rc_pre_b, k_wrist),
                k_wrist,
                cp_pre_b,
                rc_pre_b,
                prior_centroid_xy=t0_centroid_xy,
                xy_bounds=((-0.55, 0.35), (-1.05, -0.35)),
                stride=3,
                depth_noise_std_m=0.002,
                rng=np_rng,
                expected_full_pts=300.0,
            )
            reg_pre_b = register_rack_se2(
                cloud_pre_b["obs_pts"],
                cad_tmpl,
                cp_pre_b,
                prior_yaw_rad=t0_yaw,
                yaw_search_half_window_deg=35.0,
            )
            if reg_pre_b["valid"] and reg_t0["valid"]:
                pre_back_shift_est_mm = float(
                    np.linalg.norm(
                        reg_pre_b["est_holes_w"].mean(axis=0)[:2] - t0_holes_est.mean(axis=0)[:2]
                    )
                    * 1000.0
                )
            else:
                pre_back_shift_est_mm = None

            # ---- POST_RELEASE checkpoint ----
            _ep_seen[0] += 1
            gt_actual_rc = nb_rc if ev == "neighbor" else target_rc
            set_tube_in_hole(gt_actual_rc)
            sp_post = _np(sh.site_xpos).reshape(-1, 3)[sid2].copy()
            rm_post = _np(sh.site_xmat).reshape(-1, 9)[sid2].reshape(3, 3).copy()
            holes_true_post = np.array(
                [hole_world_pos(sp_post, rm_post, r_, c_, gap=GAP) for r_ in range(ROWS) for c_ in range(COLS)]
            )

            if regime == "post_target_occluded":
                tgt_pt = holes_true_post[target_rc[0] * COLS + target_rc[1]] + np.array([0.0, 0.0, 0.02])
                occlude_along_los(tgt_pt, offset=(0.06, -0.12, 0.11))
            elif regime == "post_nontarget_occluded":
                occ_rc = _distant_rc(target_rc)
                occ_pt = holes_true_post[occ_rc[0] * COLS + occ_rc[1]] + np.array([0.0, 0.0, 0.02])
                occlude_along_los(occ_pt, offset=(0.06, -0.12, 0.11))
            else:
                set_arm(q_arm_init)

            rgb_post_f, cp_post_f, rc_post_f = render_cam("front")

            if args.second_wrist_n > 0 and _sw[0] < args.second_wrist_n:
                # ---- second reachable wrist branch, same static state ----
                sync_shadow()
                a0 = _np(sh.site_xpos).reshape(-1, 3)[attach_sid].copy()
                R0 = _np(sh.site_xmat).reshape(-1, 9)[attach_sid].reshape(3, 3).copy()
                q0 = get_arm().copy()
                rack_c = _np(sh.site_xpos).reshape(-1, 3)[sid2].copy()
                v = a0 - rack_c
                v[2] = 0.0
                ang = np.deg2rad(float(args.second_wrist_azimuth_deg))
                rot = np.array([[np.cos(ang), -np.sin(ang), 0.0],
                                [np.sin(ang), np.cos(ang), 0.0],
                                [0.0, 0.0, 1.0]])
                a1 = rack_c + rot @ v
                a1[2] = a0[2]
                solve_ik(a1, R0)
                ik_err_mm = float(np.linalg.norm(_np(sh.site_xpos).reshape(-1, 3)[attach_sid] - a1) * 1000.0)
                q1 = get_arm().copy()
                travel = float(np.sum(np.abs(q1 - q0)))
                rgb_w2, cp_w2, rc_w2 = render_cam("wrist")
                q1_after = get_arm().copy()
                swdir = Path(args.second_wrist_dir) if args.second_wrist_dir else (out_dir / "wrist2")
                swdir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    swdir / f"wrist2_{ep_id}.npz",
                    rgb=rgb_w2, cp=cp_w2.astype(np.float32), rc=rc_w2.astype(np.float32),
                    k=np.asarray(k_wrist, dtype=np.float32),
                    q0=q0.astype(np.float32), q1=q1.astype(np.float32),
                    q1_after=q1_after.astype(np.float32),
                    travel=travel, ik_err_mm=ik_err_mm,
                    holes_true=holes_true_post.astype(np.float32),
                    target_rc=np.asarray(target_rc, dtype=np.int32),
                    gt_actual_rc=np.asarray(gt_actual_rc, dtype=np.int32),
                    regime=str(regime), event=str(ev),
                    rgb_front=rgb_post_f,
                    cp_front=cp_post_f.astype(np.float32), rc_front=rc_post_f.astype(np.float32),
                    k_front=np.asarray(k_front, dtype=np.float32),
                )
                set_arm(q0)   # restore the canonical post-release pose
                _sw[0] += 1
                print(f"[wrist2] {_sw[0]}/{args.second_wrist_n}  {ep_id}  regime={regime} "
                      f"azimuth={args.second_wrist_azimuth_deg:.0f}  travel={travel:.3f} rad  "
                      f"ik_err={ik_err_mm:.1f} mm", flush=True)
                if _sw[0] >= args.second_wrist_n:
                    print("[wrist2] probe complete, exiting before manifest write", flush=True)
                    raise SystemExit(0)

            if args.dump_depth_n > 0 and _ep_seen[0] >= args.dump_depth_skip and depth_dumps[0] < args.dump_depth_n:
                ddir = Path(args.dump_depth_dir) if args.dump_depth_dir else (out_dir / "depth_probe")
                ddir.mkdir(parents=True, exist_ok=True)
                H_, W_ = int(rgb_post_f.shape[0]), int(rgb_post_f.shape[1])
                fx_, fy_, cx_, cy_ = [float(v) for v in k_front]
                dmap = np.full((H_, W_), np.nan, dtype=np.float32)
                for v_ in range(H_):
                    for u_ in range(W_):
                        dv_ = rc_post_f @ np.array(
                            [(u_ - cx_) / fx_, -(v_ - cy_) / fy_, -1.0], dtype=float
                        )
                        n_ = float(np.linalg.norm(dv_))
                        if n_ <= 0.0:
                            continue
                        dist_ = mujoco.mj_ray(m, sh, cp_post_f, dv_ / n_, None, 1, -1, None)
                        if 0.0 < dist_ < 20.0:
                            dmap[v_, u_] = float(dist_)
                np.savez_compressed(
                    ddir / f"depth_{ep_id}.npz",
                    depth_range=dmap,
                    cp=cp_post_f.astype(np.float32),
                    rc=rc_post_f.astype(np.float32),
                    k=np.asarray(k_front, dtype=np.float32),
                    holes_true=holes_true_post.astype(np.float32),
                    target_rc=np.asarray(target_rc, dtype=np.int32),
                    gt_actual_rc=np.asarray(gt_actual_rc, dtype=np.int32),
                    regime=str(regime),
                    event=str(ev),
                    rgb=rgb_post_f,
                )
                depth_dumps[0] += 1
                print(f"[depth] {depth_dumps[0]}/{args.dump_depth_n}  {ep_id}  regime={regime} "
                      f"target={target_rc} tube={gt_actual_rc}", flush=True)
                if depth_dumps[0] >= args.dump_depth_n:
                    print("[depth] probe complete, exiting before manifest write", flush=True)
                    raise SystemExit(0)
            cloud_post_f = extract_target_rack_cloud(
                rgb_post_f,
                scalar_depth_fn(cp_post_f, rc_post_f, k_front),
                k_front,
                cp_post_f,
                rc_post_f,
                prior_centroid_xy=t0_centroid_xy,
                depth_noise_std_m=0.002,
                rng=np_rng,
            )
            reg_post_f = register_rack_se2(
                cloud_post_f["obs_pts"],
                cad_tmpl,
                cp_post_f,
                prior_yaw_rad=t0_yaw,
                yaw_search_half_window_deg=35.0,
            )
            pre_front_locked = bool(reg_pre_f["valid"]) and cloud_pre_f["visible_ratio"] >= 0.85
            if reg_post_f["valid"] and reg_pre_f["valid"]:
                post_jump_mm = float(
                    np.linalg.norm(
                        reg_post_f["est_holes_w"].mean(axis=0)[:2]
                        - reg_pre_f["est_holes_w"].mean(axis=0)[:2]
                    )
                    * 1000.0
                )
            else:
                post_jump_mm = 0.0

            if pre_front_locked:
                # Keep clean pre_grasp lock unless post_front is also unoccluded AND temporally consistent (<15 mm).
                post_front_reliable = (
                    bool(reg_post_f["valid"])
                    and cloud_post_f["visible_ratio"] >= 0.85
                    and post_jump_mm < 15.0
                )
            else:
                post_front_reliable = bool(reg_post_f["valid"]) and (
                    cloud_post_f["visible_ratio"] >= 0.78
                    or not reg_pre_f["valid"]
                    or cloud_post_f["visible_ratio"] >= cloud_pre_f["visible_ratio"]
                )
            if post_front_reliable:
                post_est_holes_f = reg_post_f["est_holes_w"]
            elif reg_pre_f["valid"]:
                post_est_holes_f = reg_pre_f["est_holes_w"]
            else:
                post_est_holes_f = t0_holes_est
            post_p95_mm = float(
                np.percentile(np.linalg.norm(post_est_holes_f - holes_true_post, axis=1) * 1000.0, 95)
            )
            actual_idx = gt_actual_rc[0] * COLS + gt_actual_rc[1]
            gt_front_slot_labels = _hidden_slot_labels(
                m, sh, cp_post_f, holes_true_post, actual_idx, robot_body_ids
            )

            front_img_path = img_dir / f"{ep_id}_post_front.png"
            Image.fromarray(rgb_post_f).save(front_img_path)

            # Hidden back wrist view at post_release
            set_arm(q_arm_init)
            back_anchor = post_est_holes_f[target_rc[0] * COLS + target_rc[1]]
            solve_ik(back_anchor + np.array([0.0, 0.16, 0.26]), R_DOWN)
            rgb_post_b, cp_post_b, rc_post_b = render_cam("wrist")
            gt_back_slot_labels = _hidden_slot_labels(
                m, sh, cp_post_b, holes_true_post, actual_idx, robot_body_ids
            )
            back_img_path = img_dir / f"{ep_id}_post_back.png"
            Image.fromarray(rgb_post_b).save(back_img_path)

            # Update cached rack pose on post_back purely from reliable pure RGB-D estimate (no GT!)
            back_est_holes = post_est_holes_f
            if (not post_front_reliable) and (not reg_pre_f["valid"]) and reg_pre_b["valid"]:
                back_est_holes = reg_pre_b["est_holes_w"]

            gt_rack_shift_mm = float(
                np.linalg.norm(mpos0_base[mo2][:2] - _np(sim.data.mocap_pos[0, mo2])[:2]) * 1000.0
            )
            record = {
                "episode_id": ep_id,
                "pid": pid,
                "split": split,
                "event": ev,
                "regime": regime,
                "target_rc": list(target_rc),
                "pre_grasp": {
                    "rack_shift_est_mm": round(pre_shift_est_mm, 3),
                    "visible_ratio": cloud_pre_f["visible_ratio"],
                    "n_sol": int(reg_pre_f["n_sol"]),
                    "n_sol_mod180": int(reg_pre_f["n_sol_mod180"]),
                    "margin": reg_pre_f["margin"],
                    "res_mm": reg_pre_f["res_mm"],
                    "est_holes_w": np.round(reg_pre_f["est_holes_w"], 6).tolist(),
                },
                "post_release": {
                    "front_img": str(front_img_path),
                    "K_front": np.round(k_front, 4).tolist(),
                    "cp_front": np.round(cp_post_f, 6).tolist(),
                    "Rc_front": np.round(rc_post_f, 6).tolist(),
                    "est_holes_w": np.round(post_est_holes_f, 6).tolist(),
                    "pose_source": (
                        "post_front"
                        if post_front_reliable
                        else ("pre_front_cached" if reg_pre_f["valid"] else "t0_cached")
                    ),
                    "rack_shift_est_mm": round(
                        float(
                            np.linalg.norm(
                                post_est_holes_f.mean(axis=0)[:2] - t0_holes_est.mean(axis=0)[:2]
                            )
                            * 1000.0
                        ),
                        3,
                    ),
                    "visible_ratio": cloud_post_f["visible_ratio"],
                    "reg_p95_mm_debug": round(post_p95_mm, 3),
                },
                "hidden": {
                    "gt_event": ev,
                    "gt_actual_rc": list(gt_actual_rc),
                    "gt_rack_shift_mm": round(gt_rack_shift_mm, 3),
                    "gt_front_slot_labels": gt_front_slot_labels,
                    "gt_back_slot_labels": gt_back_slot_labels,
                    "pre_back": {
                        "rack_shift_est_mm": round(pre_back_shift_est_mm, 3)
                        if pre_back_shift_est_mm is not None
                        else None,
                        "visible_ratio": cloud_pre_b["visible_ratio"],
                    },
                    "post_back": {
                        "back_img": str(back_img_path),
                        "K_back": np.round(k_wrist, 4).tolist(),
                        "cp_back": np.round(cp_post_b, 6).tolist(),
                        "Rc_back": np.round(rc_post_b, 6).tolist(),
                        "est_holes_w": np.round(back_est_holes, 6).tolist(),
                    },
                },
            }
            records.append(json.dumps(record, ensure_ascii=False))

        if (idx_p + 1) % 5 == 0 or (idx_p + 1) == len(shard_parents):
            print(
                f"[shard {args.shard_id}/{args.num_shards}] {idx_p + 1}/{len(shard_parents)} "
                f"parents ({len(records)} ep) elapsed={time.time() - t_start:.1f}s",
                flush=True,
            )

    manifest_path.write_text("\n".join(records) + "\n", encoding="utf-8")
    print(f"[shard {args.shard_id}] DONE wrote {len(records)} episodes to {manifest_path}")
    env.close()


if __name__ == "__main__":
    main()
