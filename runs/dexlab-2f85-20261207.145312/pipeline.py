#!/usr/bin/env python3
"""UR5e + Robotiq 2F-85 : grasp / lift / insert verification in DexBioLab.

Scene   : official DexBioLab workcell (dex2f85/task_2f85.py -- same entity set,
          same reset event, same sim options as xhand_tube_insert/env_cfgs.py)
Judge   : official `check_success` (|xy| < 15 mm, 5 mm < z < 7 mm), unmodified
IK      : mj_jacSite + damped least squares (lambda, per-substep joint targets),
          i.e. the same scheme as mjlab's DifferentialIKAction, but solved on a
          CPU mirror of the live warp state so that the Cartesian servo can be
          seeded (multi-start) and monitored.
Gripper : the 2F-85 tendon actuator driven directly in its native ctrl scale.
"""
from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))

import mujoco
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from dex2f85.task_2f85 import make_ur5e_2f85_tube_insert_env_cfg
from dex2f85.ur5e_2f85 import EEF_SITE
from src.tasks.config.xhand_tube_insert.env_cfgs import check_success

OPEN_CTRL = 0.0
ARM_JOINTS = 6


def np_(x):
    return np.array(x.detach().cpu().numpy() if hasattr(x, "detach") else x, dtype=float)


def quat2mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float) / np.linalg.norm(q))
    return R.reshape(3, 3)


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def quat_angle(q1, q2):
    d = abs(float(np.dot(np.asarray(q1) / np.linalg.norm(q1), np.asarray(q2) / np.linalg.norm(q2))))
    return math.degrees(2.0 * math.acos(min(1.0, d)))


def rot_err(R_cur, R_des):
    qe = mat2quat(R_des @ R_cur.T)
    if qe[0] < 0:
        qe = -qe
    ang = 2.0 * math.acos(min(1.0, qe[0]))
    s = math.sqrt(max(1e-12, 1.0 - qe[0] ** 2))
    return qe[1:] * (ang / s), math.degrees(ang)


class Rig:
    def __init__(self, theta_deg: float, device: str = "cuda:0", w_ori=0.5, lam=0.04):
        cfg = make_ur5e_2f85_tube_insert_env_cfg()
        cfg.episode_length_s = 900.0
        cfg.terminations.pop("success")     # official judge is evaluated explicitly
        cfg.actions = {}                    # arm is driven by our own IK servo
        self.env = ManagerBasedRlEnv(cfg=cfg, device=device)
        self.m = self.env.sim.mj_model
        self.robot = self.env.scene["robot"]
        self.tube = self.env.scene["centrifuge_50ml"]
        self.grip_id = next(i for i in range(self.m.nu)
                            if self.m.actuator(i).name.endswith("fingers_actuator"))
        self.site = self.m.site("robot/" + EEF_SITE).id
        self.arm_ids = torch.arange(ARM_JOINTS, dtype=torch.long, device=self.env.device)
        self.empty_action = torch.zeros(1, 0, device=self.env.device)
        self.d = mujoco.MjData(self.m)
        self.log = []
        self.w_ori, self.lam = w_ori, lam
        self.theta = math.radians(theta_deg)
        # grasp orientation: R = Rx(pi + theta); fingers close along world x,
        # approach axis a = (0, sin th, -cos th)
        self.grasp_quat = np.array([-math.sin(self.theta / 2), math.cos(self.theta / 2), 0.0, 0.0])
        self.approach = np.array([0.0, math.sin(self.theta), -math.cos(self.theta)])
        self.ik_calls = 0

    # ---------------- state ----------------
    def sync(self):
        q = np_(self.env.sim.data.qpos)[0]
        self.d.qpos[:] = q
        self.d.qvel[:] = 0.0
        self.d.mocap_pos[:] = np_(self.env.sim.mj_data.mocap_pos)
        self.d.mocap_quat[:] = np_(self.env.sim.mj_data.mocap_quat)
        mujoco.mj_forward(self.m, self.d)

    def eef(self):
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3)

    def tube_pose(self):
        return np_(self.tube.data.root_link_pose_w)[0].copy()

    def set_grip(self, ctrl):
        self.env.sim.data.ctrl[:, self.grip_id] = float(ctrl)

    def step(self):
        self.env.step(self.empty_action)
        self.sync()

    # ---------------- IK ----------------
    def _ik(self, target, R_des, q0, iters=15, max_dq=0.10):
        q = q0.copy()
        for _ in range(iters):
            self.d.qpos[:ARM_JOINTS] = q
            mujoco.mj_forward(self.m, self.d)
            ep = target - self.d.site_xpos[self.site]
            R = self.d.site_xmat[self.site].reshape(3, 3)
            er, _ = rot_err(R, R_des)
            jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            # NB: mj_jacSite returns (3, nv) -- the joint slice is the *column*
            # axis, not the row axis (row axis is xyz).  Slicing rows gave a
            # (3, nv) stack and a 20-vector dq, which never broadcast.
            J = np.vstack([jp[:, :ARM_JOINTS], self.w_ori * jr[:, :ARM_JOINTS]])
            dx = np.concatenate([ep, self.w_ori * er])
            dq = J.T @ np.linalg.solve(J @ J.T + self.lam ** 2 * np.eye(6), dx)
            q = np.clip(q + np.clip(dq, -max_dq, max_dq),
                        self.m.jnt_range[:ARM_JOINTS, 0], self.m.jnt_range[:ARM_JOINTS, 1])
        self.ik_calls += 1
        return q

    def ik_residual(self, target, R_des):
        ep = target - self.d.site_xpos[self.site]
        er, ang = rot_err(self.d.site_xmat[self.site].reshape(3, 3), R_des)
        return float(np.linalg.norm(ep)), ang

    def multistart(self, target, R_des, n_random=24, seed=0, iters=1200):
        """Global-ish IK for a *goal* pose; used to pick a non-singular seed."""
        rng = np.random.default_rng(seed)
        # NB: keyframes live on the model (MjModel.key_qpos), never on MjData.
        if self.m.nkey > 0:
            q_home = np.asarray(self.m.key_qpos[0][:ARM_JOINTS], dtype=float).copy()
        else:
            q_home = self.d.qpos[:ARM_JOINTS].copy()
        seeds = [q_home.copy(),
                 np.array([-1.27, -2.48, -0.79, -1.86, 1.70, -1.29]),
                 np.array([-1.22, 2.8, 1.35, 3.7, 1.57, -1.22])]
        seeds += [rng.uniform(self.m.jnt_range[:ARM_JOINTS, 0], self.m.jnt_range[:ARM_JOINTS, 1])
                  for _ in range(n_random)]
        best = None
        for s in seeds:
            q = self._ik(target, R_des, s, iters=iters, max_dq=0.15)
            self.d.qpos[:ARM_JOINTS] = q
            mujoco.mj_forward(self.m, self.d)
            ep, ang = self.ik_residual(target, R_des)
            cost = float(np.abs(q - q_home).sum())
            if ep < 0.001 and ang < 1.0:
                if best is None or cost < best[0]:
                    best = (cost, q.copy(), ep, ang)
            elif best is None or ep + 1e-3 * ang < best[2] + 1e-3 * best[3]:
                # keep the best-effort solution so a reach failure is *reported*,
                # never silently turned into "no seed" (no silent downgrade)
                best = (cost, q.copy(), ep, ang)
        return best

    # ---------------- motion ----------------
    def joint_move(self, q_goal, n_steps=120):
        q0 = self.d.qpos[:ARM_JOINTS].copy()
        for i in range(1, n_steps + 1):
            q = q0 + (q_goal - q0) * (i / n_steps)
            self.robot.set_joint_position_target(
                torch.as_tensor(q, dtype=torch.float32, device=self.env.device).reshape(1, -1),
                joint_ids=self.arm_ids)
            self.step()

    def goto(self, target, target_quat=None, n_steps=40, grip=None, iters=15, max_dq=0.10):
        R_des = quat2mat(self.grasp_quat if target_quat is None else target_quat)
        p0, _ = self.eef()
        tgt = np.asarray(target, float)
        for i in range(1, n_steps + 1):
            p = p0 + (tgt - p0) * (i / n_steps)
            q = self._ik(p, R_des, self.d.qpos[:ARM_JOINTS].copy(), iters=iters, max_dq=max_dq)
            self.robot.set_joint_position_target(
                torch.as_tensor(q, dtype=torch.float32, device=self.env.device).reshape(1, -1),
                joint_ids=self.arm_ids)
            if grip is not None:
                self.set_grip(grip)
            self.step()

    def settle(self, n_steps=20, grip=OPEN_CTRL):
        q = self.d.qpos[:ARM_JOINTS].copy()
        for _ in range(n_steps):
            self.robot.set_joint_position_target(
                torch.as_tensor(q, dtype=torch.float32, device=self.env.device).reshape(1, -1),
                joint_ids=self.arm_ids)
            self.set_grip(grip)
            self.step()

    # ---------------- diagnostics ----------------
    def contacts(self):
        cs = []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            n = []
            for g in (c.geom1, c.geom2):
                nm = self.m.geom(g).name
                n.append(nm if nm else "<%s>" % self.m.body(self.m.geom_bodyid[g]).name)
            cs.append((n[0], n[1], float(c.dist)))
        return cs

    def classify(self):
        out = {"pad_tube": [], "other_tube": [], "rack_tube": [], "table_tube": []}
        for a, b, d in self.contacts():
            for x, y in ((a, b), (b, a)):
                if "centrifuge_50ml" not in y:
                    continue
                if "gripper" in x and "pad" in x:
                    out["pad_tube"].append((x, y, d))
                elif "gripper" in x:
                    out["other_tube"].append((x, y, d))
                elif "centrifuge_10slot" in x:
                    out["rack_tube"].append((x, y, d))
                else:
                    out["table_tube"].append((x, y, d))
                break
        return out

    def record(self, tag, extra=None):
        tp = self.tube_pose()
        p, R = self.eef()
        qe = mat2quat(R)
        c = self.classify()
        row = {"tag": tag,
               "qpos": [round(float(v), 4) for v in self.d.qpos[:ARM_JOINTS]],
               "tube_root": [round(float(v), 6) for v in tp[:3]],
               "tube_quat": [round(float(v), 4) for v in tp[3:]],
               "eef_pos": [round(float(v), 6) for v in p],
               "grip_ctrl": float(np_(self.env.sim.data.ctrl)[0, self.grip_id]),
               "n_pad_tube": len(c["pad_tube"]),
               "n_other_tube": len(c["other_tube"]),
               "n_rack_tube": len(c["rack_tube"]),
               "n_table_tube": len(c["table_tube"]),
               "other_tube_pairs": sorted({(a, b) for a, b, _ in c["other_tube"]})}
        if extra:
            row.update(extra)
        self.log.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return row


def run(theta_deg, grasp_z, close_ctrl, lift_h=0.06, out_dir=None):
    t0 = time.time()
    rig = Rig(theta_deg)
    env = rig.env
    env.reset()
    rig.sync()

    # ---------- A. let the tube settle (starts 3 mm above its rack seat) ----
    tp0 = rig.tube_pose()
    p = tp0.copy(); p[2] += 0.003
    rig.tube.write_root_link_pose_to_sim(
        torch.as_tensor(p, dtype=torch.float32, device=env.device).reshape(1, 7))
    rig.settle(4)                                     # 100 substeps
    tp_a = rig.tube_pose()
    rig.settle(16)                                    # +400 = 500 substeps
    tp_b = rig.tube_pose()
    drift = float(np.linalg.norm(tp_b[:3] - tp_a[:3]))
    rig.record("settle", {"substeps": 500, "settle_drift_m": round(drift, 7),
                          "tube_z_m": round(float(tp_b[2]), 6)})
    axis = quat2mat(tp_b[3:] / np.linalg.norm(tp_b[3:]))[:, 2]
    grasp_pt = tp_b[:3] + axis * grasp_z

    # ---------- B. approach (seeded multi-start IK + Cartesian servo) ------
    pre = grasp_pt - 0.08 * rig.approach
    seed = rig.multistart(pre, quat2mat(rig.grasp_quat))
    if seed is None:
        print("NO_IK_SEED for pre-grasp"); return None
    rig.joint_move(seed[1], n_steps=140)
    ep, ang = rig.ik_residual(pre, quat2mat(rig.grasp_quat))
    rig.goto(pre, n_steps=25, iters=25)
    ep, ang = rig.ik_residual(pre, quat2mat(rig.grasp_quat))
    rig.record("pre_grasp", {"ik_resid_pos_m": round(ep, 6), "ik_resid_ang_deg": round(ang, 4)})

    rig.goto(grasp_pt, n_steps=30, iters=25)
    ep, ang = rig.ik_residual(grasp_pt, quat2mat(rig.grasp_quat))
    tube_pre = rig.tube_pose()
    rig.record("at_grasp", {"ik_resid_pos_m": round(ep, 6), "ik_resid_ang_deg": round(ang, 4),
                            "grasp_target": [round(float(v), 5) for v in grasp_pt],
                            "tube_xy_minus_eef_xy": [round(float(tube_pre[0] - rig.eef()[0][0]), 6),
                                                     round(float(tube_pre[1] - rig.eef()[0][1]), 6)]})

    # ---------- C. close the gripper --------------------------------------
    tube_before_close = rig.tube_pose()
    for i in range(25):
        c = OPEN_CTRL + (close_ctrl - OPEN_CTRL) * (i + 1) / 25.0
        rig.set_grip(c)
        q = rig.d.qpos[:ARM_JOINTS].copy()
        rig.robot.set_joint_position_target(
            torch.as_tensor(q, dtype=torch.float32, device=env.device).reshape(1, -1),
            joint_ids=rig.arm_ids)
        rig.step()
    rig.settle(30, grip=close_ctrl)
    tube_after_close = rig.tube_pose()
    d_close = float(np.linalg.norm(tube_after_close[:3] - tube_before_close[:3]))
    rec = rig.record("closed", {"tube_shift_on_close_m": round(d_close, 6),
                                "tube_tilt_deg": round(quat_angle(tube_after_close[3:] /
                                                 np.linalg.norm(tube_after_close[3:]), [1, 0, 0, 0]), 3)})

    # ---------- D. lift 60 mm --------------------------------------------
    eef_before_lift = rig.eef()[0].copy()
    p_lift = grasp_pt.copy(); p_lift[2] += lift_h
    rig.goto(p_lift, n_steps=40, grip=close_ctrl, iters=20, max_dq=0.06)
    rig.settle(20, grip=close_ctrl)
    tube_lift = rig.tube_pose(); eef_l = rig.eef()[0]
    dz = float(tube_lift[2] - tube_after_close[2])
    rig.record("lifted", {"lift_cmd_m": lift_h, "tube_dz_m": round(dz, 6),
                          "eef_dz_m": round(float(eef_l[2] - eef_before_lift[2]), 6)})
    hold_off = tube_lift[:3] - eef_l

    # ---------- E. transport above the target slot ------------------------
    target = np_(env.xhand_tube_insert_target_tube_pose_w)[0]
    above_z = grasp_pt[2] + 0.10
    above = np.array([target[0], target[1], above_z]) - hold_off
    rig.goto(above, n_steps=60, grip=close_ctrl, iters=20, max_dq=0.06)
    xy_err = 1e9
    for _ in range(4):
        tp = rig.tube_pose(); ep_, _ = rig.eef()
        err = target[:2] - tp[:2]
        xy_err = float(np.linalg.norm(err))
        if xy_err < 0.0006:
            break
        above = np.array([ep_[0] + err[0], ep_[1] + err[1], above_z])
        rig.goto(above, n_steps=12, grip=close_ctrl, iters=20, max_dq=0.05)
    rig.settle(15, grip=close_ctrl)
    tp = rig.tube_pose()
    xy_err = float(np.linalg.norm(tp[:2] - target[:2]))
    rig.record("above_target", {"xy_err_m": round(xy_err, 6)})

    # ---------- F. insert (monitored slow descent) ------------------------
    xy_goal = above[:2].copy()
    z_eef = rig.eef()[0][2]
    prev = rig.tube_pose()[2]
    stall = 0
    for i in range(300):
        tube_z = rig.tube_pose()[2]
        if tube_z <= 0.0072:
            break
        z_eef -= 0.0006
        rig.goto(np.array([xy_goal[0], xy_goal[1], z_eef]), n_steps=1,
                 grip=close_ctrl, iters=6, max_dq=0.01)
        if i % 25 == 24:
            tz = rig.tube_pose()[2]
            if tz > prev - 0.0002:
                stall += 1
                if stall >= 3:
                    print("INSERT_STALLED at tube_z=%.5f" % tz, flush=True)
                    break
            else:
                stall = 0
            prev = tz
    rig.settle(25, grip=close_ctrl)
    tube_ins = rig.tube_pose()
    xy_ins = float(np.linalg.norm(tube_ins[:2] - target[:2]))
    rig.record("inserted", {"xy_m": round(xy_ins, 6), "z_m": round(float(tube_ins[2]), 6),
                            "target_z_m": round(float(target[2]), 6),
                            "eef_z_m": round(float(rig.eef()[0][2]), 6)})

    # ---------- G. release ------------------------------------------------
    tube_pre_release = rig.tube_pose()
    z_rel = rig.eef()[0][2]
    for i in range(30):
        rig.set_grip(close_ctrl * (1.0 - (i + 1) / 30.0))
        q = rig.d.qpos[:ARM_JOINTS].copy()
        rig.robot.set_joint_position_target(
            torch.as_tensor(q, dtype=torch.float32, device=env.device).reshape(1, -1),
            joint_ids=rig.arm_ids)
        rig.step()
    rig.settle(20, grip=OPEN_CTRL)
    tube_open = rig.tube_pose()
    carry = float(tube_open[2] - tube_pre_release[2])
    rig.record("released", {"tube_dz_on_release_m": round(carry, 6),
                            "z_m": round(float(tube_open[2]), 6)})

    # ---------- H. retract and re-measure --------------------------------
    p_out = np.array([xy_goal[0], xy_goal[1], z_rel + 0.10])
    rig.goto(p_out, n_steps=35, grip=OPEN_CTRL, iters=20, max_dq=0.05)
    rig.settle(25, grip=OPEN_CTRL)
    tube_final = rig.tube_pose()
    final_xy = float(np.linalg.norm(tube_final[:2] - target[:2]))
    rig.record("retracted", {"final_xy_err_m": round(final_xy, 6),
                             "final_z_m": round(float(tube_final[2]), 6)})

    ok = bool(check_success(
        env, tube_cfg=SceneEntityCfg("centrifuge_50ml"),
        max_tube_target_xy_dist=0.015, min_tube_z=0.005, max_tube_z=0.007)[0])
    print("OFFICIAL_SUCCESS", ok)

    summary = {
        "theta_deg": theta_deg, "grasp_z_world": grasp_z, "close_ctrl": close_ctrl,
        "settle_drift_m": drift,
        "contact_pairs_pad_tube": rec["n_pad_tube"],
        "contact_pairs_other_gripper_tube": rec["n_other_tube"],
        "other_gripper_tube_pairs": rec["other_tube_pairs"],
        "tube_shift_on_close_m": d_close,
        "tube_tilt_after_close_deg": rec["tube_tilt_deg"],
        "tube_dz_on_lift_m": dz, "lift_cmd_m": lift_h,
        "xy_err_above_target_m": xy_err,
        "insert_xy_m": xy_ins, "insert_z_m": float(tube_ins[2]),
        "target_z_m": float(target[2]),
        "tube_dz_on_release_m": carry,
        "final_xy_err_m": final_xy, "final_tube_z_m": float(tube_final[2]),
        "official_success": ok,
        "wall_time_s": round(time.time() - t0, 1),
        "ik_calls": rig.ik_calls,
    }
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        tag = f"theta{theta_deg:g}_g{grasp_z*1000:.1f}_c{close_ctrl:g}"
        (Path(out_dir) / f"run_{tag}.json").write_text(
            json.dumps({"summary": summary, "trace": rig.log}, indent=2, ensure_ascii=False))
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", type=float, default=25.0)
    ap.add_argument("--grasp-z", type=float, default=0.086)
    ap.add_argument("--close-ctrl", type=float, default=200.0)
    ap.add_argument("--lift", type=float, default=0.06)
    ap.add_argument("--out", type=str, default=str(RUN / "results"))
    a = ap.parse_args()
    run(a.theta, a.grasp_z, a.close_ctrl, lift_h=a.lift, out_dir=a.out)
