#!/usr/bin/env python3
"""UR5e + 2F-85 : close_ctrl 扫档 + 小步抬升，全部按 1/750 s 物理子步记录滑脱。

与 pipeline.py 的区别（都是本项目自己的运行目录，不动上游）：
  1. 控制循环不再调 env.step()，而是复刻 env.step() 的内层循环
     （apply_action → write_data_to_sim → sim.step → scene.update），
     这样每个 1/750 s 物理子步都能读一次接触与管子位姿，
     "滑脱子步" 的分辨率是物理子步，不是 33 ms 控制拍。
  2. IK 种子改为全局多起点（80 个），并按"残差优先、关节余量 >0.1 rad"挑选，
     避免上一轮 elbow≈0（伸肘奇异）的局部极小把残差顶到 25–58 mm。
  3. 抬升拆成 ≤5 mm 一步，每步报位置/姿态残差与关节限位余量。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUN)

import mujoco
import torch

from pipeline import Rig, np_, quat2mat, mat2quat, rot_err, quat_angle, ARM_JOINTS, OPEN_CTRL
from dex2f85.ur5e_2f85 import EEF_SITE
from src.tasks.config.xhand_tube_insert.env_cfgs import check_success
from mjlab.managers.scene_entity_config import SceneEntityCfg

GRASP_Z = 0.097
DEVICE = os.environ.get("DEV", "cuda:0")


def axis_tilt_deg(quat_wxyz):
    """管体自身 z 轴与世界 z 的夹角。

    注意：不能用 quat_angle(q, identity) 当"倾角"——这根管子是回转体，
    reset 给它的根位姿带一个绕自身轴的偏摆，quat_angle 会把它算成 80 多度，
    物理上管子仍然竖直。真正该看的是轴与竖直方向的夹角。
    """
    R = quat2mat(np.asarray(quat_wxyz, float) / np.linalg.norm(quat_wxyz))
    return float(math.degrees(math.acos(min(1.0, abs(float(R[2, 2]))))))


def qlog(q):
    return [round(float(v), 5) for v in q]


class Rig2(Rig):
    def __init__(self, theta_deg: float = 0.0, device: str = DEVICE):
        super().__init__(theta_deg=theta_deg, device=device)
        self.phys_dt = float(self.env.cfg.sim.mujoco.timestep)
        self.decim = int(self.env.cfg.decimation)
        self.lo = self.m.jnt_range[:ARM_JOINTS, 0].copy()
        self.hi = self.m.jnt_range[:ARM_JOINTS, 1].copy()
        self.mon = []            # per-substep monitor rows
        self.sub_count = 0

    # ---------------- physics-substep driver ----------------
    def _one_substep(self):
        e = self.env
        e.action_manager.apply_action()
        e.scene.write_data_to_sim()
        e.sim.step()
        e.scene.update(dt=self.phys_dt)
        self.sync()
        self.sub_count += 1

    def substeps(self, n=1, grip=None, watch=False):
        if grip is not None:
            self.set_grip(grip)
        for _ in range(n):
            self._one_substep()
            if watch:
                tp = self.tube_pose()
                p, _ = self.eef()
                c = self.classify()
                self.mon.append({
                    "i": self.sub_count,
                    "t": round(self.sub_count * self.phys_dt, 5),
                    "pad": len(c["pad_tube"]),
                    "other": len(c["other_tube"]),
                    "rack": len(c["rack_tube"]),
                    "table": len(c["table_tube"]),
                    "tube": [round(float(v), 6) for v in tp[:3]],
                    "rel": [round(float(v), 6) for v in (tp[:3] - p)],
                })

    def ticks(self, n_ticks=1, grip=None, watch=False):
        self.substeps(n_ticks * self.decim, grip=grip, watch=watch)

    # 兼容 pipeline.Rig 的 step()（用于 joint_move 等）
    def step(self):
        self.substeps(self.decim)

    # ---------------- IK ----------------
    def _margin(self, q):
        return float(np.minimum(q - self.lo, self.hi - q).min())

    def global_ik(self, goal, R_des, n_random=80, iters=1500, seed=0, min_margin=0.10):
        """残差优先，其次关节余量；返回 (q, resid_m, resid_deg, margin)。"""
        rng = np.random.default_rng(seed)
        seeds = [self.d.qpos[:ARM_JOINTS].copy(),
                 np.array([-1.5708, -1.5708, -1.5708, 3.1416, -1.5708, -0.7854]),
                 np.array([-1.27, -2.48, -0.79, -1.86, 1.70, -1.29])]
        seeds += [rng.uniform(self.lo, self.hi) for _ in range(n_random)]
        best = None
        for s in seeds:
            q = self._ik(goal, R_des, s, iters=iters, max_dq=0.15)
            self.d.qpos[:ARM_JOINTS] = q
            mujoco.mj_forward(self.m, self.d)
            ep, ang = self.ik_residual(goal, R_des)
            marg = self._margin(q)
            ok = 0.0 if marg >= min_margin else 1.0
            key = (round(ep, 4), ok, -marg)
            if best is None or key < best[0]:
                best = (key, q.copy(), ep, ang, marg)
        _, q, ep, ang, marg = best
        self.d.qpos[:ARM_JOINTS] = q
        mujoco.mj_forward(self.m, self.d)
        return q, ep, ang, marg

    def cont_ik(self, goal, R_des, q_from, iters=2500, tol_m=0.002, tol_deg=1.0):
        """沿当前分支继续：收敛解里挑离 q_from 最近的；若都不收敛就用残差最小的。"""
        q = self._ik(goal, R_des, q_from, iters=iters, max_dq=0.10)
        self.d.qpos[:ARM_JOINTS] = q
        mujoco.mj_forward(self.m, self.d)
        ep, ang = self.ik_residual(goal, R_des)
        if ep > tol_m or ang > tol_deg:     # 退一步：全局重解，再挑最近的收敛解
            qg, epg, angg, _ = self.global_ik(goal, R_des, n_random=40, iters=1500)
            if epg < ep:
                q, ep, ang = qg, epg, angg
                self.d.qpos[:ARM_JOINTS] = q
                mujoco.mj_forward(self.m, self.d)
        return q, ep, ang

    # ---------------- motion ----------------
    def goto2(self, goal, n_steps=30, iters=200, max_dq=0.05, grip=None, watch=True,
              target_quat=None):
        R_des = quat2mat(self.grasp_quat if target_quat is None else target_quat)
        p0, _ = self.eef()
        goal = np.asarray(goal, float)
        for i in range(1, n_steps + 1):
            p = p0 + (goal - p0) * (i / n_steps)
            q = self._ik(p, R_des, self.d.qpos[:ARM_JOINTS].copy(), iters=iters, max_dq=max_dq)
            self.robot.set_joint_position_target(
                torch.as_tensor(q, dtype=torch.float32, device=self.env.device).reshape(1, -1),
                joint_ids=self.arm_ids)
            self.ticks(1, grip=grip, watch=watch)
        p, R = self.eef()
        ep = float(np.linalg.norm(goal - p))
        _, ang = rot_err(R, R_des)
        return ep, ang

    def joint_move2(self, q_goal, n_ticks=120, grip=None, watch=False):
        q0 = self.d.qpos[:ARM_JOINTS].copy()
        for i in range(1, n_ticks + 1):
            q = q0 + (q_goal - q0) * (i / n_ticks)
            self.robot.set_joint_position_target(
                torch.as_tensor(q, dtype=torch.float32, device=self.env.device).reshape(1, -1),
                joint_ids=self.arm_ids)
            self.ticks(1, grip=grip, watch=watch)


def analyse_mon(mon, tag):
    """从子步序列里找滑脱：pad 接触数首次下降 / 管子相对指垫沿轴位移 >1 mm。"""
    if not mon:
        return {"tag": tag, "n_substeps": 0}
    pad = np.array([r["pad"] for r in mon])
    rel = np.array([r["rel"] for r in mon])
    d = np.linalg.norm(rel - rel[0], axis=1)
    drop = np.nonzero(pad < pad[0])[0] if pad[0] > 0 else np.array([], int)
    slip = np.nonzero(d > 0.001)[0]
    return {"tag": tag,
            "n_substeps": len(mon),
            "pad_first": int(pad[0]), "pad_min": int(pad.min()), "pad_last": int(pad[-1]),
            "first_pad_drop_substep": int(drop[0]) if len(drop) else None,
            "first_pad_drop_t_s": round(float(mon[int(drop[0])]["t"]), 5) if len(drop) else None,
            "first_slip_substep": int(slip[0]) if len(slip) else None,
            "first_slip_t_s": round(float(mon[int(slip[0])]["t"]), 5) if len(slip) else None,
            "max_rel_drift_mm": round(float(1000 * d.max()), 3),
            "rack_contact_at_end": int(mon[-1]["rack"])}


def probe_geometry(rig):
    m = rig.m
    for name in ("table", "centrifuge_10slot_1", "centrifuge_10slot_2", "centrifuge_50ml"):
        b = next((i for i in range(m.nbody) if m.body(i).name == name), None)
        if b is None:
            continue
        print("BODY", name, json.dumps([round(float(v), 5) for v in m.body_pos[b]]))
    tube = rig.tube_pose()
    print("TUBE_ROOT", json.dumps([round(float(v), 6) for v in tube[:3]]))
    # 管子质心（世界系），用来判断抓取点是否高于质心
    bid = m.body("centrifuge_50ml/centrifuge_50ml_screw_body").id
    com = np.zeros(3)
    mass = 0.0
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == bid and m.body_mass[bid] > 0:
            pass
    print("TUBE_MASS", round(float(m.body_mass[bid] + m.body_mass[m.body("centrifuge_50ml/centrifuge_50ml_screw_cap").id]), 6))
    sub = m.body_subtreemass[bid]
    print("TUBE_SUBTREE_MASS", round(float(sub), 6))
    # 按子步统计：管身在源孔通道里是否仍有接触
    print("RACK1_GEOMS", [m.geom(g).name or "<%s>" % m.body(m.geom_bodyid[g]).name
                          for g in range(m.ngeom)
                          if m.body(m.geom_bodyid[g]).name.startswith("centrifuge_10slot_1")][:6])


def run(close_ctrl, out_dir, tag, lift_step_mm=5.0, lift_total_mm=60.0, transport=True):
    t0 = time.time()
    rig = Rig2(theta_deg=0.0)
    env = rig.env
    env.reset()
    rig.sync()
    R_des = quat2mat(rig.grasp_quat)
    rec = {"tag": tag, "close_ctrl": close_ctrl, "phases": []}
    print("PHASE", json.dumps({"tag": "reset"}), flush=True)
    probe_geometry(rig)

    # ---------- A. 让管子自然落座 ----------
    rig.mon = []
    rig.ticks(20, grip=OPEN_CTRL, watch=False)     # 500 物理子步
    tp_a = rig.tube_pose()
    rig.mon = []
    rig.ticks(20, grip=OPEN_CTRL, watch=True)
    tp_b = rig.tube_pose()
    rec["settle"] = {"tube_z_m": round(float(tp_b[2]), 6),
                     "drift_over_500_substeps_m": round(float(np.linalg.norm(tp_b[:3] - tp_a[:3])), 8),
                     "substeps": 500,
                     "tube_quat_wxyz": [round(float(v), 5) for v in tp_b[3:]],
                     "tube_axis_vs_world_z_deg": round(axis_tilt_deg(tp_b[3:]), 4)}

    # ---------- B. 空载移到抓取位姿 ----------
    axis = quat2mat(tp_b[3:] / np.linalg.norm(tp_b[3:]))[:, 2]
    grasp_pt = tp_b[:3] + axis * GRASP_Z
    pre = grasp_pt - 0.08 * rig.approach
    q_pre, e_pre, a_pre, mgn = rig.global_ik(pre, R_des, n_random=60, iters=1500)
    rig.joint_move2(q_pre, n_ticks=180, grip=OPEN_CTRL)
    e1, a1 = rig.goto2(pre, n_steps=30, iters=200, max_dq=0.06, grip=OPEN_CTRL, watch=False)
    e2, a2 = rig.goto2(grasp_pt, n_steps=30, iters=200, max_dq=0.04, grip=OPEN_CTRL, watch=False)
    rec["phases"].append({"phase": "approach",
                          "pre_resid_mm": round(1000 * e1, 3), "pre_resid_deg": round(a1, 4),
                          "grasp_resid_mm": round(1000 * e2, 3), "grasp_resid_deg": round(a2, 4),
                          "global_ik_pre_resid_mm": round(1000 * e_pre, 4),
                          "ik_margin_rad": round(mgn, 3)})
    print("APPROACH", json.dumps(rec["phases"][-1]), flush=True)

    # ---------- C. 闭合（25 拍斜坡）+ 稳定 ----------
    tube_before = rig.tube_pose()
    rig.mon = []
    n_ramp = 25
    for i in range(n_ramp):
        c = OPEN_CTRL + (close_ctrl - OPEN_CTRL) * (i + 1) / n_ramp
        q = rig.d.qpos[:ARM_JOINTS].copy()
        rig.robot.set_joint_position_target(
            torch.as_tensor(q, dtype=torch.float32, device=rig.env.device).reshape(1, -1),
            joint_ids=rig.arm_ids)
        rig.ticks(1, grip=c, watch=True)
    rig.ticks(30, grip=close_ctrl, watch=True)
    close_mon = list(rig.mon)
    tube_after = rig.tube_pose()
    d_close = float(np.linalg.norm(tube_after[:3] - tube_before[:3]))
    c0 = rig.classify()
    rec["close"] = {"tube_shift_m": round(d_close, 6),
                    "pad_pairs": len(c0["pad_tube"]),
                    "other_pairs": len(c0["other_tube"]),
                    "other_names": sorted({(a, b) for a, b, _ in c0["other_tube"]}),
                    "rack_pairs": len(c0["rack_tube"]),
                    "tube_axis_vs_world_z_deg": round(axis_tilt_deg(tube_after[3:]), 4),
                    "tube_quat_wxyz": [round(float(v), 5) for v in tube_after[3:]],
                    "mon": analyse_mon(close_mon, "close")}
    # 过盈量：ctrl→开口 实测曲线线性插值
    def opening_mm(c):
        xs = [0, 40, 80, 120, 160, 200, 255]
        ys = [93.16, 81.22, 68.32, 54.62, 40.34, 25.67, 8.29]
        return float(np.interp(c, xs, ys))
    rec["close"]["opening_mm"] = round(opening_mm(close_ctrl), 3)
    rec["close"]["interference_mm"] = round(26.0 - opening_mm(close_ctrl), 3)
    print("CLOSE", json.dumps(rec["close"], default=str), flush=True)

    # ---------- D. 抬升：≤5 mm 一步 ----------
    eef0 = rig.eef()[0].copy()
    tube0 = rig.tube_pose().copy()
    n_step = int(round(lift_total_mm / lift_step_mm))
    lift_rows = []
    for k in range(1, n_step + 1):
        dz = lift_step_mm * k / 1000.0
        goal = grasp_pt + np.array([0.0, 0.0, dz])
        rig.mon = []
        ep, ang = rig.goto2(goal, n_steps=8, iters=200, max_dq=0.02,
                            grip=close_ctrl, watch=True)
        mgn = rig._margin(rig.d.qpos[:ARM_JOINTS])
        eefz = rig.eef()[0][2]
        tubez = rig.tube_pose()[2]
        row = {"step": k, "cmd_dz_mm": round(lift_step_mm * k, 2),
               "eef_dz_mm": round(1000 * (eefz - eef0[2]), 2),
               "tube_dz_mm": round(1000 * (tubez - tube0[2]), 2),
               "resid_mm": round(1000 * ep, 3), "resid_deg": round(ang, 4),
               "min_margin_rad": round(mgn, 4),
               "pad": len(rig.classify()["pad_tube"]),
               "other": len(rig.classify()["other_tube"]),
               "mon": analyse_mon(rig.mon, "lift_%02d" % k)}
        lift_rows.append(row)
        print("LIFT", json.dumps(row), flush=True)
    rec["lift"] = {"steps": lift_rows,
                   "tube_dz_m": round(float(rig.tube_pose()[2] - tube0[2]), 6),
                   "eef_dz_m": round(float(rig.eef()[0][2] - eef0[2]), 6),
                   "resid_last_mm": lift_rows[-1]["resid_mm"],
                   "pad_last": lift_rows[-1]["pad"]}
    hold_off = rig.tube_pose()[:3] - rig.eef()[0]

    # ---------- E. 运输到目标孔上方 ----------
    target = np_(env.xhand_tube_insert_target_tube_pose_w)[0].copy()
    taxis = quat2mat(target[3:] / np.linalg.norm(target[3:]))[:, 2]
    eef_insert = target[:3] + taxis * GRASP_Z
    eef_above = eef_insert + np.array([0.0, 0.0, 0.10])
    if transport:
        z_now = rig.eef()[0][2]
        p_from = rig.eef()[0].copy()
        p_to = np.array([eef_above[0], eef_above[1], z_now])
        q_cur = rig.d.qpos[:ARM_JOINTS].copy()
        way_rows = []
        rig.mon = []
        n_wp = 6
        for i in range(1, n_wp + 1):
            wp = p_from + (p_to - p_from) * (i / n_wp)
            q_cur, ep, ang = rig.cont_ik(wp, R_des, q_cur)
            rig.joint_move2(q_cur, n_ticks=25, grip=close_ctrl, watch=True)
            way_rows.append({"wp": i, "goal": [round(float(v), 5) for v in wp],
                             "ik_resid_mm": round(1000 * ep, 3),
                             "ik_resid_deg": round(ang, 4),
                             "eef": [round(float(v), 5) for v in rig.eef()[0]],
                             "tube": [round(float(v), 5) for v in rig.tube_pose()[:3]],
                             "min_margin_rad": round(rig._margin(rig.d.qpos[:ARM_JOINTS]), 4),
                             "pad": len(rig.classify()["pad_tube"])})
            print("TRANSPORT", json.dumps(way_rows[-1]), flush=True)
        ep, ang = rig.goto2(eef_above, n_steps=30, iters=200, max_dq=0.05,
                            grip=close_ctrl, watch=True)
        tube_now = rig.tube_pose()
        xy_now = float(np.linalg.norm(tube_now[:2] - target[:2]))
        rec["transport"] = {"waypoints": way_rows,
                            "resid_mm": round(1000 * ep, 3), "resid_deg": round(ang, 4),
                            "xy_err_to_target_mm": round(1000 * xy_now, 3),
                            "pad": len(rig.classify()["pad_tube"]),
                            "other": len(rig.classify()["other_tube"]),
                            "mon": analyse_mon(rig.mon, "transport")}
        print("ABOVE_TARGET", json.dumps({k: v for k, v in rec["transport"].items() if k != "waypoints"}),
              flush=True)
    else:
        rec["transport"] = None

    # ---------- F. 插入：0.6 mm 一拍，直到管根 z ≤ 7.2 mm ----------
    hold_off = rig.tube_pose()[:3] - rig.eef()[0]
    rig.mon = []
    eef_now = rig.eef()[0].copy()
    hit = False
    ins_rows = []
    for i in range(400):
        tube = rig.tube_pose()
        if tube[2] <= 0.0072:
            hit = True
            break
        err = np.array([target[0], target[1], 0.0]) - np.array([tube[0], tube[1], 0.0])
        eef_now = eef_now + np.array([err[0], err[1], 0.0])
        eef_now[2] -= 0.0006
        if i % 50 == 0:
            ep, ang = rig.goto2(eef_now, n_steps=1, iters=120, max_dq=0.02,
                                grip=close_ctrl, watch=True)
            ins_rows.append({"i": i, "tube_z_mm": round(1000 * tube[2], 2),
                             "resid_mm": round(1000 * ep, 3),
                             "pad": len(rig.classify()["pad_tube"])})
        else:
            rig.goto2(eef_now, n_steps=1, iters=120, max_dq=0.02, grip=close_ctrl, watch=True)
    rig.ticks(25, grip=close_ctrl, watch=True)
    ins_mon = list(rig.mon)
    tube_ins = rig.tube_pose()
    xy_ins = float(np.linalg.norm(tube_ins[:2] - target[:2]))
    rec["insert"] = {"reached_z_gate": hit, "xy_mm": round(1000 * xy_ins, 3),
                     "tube_z_mm": round(1000 * float(tube_ins[2]), 3),
                     "target_z_mm": round(1000 * float(target[2]), 3),
                     "pad": len(rig.classify()["pad_tube"]),
                     "other": len(rig.classify()["other_tube"]),
                     "rack": len(rig.classify()["rack_tube"]),
                     "table": len(rig.classify()["table_tube"]),
                     "samples": ins_rows, "mon": analyse_mon(ins_mon, "insert"),
                    "first_seat_substep": next((r["i"] for r in ins_mon if r["rack"] > 0), None),
                    "tube_axis_vs_world_z_deg": round(axis_tilt_deg(tube_ins[3:]), 4)}
    print("INSERT", json.dumps(rec["insert"], default=str), flush=True)

    # ---------- G. 松手 ----------
    tube_pre_rel = rig.tube_pose()
    rig.mon = []
    for i in range(30):
        c = close_ctrl * (1.0 - (i + 1) / 30.0)
        q = rig.d.qpos[:ARM_JOINTS].copy()
        rig.robot.set_joint_position_target(
            torch.as_tensor(q, dtype=torch.float32, device=rig.env.device).reshape(1, -1),
            joint_ids=rig.arm_ids)
        rig.ticks(1, grip=c, watch=True)
    rel_mon = list(rig.mon)
    rig.ticks(20, grip=OPEN_CTRL, watch=False)
    tube_rel = rig.tube_pose()
    # 符号约定：tube_dz_mm = z(松手后) - z(松手前)；正 = 松手时被带高
    rec["release"] = {"tube_dz_mm": round(1000 * float(tube_rel[2] - tube_pre_rel[2]), 4),
                      "xy_shift_mm": round(1000 * float(np.linalg.norm(tube_rel[:2] - tube_pre_rel[:2])), 4),
                      "tube_z_mm": round(1000 * float(tube_rel[2]), 3),
                      "mon": analyse_mon(rel_mon, "release")}
    print("RELEASE", json.dumps(rec["release"], default=str), flush=True)

    # ---------- H. 退开 + 官方判据 ----------
    p_out = rig.eef()[0] + np.array([0.0, 0.0, 0.10])
    rig.goto2(p_out, n_steps=30, iters=150, max_dq=0.05, grip=OPEN_CTRL, watch=False)
    rig.ticks(25, grip=OPEN_CTRL, watch=False)
    tube_final = rig.tube_pose()
    ok = bool(check_success(env, tube_cfg=SceneEntityCfg("centrifuge_50ml"),
                            max_tube_target_xy_dist=0.015,
                            min_tube_z=0.005, max_tube_z=0.007)[0])
    rec["final"] = {"official_success": ok,
                    "xy_err_mm": round(1000 * float(np.linalg.norm(tube_final[:2] - target[:2])), 3),
                    "tube_z_mm": round(1000 * float(tube_final[2]), 3),
                    "table_contacts": len(rig.classify()["table_tube"])}
    rec["wall_time_s"] = round(time.time() - t0, 1)
    print("FINAL", json.dumps(rec["final"]), flush=True)

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(out_dir, "sweep_%s.json" % tag), "w") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--close-ctrl", type=float, default=200.0)
    ap.add_argument("--out", default=os.path.join(RUN, "results"))
    ap.add_argument("--notransport", action="store_true")
    a = ap.parse_args()
    tag = "c%03d" % int(round(a.close_ctrl))
    run(a.close_ctrl, a.out, tag, transport=not a.notransport)
