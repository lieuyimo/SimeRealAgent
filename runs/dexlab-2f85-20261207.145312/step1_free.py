#!/usr/bin/env python3
"""第 1 步（空载可达性）：不管管子，只看 UR5e+2F-85 能不能收敛到"目标孔上方/插入位姿"。

任务定义（来自官方 reset，未改）：
    source = centrifuge_10slot_1 的第 (0,0) 孔  → 管子出生就在这里（settle 后 n_rack_tube=5）
    target = centrifuge_10slot_2 的第 (2,0) 孔  → env.xhand_tube_insert_target_tube_pose_w
所以任务是**从源管架孔里把管子拔出来、横移 255 mm、插入第二个管架的孔**，
不是"手摆一根外面的管子再插进架"。255 mm 是源孔↔目标孔的真实距离，
不是误差（上一轮 insert_xy_m/final_xy_err_m 都等于它，是管子掉到桌面后停在 x=-0.054
的位置，与目标孔相距 255 mm）。

本脚本只回答一个问题：这个目标位姿空载够不够得到。
  A. 官方目标位姿 → 反解 eef 该到的位姿（管根在孔里时，指垫中点 = 管根 + 0.097·管轴）
  B. 用 Rig 的阻尼最小二乘 + 多起点，先粗解，再 joint_move 过去，再 goto 收敛
  C. 每次报：位置残差(mm) / 姿态残差(deg) / 每个臂关节到限位的余量 / 最小余量关节
  D. 再用纯运动学（60 随机种子，不含动力学）求同一个位姿的最小残差，
     用来区分"够不到"（运动学残差也大）和"动力学跟不上"（运动学能到）
"""
from __future__ import annotations

import json
import math
import os
import sys

import mujoco
import numpy as np

RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUN)

from pipeline import Rig, np_, quat2mat, mat2quat, rot_err, ARM_JOINTS
from dex2f85.ur5e_2f85 import EEF_SITE

GRASP_Z = 0.097          # 已定稿的抓取高度（沿管轴，从管根起）
DEVICE = os.environ.get("DEV", "cuda:0")
OUT = os.path.join(RUN, "results", "step1_free.json")


def main():
    rig = Rig(theta_deg=0.0, device=DEVICE)
    env = rig.env
    env.reset()
    rig.sync()
    rig.set_grip(0.0)                     # 空载：手指全开

    m = rig.m
    sid = rig.site

    # --- 关节顺序自检（qpos[0:6] 必须是臂关节） ---
    jn = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] in (3,)]  # 3 = slide/hinge
    hinge = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == 3]
    print("HINGE_JOINTS", json.dumps(hinge[:8]))
    arm_names = hinge[:ARM_JOINTS]
    lo = np.array([m.jnt_range[m.joint(n).id, 0] for n in arm_names])
    hi = np.array([m.jnt_range[m.joint(n).id, 1] for n in arm_names])
    print("ARM_JOINTS_QPOS0_5", json.dumps(arm_names))
    print("ARM_LIMITS", json.dumps({n: [round(a, 4), round(b, 4)]
                                   for n, a, b in zip(arm_names, lo, hi)}))

    # --- 官方目标与 eef 目标位姿 ---
    target = np_(env.xhand_tube_insert_target_tube_pose_w)[0].copy()
    tq = target[3:] / np.linalg.norm(target[3:])
    axis = quat2mat(tq)[:, 2]
    src = rig.tube_pose()
    print("TARGET_TUBE_ROOT", json.dumps([round(float(v), 6) for v in target[:3]]))
    print("SOURCE_TUBE_ROOT", json.dumps([round(float(v), 6) for v in src[:3]]))
    print("SOURCE_TO_TARGET_XY_M", round(float(np.linalg.norm(target[:2] - src[:2])), 6))

    R_des = quat2mat(rig.grasp_quat)
    eef_insert = target[:3] + axis * GRASP_Z
    eef_above = eef_insert + np.array([0.0, 0.0, 0.10])
    print("EEF_GOALS", json.dumps({
        "above": [round(float(v), 6) for v in eef_above],
        "insert": [round(float(v), 6) for v in eef_insert]}))

    def report(tag, goal, extra=None):
        p, R = rig.eef()
        ep = float(np.linalg.norm(goal - p))
        _, ang = rot_err(R, R_des)
        qa = rig.d.qpos[:ARM_JOINTS].copy()
        marg = np.minimum(qa - lo, hi - qa)
        row = {"tag": tag,
               "eef_pos": [round(float(v), 6) for v in p],
               "goal": [round(float(v), 6) for v in goal],
               "resid_pos_mm": round(1000 * ep, 3),
               "resid_ang_deg": round(ang, 4),
               "qpos": [round(float(v), 5) for v in qa],
               "limit_margin_rad": [round(float(v), 5) for v in marg],
               "min_margin_rad": round(float(marg.min()), 5),
               "min_margin_joint": arm_names[int(marg.argmin())],
               "n_at_limit": int((marg < 1e-3).sum())}
        if extra:
            row.update(extra)
        print("REACH", json.dumps(row), flush=True)
        return row

    out = {"target_tube_root": target.tolist(),
           "source_tube_root": src.tolist(),
           "source_to_target_xy_m": float(np.linalg.norm(target[:2] - src[:2])),
           "goals": {"above": eef_above.tolist(), "insert": eef_insert.tolist()},
           "steps": []}

    # ---------- A. 空载到目标孔上方 ----------
    t0 = rig.multistart(eef_above, R_des, n_random=32, seed=7, iters=2500)
    print("MULTISTART_ABOVE", json.dumps({"ok": t0 is not None,
                                          "resid_mm": None if t0 is None else round(1000 * t0[2], 3),
                                          "ang_deg": None if t0 is None else round(t0[3], 4),
                                          "q": None if t0 is None else [round(float(v), 5) for v in t0[1]]}))
    out["multistart_above"] = {"ok": t0 is not None,
                               "resid_mm": None if t0 is None else 1000 * t0[2],
                               "ang_deg": None if t0 is None else t0[3]}
    if t0 is None:
        print("NO_IK_SEED even best-effort -> target above is kinematically unreachable")
    else:
        rig.joint_move(t0[1], n_steps=180)
        out["steps"].append(report("after_joint_move_to_above", eef_above))
        rig.goto(eef_above, n_steps=40, iters=25, grip=0.0, max_dq=0.08)
        out["steps"].append(report("above_converged", eef_above))

        # ---------- B. 5 mm 小步下降到 insert ----------
        z0 = eef_above[2]
        k = 0
        while z0 - 0.005 * (k + 1) > eef_insert[2] - 1e-9:
            k += 1
            z = max(z0 - 0.005 * k, eef_insert[2])
            way = np.array([eef_insert[0], eef_insert[1], z])
            rig.goto(way, n_steps=3, iters=25, grip=0.0, max_dq=0.03)
            if k % 2 == 0 or way[2] <= eef_insert[2] + 1e-9:
                out["steps"].append(report("descend_%03dmm" % round(1000 * (z0 - z)), way))
        rig.goto(eef_insert, n_steps=30, iters=30, grip=0.0, max_dq=0.03)
        out["steps"].append(report("insert_converged", eef_insert))

        # ---------- C. 再深入 1 cm（余量探测，不判成功） ----------
        deeper = eef_insert - np.array([0.0, 0.0, 0.010])
        rig.goto(deeper, n_steps=20, iters=25, grip=0.0, max_dq=0.03)
        out["steps"].append(report("deeper_10mm", deeper))

    # ---------- D. 纯运动学（60 随机种子） ----------
    base = mujoco.MjData(m)
    base.qpos[:] = np_(env.sim.data.qpos)[0]
    base.mocap_pos[:] = np_(env.sim.mj_data.mocap_pos)
    base.mocap_quat[:] = np_(env.sim.mj_data.mocap_quat)
    mujoco.mj_forward(m, base)

    def kin(goal, seed, iters=4000, lam=0.03, max_dq=0.15):
        d = mujoco.MjData(m)
        d.qpos[:] = base.qpos
        d.qpos[:ARM_JOINTS] = seed
        d.mocap_pos[:] = base.mocap_pos
        d.mocap_quat[:] = base.mocap_quat
        mujoco.mj_forward(m, d)
        for _ in range(iters):
            ep = goal - d.site_xpos[sid]
            er, _ = rot_err(d.site_xmat[sid].reshape(3, 3), R_des)
            jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, sid)
            J = np.vstack([jp[:, :ARM_JOINTS], 0.6 * jr[:, :ARM_JOINTS]])
            dx = np.concatenate([ep, 0.6 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), dx)
            d.qpos[:ARM_JOINTS] = np.clip(d.qpos[:ARM_JOINTS] + np.clip(dq, -max_dq, max_dq), lo, hi)
            mujoco.mj_forward(m, d)
        _, ang = rot_err(d.site_xmat[sid].reshape(3, 3), R_des)
        return float(np.linalg.norm(d.site_xpos[sid] - goal)), ang, d.qpos[:ARM_JOINTS].copy()

    rng = np.random.default_rng(0)
    seeds = [rig.d.qpos[:ARM_JOINTS].copy(),
             np.array([-1.5708, -1.5708, -1.5708, 3.1416, -1.5708, -0.7854]),
             np.array([-1.27, -2.48, -0.79, -1.86, 1.70, -1.29])]
    seeds += [rng.uniform(lo, hi) for _ in range(60)]
    kin_out = {}
    for name, goal in (("above", eef_above), ("insert", eef_insert)):
        best = None
        for s in seeds:
            e, a, q = kin(goal, s)
            if best is None or (e + 1e-3 * a) < (best[0] + 1e-3 * best[1]):
                best = (e, a, q)
        marg = np.minimum(best[2] - lo, hi - best[2])
        kin_out[name] = {"best_pos_err_mm": round(1000 * best[0], 4),
                         "best_ang_err_deg": round(best[1], 4),
                         "qpos": [round(float(v), 5) for v in best[2]],
                         "min_margin_rad": round(float(marg.min()), 5),
                         "min_margin_joint": arm_names[int(marg.argmin())]}
        print("KIN", name, json.dumps(kin_out[name]))
    out["kin"] = kin_out

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
