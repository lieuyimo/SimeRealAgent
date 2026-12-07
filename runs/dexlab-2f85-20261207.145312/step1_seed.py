#!/usr/bin/env python3
"""第 1 步补测：区分"够不到" vs "局部极小 / 伺服进不去奇异位形"。

上一测结果：
  * 纯运动学（60 随机种子，lam=0.03，4000 次）：above 与 insert 残差均为 0.000 mm / 0.000 deg
    → 目标位姿运动学上完全可达，不存在"够不到"。
  * 但 Rig.multistart 只给到 50.7 mm，且解出来 elbow≈0（臂伸直），
    goto 收敛到 above 残差 58 mm、insert 32 mm —— 这是**肘部奇异**局部极小。

本脚本做对照实验：
  A. 用"全局运动学最优解"做种子 → joint_move → goto，看伺服能不能压到亚毫米；
  B. 用上一测（multistart 的直肘解）做种子，复现 58 mm，作为对照；
  C. 从 above 到 insert 用关节空间插值（两端都用全局解），每 5 mm 报残差与限位余量。
"""
from __future__ import annotations

import json
import os
import sys

import mujoco
import numpy as np

RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUN)

from pipeline import Rig, np_, quat2mat, rot_err, ARM_JOINTS
from dex2f85.ur5e_2f85 import EEF_SITE

GRASP_Z = 0.097
DEVICE = os.environ.get("DEV", "cuda:0")
OUT = os.path.join(RUN, "results", "step1_seed.json")


def main():
    rig = Rig(theta_deg=0.0, device=DEVICE)
    env = rig.env
    env.reset(); rig.sync(); rig.set_grip(0.0)
    m = rig.m; sid = rig.site
    hinge = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == 3]
    arm = hinge[:ARM_JOINTS]
    lo = np.array([m.jnt_range[m.joint(n).id, 0] for n in arm])
    hi = np.array([m.jnt_range[m.joint(n).id, 1] for n in arm])

    target = np_(env.xhand_tube_insert_target_tube_pose_w)[0].copy()
    axis = quat2mat(target[3:] / np.linalg.norm(target[3:]))[:, 2]
    src = rig.tube_pose()
    grasp_src = src[:3] + quat2mat(src[3:] / np.linalg.norm(src[3:]))[:, 2] * GRASP_Z
    R_des = quat2mat(rig.grasp_quat)
    eef_insert = target[:3] + axis * GRASP_Z
    eef_above = eef_insert + np.array([0.0, 0.0, 0.10])

    base = mujoco.MjData(m)
    base.qpos[:] = np_(env.sim.data.qpos)[0]
    base.mocap_pos[:] = np_(env.sim.mj_data.mocap_pos)
    base.mocap_quat[:] = np_(env.sim.mj_data.mocap_quat)
    mujoco.mj_forward(m, base)

    def kin(goal, seed, iters=4000, lam=0.03, w_ori=0.6, max_dq=0.15):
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
            J = np.vstack([jp[:, :ARM_JOINTS], w_ori * jr[:, :ARM_JOINTS]])
            dx = np.concatenate([ep, w_ori * er])
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), dx)
            d.qpos[:ARM_JOINTS] = np.clip(d.qpos[:ARM_JOINTS] + np.clip(dq, -max_dq, max_dq), lo, hi)
            mujoco.mj_forward(m, d)
        _, ang = rot_err(d.site_xmat[sid].reshape(3, 3), R_des)
        return float(np.linalg.norm(d.site_xpos[sid] - goal)), ang, d.qpos[:ARM_JOINTS].copy()

    rng = np.random.default_rng(0)
    home = np.array([-1.5708, -1.5708, -1.5708, 3.1416, -1.5708, -0.7854])
    seeds = [home, np.array([-1.27, -2.48, -0.79, -1.86, 1.70, -1.29])]
    seeds += [rng.uniform(lo, hi) for _ in range(80)]

    def best_kin(goal, min_margin=0.10):
        best = None
        for s in seeds:
            e, a, q = kin(goal, s)
            marg = float(np.minimum(q - lo, hi - q).min())
            key = e + 1e-3 * a + (0.0 if marg >= min_margin else 1.0)
            if best is None or key < best[0]:
                best = (key, e, a, q, marg)
        return best

    def report(tag, goal):
        p, R = rig.eef()
        ep = float(np.linalg.norm(goal - p)); _, ang = rot_err(R, R_des)
        qa = rig.d.qpos[:ARM_JOINTS].copy()
        marg = np.minimum(qa - lo, hi - qa)
        row = {"tag": tag, "resid_pos_mm": round(1000 * ep, 3), "resid_ang_deg": round(ang, 4),
               "eef_pos": [round(float(v), 6) for v in p],
               "qpos": [round(float(v), 5) for v in qa],
               "min_margin_rad": round(float(marg.min()), 4),
               "min_margin_joint": arm[int(marg.argmin())],
               "n_at_limit": int((marg < 1e-3).sum())}
        print("REACH", json.dumps(row), flush=True)
        return row

    out = {"goals": {"grasp_src": grasp_src.tolist(), "above": eef_above.tolist(),
                     "insert": eef_insert.tolist()}, "runs": []}

    # --- A. 全局运动学最优解做种子 ---
    kA = best_kin(eef_above)
    print("KIN_ABOVE", json.dumps({"pos_mm": round(1000 * kA[1], 4), "ang_deg": round(kA[2], 4),
                                   "q": [round(float(v), 5) for v in kA[3]],
                                   "min_margin_rad": round(kA[4], 4)}), flush=True)
    rig.joint_move(kA[3], n_steps=200)
    out["runs"].append(report("A_joint_move_global_seed", eef_above))
    rig.goto(eef_above, n_steps=40, iters=30, grip=0.0, max_dq=0.06)
    out["runs"].append(report("A_goto_converged", eef_above))

    # --- C. 关节空间插值 above -> insert（两端都用运动学解） ---
    kI = best_kin(eef_insert)
    print("KIN_INSERT", json.dumps({"pos_mm": round(1000 * kI[1], 4), "ang_deg": round(kI[2], 4),
                                    "q": [round(float(v), 5) for v in kI[3]],
                                    "min_margin_rad": round(kI[4], 4)}), flush=True)
    q0 = kA[3].copy()
    for i in range(1, 21):
        q = q0 + (kI[3] - q0) * (i / 20.0)
        rig.joint_move(q, n_steps=12)
        way = eef_above + (eef_insert - eef_above) * (i / 20.0)
        out["runs"].append(report("C_interp_%02d" % i, way))
    rig.goto(eef_insert, n_steps=30, iters=30, grip=0.0, max_dq=0.04)
    out["runs"].append(report("C_insert_converged", eef_insert))

    # --- B. 对照：直肘局部极小种子 ---
    rig2 = Rig(theta_deg=0.0, device=DEVICE)
    rig2.env.reset(); rig2.sync(); rig2.set_grip(0.0)
    straight = np.array([-1.63243, -2.80403, 0.01488, 1.26794, -1.56013, 1.50904])
    rig2.joint_move(straight, n_steps=200)
    rig2.goto(eef_above, n_steps=40, iters=30, grip=0.0, max_dq=0.06)
    p, R = rig2.eef()
    eB = float(np.linalg.norm(eef_above - p)); _, aB = rot_err(R, R_des)
    print("REACH", json.dumps({"tag": "B_straight_elbow_seed", "resid_pos_mm": round(1000 * eB, 3),
                               "resid_ang_deg": round(aB, 4),
                               "qpos": [round(float(v), 5) for v in rig2.d.qpos[:ARM_JOINTS]]}))
    out["runs"].append({"tag": "B_straight_elbow_seed", "resid_pos_mm": 1000 * eB,
                        "resid_ang_deg": aB})

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
