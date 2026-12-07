import os, sys, math
RUN = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, RUN)
import numpy as np, mujoco, torch
from mjlab.envs import ManagerBasedRlEnv
from dex2f85.task_2f85 import make_ur5e_2f85_tube_insert_env_cfg
from dex2f85.ur5e_2f85 import EEF_SITE
def np_(x): return np.array(x.detach().cpu().numpy() if hasattr(x,"detach") else x, dtype=float)
cfg = make_ur5e_2f85_tube_insert_env_cfg(); cfg.terminations.pop("success")
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.reset()
m = env.sim.mj_model; sid = m.site("robot/"+EEF_SITE).id
q = np.zeros(4); mujoco.mju_mat2Quat(q, np_(env.sim.data.site_xmat)[0,sid].reshape(9))
target = np.array([0.117, -0.71294, 0.10246]); tq = np.array([0,1,0,0], float)
grip = next(i for i in range(m.nu) if m.actuator(i).name.endswith("fingers_actuator"))
env.sim.data.ctrl[:, grip] = 0.0
a = torch.zeros(1,7, device=env.device)
a[0,:3] = torch.as_tensor(target, dtype=torch.float32); a[0,3:] = torch.as_tensor(tq, dtype=torch.float32)
for i in range(1, 301):
    env.step(a)
    if i % 25 == 0 or i < 6:
        p = np_(env.sim.data.site_xpos)[0,sid]
        print(f"step {i:4d} pos={np.round(p,4)} err={np.round(1000*(p-target),2)} mm  qpos={np.round(np_(env.sim.data.qpos)[0,:6],3)}")
qpos = np_(env.sim.data.qpos)[0]
print("joint limits:", m.jnt_range[:6])
print("ctrl:", np.round(np_(env.sim.data.ctrl)[0],3))
print("actuator_force:", np.round(np_(env.sim.data.actuator_force)[0],2))
print("\n-- CPU kinematic DLS from current qpos --")
d = mujoco.MjData(m); d.qpos[:] = qpos; mujoco.mj_forward(m,d)
def quat2mat(qq):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, qq/np.linalg.norm(qq)); return R.reshape(3,3)
Rt = quat2mat(tq)
for it in range(3000):
    p = d.site_xpos[sid].copy(); R = d.site_xmat[sid].reshape(3,3)
    ep = target - p
    # orientation error
    Re = Rt @ R.T
    qe = np.zeros(4); mujoco.mju_mat2Quat(qe, Re.reshape(9))
    if qe[0] < 0: qe = -qe
    ang = 2*math.acos(min(1.0,qe[0])); s = math.sqrt(max(1e-12, 1-qe[0]**2))
    er = qe[1:]*ang/s
    jp = np.zeros((3,m.nv)); jr = np.zeros((3,m.nv))
    mujoco.mj_jacSite(m, d, jp, jr, sid)
    J = np.vstack([jp[:, :6], jr[:, :6]])
    dx = np.concatenate([ep, 0.5*er])
    dq = J.T @ np.linalg.solve(J@J.T + 0.03**2*np.eye(6), dx)
    d.qpos[:6] += np.clip(dq, -0.05, 0.05); mujoco.mj_forward(m,d)
    if it % 500 == 0:
        print(f"  it {it:4d} err={np.round(1000*(d.site_xpos[sid]-target),2)} mm")
print("final kinematic err mm:", np.round(1000*(d.site_xpos[sid]-target),2), "qpos", np.round(d.qpos[:6],3))
print("limits hit:", np.round(d.qpos[:6]-m.jnt_range[:6,0],3), np.round(m.jnt_range[:6,1]-d.qpos[:6],3))
