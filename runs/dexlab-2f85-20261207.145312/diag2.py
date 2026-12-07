import os, sys, math
RUN = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, RUN)
import numpy as np, mujoco
from mjlab.envs import ManagerBasedRlEnv
from dex2f85.task_2f85 import make_ur5e_2f85_tube_insert_env_cfg
from dex2f85.ur5e_2f85 import EEF_SITE
def np_(x): return np.array(x.detach().cpu().numpy() if hasattr(x,"detach") else x, dtype=float)
cfg = make_ur5e_2f85_tube_insert_env_cfg(); cfg.terminations.pop("success")
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.reset()
m = env.sim.mj_model; sid = m.site("robot/"+EEF_SITE).id
base = mujoco.MjData(m)
base.qpos[:] = np_(env.sim.mj_data.qpos); base.mocap_pos[:] = np_(env.sim.mj_data.mocap_pos); base.mocap_quat[:] = np_(env.sim.mj_data.mocap_quat)
mujoco.mj_forward(m, base)

def quat2mat(qq):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, qq/np.linalg.norm(qq)); return R.reshape(3,3)

def solve(target, tq, seed, w_ori=0.5, iters=900, lam=0.03):
    d = mujoco.MjData(m); d.qpos[:] = base.qpos; d.qpos[:6] = seed; d.mocap_pos[:] = base.mocap_pos; d.mocap_quat[:] = base.mocap_quat
    mujoco.mj_forward(m, d)
    Rt = quat2mat(tq)
    for it in range(iters):
        p = d.site_xpos[sid].copy(); R = d.site_xmat[sid].reshape(3,3)
        ep = target - p
        Re = Rt @ R.T; qe = np.zeros(4); mujoco.mju_mat2Quat(qe, Re.reshape(9))
        if qe[0] < 0: qe = -qe
        ang = 2*math.acos(min(1.0,qe[0])); s = math.sqrt(max(1e-12,1-qe[0]**2)); er = qe[1:]*ang/s
        jp = np.zeros((3,m.nv)); jr = np.zeros((3,m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.vstack([jp[:,:6], w_ori*jr[:,:6]]); dx = np.concatenate([ep, w_ori*er])
        dq = J.T @ np.linalg.solve(J@J.T + lam**2*np.eye(6), dx)
        d.qpos[:6] = np.clip(d.qpos[:6] + np.clip(dq,-0.1,0.1), m.jnt_range[:6,0], m.jnt_range[:6,1])
        mujoco.mj_forward(m,d)
    R = d.site_xmat[sid].reshape(3,3); Re = Rt@R.T; qe=np.zeros(4); mujoco.mju_mat2Quat(qe, Re.reshape(9))
    return np.linalg.norm(d.site_xpos[sid]-target), math.degrees(2*math.acos(min(1.,abs(qe[0])))), d.qpos[:6].copy()

rng = np.random.default_rng(0)
seeds = [np.array([-1.5708,-1.5708,-1.5708, 3.1416,-1.5708,-0.7854]),
         np.array([-1.5708,-1.2,-2.0, 1.5,-1.57, 0.0]),
         np.array([-1.57,-2.0,-1.2, 1.57,-1.57, 0.0])] + [rng.uniform(-3,3,6) for _ in range(10)]
targets = {"tip":np.array([0.117,-0.71294,0.1025])}
def q_roll(axis_name, th):
    # R = Rx(pi+th) when closing along x; rotate about tool z by 90deg when closing along y
    base_q = np.array([-math.sin(th/2), math.cos(th/2), 0.0, 0.0])
    if axis_name=="x": return base_q
    r90 = np.array([math.cos(math.pi/4), 0,0, math.sin(math.pi/4)])
    w1,x1,y1,z1 = base_q; w2,x2,y2,z2 = r90
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
for thdeg in [0,15,25,35,45]:
    for roll in ["x","y"]:
        q = q_roll(roll, math.radians(thdeg))
        best=(9,0,None)
        for s in seeds:
            e,a,qp = solve(targets["tip"], q, s)
            if e+a/100 < best[0]+best[1]/100: best=(e,a,qp)
        print(f"theta={thdeg:3d} closing={'world x' if roll=='x' else 'world y'}  best_err={1000*best[0]:7.2f} mm  ori={best[1]:6.2f} deg  qpos={np.round(best[2],2)}")
