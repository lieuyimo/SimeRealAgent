"""Aim the Shadow wrist CAMERA at the rack by solving IK on the hand site.

The camera is rigidly mounted on the hand, so the camera offset in the hand frame is
constant. Measure it once, invert it to get the hand pose that puts the camera at a
desired pose looking at the rack centre, then solve IK for the hand.
Objective is the angle between the camera forward axis and the direction to the rack.
"""
import os, sys, math
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, mujoco
from scipy.spatial.transform import Rotation as Rot
REPO = "/data/webar_check05/DexBioLab"; sys.path.insert(0, REPO)
import src.tasks  # noqa
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
import imageio.v2 as imageio

cfg = load_env_cfg("Shadow-Tube-Insert", play=True); cfg.scene.num_envs = 1
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.reset()
m = env.sim.mj_model; d = env.sim.mj_data
wrist_cam = [v for k, v in env.scene._sensors.items() if "wrist" in k][0]
ci_wrist = [i for i in range(m.ncam) if m.camera(i).name == "robot/wrist_cam"][0]
arm_jnts = [j for j in range(m.njnt) if m.jnt_type[j] == 3][:6]
arm_qadr = [int(m.jnt_qposadr[j]) for j in arm_jnts]
arm_dofadr = [int(m.jnt_dofadr[j]) for j in arm_jnts]
zero = torch.zeros((1,)+env.single_action_space.shape, dtype=torch.float32, device=env.device)

def _np(x): return np.asarray(x.cpu() if hasattr(x,"cpu") else x, float)
q_init = np.array([q for q in _np(env.sim.data.qpos[0])], float)[arm_qadr].copy()

def sync_shadow():
    """The numpy mj_data is a STALE shadow copy; it must be re-synced before mj_forward."""
    d.qpos[:] = _np(env.sim.data.qpos[0])
    d.qvel[:] = _np(env.sim.data.qvel[0])
    d.mocap_pos[:] = _np(env.sim.data.mocap_pos[0])
    d.mocap_quat[:] = _np(env.sim.data.mocap_quat[0])
    mujoco.mj_forward(m, d)

def set_arm(v):
    for i,a in enumerate(arm_qadr): env.sim.data.qpos[0,a] = float(v[i])
    env.sim.data.qvel[0,:] = 0.0
    for i in range(6): env.sim.data.ctrl[0,i] = float(v[i])
    env.sim.forward()
    sync_shadow()

def cam_pose():
    sync_shadow()
    return _np(d.cam_xpos).reshape(-1,3)[ci_wrist].copy(), _np(d.cam_xmat).reshape(-1,9)[ci_wrist].reshape(3,3).copy()

# find a site on the hand (IK target)
cand = [m.site(i).name for i in range(m.nsite) if any(t in m.site(i).name.lower() for t in ("palm","attach","tool","tcp"))]
print("site candidates:", cand[:6])
attach_sid = m.site("robot/attachment_site").id
print("attach_sid:", m.site(attach_sid).name if attach_sid is not None else None)

# rack centre from the site
sid2 = [i for i in range(m.nsite) if m.site(i).name == "centrifuge_10slot_2/centrifuge_10slot-50ml"][0]
mujoco.mj_forward(m, d)
sp = _np(d.site_xpos).reshape(-1,3)[sid2].copy()
sm = _np(d.site_xmat).reshape(-1,9)[sid2].reshape(3,3)
GAP=0.036
holes = np.array([sp + r_*GAP*sm[:,1] + c_*GAP*sm[:,0] for r_ in range(5) for c_ in range(2)])
rack_c = holes.mean(axis=0)
print("rack centre:", np.round(rack_c,3))

set_arm(q_init)
P_c, R_c = cam_pose(); P_p = _np(d.site_xpos).reshape(-1,3)[attach_sid].copy(); R_p = _np(d.site_xmat).reshape(-1,9)[attach_sid].reshape(3,3).copy()
fwd = -R_c[:,2]
to_rack = (rack_c - P_c); to_rack/=np.linalg.norm(to_rack)
print(f"init: cam at {np.round(P_c,3)} dist={np.linalg.norm(rack_c-P_c):.3f} m  "
      f"fwd·to_rack={float(fwd@to_rack):+.3f}  angle={math.degrees(math.acos(np.clip(fwd@to_rack,-1,1))):.1f} deg")

# camera pose in the hand frame (constant)
T_pc = np.eye(4); T_pc[:3,:3] = R_p.T@R_c; T_pc[:3,3] = R_p.T@(P_c-P_p)
R_pc = T_pc[:3,:3]; t_pc = T_pc[:3,3]

def ik(tp, r_des, iters=200):
    q = np.array([float(_np(env.sim.data.qpos[0])[a]) for a in arm_qadr])
    jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_forward(m, d)
        p0 = _np(d.site_xpos).reshape(-1,3)[attach_sid]; r0 = _np(d.site_xmat).reshape(-1,9)[attach_sid].reshape(3,3)
        ep = np.asarray(tp,float)-p0
        if np.linalg.norm(ep) < 2e-3: break
        mujoco.mj_jacSite(m, d, jacp, jacr, attach_sid)
        jp = jacp[:, arm_dofadr]; jr = jacr[:, arm_dofadr]
        er = Rot.from_matrix(np.asarray(r_des,float) @ r0.T).as_rotvec()
        J = np.vstack([jp, 0.15*jr]); err = np.concatenate([ep, 0.15*er])
        dq = J.T @ np.linalg.solve(J@J.T + 0.03*np.eye(6), err)
        q = np.clip(q + np.clip(dq, -0.08, 0.08), -3.2, 3.2)
        for i,a in enumerate(arm_qadr): env.sim.data.qpos[0,a] = q[i]
    set_arm(q); return q

best = None
P_c0 = P_c.copy()           # keep the camera where it already is; only re-aim it
for dz in (0.0, 0.06, 0.12, 0.18):
    for dxy in ((0.0,0.0), (0.05,-0.05), (-0.05,-0.05), (0.0,-0.08)):
        Pc = P_c0 + np.array([dxy[0], dxy[1], dz])
        fwd = (rack_c - Pc); fwd /= np.linalg.norm(fwd)
        zc = -fwd
        up = np.array([0,0,1.0]); xc = np.cross(up, zc); xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        Rc = np.stack([xc, yc, zc], axis=1)
        Rp = Rc @ R_pc.T; Pp = Pc - Rp @ t_pc
        q = ik(Pp, Rp)
        P2, R2 = cam_pose(); f2 = -R2[:,2]; v = rack_c - P2; d2 = np.linalg.norm(v); v /= d2
        ang = math.degrees(math.acos(np.clip(f2@v, -1, 1)))
        print(f"dz={dz:.2f} dxy=({dxy[0]:+.2f},{dxy[1]:+.2f}) -> dist={d2:.3f} m angle={ang:5.1f} deg q={np.round(q,2)}")
        if best is None or ang < best[0]: best = (ang, q.copy(), dz, dxy, d2)
print(f"\nBEST angle={best[0]:.1f} deg  dist={best[4]:.3f} m  (dz {best[2]} dxy {best[3]})")
set_arm(best[1])
env.step(zero); wrist_cam._invalidate_cache()
img = env.obs_buf["gs_wrist_cam_rgb"][0].detach().cpu().numpy()
imageio.imwrite("/tmp/shadow_aimed_wrist.png", img)
print("saved /tmp/shadow_aimed_wrist.png  q =", [round(float(x),6) for x in best[1]])
