"""Decisive test: is the wrist-view failure caused by the CAMERA MOUNT QUAT?

Chain established by code reading:
  - CameraSensor._is_wrapping_existing = (camera_name is not None). Both tasks wrap
    'robot/wrist_cam', so sensor cfg pos/quat/parent_body are DEAD parameters.
  - Effective extrinsics come from the ROBOT MJCF:
      XHand: task spec_fn overrides wrist_cam with a measured D405 eye-in-hand calibration.
      Shadow: factory camera on hand:rh_palm, quat forward = (0.349,-0.574,0.741) in the
              palm frame -> 48 deg above the tool axis, 59 deg off to the side.
This probe does NOT move the arm. It only patches the mount quat (model constant) to
re-aim the existing camera at the rack centre, then renders. If the rack appears,
the root cause is the mount, and the fix is a calibration-layer quat override.
"""
import os, sys, math
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, mujoco
REPO = "/data/webar_check05/DexBioLab"; sys.path.insert(0, REPO)
import src.tasks  # noqa
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
import imageio.v2 as imageio

cfg = load_env_cfg("Shadow-Tube-Insert", play=True); cfg.scene.num_envs = 1
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.reset()
sim = env.sim
m, d = sim.mj_model, sim.mj_data
wrist_cam = [v for k, v in env.scene._sensors.items() if "wrist" in k][0]
ci = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "robot/wrist_cam")
zero = torch.zeros((1,)+env.single_action_space.shape, dtype=torch.float32, device=env.device)

def _np(x): return np.asarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x, float)
def sync():
    d.qpos[:]=_np(sim.data.qpos[0]); d.qvel[:]=_np(sim.data.qvel[0])
    d.mocap_pos[:]=_np(sim.data.mocap_pos[0]); d.mocap_quat[:]=_np(sim.data.mocap_quat[0])
    mujoco.mj_forward(m, d)
def render(tag):
    env.step(zero); wrist_cam._invalidate_cache(); env.step(zero)
    img = env.obs_buf["gs_wrist_cam_rgb"][0].detach().cpu().numpy()
    imageio.imwrite(f"/tmp/mount_{tag}.png", img)
    f = img.astype(np.float32)/255.0; r,g,b = f[...,0],f[...,1],f[...,2]
    blue = float(((b>0.35)&(b>r+0.12)&(b>g+0.05)).mean())
    print(f"[{tag}] mean={img.mean():.1f} blue={blue:.4f} -> /tmp/mount_{tag}.png")
    return img

def R2q(R):
    t = np.trace(R)
    if t > 0: s = math.sqrt(t+1)*2; return np.array([s/4, (R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s])
    i = int(np.argmax(np.diag(R)))
    if i==0: s=math.sqrt(1+R[0,0]-R[1,1]-R[2,2])*2; q=np.array([(R[2,1]-R[1,2])/s, s/4, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s])
    elif i==1: s=math.sqrt(1+R[1,1]-R[0,0]-R[2,2])*2; q=np.array([(R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, s/4, (R[1,2]+R[2,1])/s])
    else: s=math.sqrt(1+R[2,2]-R[0,0]-R[1,1])*2; q=np.array([(R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, s/4])
    return q/np.linalg.norm(q)

sync()
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "centrifuge_10slot_2/centrifuge_10slot-50ml")
GAP=0.036
sp = d.site_xpos[sid].copy(); sm = d.site_xmat[sid].reshape(3,3)
holes = np.array([sp + r_*GAP*sm[:,1] + c_*GAP*sm[:,0] for r_ in range(5) for c_ in range(2)])
rack_c = holes.mean(axis=0)
bi = int(m.cam_bodyid[ci])
P_palm = d.xpos[bi].copy(); R_palm = d.xmat[bi].reshape(3,3).copy()
P_c = d.cam_xpos[ci].copy()
print(f"palm body '{m.body(bi).name}' at {np.round(P_palm,3)}; cam at {np.round(P_c,3)}")
print(f"rack centre {np.round(rack_c,3)}, dist={np.linalg.norm(rack_c-P_c):.3f} m")

render("factory")

# desired camera rotation in WORLD: look at rack centre, up=+z
fwd = rack_c - P_c; fwd /= np.linalg.norm(fwd)
zc = -fwd
up = np.array([0,0,1.0]); xc = np.cross(up, zc); xc /= np.linalg.norm(xc); yc = np.cross(zc, xc)
R_world = np.stack([xc, yc, zc], axis=1)
q_local = R2q(R_palm.T @ R_world)
print(f"re-aim quat in palm frame: {np.round(q_local,6)}")

# patch BOTH models (numpy shadow for measurement, mjwarp for rendering)
m.cam_quat[ci] = q_local
print("sim.model.cam_quat shape:", tuple(sim.model.cam_quat.shape))
sim.model.cam_quat[:, ci] = torch.tensor(q_local, dtype=sim.model.cam_quat.dtype, device=sim.model.cam_quat.device)
sync()
P_c2 = d.cam_xpos[ci].copy(); f2 = -d.cam_xmat[ci].reshape(3,3)[:,2]
v = rack_c-P_c2; v/=np.linalg.norm(v)
print(f"after patch: cam at {np.round(P_c2,3)}, aim angle to rack = {math.degrees(math.acos(np.clip(f2@v,-1,1))):.2f} deg")

img = render("reaimed")
# project the 10 hole centres into pixels to check in-frame with the patched mount
K = np.zeros((3,3)); H,W = img.shape[0], img.shape[1]
fovy = m.cam_fovy[ci]; K[0,0]=K[1,1]=(H/2)/math.tan(math.radians(fovy)/2); K[0,2]=W/2; K[1,2]=H/2
R_c = d.cam_xmat[ci].reshape(3,3); T_c = d.cam_xpos[ci]
uv = []
for h in holes:
    p = K @ (R_c.T @ (h - T_c)); z = p[2]
    uv.append((p[0]/z, p[1]/z) if z > 0 else (float("nan"),)*2)
inframe = sum(1 for u,v_ in uv if (u==u) and 0<=u<W and 0<=v_<H)
print(f"hole centres in frame: {inframe}/10  pixels={[(round(u),round(v_)) for u,v_ in uv]}")
