"""Does the blue mask fire on the RACK in each domain?

Project the 10 hole centres into the front image, take their pixel bbox, and count
blue-mask pixels inside it versus outside. Also report the mean RGB of the rack
region so the colour thresholds can be compared against the Shadow render.
"""
import os, sys, math
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, mujoco
REPO = "/data/webar_check05/DexBioLab"; sys.path.insert(0, REPO)
sys.path.insert(0, "/data/webar_check05/p1_run/src")
import src.tasks  # noqa
from webar_agent.rgbd_detector import segment_rack_blue_mask
from webar_agent.scorer import hole_world_pos
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv

GAP = 0.036
def _np(x): return np.asarray(x.cpu() if hasattr(x, "cpu") else x, dtype=float)

def probe(task):
    cfg = load_env_cfg(task, play=True); cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.reset()
    sim = env.sim; m, sh = sim.mj_model, sim.mj_data
    front = [v for k, v in env.scene._sensors.items() if "front" in k][0]
    ci = [i for i in range(m.ncam) if m.camera(i).name == "gs_front_cam_rgb"][0]
    sid = [i for i in range(m.nsite) if "centrifuge_10slot-50ml" in m.site(i).name][0]
    zero = torch.zeros((1,)+env.single_action_space.shape, dtype=torch.float32, device=env.device)
    env.step(zero); front._invalidate_cache()
    sh.qpos[:] = _np(sim.data.qpos[0]); sh.mocap_pos[:] = _np(sim.data.mocap_pos[0]); sh.mocap_quat[:] = _np(sim.data.mocap_quat[0])
    cq = _np(sim.model.cam_quat); m.cam_quat[:] = cq[0] if cq.ndim == 3 else cq
    mujoco.mj_forward(m, sh)
    rgb = front._compute_data().rgb[0].detach().cpu().numpy()
    H, W = rgb.shape[:2]
    K = np.asarray(m.cam_intrinsic[ci], dtype=float)
    if K[0] <= 1.0:
        f = (H/2)/math.tan(math.radians(float(m.cam_fovy[ci]))/2); K = np.array([f,f,W/2,H/2])
    fx, fy, cx, cy = K
    cp = sh.cam_xpos.reshape(-1,3)[ci].copy(); Rc = sh.cam_xmat.reshape(-1,9)[ci].reshape(3,3).copy()
    sp = sh.site_xpos.reshape(-1,3)[sid].copy(); rm = sh.site_xmat.reshape(-1,9)[sid].reshape(3,3).copy()

    uv = []
    for r_ in range(5):
        for c_ in range(2):
            h = hole_world_pos(sp, rm, r_, c_, gap=GAP)
            v = Rc.T @ (h - cp); z = -v[2]
            uv.append((fx*v[0]/z + cx, -fy*v[1]/z + cy, z))
    uv = np.asarray(uv)
    u0, v0 = np.floor(uv[:,0].min()).astype(int), np.floor(uv[:,1].min()).astype(int)
    u1, v1 = np.ceil(uv[:,0].max()).astype(int), np.ceil(uv[:,1].max()).astype(int)
    u0, v0 = max(0,u0), max(0,v0); u1, v1 = min(W,u1), min(H,v1)
    mask = segment_rack_blue_mask(rgb)
    inside = int(mask[v0:v1, u0:u1].sum()) if (u1>u0 and v1>v0) else 0
    total = int(mask.sum())
    print(f"\n=== {task} ===  {W}x{H}")
    print(f"  rack pixel bbox: u[{u0},{u1}] v[{v0},{v1}]  -> {u1-u0}x{v1-v0} px = {(u1-u0)*(v1-v0)} px area")
    print(f"  blue mask total {total} px; inside rack bbox {inside} px ({100*inside/max(total,1):.1f}%)")
    if u1>u0 and v1>v0:
        reg = rgb[v0:v1, u0:u1].reshape(-1,3).astype(float)
        print(f"  mean RGB in rack bbox: {np.round(reg.mean(axis=0),1)}  "
              f"blue-ish frac (b>r+12 & b>g+5): {100*float(((reg[:,2]>reg[:,0]+12)&(reg[:,2]>reg[:,1]+5)).mean()):.1f}%")
    print(f"  depth of holes: {uv[:,2].min():.3f}-{uv[:,2].max():.3f} m")
    print(f"  rack site world: {np.round(sp,3)}")
    del env; torch.cuda.empty_cache()

probe("XHand-Tube-Insert")
probe("Shadow-Tube-Insert")
