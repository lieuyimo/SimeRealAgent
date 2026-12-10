"""Shadow front view at the OFFICIAL dataset resolution (640x480) vs the task cfg (320x240).

The Guideline lists the ABPP-Shadow-Tube-Insert RGB streams as 640x480, but the sim
task cfg declares 320x240. Declaring the sensors at the official resolution is a
sensor-declaration adaptation (interface layer), not a method change. This probe
measures whether the rack then subtends enough pixels for the frozen blue mask to fire.
"""
import os, sys, math
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, mujoco
REPO = "/data/webar_check05/DexBioLab"; sys.path.insert(0, REPO)
sys.path.insert(0, "/data/webar_check05/p1_run/src")
import src.tasks  # noqa
from webar_agent.rgbd_detector import segment_rack_blue_mask, _connected_components
from webar_agent.scorer import hole_world_pos
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv

GAP = 0.036
Z_BAND = (0.002, 0.085); XY_BOUNDS = ((-0.48, 0.32), (-0.98, -0.42))
def _np(x): return np.asarray(x.cpu() if hasattr(x, "cpu") else x, dtype=float)

def probe(w, h):
    cfg = load_env_cfg("Shadow-Tube-Insert", play=True); cfg.scene.num_envs = 1
    n = 0
    for s in cfg.scene.sensors:
        if "cam" in getattr(s, "name", "").lower():
            s.width, s.height = w, h; n += 1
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
            hh = hole_world_pos(sp, rm, r_, c_, gap=GAP)
            v = Rc.T @ (hh - cp); z = -v[2]
            uv.append((fx*v[0]/z + cx, -fy*v[1]/z + cy, z))
    uv = np.asarray(uv)
    u0 = max(0, int(np.floor(uv[:,0].min()))); v0 = max(0, int(np.floor(uv[:,1].min())))
    u1 = min(W, int(np.ceil(uv[:,0].max()))); v1 = min(H, int(np.ceil(uv[:,1].max())))
    mask = segment_rack_blue_mask(rgb)
    _, comps = _connected_components(mask, min_area=40)
    inside = int(mask[v0:v1, u0:u1].sum()) if (u1>u0 and v1>v0) else 0
    total = int(mask.sum())
    print(f"\n=== Shadow declared {w}x{h} (sensors patched: {n}) -> rendered {W}x{H}, fx={fx:.1f} ===")
    print(f"  rack pixel bbox: u[{u0},{u1}] v[{v0},{v1}] = {u1-u0}x{v1-v0} px ({(u1-u0)*(v1-v0)} px area)")
    print(f"  blue mask total {total} px; INSIDE rack bbox {inside} px ({100*inside/max(total,1):.1f}%)")
    print(f"  components(>=40px): {len(comps)}")
    if u1>u0 and v1>v0:
        reg = rgb[v0:v1, u0:u1].reshape(-1,3).astype(float)
        print(f"  mean RGB in bbox: {np.round(reg.mean(axis=0),1)}  blue-ish: {100*float(((reg[:,2]>reg[:,0]+12)&(reg[:,2]>reg[:,1]+5)).mean()):.1f}%")
    # gate survival (world-frame gates are still XHand-specific; reported separately)
    n_s = n_d = n_z = n_all = 0
    for _cid, x0_, y0_, x1_, y1_ in comps:
        for vv in range(max(0,y0_), min(H,y1_), 2):
            for uu in range(max(0,x0_), min(W,x1_), 2):
                if not mask[vv,uu]: continue
                n_s += 1
                dv = Rc @ np.array([(uu-cx)/fx, -(vv-cy)/fy, -1.0]); dv /= np.linalg.norm(dv)
                dist = mujoco.mj_ray(m, sh, cp, dv, None, 1, -1, None)
                if dist is None or not (0.0 < dist < 10.0): continue
                n_d += 1
                p = cp + dist*dv
                z_ok = Z_BAND[0] <= p[2] <= Z_BAND[1]
                xy_ok = (XY_BOUNDS[0][0] <= p[0] <= XY_BOUNDS[0][1]) and (XY_BOUNDS[1][0] <= p[1] <= XY_BOUNDS[1][1])
                if z_ok: n_z += 1
                if z_ok and xy_ok: n_all += 1
    print(f"  sampled {n_s} px -> depth ok {n_d} -> pass z_band {n_z} -> pass ALL {n_all}")
    print(f"  rack site world {np.round(sp,3)} (XHand gates: z REJECT, xy REJECT)")
    del env; torch.cuda.empty_cache()

probe(320, 240)
probe(640, 480)
