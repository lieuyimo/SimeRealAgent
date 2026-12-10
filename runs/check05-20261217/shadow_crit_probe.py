"""Per-criterion pass rate of segment_rack_blue_mask inside the rack bbox, both domains."""
import os, sys, math
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, mujoco
REPO = "/data/webar_check05/DexBioLab"; sys.path.insert(0, REPO)
sys.path.insert(0, "/data/webar_check05/p1_run/src")
import src.tasks  # noqa
from webar_agent.scorer import hole_world_pos
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv

GAP = 0.036
def _np(x): return np.asarray(x.cpu() if hasattr(x, "cpu") else x, dtype=float)

def probe(task, w=None, h=None):
    cfg = load_env_cfg(task, play=True); cfg.scene.num_envs = 1
    if w:
        for s in cfg.scene.sensors:
            if "cam" in getattr(s, "name", "").lower(): s.width, s.height = w, h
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
            uv.append((fx*v[0]/z + cx, -fy*v[1]/z + cy))
    uv = np.asarray(uv)
    u0 = max(0,int(np.floor(uv[:,0].min()))); v0 = max(0,int(np.floor(uv[:,1].min())))
    u1 = min(W,int(np.ceil(uv[:,0].max()))); v1 = min(H,int(np.ceil(uv[:,1].max())))
    reg = rgb[v0:v1, u0:u1].reshape(-1,3).astype(np.int16)
    r, g, b = reg[:,0], reg[:,1], reg[:,2]
    crit = {
        "b >= 70":        b >= 70,
        "b - r > 28":     (b - r) > 28,
        "b - g > 12":     (b - g) > 12,
        "r < 115":        r < 115,
        "g < 155":        g < 155,
    }
    allc = np.ones(len(reg), bool)
    for k in crit: allc &= crit[k]
    tag = f"{task}" + (f" @{w}x{h}" if w else "")
    print(f"\n=== {tag} ===  bbox {u1-u0}x{v1-v0} = {len(reg)} px")
    print(f"  RGB median {np.median(reg,axis=0).astype(int).tolist()}  "
          f"r p10/p90 {int(np.percentile(r,10))}/{int(np.percentile(r,90))}  "
          f"g p10/p90 {int(np.percentile(g,10))}/{int(np.percentile(g,90))}")
    for k, v in crit.items():
        print(f"  {k:12s} pass {100*float(v.mean()):5.1f}%")
    print(f"  ALL 5       pass {100*float(allc.mean()):5.1f}%   -> {int(allc.sum())} px")
    del env; torch.cuda.empty_cache()

probe("XHand-Tube-Insert")
probe("Shadow-Tube-Insert")
probe("Shadow-Tube-Insert", 640, 480)
