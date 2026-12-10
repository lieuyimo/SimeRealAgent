"""Why does the front-view cloud extraction return nothing in the Shadow domain?

Instrument extract_target_rack_cloud gate by gate on the FRONT view (static camera),
for Shadow and XHand, and report how many candidate points survive each gate.
Gates, in order: blue mask -> components >=40 px -> valid ray depth -> world-space
z_band / xy_bounds -> >=12 points -> clusters.
"""
import os, sys, math
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, mujoco
REPO = "/data/webar_check05/DexBioLab"; sys.path.insert(0, REPO)
sys.path.insert(0, "/data/webar_check05/p1_run/src")
import src.tasks  # noqa
from webar_agent.rgbd_detector import segment_rack_blue_mask, _connected_components
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv

Z_BAND = (0.002, 0.085)
XY_BOUNDS = ((-0.48, 0.32), (-0.98, -0.42))

def _np(x): return np.asarray(x.cpu() if hasattr(x, "cpu") else x, dtype=float)

def probe(task):
    cfg = load_env_cfg(task, play=True); cfg.scene.num_envs = 1
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); env.reset()
    sim = env.sim; m, sh = sim.mj_model, sim.mj_data
    front = [v for k, v in env.scene._sensors.items() if "front" in k][0]
    ci = [i for i in range(m.ncam) if m.camera(i).name == "gs_front_cam_rgb"][0]
    zero = torch.zeros((1,)+env.single_action_space.shape, dtype=torch.float32, device=env.device)
    env.step(zero); front._invalidate_cache()
    sh.qpos[:] = _np(sim.data.qpos[0]); sh.mocap_pos[:] = _np(sim.data.mocap_pos[0]); sh.mocap_quat[:] = _np(sim.data.mocap_quat[0])
    cq = _np(sim.model.cam_quat); m.cam_quat[:] = cq[0] if cq.ndim == 3 else cq
    mujoco.mj_forward(m, sh)
    rgb = front._compute_data().rgb[0].detach().cpu().numpy()
    H, W = rgb.shape[:2]
    K = np.asarray(m.cam_intrinsic[ci], dtype=float)
    if K[0] <= 1.0:
        f = (H/2)/math.tan(math.radians(float(m.cam_fovy[ci]))/2)
        K = np.array([f, f, W/2, H/2])
    cp = sh.cam_xpos.reshape(-1,3)[ci].copy(); Rc = sh.cam_xmat.reshape(-1,9)[ci].reshape(3,3).copy()
    fx, fy, cx, cy = K

    mask = segment_rack_blue_mask(rgb)
    _, comps = _connected_components(mask, min_area=40)
    print(f"\n=== {task} ===  image {W}x{H}  fx={fx:.1f}")
    print(f"  blue mask px: {int(mask.sum())}   components(>=40px): {len(comps)}")

    n_mask = n_depth_ok = n_z_ok = n_xy_ok = n_all = 0
    pts = []
    for _cid, x0, y0, x1, y1 in comps:
        for v in range(max(0,y0), min(H,y1), 2):
            for u in range(max(0,x0), min(W,x1), 2):
                if not mask[v,u]: continue
                n_mask += 1
                dv = Rc @ np.array([(u-cx)/fx, -(v-cy)/fy, -1.0]); dv /= np.linalg.norm(dv)
                dist = mujoco.mj_ray(m, sh, cp, dv, None, 1, -1, None)
                if dist is None or not (0.0 < dist < 10.0): continue
                n_depth_ok += 1
                p = cp + dist*dv
                z_ok = Z_BAND[0] <= p[2] <= Z_BAND[1]
                xy_ok = (XY_BOUNDS[0][0] <= p[0] <= XY_BOUNDS[0][1]) and (XY_BOUNDS[1][0] <= p[1] <= XY_BOUNDS[1][1])
                if z_ok: n_z_ok += 1
                if xy_ok: n_xy_ok += 1
                if z_ok and xy_ok: n_all += 1
                pts.append(p)
    print(f"  sampled blue px (stride 2): {n_mask}")
    print(f"  valid ray depth:            {n_depth_ok}")
    print(f"  pass z_band {Z_BAND}: {n_z_ok}")
    print(f"  pass xy_bounds:             {n_xy_ok}")
    print(f"  pass ALL gates:             {n_all}   (pipeline needs >=12)")
    if pts:
        P = np.asarray(pts)
        print(f"  world extent of blue px: x[{P[:,0].min():.3f},{P[:,0].max():.3f}] "
              f"y[{P[:,1].min():.3f},{P[:,1].max():.3f}] z[{P[:,2].min():.3f},{P[:,2].max():.3f}]")
        print(f"  median world point: {np.round(np.median(P,axis=0),3)}")
    # where is the rack actually?
    sid = [i for i in range(m.nsite) if "centrifuge_10slot-50ml" in m.site(i).name]
    if sid:
        sp = sh.site_xpos.reshape(-1,3)[sid[0]].copy()
        print(f"  rack site world pos: {np.round(sp,3)}  -> z_band {'OK' if Z_BAND[0]<=sp[2]<=Z_BAND[1] else 'REJECT'}, "
              f"xy {'OK' if (XY_BOUNDS[0][0]<=sp[0]<=XY_BOUNDS[0][1] and XY_BOUNDS[1][0]<=sp[1]<=XY_BOUNDS[1][1]) else 'REJECT'}")
    del env; torch.cuda.empty_cache()

probe("XHand-Tube-Insert")
probe("Shadow-Tube-Insert")
