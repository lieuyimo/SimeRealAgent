"""导出 RGB-D + 真值（架姿、孔心、内参），供离线做点云配准。"""
import os,sys,json
from pathlib import Path
os.environ.setdefault("MUJOCO_GL","egl")
import numpy as np, mujoco, torch
REPO=Path("/home/user/.local/share/vr-webar/upstream/AutoBioPlus-Benchmark")
sys.path.insert(0,str(REPO)); import src.tasks
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
OUT=Path("/home/user/tmpwork/check04/rgbd"); OUT.mkdir(parents=True, exist_ok=True)
cfg=load_env_cfg("ABPP-XHand-Tube-Insert",play=True); cfg.scene.num_envs=1
env=ManagerBasedRlEnv(cfg=cfg,device="cuda:0"); env.reset()
m=env.sim.mj_model; d=env.sim.mj_data
def _np(x): return np.asarray(x.cpu() if hasattr(x,"cpu") else x, float)
ci=[i for i in range(m.ncam) if m.camera(i).name=="gs_front_cam_rgb"][0]
FX,FY,CX,CY = 607.0804443359375, 606.4393310546875, 322.630126953125, 242.50436401367188
W,H = 640,480
GAP,ROWS,COLS = 0.036,5,2

with mujoco.Renderer(m, height=H, width=W) as r:
    r.update_scene(d, camera=ci); rgb = r.render()
    r.enable_depth_rendering(); depth = r.render()
print("rgb", rgb.shape, "depth", depth.dtype, "range", round(float(depth.min()),3), round(float(depth.max()),3))

cp  = _np(d.cam_xpos).reshape(-1,3)[ci]
cxm = _np(d.cam_xmat).reshape(-1,9)[ci].reshape(3,3)

# 真值：架位姿 + 孔心
truth={}
sx=_np(d.site_xpos).reshape(-1,3); sm=_np(d.site_xmat).reshape(-1,9)
for rname,tag in (("centrifuge_10slot_1","slot_1"),("centrifuge_10slot_2","slot_2")):
    sid=[i for i in range(m.nsite) if m.site(i).name==rname+"/centrifuge_10slot-50ml"][0]
    sp=sx[sid]; R=sm[sid].reshape(3,3)
    holes=[]
    for r_ in range(ROWS):
        for c in range(COLS):
            p = sp + r_*GAP*R[:,1] + c*GAP*R[:,0]
            holes.append([round(float(v),6) for v in p])
    truth[tag]=dict(site_pos=[round(float(v),6) for v in sp],
                    site_xmat=[[round(float(v),6) for v in row] for row in R],
                    holes=holes)

# 真值架体几何（用于模板/掩码）：世界系 AABB
bid = m.body("centrifuge_10slot_2/centrifuge_10slot").id
gxs=[]; 
for g in range(m.ngeom):
    if m.geom_bodyid[g]!=bid: continue
    if not (m.geom_contype[g] or m.geom_conaffinity[g]): continue
    xp=_np(d.geom_xpos).reshape(-1,3)[g]; sz=m.geom_size[g]
    if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
        gxs.append([xp[0]-sz[0], xp[0]+sz[0], xp[1]-sz[1], xp[1]+sz[1], xp[2]-sz[2], xp[2]+sz[2]])
gx=np.array(gxs)
aabb=[round(float(v),4) for v in [gx[:,0].min(),gx[:,1].max(),gx[:,2].min(),gx[:,3].max(),gx[:,4].min(),gx[:,5].max()]]
print("rack2 AABB(世界)", aabb)

np.savez_compressed(OUT/"rgbd.npz", rgb=rgb, depth=depth,
                    K=np.array([[FX,0,CX],[0,FY,CY],[0,0,1]], float),
                    cam_pos=cp, cam_xmat=cxm.reshape(3,3),
                    rack2_aabb=np.array(aabb))
(OUT/"truth.json").write_text(json.dumps(dict(truth=truth, width=W, height=H), indent=1))
print("SAVED", OUT/"rgbd.npz", "and truth.json")
env.close()
