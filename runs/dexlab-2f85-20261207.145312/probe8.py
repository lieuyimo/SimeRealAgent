import os, sys, math
RUN = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, RUN)
import numpy as np, mujoco
from dex2f85.ur5e_2f85 import get_spec, EEF_SITE
m = get_spec().compile(); d = mujoco.MjData(m)
for _ in range(2000): d.ctrl[0]=0.0; mujoco.mj_step(m,d)
sid = m.site(EEF_SITE).id; R = d.site_xmat[sid].reshape(3,3); p = d.site_xpos[sid]
f = lambda w: R.T@(w-p)
print("gripper bodies in eef frame:")
for i in range(m.nbody):
    n = m.body(i).name
    if n.startswith("gripper"): print(f"  {n:28s} {np.round(f(d.xpos[i])*1000,1)}")
print("\ncollision geoms in eef frame (centre, AABB min/max):")
for g in range(m.ngeom):
    if m.geom_contype[g]==0 and m.geom_conaffinity[g]==0: continue
    b = m.body(m.geom_bodyid[g]).name
    if not b.startswith("gripper"): continue
    gt = m.geom_type[g]; gR=d.geom_xmat[g].reshape(3,3); gp=d.geom_xpos[g]
    if gt==mujoco.mjtGeom.mjGEOM_MESH:
        mid=m.geom_dataid[g]; a=m.mesh_vertadr[mid]; n=m.mesh_vertnum[mid]; v=m.mesh_vert[a:a+n]
    elif gt==mujoco.mjtGeom.mjGEOM_BOX:
        sx,sy,sz=m.geom_size[g]; v=np.array([[i*sx,j*sy,k*sz] for i in(-1,1) for j in(-1,1) for k in(-1,1)])
    else: continue
    w=(gR@v.T).T+gp; s_=(R.T@(w-p).T).T*1000
    print(f"  g{g:3d} {m.geom(g).name or '-':22s} {b:26s} gsize={np.round(m.geom_size[g],4)} c={np.round(f(gp)*1000,1)} zrange=({s_[:,2].min():.1f},{s_[:,2].max():.1f}) rmin={np.sqrt(s_[:,0]**2+s_[:,1]**2).min():.1f}")
