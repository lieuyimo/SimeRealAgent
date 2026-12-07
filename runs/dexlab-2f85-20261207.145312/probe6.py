import os, sys, math
RUN = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, RUN)
import numpy as np, mujoco
from dex2f85.ur5e_2f85 import get_spec, EEF_SITE, GRIPPER_JOINT_ORDER
m = get_spec().compile()
d = mujoco.MjData(m)
sid = m.site(EEF_SITE).id
asid = m.site("attachment_site").id
print("eef site local pos", m.site_pos[sid], "norm", np.linalg.norm(m.site_pos[sid]))
for ctrl in [0.0, 172.0, 200.0]:
    d = mujoco.MjData(m)
    for _ in range(3000):
        d.ctrl[0] = ctrl; mujoco.mj_step(m, d)
    R = d.site_xmat[sid].reshape(3,3); p = d.site_xpos[sid]
    # gather collision geom vertices in site frame
    pts = []  # (name, Nx3 in site frame)
    for g in range(m.ngeom):
        if m.geom_contype[g]==0 and m.geom_conaffinity[g]==0: continue
        gt = m.geom_type[g]; gp = d.geom_xpos[g]; gR = d.geom_xmat[g].reshape(3,3)
        if gt == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]; a = m.mesh_vertadr[mid]; n = m.mesh_vertnum[mid]
            v = m.mesh_vert[a:a+n]
        elif gt == mujoco.mjtGeom.mjGEOM_BOX:
            sx,sy,sz = m.geom_size[g]
            v = np.array([[i*sx,j*sy,k*sz] for i in(-1,1) for j in(-1,1) for k in(-1,1)])
        elif gt == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r_,h = m.geom_size[g][:2]
            v = np.array([[r_*math.cos(t), r_*math.sin(t), k*h] for t in np.linspace(0,2*np.pi,16) for k in (-1,1)])
        else: continue
        w = (gR @ v.T).T + gp
        s_ = (R.T @ (w - p).T).T
        names = [m.geom(g).name or f"<unnamed {m.body(m.geom_bodyid[g]).name}>"]
        pts.append((names[0], s_))
    print(f"\n=== ctrl {ctrl}: pad axis clearance vs site-frame z (approach axis) ===")
    print(f"{'s[mm]':>7} {'min_r[mm]':>10}  geom")
    for lo in np.arange(-0.045, 0.175, 0.005):
        hi = lo+0.005
        best, bestn = 1e9, ""
        for name, s_ in pts:
            sel = s_[(s_[:,2]>=lo)&(s_[:,2]<hi)]
            if len(sel)==0: continue
            r = np.sqrt(sel[:,0]**2 + sel[:,1]**2).min()
            if r < best: best, bestn = r, name
        if best < 1e8:
            print(f"{(lo+0.0025)*1000:7.1f} {best*1000:10.2f}  {bestn}")
