import os, sys
RUN = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, RUN)
import numpy as np, mujoco
from dex2f85.ur5e_2f85 import get_spec, EEF_SITE
sp = get_spec()
for s in sp.sites:
    print(f"{s.name:22s} pos={np.round(np.asarray(s.pos),4)} quat={np.round(np.asarray(s.quat),4)} parent={s.parent.name if s.parent else None}")
m = sp.compile()
for nm in ["attachment_site","eef_tip"]:
    i = m.site(nm).id
    print(nm, "site_quat", np.round(m.site_quat[i],4), "site_pos", np.round(m.site_pos[i],4))
# pad positions in each frame after posing
d = mujoco.MjData(m)
for _ in range(2000): d.ctrl[0]=0.0; mujoco.mj_step(m,d)
for nm in ["attachment_site","eef_tip"]:
    i = m.site(nm).id; R = d.site_xmat[i].reshape(3,3); p = d.site_xpos[i]
    for g in ["gripper/right_pad1","gripper/right_pad2"]:
        print(f"  {g:20s} in {nm:16s}", np.round(R.T@(d.geom_xpos[m.geom(g).id]-p),4))
