import os, sys
ROOT = os.environ["WEBAR_DEXBIO_ROOT"]; sys.path.insert(0, ROOT)
import numpy as np, mujoco
from assets.mjcf.robot.common import enable_gravity_compensation
spec = mujoco.MjSpec.from_file(os.path.join(ROOT,"assets/mjcf/robot/ur5e.xml"))
for a in list(spec.actuators): spec.delete(a)
spec.attach(mujoco.MjSpec.from_file(os.path.join(ROOT,"assets/mjcf/robot/2f85.xml")), prefix="gripper/", site="attachment_site")
enable_gravity_compensation(spec.body("base"))
m = spec.compile()
sid = m.site("attachment_site").id
gidL = m.geom("gripper/left_pad1").id; gidR = m.geom("gripper/right_pad1").id
gidL2 = m.geom("gripper/left_pad2").id; gidR2 = m.geom("gripper/right_pad2").id
print(f"{'ctrl':>5} {'driver':>8} {'ctr_dist_mm':>11} {'clear_mm':>9} {'midz_mm':>8} {'zspan_mm':>16}")
for ctrl in [0,40,80,120,140,160,172,180,190,200,220,255]:
    d = mujoco.MjData(m)
    for _ in range(3000):
        d.ctrl[0] = ctrl
        mujoco.mj_step(m,d)
    R = d.site_xmat[sid].reshape(3,3); p = d.site_xpos[sid]
    L = R.T@(d.geom_xpos[gidL]-p); Rr = R.T@(d.geom_xpos[gidR]-p)
    L2 = R.T@(d.geom_xpos[gidL2]-p); R2 = R.T@(d.geom_xpos[gidR2]-p)
    ctr = abs(Rr[0]-L[0])*1000
    clear = (abs(Rr[0]-L[0]) - 2*0.004)*1000
    midz = 0.5*(max(L[2],L2[2])+min(L[2],L2[2]))*1000
    span = (max(L[2],L2[2]) - min(L[2],L2[2]))*1000
    dq = float(d.qpos[m.joint("gripper/right_driver_joint").qposadr])
    print(f"{ctrl:5d} {dq:8.4f} {ctr:11.2f} {clear:9.2f} {midz:8.2f}  {span:14.2f}")
