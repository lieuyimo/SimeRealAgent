import os, sys
ROOT = os.environ["WEBAR_DEXBIO_ROOT"]; sys.path.insert(0, ROOT)
import numpy as np, mujoco
from assets.mjcf.robot.common import enable_gravity_compensation

ARM = {"shoulder_pan": -0.5*np.pi, "shoulder_lift": -0.5*np.pi, "elbow": -0.5*np.pi,
       "wrist_1": np.pi, "wrist_2": -0.5*np.pi, "wrist_3": -0.25*np.pi}

spec = mujoco.MjSpec.from_file(os.path.join(ROOT,"assets/mjcf/robot/ur5e.xml"))
for a in list(spec.actuators): spec.delete(a)
spec.attach(mujoco.MjSpec.from_file(os.path.join(ROOT,"assets/mjcf/robot/2f85.xml")), prefix="gripper/", site="attachment_site")
enable_gravity_compensation(spec.body("base"))
m = spec.compile(); d = mujoco.MjData(m)
for j,v in ARM.items(): d.qpos[m.joint(j).qposadr] = v
d.qpos[6:] = 0.0    # gripper joints at rest (open)
d.ctrl[:] = 0.0
for _ in range(3000): mujoco.mj_step(m, d)
mujoco.mj_forward(m, d)
print("ctrl0 gripper joints", d.qpos[6:])
sid = m.site("attachment_site").id
R = d.site_xmat[sid].reshape(3,3); p = d.site_xpos[sid]
print("attachment_site world pos", p)
print("attachment_site world R\n", np.round(R,4))
def to_site(world_pt):
    return R.T @ (world_pt - p)
for name in ["gripper/left_pad1","gripper/right_pad1","gripper/left_pad2","gripper/right_pad2","gripper/left_follower","gripper/right_follower"]:
    gid = m.geom(name).id
    c = d.geom_xpos[gid]
    print(f"{name:26s} site-frame center {np.round(to_site(c),5)}")
    # pad face: pads are boxes with local axes from geom_xmat
    Rg = d.geom_xmat[gid].reshape(3,3)
    print("                          site-frame axes\n", np.round(R.T@Rg,3))
# finger opening: distance between pad face planes
lp = d.geom_xpos[m.geom("gripper/left_pad1").id]; rp = d.geom_xpos[m.geom("gripper/right_pad1").id]
print("world dist pad centers", np.linalg.norm(lp-rp))
print("site-frame delta", to_site(rp)-to_site(lp))
print("\n-- sites with prefixed names:", [m.site(i).name for i in range(m.nsite)])
