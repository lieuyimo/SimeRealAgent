import os, sys
ROOT = os.environ["WEBAR_DEXBIO_ROOT"]
sys.path.insert(0, ROOT)
import numpy as np, mujoco

robot = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets/mjcf/robot/ur5e.xml"))
grip = mujoco.MjSpec.from_file(os.path.join(ROOT, "assets/mjcf/robot/2f85.xml"))
robot.attach(grip, prefix="gripper/", site="attachment_site")
m = robot.compile()
d = mujoco.MjData(m)
print("nq", m.nq, "nv", m.nv, "nu", m.nu, "nbody", m.nbody, "nsite", m.nsite)
mujoco.mj_forward(m, d)
mujoco.mj_resetDataKeyframe(m, d, 0) if m.nkey else None
mujoco.mj_forward(m, d)
print("\n-- joints")
for i in range(m.njnt):
    print(f"  {i:2d} {m.joint(i).name:32s} type={m.jnt_type[i]} qposadr={m.jnt_qposadr[i]} range={m.jnt_range[i]}")
print("\n-- actuators")
for i in range(m.nu):
    print(f"  {i:2d} {m.actuator(i).name:28s} ctrlrange={m.actuator_ctrlrange[i]} gain={m.actuator_gainprm[i][:1]}")
print("\n-- sites")
for i in range(m.nsite):
    print(f"  {i:2d} {m.site(i).name:28s} body={m.body(m.site_bodyid[i]).name:16s} pos={m.site_pos[i]}")
print("\n-- bodies containing 'pad'")
for i in range(m.nbody):
    n = m.body(i).name
    if "pad" in n: print("   ", i, n)
print("\n-- geoms with names")
for i in range(m.ngeom):
    n = m.geom(i).name
    if n: print(f"  {i:3d} {n:34s} body={m.body(m.geom_bodyid[i]).name:18s} type={m.geom_type[i]} pos={m.geom_pos[i]} size={m.geom_size[i]} contype={m.geom_contype[i]}")
