import os, sys
RUN = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, RUN)
import mujoco
from mjlab.entity.entity import Entity
from dex2f85.ur5e_2f85 import get_ur5e_2f85_cfg, get_spec
sp = get_spec()
print("spec joints:", [j.name for j in sp.joints])
print("spec sites:", [s.name for s in sp.sites])
e = Entity(get_ur5e_2f85_cfg())
print("entity joint_names:", e.joint_names)
print("entity site_names:", e.site_names)
print("entity actuator names:", [a.name for a in e.actuators])
m = e.spec.compile()
print("compiled joints:", [m.joint(i).name for i in range(m.njnt)])
print("compiled act:", [m.actuator(i).name for i in range(m.nu)])
