import os, sys, time, math
RUN = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, RUN)
import numpy as np, torch, mujoco
from mjlab.envs import ManagerBasedRlEnv
from dex2f85.task_2f85 import make_ur5e_2f85_tube_insert_env_cfg
from dex2f85.ur5e_2f85 import EEF_SITE

def T(x): return np.asarray(x.detach().cpu().numpy() if hasattr(x,"detach") else x)
cfg = make_ur5e_2f85_tube_insert_env_cfg()
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
m = env.sim.mj_model
grip_id = next(i for i in range(m.nu) if m.actuator(i).name.endswith("fingers_actuator"))
sid = m.site("robot/"+EEF_SITE).id
obs,_ = env.reset()
tube = env.scene["centrifuge_50ml"]
print("tube qpos      ", T(env.sim.data.qpos)[0, -7:])
print("tube root pose ", T(tube.data.root_link_pose_w)[0])
print("target pose    ", T(env.xhand_tube_insert_target_tube_pose_w)[0])
print("eef site pos   ", T(env.sim.data.site_xpos)[0, sid])
print("ctrl           ", T(env.sim.data.ctrl)[0])
env.sim.data.ctrl[:, grip_id] = 100.0
print("ctrl after wr   ", T(env.sim.data.ctrl)[0])
wd = env.sim.wp_data
print("wp_data has ncon:", hasattr(wd, "ncon"), "contact:", hasattr(wd,"contact"))
try:
    print("ncon", T(wd.ncon))
except Exception as e:
    print("ncon err", e)
try:
    c = wd.contact
    print("contact fields", [a for a in dir(c) if not a.startswith('_')][:20])
except Exception as e:
    print("contact err", e)
print("sim.mj_data ncon", env.sim.mj_data.ncon)
# CPU mirror contact probe
mj_d = mujoco.MjData(m)
mj_d.qpos[:] = T(env.sim.data.qpos)[0]
mujoco.mj_forward(m, mj_d)
print("cpu mirror ncon", mj_d.ncon)
