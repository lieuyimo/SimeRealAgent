import os, sys
RUN = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, RUN)
import numpy as np, torch, mujoco
from mjlab.envs import ManagerBasedRlEnv
from dex2f85.task_2f85 import make_ur5e_2f85_tube_insert_env_cfg
def T(x): return np.asarray(x.detach().cpu().numpy() if hasattr(x,"detach") else x)
cfg = make_ur5e_2f85_tube_insert_env_cfg()
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
m = env.sim.mj_model
env.reset()
q = T(env.sim.data.qpos)[0]
print("qpos[0:14]      ", np.round(q[:14],4))
print("keyframe qpos   ", np.round(m.key_qpos[0][:14],4) if m.nkey else "no key")
b = m.body("robot/base").id
print("robot/base xpos ", T(env.sim.data.xpos)[0,b], "quat", T(env.sim.data.xquat)[0,b])
for nm in ["robot/attachment_site","robot/eef_tip","robot/gripper/pinch","robot/pinch"]:
    i=m.site(nm).id; print(f"{nm:26s}", np.round(T(env.sim.data.site_xpos)[0,i],4))
print("mocap pos", T(env.sim.mj_data.mocap_pos), "nq", m.nq, "nmocap", m.nmocap)
wd = env.sim.wp_data
print("wp_data attrs:", [a for a in dir(wd) if not a.startswith("_")])
