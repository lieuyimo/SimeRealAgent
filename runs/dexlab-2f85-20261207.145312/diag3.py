import os, sys, math, time
RUN = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, RUN)
import numpy as np, mujoco, torch
from mjlab.envs import ManagerBasedRlEnv
from dex2f85.task_2f85 import make_ur5e_2f85_tube_insert_env_cfg
from dex2f85.ur5e_2f85 import EEF_SITE
def np_(x): return np.array(x.detach().cpu().numpy() if hasattr(x,"detach") else x, dtype=float)
cfg = make_ur5e_2f85_tube_insert_env_cfg(); cfg.terminations.pop("success")
cfg.actions = {}
t0=time.time(); env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); print("built", time.time()-t0)
obs,_ = env.reset(); print("reset ok", {k:tuple(v.shape) for k,v in obs.items()})
robot = env.scene["robot"]
print("entity joint_names", robot.joint_names)
sid = env.sim.mj_model.site("robot/"+EEF_SITE).id
print("eef before", np_(env.sim.data.site_xpos)[0,sid])
q_target = np.array([-1.27,-2.48,-0.79,-1.86,1.70,-1.29])
tgt = torch.as_tensor(q_target, dtype=torch.float32, device=env.device).reshape(1,6)
arm_ids = torch.arange(6, dtype=torch.long, device=env.device)
empty = torch.zeros(1, 0, device=env.device)
for i in range(120):
    robot.set_joint_position_target(tgt, joint_ids=arm_ids)
    env.step(empty)
print("eef after ", np_(env.sim.data.site_xpos)[0,sid])
print("qpos      ", np.round(np_(env.sim.data.qpos)[0,:6],3))
print("ctrl      ", np.round(np_(env.sim.data.ctrl)[0],2))
print("tube z", np_(env.scene["centrifuge_50ml"].data.root_link_pose_w)[0][:3])
