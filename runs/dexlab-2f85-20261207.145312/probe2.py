import os, sys, time
ROOT = os.environ["WEBAR_DEXBIO_ROOT"]
sys.path.insert(0, ROOT)
t0=time.time()
import mujoco
from src import MJCF_ROOT
import src.tasks.config.xhand_tube_insert.env_cfgs as E
print(f"import env_cfgs ok in {time.time()-t0:.1f}s")
print("robot base pos/rot:", E._INSERT_ROBOT_BASE_POS, E._INSERT_ROBOT_BASE_ROT)
print("arm joint pos:", E._INSERT_ROBOT_ARM_JOINT_POS)
print("table cfg pos:", E.get_gaussian_hidden_table_cfg().init_state.pos)
import assets.mjcf.object.centrifuge_50ml as T
sp = T.get_centrifuge_50ml_spec(); m = sp.compile()
print("tube nq", m.nq, "mass", m.body_mass[1] if m.nbody>1 else None, "bodies", [m.body(i).name for i in range(m.nbody)])
d = mujoco.MjData(m); mujoco.mj_forward(m,d)
for i in range(m.ngeom):
    print("  geom", i, m.geom(i).name, "type", m.geom_type[i], "pos", m.geom_pos[i], "size", m.geom_size[i], "con", m.geom_contype[i], m.geom_conaffinity[i], "mass", m.body_mass[m.geom_bodyid[i]])
print("total tube mass", m.body_mass.sum() if m.nbody>1 else 0)
