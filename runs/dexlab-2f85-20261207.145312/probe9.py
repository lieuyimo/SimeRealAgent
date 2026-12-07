import os, sys
RUN = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, RUN)
import numpy as np, mujoco
from src import MJCF_ROOT
from assets.mjcf.object.centrifuge_10slot import get_centrifuge_10slot_spec
sp = get_centrifuge_10slot_spec(); m = sp.compile()
print("ngeom", m.ngeom, "nq", m.nq, "nbody", m.nbody)
print("sites:", [(m.site(i).name, np.round(m.site_pos[i],4), np.round(m.site_quat[i],3)) for i in range(m.nsite)])
print("\ncollision geoms (rack frame):")
for g in range(m.ngeom):
    if m.geom_contype[g]==0 and m.geom_conaffinity[g]==0: continue
    print(f"  {g:3d} {m.geom(g).name or '-':22s} type={m.geom_type[g]} pos={np.round(m.geom_pos[g],4)} size={np.round(m.geom_size[g],4)}")
