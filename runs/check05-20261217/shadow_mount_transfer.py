"""Transfer the XHand D405 eye-in-hand mount to the Shadow hand.

Both tasks IK the arm to the SAME anchor convention: attachment_site at
hole + [0, 0.16, 0.26] with R_DOWN. XHand's task overrides its wrist_cam with a
measured D405 calibration on wrist_3_link. Express that camera pose relative to
the XHand ATTACHMENT SITE (constant), then apply the same relative pose to the
Shadow hand at its anchor: patch sim.model.cam_pos/cam_quat and render.
"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, torch, mujoco
from scipy.spatial.transform import Rotation as Rot
REPO = "/data/webar_check05/DexBioLab"; sys.path.insert(0, REPO)
sys.path.insert(0, "/data/webar_check05/p1_run/src")
import src.tasks  # noqa
from webar_agent.scorer import hole_world_pos
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
import imageio.v2 as imageio

GAP=0.036; R_DOWN=np.array([[1,0,0],[0,-1,0],[0,0,-1]],float)

def _np(x): return np.asarray(x.cpu() if hasattr(x,"cpu") else x,dtype=float)

def quat2mat(q):  # wxyz
    w,x,y,z=q
    return np.array([
      [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
      [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
      [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
def mat2quat(R):
    r=Rot.from_matrix(R); q=r.as_quat()  # xyzw
    return np.array([q[3],q[0],q[1],q[2]])

# ---------- stage 1: XHand camera pose relative to its attachment site ----------
cfg=load_env_cfg("XHand-Tube-Insert",play=True); cfg.scene.num_envs=1
env=ManagerBasedRlEnv(cfg=cfg,device="cuda:0"); env.reset()
sim=env.sim; m,sh=sim.mj_model,sim.mj_data
ci=[i for i in range(m.ncam) if m.camera(i).name=="robot/wrist_cam"][0]
attach=m.site("robot/attachment_site").id
def xh_snapshot():
    d=sh
    d.qpos[:]=_np(sim.data.qpos[0]); d.mocap_pos[:]=_np(sim.data.mocap_pos[0]); d.mocap_quat[:]=_np(sim.data.mocap_quat[0])
    cq=_np(sim.model.cam_quat); m.cam_quat[:]=cq[0] if cq.ndim==3 else cq
    cp_=_np(sim.model.cam_pos);  m.cam_pos[:]=cp_[0] if cp_.ndim==3 else cp_
    mujoco.mj_forward(m,d)
    Ps=d.site_xpos.reshape(-1,3)[attach].copy(); Rs=d.site_xmat.reshape(-1,9)[attach].reshape(3,3).copy()
    Pc=d.cam_xpos.reshape(-1,3)[ci].copy();     Rc=d.cam_xmat.reshape(-1,9)[ci].reshape(3,3).copy()
    return Ps,Rs,Pc,Rc
Ps,Rs,Pc,Rc = xh_snapshot()
T_site = np.eye(4); T_site[:3,:3]=Rs; T_site[:3,3]=Ps
T_cam  = np.eye(4); T_cam[:3,:3]=Rc;  T_cam[:3,3]=Pc
T_rel = np.linalg.inv(T_site) @ T_cam   # camera in the attachment-site frame
print("XHand D405 in attach-site frame: pos", np.round(T_rel[:3,3],4), "quat(wxyz)", np.round(mat2quat(T_rel[:3,:3]),4))
del env; torch.cuda.empty_cache()

# ---------- stage 2: apply the same relative pose to Shadow at its anchor ----------
cfg=load_env_cfg("Shadow-Tube-Insert",play=True); cfg.scene.num_envs=1
env=ManagerBasedRlEnv(cfg=cfg,device="cuda:0"); env.reset()
sim=env.sim; m,sh=sim.mj_model,sim.mj_data
wrist_cam=[v for k,v in env.scene._sensors.items() if "wrist" in k][0]
ci=[i for i in range(m.ncam) if m.camera(i).name=="robot/wrist_cam"][0]
palm_bi=int(m.cam_bodyid[ci])
sid2=[i for i in range(m.nsite) if m.site(i).name=="centrifuge_10slot_2/centrifuge_10slot-50ml"][0]
attach=m.site("robot/attachment_site").id
zero=torch.zeros((1,)+env.single_action_space.shape,dtype=torch.float32,device=env.device)
arm_jnts=[j for j in range(m.njnt) if m.jnt_type[j]==3][:6]
arm_qadr=[int(m.jnt_qposadr[j]) for j in arm_jnts]; arm_dofadr=[int(m.jnt_dofadr[j]) for j in arm_jnts]
jacp=np.zeros((3,m.nv)); jacr=np.zeros((3,m.nv))
def sync():
    sh.qpos[:]=_np(sim.data.qpos[0]); sh.mocap_pos[:]=_np(sim.data.mocap_pos[0]); sh.mocap_quat[:]=_np(sim.data.mocap_quat[0])
    cq=_np(sim.model.cam_quat); m.cam_quat[:]=cq[0] if cq.ndim==3 else cq
    cp_=_np(sim.model.cam_pos);  m.cam_pos[:]=cp_[0] if cp_.ndim==3 else cp_
    mujoco.mj_forward(m,sh)
def set_arm(v):
    for i,a in enumerate(arm_qadr): sim.data.qpos[0,a]=float(v[i])
    sim.data.qvel[0,:]=0.0
    for i in range(6): sim.data.ctrl[0,i]=float(v[i])
    sim.forward()
def get_arm(): return np.array([_np(sim.data.qpos[0])[a] for a in arm_qadr])
def solve_ik(tp,r_des,iters=120):
    sync(); q=np.array([float(sh.qpos[a]) for a in arm_qadr])
    for _ in range(iters):
        mujoco.mj_forward(m,sh)
        p0=sh.site_xpos[attach]; r0=sh.site_xmat[attach].reshape(3,3)
        ep=np.asarray(tp,float)-p0
        if np.linalg.norm(ep)<3e-3: break
        mujoco.mj_jacSite(m,sh,jacp,jacr,attach)
        J=np.vstack([jacp[:,arm_dofadr],0.15*jacr[:,arm_dofadr]])
        err=np.concatenate([ep,0.15*Rot.from_matrix(r_des@r0.T).as_rotvec()])
        dq=J.T@np.linalg.solve(J@J.T+0.03*np.eye(6),err)
        q=np.clip(q+np.clip(dq,-0.08,0.08),-3.0,3.0)
        for i,a in enumerate(arm_qadr): sh.qpos[a]=q[i]
    set_arm(q); return float(np.linalg.norm(ep))

set_arm(get_arm().copy()); sync()
sp=sh.site_xpos.reshape(-1,3)[sid2].copy(); rm=sh.site_xmat.reshape(-1,9)[sid2].reshape(3,3).copy()
hole=hole_world_pos(sp,rm,2,0,gap=GAP)
res=solve_ik(hole+np.array([0,0.16,0.26]),R_DOWN)
print("shadow anchor ik res:", round(res*1000,1), "mm")

# desired camera WORLD pose = attach-site world pose @ T_rel
Ps=sh.site_xpos.reshape(-1,3)[attach].copy(); Rs=sh.site_xmat.reshape(-1,9)[attach].reshape(3,3).copy()
T_site_s=np.eye(4); T_site_s[:3,:3]=Rs; T_site_s[:3,3]=Ps
T_cam_w = T_site_s @ T_rel
P_cam_w = T_cam_w[:3,3]; R_cam_w = T_cam_w[:3,:3]
# palm frame
Pp=sh.xpos.reshape(-1,3)[palm_bi].copy(); Rp=sh.xmat.reshape(-1,9)[palm_bi].reshape(3,3).copy()
p_loc = Rp.T @ (P_cam_w[:3,3]-Pp)
R_loc = Rp.T @ R_cam_w
q_loc = mat2quat(R_loc)
print("Shadow mount in PALM frame: pos", np.round(p_loc,4), "quat(wxyz)", np.round(q_loc,6).tolist())

sim.model.cam_pos[:, ci]=torch.tensor(p_loc,dtype=sim.model.cam_pos.dtype,device=sim.model.cam_pos.device)
sim.model.cam_quat[:, ci]=torch.tensor(q_loc,dtype=sim.model.cam_quat.dtype,device=sim.model.cam_quat.device)
set_arm(get_arm().copy())  # GPU forward so mjwarp cam arrays refresh
wrist_cam._invalidate_cache(); sync()
img=wrist_cam._compute_data().rgb[0].detach().cpu().numpy()
imageio.imwrite("/tmp/mount_transferred.png",img)
f=img.astype(np.float32)/255.0; r,g,b=f[...,0],f[...,1],f[...,2]
print(f"render: mean={img.mean():.1f} blue={float(((b>0.35)&(b>r+0.12)&(b>g+0.05)).mean()):.4f}")

# project holes with the patched mount (numpy model is synced)
import math
fovy=float(m.cam_fovy[ci]); H,W=img.shape[0],img.shape[1]
fx=(H/2)/math.tan(math.radians(fovy)/2)
Rc2=sh.cam_xmat.reshape(-1,9)[ci].reshape(3,3); Tc2=sh.cam_xpos.reshape(-1,3)[ci]
holes=[hole_world_pos(sp,rm,r_,c_,gap=GAP) for r_ in range(5) for c_ in range(2)]
pix=[]
for h in holes:
    v=Rc2.T@(np.asarray(h)-Tc2)
    pix.append((fx*v[0]/(-v[2])+W/2, -fx*v[1]/(-v[2])+H/2, -v[2]))
inf=sum(1 for u,v_,z in pix if z>0 and 0<=u<W and 0<=v_<H)
print(f"hole centres in frame: {inf}/10 pix={[(round(u),round(v_)) for u,v_,z in pix]}")
# LOS clearance: ray from camera to hole centre, first hit must not be a robot geom
body_of_geom=lambda gid: int(m.geom_bodyid[gid])
robot_bodies=set()
for bd in range(m.nbody):
    nm=(mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,bd) or "").lower()
    if "robot" in nm or "hand" in nm or "ur5" in nm or "wrist" in nm: robot_bodies.add(bd)
Tc=sh.cam_xpos.reshape(-1,3)[ci].copy()
tgt=hole_world_pos(sp,rm,2,0,gap=GAP)
dv=tgt-Tc; dv/=np.linalg.norm(dv)
sol=mujoco.mj_ray(m,sh,Tc,dv,None,1,-1,None)  # distance to the first hit along the ray
print(f"ray cam->hole(2,0): hole at {np.linalg.norm(tgt-Tc):.3f} m, first hit at {sol:.3f} m"
      + ("" if sol is None else ("  (clear)" if abs(sol-np.linalg.norm(tgt-Tc))<0.005 else "  (BLOCKED before hole)")))
