"""RGB-D → 架体表面点云 → OBB+ICP 配准到 MJCF 模板 → 架姿 → 推算孔心 → 与真值比。"""
import os,sys,json
from pathlib import Path
os.environ.setdefault("MUJOCO_GL","egl")
import numpy as np, mujoco
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
REPO=Path("/home/user/.local/share/vr-webar/upstream/AutoBioPlus-Benchmark")
sys.path.insert(0,str(REPO)); import src.tasks
from mjlab.tasks.registry import load_env_cfg
from mjlab.envs import ManagerBasedRlEnv
cfg=load_env_cfg("ABPP-XHand-Tube-Insert",play=True); cfg.scene.num_envs=1
env=ManagerBasedRlEnv(cfg=cfg,device="cuda:0"); env.reset()
m=env.sim.mj_model; d=env.sim.mj_data
def _np(x): return np.asarray(x.cpu() if hasattr(x,"cpu") else x, float)
ci=[i for i in range(m.ncam) if m.camera(i).name=="gs_front_cam_rgb"][0]
FX,FY,CX,CY=607.0804443359375,606.4393310546875,322.630126953125,242.50436401367188
W,H=640,480; GAP,ROWS,COLS=0.036,5,2
cp=_np(d.cam_xpos).reshape(-1,3)[ci]; Rc=_np(d.cam_xmat).reshape(-1,9)[ci].reshape(3,3)
sx=_np(d.site_xpos).reshape(-1,3); sm=_np(d.site_xmat).reshape(-1,9)

# 目标架
rname,tag="centrifuge_10slot_2","slot_2"
bid=m.body(rname+"/centrifuge_10slot").id
sid=[i for i in range(m.nsite) if m.site(i).name==rname+"/centrifuge_10slot-50ml"][0]
sp_true=sx[sid]; R_true=sm[sid].reshape(3,3)
holes_true=np.array([sp_true + r_*GAP*R_true[:,1] + c*GAP*R_true[:,0]
                     for r_ in range(ROWS) for c in range(COLS)])

# --- 模板：架体 collision box 的表面采样（架体系 = 用真值位姿转到该架局部系） ---
tmpl_local=[]
for g in range(m.ngeom):
    if m.geom_bodyid[g]!=bid: continue
    if not (m.geom_contype[g] or m.geom_conaffinity[g]): continue
    if m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_BOX: continue
    xp=_np(d.geom_xpos).reshape(-1,3)[g]; sz=m.geom_size[g]
    Rg=_np(d.geom_xmat).reshape(-1,9)[g].reshape(3,3)
    for _ in range(12):                       # 每个 box 采 12 点
        f=np.random.default_rng(len(tmpl_local)).uniform(-1,1,3)
        a=np.abs(f); k=int(np.argmax(a)); face=f.copy(); face[k]=np.sign(face[k]) or 1.0
        plocal = face*sz
        pw = Rg@plocal + xp
        tmpl_local.append(R_true.T@(pw-sp_true))   # 转该架局部系
tmpl_local=np.array(tmpl_local)
print(f"模板点 {len(tmpl_local)}")

# --- 观测：在架体图像区域做 ray casting ---
DEPTH_SIGMA = float(os.environ.get("DEPTH_SIGMA_MM", "0")) / 1000.0
_rng_noise = np.random.default_rng(7)
def ray(u,v):
    dv = Rc @ np.array([(u-CX)/FX, -(v-CY)/FY, -1.0]); dv/=np.linalg.norm(dv)
    gid=np.zeros(1,dtype=np.int32)
    dist=mujoco.mj_ray(m,d,cp,dv,None,1,-1,gid)
    if dist<=0 or dist>20: return None,None
    if DEPTH_SIGMA > 0:
        dist = dist + _rng_noise.normal(0.0, DEPTH_SIGMA)
    return cp+dv*dist, int(gid[0])

# 用真值投影确定采样 ROI（仅用于限定搜索区域，不用其位置）
def proj(P):
    dv=Rc.T@(np.asarray(P)-cp)
    if dv[2]>=-1e-9: return None
    return (CX+FX*dv[0]/(-dv[2]), CY-FY*dv[1]/(-dv[2]))
uvs=[proj(P) for P in holes_true]
uvs=[u for u in uvs if u]
u0=int(min(u for u,_ in uvs))-30; u1=int(max(u for u,_ in uvs))+30
v0=int(min(v for _,v in uvs))-25; v1=int(max(v for _,v in uvs))+25
print(f"采样 ROI u[{u0},{u1}] v[{v0},{v1}]")

# 架体 geom id 集合（用于筛选击中架体的点）
rack_geoms=set(g for g in range(m.ngeom) if m.geom_bodyid[g]==bid and (m.geom_contype[g] or m.geom_conaffinity[g]))
obs=[]
for v in range(max(0,v0),min(H,v1),2):
    for u in range(max(0,u0),min(W,u1),2):
        P,gid=ray(u,v)
        if P is not None and gid in rack_geoms: obs.append(P)
obs=np.array(obs)
print(f"观测点 {len(obs)}（仅架体）")

# --- 配准：初值用质心+主轴，再 ICP ---
def icp(src, dst, T0, iters=40):
    T=T0.copy(); tree=cKDTree(dst)
    for _ in range(iters):
        p = src @ T[:3,:3].T + T[:3,3]
        dd, ii = tree.query(p)
        m_ = dd < 0.02
        if m_.sum() < 6: break
        A=p[m_]; B=dst[ii[m_]]
        ca,cb=A.mean(0),B.mean(0)
        H=(A-ca).T@(B-cb); U,S,Vt=np.linalg.svd(H)
        Rd=Vt.T@U.T
        if np.linalg.det(Rd)<0: Vt[-1]*=-1; Rd=Vt.T@U.T
        td=cb-Rd@ca
        Tn=np.eye(4); Tn[:3,:3]=Rd; Tn[:3,3]=td
        T=Tn@T
        if np.abs(td).max()<1e-5 and Rot.from_matrix(Rd).magnitude()<1e-5: break
    return T, dd[m_].mean() if m_.any() else np.nan

# 初值：PCA 主轴对齐 + 4 重候选（矩形架体有 90° 歧义）
def pca_basis(P):
    c = P.mean(0); X = P - c
    w, V = np.linalg.eigh(X.T @ X)
    order = np.argsort(w)[::-1]
    return c, V[:, order]

c_t, B_t = pca_basis(tmpl_local)
c_o, B_o = pca_basis(obs)
best=None
for k in range(4):
    Rk = Rot.from_euler('z', k*90, degrees=True).as_matrix()
    Ro = B_o @ Rk @ B_t.T
    if np.linalg.det(Ro) < 0:
        Ro = B_o @ np.diag([1,1,-1]) @ Rk @ B_t.T
    T0 = np.eye(4); T0[:3,:3] = Ro
    T0[:3,3] = c_o - Ro @ c_t
    Tc, rc = icp(tmpl_local, obs, T0)
    if best is None or rc < best[1]: best=(Tc, rc)
T, rms = best
print(f"  最优候选 ICP 残差 {rms*1000:.2f} mm")
print(f"ICP 残差 RMS {rms*1000:.2f} mm")

# --- 用估计的 T 推孔心：孔心局部坐标 → 世界 ---
holes_local = np.array([np.array([0,0,0]) + r_*GAP*np.array([0,1,0]) + c*GAP*np.array([1,0,0])
                        for r_ in range(ROWS) for c in range(COLS)])  # 架体系下相对 site 的偏移
# 注意：架体系的 row_dir=col1, col_dir=col0（与 MuJoCo 一致）
holes_local = np.array([R_true.T@(sp_true + r_*GAP*R_true[:,1] + c*GAP*R_true[:,0] - sp_true)
                        for r_ in range(ROWS) for c in range(COLS)])
P_holes = holes_local @ T[:3,:3].T + T[:3,3]
errs=np.linalg.norm(P_holes-holes_true,axis=1)*1000
print("\n=== 孔心推算误差（mm）")
print("  ", np.round(errs,1).tolist())
print(f"  中位 {np.median(errs):.2f}  P95 {np.percentile(errs,95):.2f}  最大 {errs.max():.2f}")
# 架姿误差
R_est=T[:3,:3]; t_est=T[:3,3]-T[:3,:3]@sp_true   # 反解架位置
print(f"  架姿旋转误差 {Rot.from_matrix(R_est@R_true.T).magnitude()*180/np.pi:.2f}°")
json.dump(dict(errs_mm=errs.tolist(), median=float(np.median(errs)),
               p95=float(np.percentile(errs,95)), max=float(errs.max()),
               icp_rms_mm=float(rms*1000), n_obs=int(len(obs)), depth_sigma_mm=float(os.environ.get("DEPTH_SIGMA_MM","0"))),
          open("/home/user/tmpwork/check04/register_result.json","w"), indent=1)
env.close()
