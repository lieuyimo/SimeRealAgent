# Shadow 转运外测报告（Guideline 检查 08 · 12/24）

日期：2026-12-10　　依据：`docs/GUIDELINE-Innov26-WebAR.md` §5 第 2 行、检查 08
状态：**外测集已生成；前视迁移成功；腕视迁移失败（需接口适配或按实报告）**

---

## 0. 做了什么

按指南「另取 20 个父布局 × 三事件 = 60 条，冻结 XHand 方法，只适配标定/接口」：

- 用 `--task shadow-tube --pid-range 60 79` 生成 **60 条** Shadow-Tube-Insert 事件（86 秒）
- 冻结项：分类器 checkpoint、分视角温度、混淆率、门控与阈值、配准与信念构造
- 适配项：任务 id、相机内参来源（见 §1）、左侧相机屏蔽（见 §2）

---

## 1. 域差异一：Shadow 相机没有内参，必须从 fovy 推

| | XHand-Tube-Insert | Shadow-Tube-Insert |
|---|---|---|
| 相机声明 | 显式传 `fovy=` 与 `intrinsics=`（D435/D405 出厂值） | `make_gaussian_camera_triplet` **只传 width/height** |
| `m.cam_intrinsic` | front `[607.08, 606.44, 322.63, 242.50]` | **`[0.01, 0.01, 0, 0]`（退化）** |
| 图像分辨率 | 640×480 | **320×240** |
| `m.cam_fovy` | front 43.18° / wrist 62.81° | 三机位均 **58.00°** |

所以 Shadow 域必须推导内参。用 MuJoCo 的 fovy→pixel 公式：

$$f_x=f_y=\frac{H/2}{\tan(\text{fovy}/2)},\qquad c_x=W/2,\ c_y=H/2$$

**先在 XHand 上验证了公式**：$240/\tan(21.59°)=606.2$ vs 实测 `m.cam_intrinsic` = **606.44**，吻合。
再用于 Shadow：$120/\tan(29°)=\mathbf{216.49}$，$c=(160,120)$。已写入 manifest 的 `K_front / K_back`。

> 推导前：front 裁剪 `in_frame` = 0/600（全空）。推导后：**600/600**。

---

## 2. 域差异二：左侧相机存在，全程不读

Shadow 域有 `gs_left_cam_rgb`（XHand 没有）。生成脚本在每次渲染前把非白名单的
`*_cam` 观测从 `obs_buf` 中剔除，并在启动时打印：

```
[task] shadow-tube: left camera present=True -> never read
```

---

## 3. 结论一：**前视迁移成功**

| 项 | 结果 |
|---|---|
| 前视裁剪 `in_frame` | **600/600** |
| 前视蓝架 HSV 命中比例 | 0.0207（有信号） |
| 前视配准 | 有效 |

---

## 4. 结论二：**腕视迁移失败**（本次最重要的负面发现）

| 项 | 结果 |
|---|---|
| 腕视裁剪 `in_frame` | **0/600** |
| `hidden.post_back.est_holes_w` | **全零** ⇒ 腕视配准 `valid=False` |
| 腕视图像 | 均值 163、蓝比例 0.0037，**画面里只有房间墙壁与柜体，架子和工作台完全不在视野内** |

**根因**：Shadow 的 reset 姿态（`shoulder_lift=-1.63, elbow=-1.51, wrist_1=-3.02…`）
让腕部相机**朝向了背离工作台的方向**。腕相机装在 `robot/wrist_3_link` 上，其朝向由机器人
初始位姿决定，不是方法的一部分。

**后果**：这条外测当前**只覆盖"仅前视"路径**，辅助腕视分支完全没被激励。
冻结方法在 Shadow 域上等价于 `no_relook`（无可达视角可用）。

---

## 5. 两条处理路径（需 PI 择一）

| 路径 | 内容 | 是否合规 | 代价 |
|---|---|---|---|
| **(a) 适配接口** | 把 Shadow 的 reset 姿态改成与 XHand 同类的"朝向工作台"位姿，再跑 60 条 | ✅ 属于指南允许的「适配接口」；改变的是机器人初始化，不是方法 | 半天 |
| **(b) 按实报告** | 如实写：冻结方法在 Shadow 域腕视不可用，外测只验证前视路径 | ✅ 最保守，且本身就是有价值的迁移结论 | 1 天（写作） |

**建议先做 (a) 再报告 (b)**：先确认"给了可用的腕视后方法能不能迁移"，再把
"未适配时腕视不可用"作为限制写出。两者并不冲突，且 (a) 只改初始位姿，不碰方法。

---

## 6. 离心机关系探针：任务可加载，但几何完全不同

| 项 | Shadow-Centrifuge-Insert |
|---|---|
| site 名 | `centrifuge/adapter-7x50-0-slot-bottom0/middle0/…` |
| 结构 | **离心机转子 + 7×50 适配槽**，不是 5×2 十孔架 |
| 相机 | 320×240，同样无内参（fovy 58°） |
| 结论 | 可加载；但**不能复用十孔架的 `gap=36 mm` / 5×2 网格逻辑**，需按适配槽几何单独实现 |

该探针正是指南所说的「同一句指令换预占槽」——同一目标槽、不同预占槽 ⇒ 应选槽与预测槽不同。
目前**尚未实现**，估 1 天。

---

## 7. 产物

```
shadow60/episodes_shard_0.jsonl        60 条 Shadow 外测 manifest（含 fovy 推导内参）
shadow60/images/                       front/back 各 60 张（240×320）
shadow60/images/p060_..._post_back.png 腕视样例：画面只有房间
dump_shadow_transfer.py                复用冻结 dump 机制（schema 与 XHand 一致）
```
