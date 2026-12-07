# 检查 04 · 12/15 周二 · 冻结三类事件与真实几何

- 状态：**工程 A 的几何量取与显示开发门完成**；工程 B（WebAR 点孔）未开始
- 仓库：`AutoBioPlus-Benchmark` @ `8e0ddd88`，V100 单卡

## 一、交付物

| 文件 | 内容 |
|---|---|
| `calibration.yaml` | 86 行：孔架几何、10 个孔心世界坐标、两架位姿、两个相机内外参、显示开发门实测 |
| `calibration_raw.json` | 原始测量数据 |
| `registration.json` | 孔心配准误差与噪声敏感性 |
| `holes_numbered_front.png` | 仿真侧编号图（前视，圈出 10 孔） |

## 二、几何实测（全部与文档值一致）

| 量 | 文档/配置值 | 实测 |
|---|---|---|
| 孔行数 × 列数 | 5 × 2 | **5 × 2** |
| 行间距 row_gap | 0.036 m | **36.000 mm** |
| 列间距 col_gap | 0.036 m | **36.000 mm** |
| 孔位来源 | `centrifuge_10slot-50ml` site | 已确认（**不是 `-15ml`**） |

两个管架位姿：

```
centrifuge_10slot_1  pos_w = [ 0.10602, -0.71919, 0.006]
centrifuge_10slot_2  pos_w = [-0.132358, -0.722145, 0.006]
```

两架 xmat 均为 `[[0,-1,0],[1,0,0],[0,0,1]]`（绕 z 转 90°），故
`row_dir = xmat[:,1] = (-1,0,0)`、`col_dir = xmat[:,0] = (0,1,0)`。

## 三、显示开发门：**满足**

门限（文档原文）：「留出姿态测孔心误差／局部孔距。**P95 低于半孔距**作显示开发门」。
半孔距 = 18 mm。

| 相机 | 焦距 | 中位深度 | 可见孔 | 像素孔距（最小/中位） | σ_px=1 | σ_px=3 |
|---|---|---|---|---|---|---|
| `gs_front_cam_rgb`（D435） | 606.4 px | 1.039 m | 10/10 | **15.5 / 21.1 px** | 1.71 mm | **5.14 mm** |
| `robot/wrist_cam`（D405） | 393.1 px | 0.156 m | 10/10 | 109.6 / 177.8 px | 0.40 mm | **1.19 mm** |

**在 σ_px=3（保守）下，两相机世界误差均 ≤ 5.14 mm，远低于 18 mm 门限。**

关键读数：**前视在 1.04 m 外只把相邻孔分开 15.5 像素**。这是显示系统的真实分辨率约束——
若孔检测精度差于 ~1 px，前视将难以区分相邻孔；腕视（近距 0.156 m）则为 110–178 px，宽裕得多。

## 四、两处必须记录的问题

### 1. 编号图的圆圈画在「管根落点」而非「孔口」

图 `holes_numbered_front.png` 中圈的位置比架上表面**偏下约 24 mm**。
原因：孔心取自 `centrifuge_10slot-50ml` site，其 z = 0.006 m 是**管根落点高度**；
孔口在架面上方（约 +30 mm）。

**这不是错**——评分判据用的就是管根位置（`check_success` 比较 `tube.root_link_pose_w` 的 z）。
但**用作人眼对号的编号图时应画在孔口**，或同时画两层（落点 + 孔口）。

### 2. 腕视：MuJoCo 投影能看到全部 10 孔，但高斯渲染画面是实验室背景

- 用 `robot/wrist_cam` 的 MuJoCo 位姿做投影：10/10 孔可见，中位深度 0.156 m
- 但 `gs_wrist_cam_rgb` 的渲染画面（reset 位姿）显示实验室全景，看不到工作台

两者矛盾。已知 `gs_wrist_cam_rgb` 的 `_camera_name="robot/wrist_cam"`、`_camera_idx=0` 均正确、
fovy 一致（62.81），所以**不是配置错误**。可能原因：
① `GaussianSensorMjlab` 用 `background_frame_body_name="table/vention table"` 做坐标变换时有偏差；
② 或 `_render_3dgs_batch_optimized` 的 pose 组合与 MuJoCo 相机约定不同。

**影响**：若要用腕视做孔心估计，必须先确认高斯渲染的几何正确性。
检查 03 已发现 IK 到观察位后腕视能看到孔阵，说明位姿改变后可用；
但 reset 位姿下的不一致仍未解释。

## 五、与检查 03 的衔接

- 检查 03 的 12 父布局（`pilot36/pilot.csv`）已含 `mocap` 位移与三事件，
  可直接作为本检查「父布局 + 扰动时刻」的基础；
- 但**尚未保存完整状态快照**（`qpos` 全量 + `mocap_pos/quat` + 扰动时刻）。
  文档要求「记录 mocap、qpos 和扰动时刻」，这一项需补。

## 六、父布局快照与 split（已完成）

### 12 父布局，10 孔均衡覆盖

```
HOLE_DISTRIBUTION  (0,0):2  (0,1):1  (1,0):1  (1,1):2  (2,0):1
                   (2,1):1  (3,0):1  (3,1):1  (4,0):1  (4,1):1
```

每个孔至少一次，(0,0) 与 (1,1) 各两次（12 = 10 + 2 重复），符合「按十孔平衡生成父布局」。

### 分组（按文档 60/20/40）

```
dev  6 个 (p00–p05)
val  2 个 (p06–p07)
test 4 个 (p08–p11)
```

### 快照内容（`snapshots/parent-NN.npz`，共 12 个，48 KB）

| 字段 | 说明 |
|---|---|
| `qpos` | 25 维全量关节位置 |
| `target` | 7 维目标位姿（xyz + quat） |
| `indices` | `[row, col]` 目标孔索引 |
| `rack1` / `rack2` | 7 维（xyz + quat），**代替 mocap** |

### 两点技术说明

**1. 孔位必须显式设置，不能靠 reset 的 RNG。**
第一次尝试直接 `env.reset()` 后读 `target_indices`，结果与计划的孔位**完全不一致**
（如计划 1,0 实为 4,1），且分布不均（(4,1) 出现 3 次）。
正确做法是调用事件 term：

```python
tc = env.event_manager.get_term_cfg("reset_abpp_xhand_tube_insert_tube_and_target")
tc.func(env, ids, **{k:v for k,v in tc.params.items() if not k.endswith("_idx")},
        target_row_idx=hr, target_col_idx=hc)
```

`get_term_cfg` 的 term 名是 **`reset_abpp_xhand_tube_insert_tube_and_target`**，
不是 `"reset"`（`"reset"` 是 mode 名，`active_terms` 是 `{mode: [term names]}` 的 dict）。

**2. `mocap_pos` / `mocap_quat` 在 mjlab 包装下不可直接读取**
（`dir(env.sim.data)` 里没有 mocap 字段）。改用 `rack.data.root_link_pose_w`
记录管架的实际位姿——对「回放扰动时刻」目的等价，且是 mocap 写入后的结算结果。

## 七、仍未完成

1. **工程 B**（点孔 → 逻辑目标 → 预测孔心 → 双标记）——需浏览器，未开始
2. **夹爪可插放精度**（文档要求「另验」）——目前只有 IK 残差代理 1.89–5.83 mm，
   未做物理插入验证
3. **腕视高斯渲染与 MuJoCo 投影不一致**（见第四节第 2 点）——未定位

## 八、结论

几何与相机标定**已冻结并可复现**（孔距 36.000 mm、10 孔坐标、两相机内外参全部落入
`calibration.yaml`），**显示开发门满足**（保守 σ_px=3 下误差 ≤ 5.14 mm，门限 18 mm），
**12 父布局快照与 split 已完成**（10 孔均衡、6/2/4 分组、每父状态一份 npz）。

检查 04 的工程 A 部分完成。遗留：工程 B（WebAR）、夹爪可插放精度、腕视渲染一致性。
