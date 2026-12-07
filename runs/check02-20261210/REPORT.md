# 检查 02 · 12/10 周四 · 逐项交三张官方复现卡

- 仓库：`AutoBio-Plus/AutoBioPlus-Benchmark` @ `8e0ddd88c465fe3dbb01aa08e3f94b35e93d15d0`
- 执行：V100（aiab-scifn），单卡 `CUDA_VISIBLE_DEVICES=1`，`num_envs=1`
- 状态：**三张卡全部完成**（采集回合 / zarr / 视频 / 官方判定 / 正例+构造反例）

## 一、三张卡总览

| 任务 | 场景 | 相机 | 采集 | zarr | 视频 | 判定正例 | 反例 |
|---|---|---|---|---|---|---|---|
| ABPP-XHand-Tube-Insert | lab2 | front + wrist（480×640） | ✅ 1/1，357 步，141.5 s | 625 KB | mp4 + png | ✅ True | 3/3 False |
| ABPP-Shadow-Tube-Insert | lab3 | front + **left** + wrist（240×320） | ✅ 1/1，390 步 | 25 MB | mp4 + png | ✅ True | 3/3 False |
| ABPP-Shadow-Centrifuge-Insert | lab1 | front + **left** + wrist（240×320） | ✅ 1/1，424 步，185.9 s | 27 MB | mp4 + png | ✅ True | 3/3 False |

## 二、最重要的发现：三个任务的判据签名完全不同

这是本次检查最有价值的产出，直接对应文档第四节「必要的评分回归」。

### 1. ABPP-XHand-Tube-Insert（缓存目标位姿）

```python
params: max_tube_target_xy_dist=0.015, min_tube_z=0.005, max_tube_z=0.007
target: env.abpp_xhand_tube_insert_target_tube_pose_w   ← reset 时缓存
判据:   ‖tube_xy − target_xy‖ < 15 mm  且  tube_z ∈ (5, 7) mm
```

**目标来自 reset 缓存**，架子若移动，评分仍用旧位置。

实测：`positive_at_target` → **True**；`neg_radial_20mm` / `neg_axial_above` / `neg_axial_below` → **False**。

### 2. ABPP-Shadow-Tube-Insert（派生真值，按架姿重算）

```python
params: rows=5, cols=2, row_gap=0.036, col_gap=0.036, height=0.0
        max_tube_target_xy_dist=0.015, min_tube_z=0.829, max_tube_z=0.831
target: rack_tube_positions_w(site_pose_w, rows, cols, row_gap, col_gap, height)
        → 展平 10 个孔位置 (1, 10, 3)，再按 target_indices=[row, col] 选孔
判据:   ‖tube_xy − target_xy‖ < 15 mm  且  tube_z ∈ (0.829, 0.831) m
```

**这是派生真值**：`site_pose_w` 是**当前架姿**，架子一动，10 个孔位置全部重算。
这正是文档要求的「依据当前架姿和原行列重算」。

实测：`positive_at_target`（目标 = R3C0，world [-0.236, -0.318, 0.830]）→ **True**；
三个反例 → **False**。

### 3. ABPP-Shadow-Centrifuge-Insert（沿 slot 轴测量）

```python
params: max_tube_target_radial_dist=0.015
        min_tube_insertion_depth=0.05, max_tube_insertion_depth=0.1
target: env.centrifuge_final_tube_pose_w
axis:   把 (0,0,1) 用 target_quat 旋转 → slot 轴
depth:  −(tube_pos − target_pos)·axis        （沿轴负方向为正）
radial: ‖(tube_pos − target_pos) − depth·axis‖
判据:   radial ≤ 15 mm  且  depth ∈ (50, 100) mm
```

**不是世界 z 窗口**，而是沿随机化后的 slot 轴测量插入深度与径向偏差。
源码注释明确说明原因：「After release, the tube physically settles deeper than that pose,
so measure depth along the randomized slot axis instead of using a fixed world-Z window」。

实测：`positive_target`（depth = 75 mm）→ **True**；
`neg_radial_20mm` / `neg_depth_too_shallow`（20 mm）/ `neg_depth_too_deep`（120 mm）→ **False**。

## 三、对项目的直接含义

1. **主实验（XHand）的评分用的是缓存目标位姿**——这印证了文档说的「XHand 原评分读取重置时缓存的目标世界位姿」。
   若要测「移架」事件，必须**另算派生真值**（用当前架姿 + 原孔号），不能直接复用原评分。
2. **Shadow-Tube 已经是派生真值**，可以直接承接移架事件，无需改造。
3. **Centrifuge 用沿轴度量**，说明「世界 z 窗口」不是统一口径；跨任务比较时必须说明这一点。
4. 三个任务的 **z 尺度不同**：XHand 5–7 **mm**、Shadow-Tube 829–831 **mm**、Centrifuge 用沿轴 depth 50–100 mm。
   任何跨任务汇总表必须逐任务注明口径，不能混算。

## 四、观测键（各任务）

| 任务 | 观测键 | 相机分辨率 |
|---|---|---|
| XHand-Tube-Insert | `current_qpos`, `gs_front_cam_rgb`, `gs_wrist_cam_rgb`, `pinch_site_pose_w`, `slot1_site_pose_w`, `target_tube_pose_w`, `tube_body_pose_w`, `tube_cap_pose_w` | 480×640 |
| Shadow-Tube-Insert | `gs_front_cam_rgb`, `gs_left_cam_rgb`, `gs_wrist_cam_rgb` | 240×320 |
| Shadow-Centrifuge-Insert | `gs_wrist_cam_rgb`, `gs_front_cam_rgb`, `gs_left_cam_rgb` | 240×320 |

**Shadow 两个任务有三路相机（含 left）**，与文档「外测屏蔽左侧相机，使观察预算匹配」的要求一致。

## 五、采集回合（XHand 主实验）

```
命令  scripts/collect.py ABPP-XHand-Tube-Insert --num-envs 1 --no-balance-goals --num-episodes 1
结果  成功 1/1，attempts=0，steps=357，141.49 s/ep
zarr  logs/smoke-ABPP-XHand-Tube-Insert/ABPP-XHand-Tube-Insert/replay_buffer.zarr（625,614 B）
```

## 六、过程中排除的问题（供后续复用）

| 问题 | 根因 | 解法 |
|---|---|---|
| `uv run` 超时 | 触发依赖 sync | 直接用 `$WEBAR_DEXBIO_PYTHON` |
| `KeyError: ABPP-...` | 未触发注册 | 先 `import src.tasks` |
| `Ninja is required` | gsplat JIT | `export PATH=$(dirname $WEBAR_DEXBIO_PYTHON):$PATH` |
| `env.step()` 解包错误 | 非 4 元组 | 用 `out[0]` / `out[2]` |
| `qpos[i:j]` 维度错误 | qpos 是 `(num_envs, nq)` | 用 `q[0, i:j]` |
| body 名找不到 | 实体名与 body 名不同 | 用 `centrifuge_50ml/centrifuge_50ml_screw_body` |
| Shadow-Tube 目标取不到 | `rack_tube_positions_w` 返回 `(1, 10, 3)` 已展平 | 用 `pos[0, row*cols + col]` |

## 七、三个任务的采集回合（全部完成）

| 任务 | 命令参数 | 结果 | 耗时 | zarr |
|---|---|---|---|---|
| ABPP-XHand-Tube-Insert | `--num-envs 1 --no-balance-goals --num-episodes 1` | rc=0，1/1，357 步 | 141.5 s | 625,614 B |
| ABPP-Shadow-Tube-Insert | 同上 + `--out-dir logs/smokecsv-...` | rc=0，1/1，390 步 | ≈184 s | 25 MB |
| ABPP-Shadow-Centrifuge-Insert | 同上 | rc=0，1/1，424 步 | 185.9 s | 27 MB |

**seed 说明**：`--seed` 不是 `collect.py` 的参数（报 `Unrecognized options: --seed`），
正确的是 `--goal-balance-seed`（默认 0，只影响目标配额配平）。环境侧 seed 记录为 `None`。

## 八、遗留项

1. **lab6.ply / table.ply** 已到位（总计 486,715,907 B），但尚未用于任何任务验证。
2. **环境 seed 未显式设置**（`None`）。若要按文档要求逐卡记录 seed，需在 env cfg 层设置，
   而非 `collect.py` 参数。
3. **工程 B（AR.js / aiortc / 远端视频）** 不属于 A 项，仍未开始。

## 九、结论

**A 项三张卡全部完成：采集回合 + 官方判定 + 正例/反例 + 视频。** 三个任务的判据签名差异已查清并逐项实测验证，
其中 Shadow-Tube 的「派生真值」与 Centrifuge 的「沿轴度量」是两个此前未知的关键机制，直接决定移架事件的评分必须如何实现。

检查 03（12/11）可以在此基础上推进：12 父布局 × 三事件的 36 条开发先导，以及同一检查点复位后渲染两个可达腕位。


---

# 追加：`render_lerobot.py` 已补跑（数据链路完成）

## 三任务 LeRobot 数据集（`autobioplus_lerobot`，注意不是 `dexbiolab_lerobot`）

| 任务 | 版本 | episodes | frames | fps | 相机 | 体积 |
|---|---|---|---|---|---|---|
| ABPP-XHand-Tube-Insert | v3.0 | 1 | **357** | 30 | front, wrist1（2 路） | 2.5 MB |
| ABPP-Shadow-Tube-Insert | v3.0 | 1 | **390** | 20 | front, **left**, wrist1 | 4.9 MB |
| ABPP-Shadow-Centrifuge-Insert | v3.0 | 1 | **424** | 20 | front, **left**, wrist1 | 5.4 MB |

**帧数 357 / 390 / 424 与各自 `collect.py` 的控制步数完全一致**（`steps=357/390/424`），
说明 zarr → LeRobot 转换无损。

命令（三任务相同，仅换 `--input-zarr`）：

```bash
scripts/render_lerobot.py --num-envs 1 --format openpi \
  --input-zarr <zarr> --width 224 --height 224
```

## 与官方发布数据的对照（`ABPP-Shadow-Tube-Insert`）

| 字段 | 官方发布 | 本次 | 结论 |
|---|---|---|---|
| codebase_version | v3.0 | v3.0 | 一致 |
| fps | 20 | **20** | 一致 |
| 相机路数 | 3（front/left/wrist1） | **3** | 一致 |
| 图像分辨率 | 480×640 | 224×224 | 按文档用 `--width 224`，非默认 |
| episodes | 100 | 1 | 最小复现（检查 02 只要求一条回合） |
| frames | 38,336 | 390 | 随 episodes 比例 |

## 一个上游行为差异（需记）

- **XHand 任务 fps=30，两个 Shadow 任务 fps=20**。这是任务级配置差异，不是渲染参数问题。

## 至此数据链路状态

`list_envs` → `play` → `collect` → `render_lerobot` **四步全部跑通**，
三个任务的 zarr 与 LeRobot 数据集均已生成。

仍缺的只有学习策略评测链路（`thirdparty/openpi` 无 checkpoints、训练需 CUDA 13，
V100 sm_70 不支持），这一条按项目文档口径属「另外需要」的部分。
