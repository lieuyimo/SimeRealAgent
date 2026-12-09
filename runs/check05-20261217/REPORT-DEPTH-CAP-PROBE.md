# 深度管盖回波探针报告

日期：2026-12-09　　结论：**方法二的物理前提成立**（管盖深度回波可分辨，7/8 检出、0/72 误报）

---

## 0. 先纠正上一条的错误说法

我此前说「原数据集没有深度」。**不准确。** 准确情况是：

| 层 | 情况 |
|---|---|
| 传感器能力 | 支持 `data_types ∈ {rgb, depth, segmentation}`，`mjlab_segmentation.py` 有 `_depth_torch` 通路 |
| 实际配置 | `make_gaussian_camera()` **未传 `data_types`** → 只渲 RGB |
| 生成脚本 | **算过深度**：`generate_xhand_360.py:310` 的 `scalar_depth_fn()` 用 `mujoco.mj_ray` 逐像素投射线供配准用（`depth_noise_std_m=0.002`） |
| 落盘 | **只存 RGB**。该函数是**惰性回调**——配准问哪几个像素就算哪几个，整幅深度图从未光栅化、从未写盘 |

即：**深度不是不存在，是从未保存**。重算不需要新物理、不需要标定，只是把已有的 `mj_ray` 包成整幅光栅化。

> 已知坑：**不要**用 `mujoco.Renderer.enable_depth_rendering()`。它在本 env 的尺度不可靠（`真实 = 5.11·depth − 2.63`，比例 0.667，残差 RMS **374 mm**），对毫米级判据是致命的。必须走 `mj_ray`。

---

## 1. 做了什麼

1. 给 `generate_xhand_360.py` 加**可选**深度落盘钩子：`--dump-depth-n N`（默认 0，关闭时对 canonical 360 条数据集零影响）。在 POST_RELEASE 前视渲染后，用 `mj_ray` 光栅化 640×480 全幅距离图（307,200 条射线/条），存 `depth_range + cp + rc + k + holes_true + gt_actual_rc`，累计 N 条后提前退出。
2. 在 lyg2049（A100）跑 shard 0，`--dump-depth-n 8`，得 8 条 episode 的深度图（覆盖三个 regime）。
3. 写 `probe_cap_depth.py` 做管盖平面检验。

---

## 2. 判据

橙色管盖（Ø34.7 mm，不透明 PP）顶面在世界系高度 `z_cap = 0.006 + 0.115 = 0.121 m`。

对每个槽，把**理想盖顶位置**投影到图像，测该像素邻域（5×5 中位）的距离，与**到管盖水平平面的解析斜距**比较：

$$t_{\text{exp}} = \frac{z_{\text{cap}} - c_{p,z}}{d_z}, \qquad \text{err} = (\text{measured} - t_{\text{exp}})$$

- 有管 → 射线打在盖面上，`err ≈ 0`
- 空槽 → 盖高 121 mm 远高于架顶 57 mm，射线**越过架体**打到远处，`err ≫ 0`
- 被机械臂挡住 → 打在前方的物体上，`err ≪ 0`

---

## 3. 结果

| episode | regime | 槽 | 实测 | 预期 | 误差 |
|---|---|---|---|---|---|
| p000_dev_moved | post_target_occluded | R1C1(tgt) | 0.9568 | 1.0770 | **−120.2 mm** ← 唯一漏检 |
| p000_dev_neighbor | post_target_occluded | R2C1 | 1.0451 | 1.0527 | −7.6 |
| p000_dev_normal | post_target_occluded | R1C1(tgt) | 1.0349 | 1.0420 | −7.0 |
| p001_dev_moved | post_nontarget_occluded | R1C2(tgt) | 1.0315 | 1.0396 | −8.0 |
| p001_dev_neighbor | post_nontarget_occluded | R2C2 | 1.0681 | 1.0750 | −6.9 |
| p001_dev_normal | post_nontarget_occluded | R1C2(tgt) | 1.0601 | 1.0667 | −6.6 |
| p002_dev_moved | post_target_occluded | R2C1(tgt) | 1.0762 | 1.0838 | −7.6 |
| p002_dev_normal | post_target_occluded | R2C1(tgt) | 1.0458 | 1.0522 | −6.3 |

```
判据 |err| <= 10 mm:
  有管槽   检出 7/8        误报 0/72
  命中残差 系统性偏置 -7.2 mm（可标定掉）
```

空槽的 `|err|` 中位 **205.5 mm**，与有管槽的 **7.3 mm** 相差近 30 倍，分离非常干净。

### 唯一的漏检其实是正确行为

`p000_dev_moved` 是 `post_target_occluded`：机械臂被摆到目标槽视线前方（`occlude_along_los`）。实测 0.9568 比盖平面**近 120 mm** —— 射线打在了前方遮挡物上。也就是说该统计量在同一帧里同时给出两个信号：

- **有干净盖面回波** ⇒ 管子存在
- **打到比盖面更近的东西** ⇒ 视野被挡

这正是方法二需要的「物理遮挡 vs 感知歧义」分离，比单纯"有管/无管"更有用。

---

## 4. 与 Blackwell 论证的关系

前两轮探针（CC-VOI、R-VOI）失败的原因一致：都在**同一份单帧 2D 特征**上做单调标量门控，只能沿同一条帕累托前沿滑动。

这次不同：**深度管盖回波是与 MobileNetV3 的 RGB crop 完全独立的物理量**。它满足 Blackwell 信息优势的条件，因此**在原理上有机会把前沿往前推**，而不是沿前沿滑动。

---

## 5. 诚实边界

1. **n = 8 条 episode，8 个正例**。样本很小，只够说"信号存在且干净"，不够说"在全数据集上稳定"。
2. **阈值敏感**：`|err| ≤ 10 mm` 时 0/72 误报；放宽到 50 mm 就变成 3/72 误报。工作点必须标定，不能随手取。
3. **仿真深度无噪声**。真机 D435i 实测中位抖动 0.466 mm（远小于 10 mm），但真实橙色管盖的反射特性需要在真机上复核。
4. **尚未接入信念**。本次只验证了「信号可分辨」，还没有把它变成 `post_belief` 的输入。中间这一步有风险——CC-VOI 的反事实坍缩就是在这里把 `false_accept` 从 0 推到 28% 的。
5. 也没证明它能降低补看率。信号存在 ≠ 前沿前移。

---

## 6. 若要继续，下一步

| 步骤 | 成本 | 风险 |
|---|---|---|
| 为 dev180 光栅化深度 | 约 10–15 s/episode ⇒ **30–45 min** | 低（脚本已验证） |
| 把管盖判据接进 `post_belief`：仅对**几何上确定无遮挡**的槽消除 `occluded` 类，槽内按 `empty:occupied` 似然比重归一化，**绝不删槽、绝不转移质量** | 半天 | **中高**（一旦犯 CC-VOI 的错误就重演 28% FA） |
| 重跑评测，只看 dev180 | 2 s | 低 |

---

## 7. 复现

```bash
# 1) 在仿真机上渲深度（lyg2049 验证过）
MUJOCO_GL=egl TORCH_EXTENSIONS_DIR=... \
  generate_xhand_360.py --out-dir OUT --shard-id 0 --num-shards 1 --dump-depth-n 8
# 2) 检验
python3 probe_cap_depth.py depth_probe/depth_*.npz
```

> 运行要点：必须把 venv 的 `bin` 放进 PATH（否则 `torch.utils.cpp_extension` 找不到 `ninja`），
> 并设 `TORCH_EXTENSIONS_DIR=/data/webar_check05/cache/torch_extensions` 复用已编译的 gsplat 扩展。
