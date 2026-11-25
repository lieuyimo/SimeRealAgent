# AutoBio 复现环境与基线实测记录 (`experiments/pilot_1130/`)

**记录日期**: `2026-11-21`  
**仓库来源**: `https://github.com/autobio-bench/AutoBio`（本地浅克隆目录：[../../third_party/AutoBio](../../third_party/AutoBio)）  
**复现脚本**: [../../scripts/reproduce_autobio_baseline.py](../../scripts/reproduce_autobio_baseline.py)

---

## 1. 可用运行环境配置（已在本机无 GPU 环境验证通过）

- **隔离虚拟环境**: `third_party/.venv_autobio`（CPython `3.12.15`）
- **最小实装核心依赖**（未安装 `torch`/`openpi`/VLA 权重等 GPU 重包）：
  - `mujoco==3.3.0`（加载原版 `./libmjlab.so.3.3.0` 插件正常，场景 `insert.xml` 编译为 `35 bodies`，`dt = 0.002 s`）
  - `numpy==2.5.4`、`scipy==1.17.1`
  - `jax==0.12.1` + `jaxlib==0.12.1`（CPU-only：`JAX_PLATFORMS=cpu`）
  - `toppra==0.6.11`（依赖 `matplotlib==3.11.2`）
  - `sympy==1.14.0`、`zstandard==0.25.0`、`tqdm==4.70.1`、`pyopengl==3.1.10`
- **关键环境变量**：
  - `JAX_PLATFORMS=cpu`（`kinematics.py` 中用 JAX 自动微分与 JIT 求解 UR5e 逆解）
  - `MPLCONFIGDIR=/tmp/matplotlib_cfg`（确保只读 `/home` 配置场景下 `toppra` 引入的 `matplotlib` 可写入字体缓存）
  - 运行前工作目录需切换至 `third_party/AutoBio/autobio`，以使 `transfer_centrifuge_tube.py` 第 3 行的 `./libmjlab.so.3.3.0` 相对路径正常加载。

---

## 2. 原版 `transfer_centrifuge_tube.py` 基线运行实测 (`seed=0`)

运行命令：

```bash
third_party/.venv_autobio/bin/python scripts/reproduce_autobio_baseline.py --seed 0
```

真实输出摘要（已同步写入 [pilot_trials.csv](pilot_trials.csv) 与 [pilot_trials.jsonl](pilot_trials.jsonl)，轨迹目录 [trajectories/autobio_base_seed0/](trajectories/autobio_base_seed0/)）：

| 实测字段 | `seed=0` 实测值 | 说明 / AutoBio 原始判据 |
| :--- | :--- | :--- |
| 任务提示 (`task_prompt`) | `pick up the centrifuge tube and move it to the other rack, row 0, col 4` | `rack1 -> rack2 (r0, c4)` |
| 管体起点 (`start_body_pos_m`) | `[0.318, -0.128, 0.830]` m | 管帽位置 `z = 0.94965 m`（管高 `119.65 mm`） |
| 目标孔位 (`target_slot_pos_m`) | `[0.318, 0.128, 0.830]` m | 跨架单管单孔固定参照 |
| 原版抓点相对管底高度 (`grasp_height_mm`) | **`114.65 mm`** | 原版专家脚本 `cap_pos - 0.005 m` |
| 原始评分 (`raw_score`) | **`1.0`** (`passed = true`) | `horiz_err < 15.0 mm` 且 `0.829 < z < 0.831 m` |
| 最终水平偏移 (`final_horiz_err_mm`) | **`0.993 mm`** | 远小于 `15.0 mm` 阈值 |
| 最终管体世界高度 (`final_body_z_m`) | **`0.829803 m`** | 落在 `(0.829, 0.831) m` 区间内 |
| 最终倾角 (`final_tilt_deg`) | **`0.003 deg`** | 基本完全直立 |
| 过程中最大抬升增量 (`max_lift_rise_mm`) | **`97.803 mm`** | 验证成功抓起并跨架越过架沿 |
| 仿真步数与墙钟耗时 | `5201` 步（`10.4 s` 物理时间），墙钟 `15.276 s` | 无 GPU 纯 CPU 可流畅执行（约 15 秒/trial） |

---

## 3. 对下一阶段（11/24–25 固定条件 1D `grasp_height` 扫描）的几何约束发现

从场景文件直接读取到的物理尺寸（供后续 1D 扫描锚定边界）：
1. **离心管几何**（`model/object/centrifuge_50ml_screw.xml`）：管身圆柱 `body_cyl` 为 `[0, 114.65] mm`（中心 `57.325 mm`，半高 `57.325 mm`，半径约 `14 mm`），管盖位置 `z = 119.65 mm`。
2. **十孔架遮挡范围**（`model/object/centrifuge_10slot.gen.xml`）：架体隔板高度 `±30 mm`（相对于架体中心 `z = 0.854 m`，顶沿约 `z = 0.884 m`，高出管底起点 `0.830 m` 约 `54 mm`）。因此管身上部 **约 `55–119 mm`** 露出在架体上方可供夹爪接近，下方 **`< 54 mm`** 会与源架/目标架隔板发生遮挡或碰撞。
3. **11/24–25 扫描策略**：在固定 `seed=0`（即固定管源孔 `-> rack2 (row 0, col 4)` 与其余控制器/释放偏移参数）下，通过继承 `Insert.Expert` 的 [../../scripts/sweep_autobio_grasp_height.py](../../scripts/sweep_autobio_grasp_height.py) 只调整 `grasp_height_mm`，真实测得接近受阻、滑落与稳定入孔的毫米边界 $\Delta h_{\text{sens}}$。

---

## 4. 11/24–25 1D `grasp_height` 自适应扫描实测结果（14 次扫描 + 1 次基线 = 15 条真实记录）

运行命令：

```bash
third_party/.venv_autobio/bin/python scripts/sweep_autobio_grasp_height.py --seed 0 --adaptive
```

汇总结果（完整逐 trial 指标见 [sweep_1d_summary.json](sweep_1d_summary.json)，已全部写入 [pilot_trials.csv](pilot_trials.csv) / [pilot_trials.jsonl](pilot_trials.jsonl)）：
- **可行总体区间**：`[65.0, 130.0] mm`（跨度 $\Delta h_{\text{sens}} = 65.0\text{ mm}$，稳健无碰撞核心区为 `[85.0, 130.0] mm`）。
- **四阶段真实物理失败边界清晰分化（共 8 成功 / 7 失败）**：
  1. `45.0 mm` $\rightarrow$ **`approach` 失败**：夹指碰撞架沿/受阻，`approach_z_err_mm = 10.17 mm`，管体被撞偏后倾角 `88.23 deg`、水平误差 `305.92 mm`。
  2. `55.0 mm` / `60.0 mm` $\rightarrow$ **`insert` 失败**：夹指偏低，能抓起并运到目标孔上方（`post_transport_horiz_err = 3.17–3.98 mm`），但降落插入时指垫干涉孔沿，最终落位深度偏低（`z = 0.8280–0.8285 m < 0.829 m`）且水平偏出 `8.04–11.65 mm`。
  3. `62.5 mm` $\rightarrow$ **`transport` 滑落**：起升 `88.9 mm` 后水平平移途中脱手坠落（`z = 0.014 m`，`tilt = 87.88 deg`，`horiz_err = 325.86 mm`）。
  4. `65.0 mm` vs. `75.0 mm` $\rightarrow$ **下沿非单调 Pocket 现象**：`65.0 mm` 侥幸成功入孔（`1.62 mm`），但 **`75.0 mm` 在 `insert` 阶段发生孔沿刮擦**（`z = 0.8284 m`，`tilt = 5.10 deg`），说明靠近下边界的一次偶发成功不足以保证邻域稳健，需要 `VERIFY` 复验机制。
  5. `85.0–130.0 mm`（含原版 `114.65 mm`）$\rightarrow$ **连续稳健可行带**：`horiz_err = 0.09–0.99 mm`，`tilt <= 0.003 deg`，`z ≈ 0.8298 m`。
  6. `132.5 mm` / `135.0 mm` $\rightarrow$ **`grasp` 陡崖失效**：高出 `119.65 mm` 管帽过多，合拢抓空（`lift_rise = -0.2 mm`，试管留在原孔位），仅 **`2.5 mm`** 即跌落失败（`130.0` 成功 vs. `132.5` 完全抓空）。

---

## 5. 11/26–27 开源 AutoBio 斜拍基准与 2×2 配对恢复回放 (`autobio_camera_bench`)

运行命令：

```bash
third_party/.venv_autobio/bin/python scripts/bench_autobio_oblique_pointing.py
```

1. **Part A — 开源斜拍投影误差拆解（[oblique_camera_open_source.json](oblique_camera_open_source.json)，`N=240`/动作）**：
   - 基于 `insert.xml` 开源相机参数：`table_cam_front`（世界坐标 `[1.2, 0.0, 1.45] m`，俯仰 `29.87 deg`）与 `table_cam_left`（`[0.0, -1.2, 1.45] m`，`26.95 deg`），测试原生 `1280x960` 与 HuggingFace LeRobot `224x224`。
   - **确定性圆柱视差（无任何 PnP 噪声）**：平面射线相交相比 $R=14.0\text{ mm}$ 管壁前表面均值偏低 `7.22–8.16 mm`（最大 `8.86 mm`）。
   - **总体误差对比**：`initial` = **`9.256 ± 6.502 mm`**（`max 34.56 mm`），`repick` = **`8.924 ± 6.621 mm`**，`realign` = **`2.545 ± 2.092 mm`**（`1280x960` 下 **`1.544–1.580 mm`**）。
2. **Part B — 真实 MuJoCo 2×2 配对恢复对照（[paired_recovery_2x2.json](paired_recovery_2x2.json)，12 次 rollout，已同步写入 `pilot_trials.{csv,jsonl}`）**：
   - **落地错误（`A1/A2`）**：`initial` `0/2` $\rightarrow$ `realign` **`2/2`**（`h=122.8 / 85.6 mm` 成功入孔）；`repick` **`0/2`**（仍 `132.5 mm` 抓空 / `57.5 mm` 坠落）。
   - **建议效用错误（`B1/B2`）**：`initial` `0/2` $\rightarrow$ `realign` **`0/2`**（`132.8 mm` 抓空 / `58.1 mm` 运输坠落）；`repick` **`2/2`**（`110.4 / 95.3 mm` 成功入孔）。

---

## 6. 首轮 7D 真物理 AutoBio MuJoCo 对比基准（`210` 次 rollout，$B=10, H=2, \text{seeds}=\{0,1,2\}$）

运行命令（`spawn` 4 进程并行，单线程 BLAS/OMP）：

```bash
PYTHONPATH=src third_party/.venv_autobio/bin/python scripts/run_autobio_bbo_benchmark.py --workers 4 --budget 10 --human-budget 2 --seeds 0 1 2
```

结果文件：[autobio_7d_bbo_summary.json](autobio_7d_bbo_summary.json)（总计 `21` 个 job / `210` 次真实 MuJoCo rollout，墙钟 `565.55 s`，逐 trial 轨迹见 [autobio_7d_bbo_trials.jsonl](autobio_7d_bbo_trials.jsonl)）：

| `label` | `regime` | `runs` | `success` | `mean_best_feasible_obj` | `mean_first_success_trial` | `mean_human_queries` | `mean_human_sec` | `verified_rate_pct` | `mean_wall_sec` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_STANDARD_CBO` | `cold_start` | 3 | 3/3 (100.0%) | 0.6792 | 1.33 | 0 | 0.0 | 0.0% | 114.19 |
| `B2_STATIC_PRIOR_BO` | `noisy_oblique` | 3 | 3/3 (100.0%) | 0.6711 | 1.33 | 0 | 8.5 | 0.0% | 118.43 |
| `B2_STATIC_PRIOR_BO` | `misleading` | 3 | **0/3 (0.0%)** | `null` | `null` | 0 | 8.5 | 0.0% | 51.77 |
| `B4_INTERACTIVE_BO` | `noisy_oblique` | 3 | 3/3 (100.0%) | 0.6821 | 5.33 | 2 | 18.0 | 0.0% | 95.45 |
| `FULL_AGENTIC_WEBAR_BBO` | `noisy_oblique` | 3 | 3/3 (100.0%) | 0.6667 | 1.33 | 0 | 8.5 | 100.0% | 128.15 |
| `FULL_AGENTIC_WEBAR_BBO` | `misleading` | 3 | **3/3 (100.0%)** | **0.6587** | **4.0** | **1** | **14.5** | **100.0%** | 111.84 |
| `ABLATION_NO_PRIOR_REV` | `misleading` | 3 | 3/3 (100.0%) | 0.6441 | 4.0 | 1 | 14.5 | 100.0% | 73.21 |

---

## 7. 高难度物理变体 7D AutoBio MuJoCo 对比基准（`autobio_cluttered_wet_7d`，`480` 次 rollout，$B=12, H=2, \text{seeds}=\{0..4\}$）

物理改型方式（不修改 `third_party/AutoBio` 任何文件，加载时通过 `MjSpec` 与 `MjModel` 注入）：
- `spec.memory = 64 MB`（避免窄间隙碰撞接触约束溢出）
- 中央生物安全隔墙 `bench_barrier_wall`（顶面 `z=0.992 m`，高出管底 `162 mm`）
- 源孔冷却护套 `cryo_collar_0..3`（高出管底 `92 mm`，限制抓握区间）与目标精密导套 `target_collar_0..3`（内孔 `±15.5 mm`，仅 `1.5 mm` 侧向余量）
- 管体及管盖质量/惯量 `6x`（`~0.202 kg`），`geom_priority=1`、`friction=[0.14, 0.001]`，并联合监控举升/放入最大轴向滑移速度 `qvel[z]`

运行命令：

```bash
PYTHONPATH=src third_party/.venv_autobio/bin/python scripts/run_autobio_bbo_benchmark.py --variant cluttered_wet --workers 4 --budget 12 --human-budget 2 --seeds 0 1 2 3 4
```

结果文件：[autobio_hard_7d_bbo_summary.json](autobio_hard_7d_bbo_summary.json)（`40` 个 job / `480` 次真实 MuJoCo rollout，墙钟 `1288.98 s`，逐 trial 轨迹见 [autobio_hard_7d_bbo_trials.jsonl](autobio_hard_7d_bbo_trials.jsonl)）：

| `label` | `regime` | `runs` | `success` | `mean_best_feasible_obj` | `mean_first_success_trial` | `mean_human_queries` | `mean_human_sec` | `verified_rate_pct` | `mean_wall_sec` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1_STANDARD_CBO` | `cold_start` | 5 | **0/5 (0.0%)** | `null` | `null` | 0 | 0.0 | 0.0% | 70.38 |
| `B2_STATIC_PRIOR_BO` | `noisy_oblique` | 5 | 5/5 (100.0%) | 0.6322 | 3 | 0 | 8.5 | 0.0% | 154.07 |
| `B2_STATIC_PRIOR_BO` | `misleading` | 5 | **0/5 (0.0%)** | `null` | `null` | 0 | 8.5 | 0.0% | 79.80 |
| `B4_INTERACTIVE_BO` | `noisy_oblique` | 5 | 3/5 (60.0%) | 0.6293 | 8 | 2 | 18.0 | 0.0% | 104.17 |
| `FULL_AGENTIC_WEBAR_BBO` | `noisy_oblique` | 5 | **5/5 (100.0%)** | **0.6381** | **2.2** | 0.4 | 10.9 | 80.0% | 185.74 |
| `FULL_AGENTIC_WEBAR_BBO` | `misleading` | 5 | **5/5 (100.0%)** | 0.6268 | 5.8 | 2 | 20.5 | 100.0% | 178.09 |
| `ABLATION_NO_PRIOR_REV` | `misleading` | 5 | 3/5 (60.0%) | 0.6348 | 4.67 | 1.6 | 18.1 | 60.0% | 128.18 |
| `ABLATION_NO_STAGE_CREDIT` | `misleading` | 5 | 2/5 (40.0%) | 0.6203 | 4 | 2 | 26.5 | 40.0% | 97.36 |

---

## 8. 实验 A：`-VoIAskGate` 消融、`H=0` 跨任务选择性迁移与多孔位泛化（`37` 作业 / `444` 次 rollout）

关键机制验证：在 [spatial_guidance.py](../../src/webar_bbo/spatial_guidance.py) 中当 `obstacle_raised=True` 时对 `CLEARANCE_DEPENDENT` 的 `pre_place_height` 中心执行相对障碍增量 $\Delta h_{\text{obs}}$ 平移，同时放大 `prior_std * 2.0`、清除过时 `hard_bounds` 并衰减 `confidence * 0.65`。

运行命令：

```bash
PYTHONPATH=src third_party/.venv_autobio/bin/python scripts/run_autobio_experiment_a.py --workers 4 --budget 12 --human-budget 2
# 修复 relative-clearance 迁移逻辑后仅重跑 TRANSFER_SELECTIVE_SCOPE (5 jobs / 60 rollouts) 并原子合并：
PYTHONPATH=src third_party/.venv_autobio/bin/python scripts/run_autobio_experiment_a.py --workers 4 --budget 12 --human-budget 2 --only-label TRANSFER_SELECTIVE_SCOPE --merge-existing
```

结果文件：[autobio_exp_a_summary.json](autobio_exp_a_summary.json)（`37` 个 job / `444` 次真实 MuJoCo rollout，逐 trial 轨迹见 [autobio_exp_a_trials.jsonl](autobio_exp_a_trials.jsonl)）：

| `block` | `label` | `regime` | `runs` | `success` | `mean_best_feasible_obj` | `mean_first_success_trial` | `mean_human_queries` | `mean_human_sec` | `verified_rate_pct` | `mean_wall_sec` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `voi_ablation` | `ABLATION_NO_VOI_GATE` | `noisy_oblique` | 5 | 5/5 (100.0%) | 0.6443 | 2.2 | 2 | 21.1 | 100.0% | 185.11 |
| `selective_transfer` | `TRANSFER_COLD_START` | `transfer_cold` | 5 | **0/5 (0.0%)** | `null` | `null` | 0 | 0.0 | 0.0% | 70.25 |
| `selective_transfer` | `TRANSFER_NAIVE_STATIC` | `transfer_naive_static` | 5 | **0/5 (0.0%)** | `null` | `null` | 0 | 8.5 | 0.0% | 87.93 |
| `selective_transfer` | `TRANSFER_NAIVE_WITH_REV` | `transfer_naive_rev` | 5 | 1/5 (20.0%) | 0.6594 | 4 | 0 | 8.5 | 20.0% | 96.85 |
| `selective_transfer` | **`TRANSFER_SELECTIVE_SCOPE`** | `transfer_selective` | 5 | **5/5 (100.0%)** | **0.6587** | **2.4** | **0** | 8.5 | **100.0%** | 172.65 |
| `multi_layout` | `MULTI_B1_STANDARD_CBO` | `cold_start` | 3 | 0/3 (0.0%) | `null` | `null` | 0 | 0.0 | 0.0% | 102.18 |
| `multi_layout` | `MULTI_B2_STATIC_PRIOR_BO` | `misleading` | 3 | 0/3 (0.0%) | `null` | `null` | 0 | 8.5 | 0.0% | 133.75 |
| `multi_layout` | `MULTI_FULL_AGENTIC_WEBAR_BBO` | `noisy_oblique` | 3 | **1/3 (33.3%)** | 0.6003 | 4 | 2 | 20.5 | 33.3% | 187.74 |
| `multi_layout` | `MULTI_FULL_AGENTIC_WEBAR_BBO` | `misleading` | 3 | **1/3 (33.3%)** | 0.5433 | 7 | 2 | 20.5 | 33.3% | 188.32 |
