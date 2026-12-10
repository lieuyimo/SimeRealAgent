# 数据字典、指标对照表与种子表

依据 `docs/GUIDELINE-Innov26-WebAR.md` 检查 01 / 02 / 04 的写作组交付项。三份
此前记为"未见交付物"，本轮补齐。

版本：仓库 `8e0ddd88`；论文稿私有库见提交历史。所有数字可追到文件与字段。

---

## 一、数据字典

### 1.1 原始与派生数据

| 数据 | 路径 | 规模 | 官方 / 派生 | Agent 可见 |
|---|---|---|---|---|
| 上游仓库 | `upstream/DexBioLab` @ `8e0ddd88` | 14 个 `ABPP-` 任务 | 官方 | 代码 |
| 场景 PLY | `lab1`–`lab6`, `table` | 7 个 | 官方 | 背景渲染 |
| Shadow-Tube 官方数据 | HF 数据卡 | 100 条 / 38,336 帧 | 官方 | RGB（左侧永不读） |
| Shadow-Centrifuge 官方数据 | HF 数据卡 | 100 条 / 43,231 帧 | 官方 | RGB（左侧永不读） |
| 数字孪生主数据集 | `runs/check05-20261217/`（生成脚本 `generate_xhand_360.py`） | **360 条 = 120 父布局 × 3 事件** | 派生 | 见 1.3 |
| 深度管盖探针 | `v2_vr_sprint/capdepth_probe_v2.json` | 240 条 | 派生 | 仅评估 |
| 深度测试确认 | `v2_vr_sprint/capdepth_test120_confirmation.json` | 120 条 | 派生 | 仅评估 |
| 视角几何探针 | `v2_vr_sprint/view_geometry_probe.json` | 单次几何量测 | 派生 | 仅评估 |
| Shadow 外测 | `runs/check05-20261217/shadow60/` | 60 条 = 20 父布局 × 3 事件 | 派生 | 见 1.3 |
| 人因试次池 | `runs/check06-20261218/trial_pool.json` | 36 条 = 3 块 × 12 | 派生 | 见 1.3 |

> 注意区分两个「父布局数」：检查 04 的冻结快照是 **12 个父布局**（用于几何量测），
> 主数据集是 **120 个父布局**（60 dev / 20 val / 40 test）。

### 1.2 划分

| 划分 | 父布局 | 条数 | 用途 |
|---|---|---|---|
| dev | 60 | 180 | 表示训练、`p_vis` 估计、深度前线扫描 |
| val | 20 | 60 | 分视角温度标定、通道误差 Laplace 估计、基线调参 |
| test | 40 | 120 | **封板**；参数全锁、单次、结果好坏都报 |

划分按**父布局 ID**，不按 episode，因此同一父布局的三事件必在同一划分。

### 1.3 episode 记录字段（`episodes_shard_*.jsonl`）

| 字段 | 含义 | 来源 |
|---|---|---|
| `episode_id` | `p{pid:03d}_{split}_{event}` | — |
| `pid` / `split` / `event` | 父布局、划分、事件（normal/moved/neighbor） | 调度表 |
| `regime` | clear / pre_occluded / post_target_occluded / post_nontarget_occluded | 构造 |
| `target_rc` | 目标槽 (row, col) | 调度表 |
| `pre_grasp.*` | 抓取前前视配准：`rack_shift_est_mm`、`visible_ratio`、`n_sol`、`n_sol_mod180`、`res_mm`、`est_holes_w` | 纯 RGB-D 配准 |
| `post_release.*` | 松手后前视：`K_front`、`cp_front`、`Rc_front`、`est_holes_w`、`pose_source`、`rack_shift_est_mm`、`reg_p95_mm_debug`、`front_img` | 同上 |
| `post_release.pose_source` | `post_front` / `pre_front_cached` / `t0_cached` | 首视是否可靠 |
| `hidden.pre_back` | 抓取前腕视：`rack_shift_est_mm`、`visible_ratio` | 腕视诊断 |
| `hidden.post_back` | 松手后腕视：`back_img`、`K_back`、`cp_back`、`Rc_back`、`est_holes_w` | 腕视裁剪用孔位 |
| `hidden.gt_*` | 真值：`gt_event`、`gt_actual_rc`、`gt_rack_shift_mm`、逐槽遮挡标签 | **仅评估** |

### 1.4 离线 dump 字段（`v2_vr_sprint/episode_dump_v2.jsonl`，360 条）

| 字段 | 含义 |
|---|---|
| `pre_grasp.front_visible_ratio` / `front_n_sol_mod180` / `front_margin` | 抓取前前视量 |
| `pre_grasp.front_belief_handcrafted` / `front_belief_state_ids` | 手工信念 |
| `post_release.front_probs_cal` / `back_probs_cal` | **分视角温度标定后**的 10×3 类概率 |
| `post_release.front_logits` / `back_logits` | 标定前 logits |
| `post_release.in_frame_front` / `in_frame_back` | 10 布尔，槽是否落在画内 |
| `post_release.joint_probs_front_raw` / `joint_probs_fused_raw` | 联合概率 |
| `derived_cfg` | 该条生成时所用的冻结参数快照 |

### 1.5 人因试次池字段（`trial_pool.json`）

顶层：`spec`、`seed`、`n_trials`、`n_blocks`、`regime_quota_per_block`、
`lock_sha256`（集合哈希）、`order_sha256`（顺序哈希）、`blocks`。

每条试次：`episode_id`、`pid`、`regime`、`event`、`target_rc`、`front_holes_uv`、
`K_front`、`cp_front`、`Rc_front`、`front_img`、`back_img`、`pre_front_img`、
`pre_back_img`、`back_holes_uv`、`front_probs`、`back_probs`、`gt_actual_rc`、
`pre_grasp`、`pre_back`。

---

## 二、指标对照表

指南第七节规划的**四图两表**与论文实物的对应关系。

| 指南图表 | 论文实物 | 状态 | 数据源 |
|---|---|---|---|
| 图 1 · 同一订单的三种现场变化 | `fig2_qualitative_regimes` | 部分（映射未正式对齐） | `assets/p08*_test_*.png` |
| 图 2 · 为什么值得补这一次 | 已并入 `fig4_evoi_benchmark` 的机位部分；选视主张已降级为「何时补看」 | 部分 | `evoi_probe_v2.json` |
| 图 3 · 正确率与补看成本 | `fig4_evoi_benchmark` + `fig7_depth_frontier` | 完成 | `test120_v2_summary.json`、`capdepth_curves_v2.json` |
| 图 4 · 操作员的首次处置 | **缺**（需人因数据，N=0） | 阻塞 | — |
| 表 1 · 任务、数据与权限 | `tab:data_permissions`（本轮新增，论文第 24 页） | 完成 | 本文第一节 |
| 表 2 · 域迁移、关系与实物 | **缺** | 部分：仅 Shadow-Tube 一格有数据 | `REPORT-SHADOW-TRANSFER.md` |
| （额外）图 3 · 配准验证 | `fig3_rgbd_verification` | 完成 | `pure_rgbd_verify.json` |
| （额外）图 5 · 闭环 | `fig5_closed_loop_10holes` | 完成 | `closed_loop_10holes.json` |
| （额外）图 6 · 工作台 | `fig6_webar_workbench` | 完成 | `webar_system_benchmark.json` |
| （额外）图 1 · 系统总览 | `fig1_system_overview` | 完成 | — |

### 2.1 逐指标核对（审计脚本已覆盖 54 项）

`paper/latex_neuro_symbolic/scripts/audit_manuscript.py` 从 10 个 JSON 读入，
逐字核对 54 项指标在 `main.tex` 中出现。覆盖：

| 来源 JSON | 核对内容 |
|---|---|
| `pure_rgbd_verify.json` | 配准 P95、近距探针、严重遮挡失效值 |
| `classifier_calibration_v2.json` | 温度、ECE |
| `test120_v2_summary.json` | 八策略准确率、补看率、成本 |
| `rgbd_robustness_v2.json` | 噪声/丢点扫描 |
| `closed_loop_10holes.json`、`closed_loop_e2e_v2.json` | 闭环插入 |
| `webar_system_benchmark.json` | 重投影、位姿、门控耗时 |
| `d435i_hardware_probe.json` | 抖动、丢点、平面 |
| `capdepth_test120_confirmation.json` | 深度管盖测试确认 |
| `view_geometry_probe.json` | 视角几何界 |
| `shadow_transfer_probe.json` | Shadow 外测两条根因 |

另核：图数=7、label/ref 全解析、BibTeX 60/60 引用、摘要≤250 词、无草稿残留标记。

---

## 三、种子表

| 用途 | 位置 | 值 |
|---|---|---|
| 环境全局种子 | `generate_xhand_360.py`：`cfg.seed = 42 + shard_id` | 42 + shard |
| 每条父布局 torch | `torch.manual_seed(10000 + pid)` | 10000 + pid |
| 每条父布局 numpy | `np.random.default_rng(10000 + pid)` | 10000 + pid |
| 架 2 初始偏航抖动 | 同上 rng，±8° | 由 pid 派生 |
| 移架平移 / 偏航 | 同上 rng：`dy = ±U(0.038,0.050)` m，`dyaw = U(-4.5°,4.5°)` | 由 pid 派生 |
| 深度噪声 | `depth_noise_std_m = 0.002` + 同上 rng | 由 pid 派生 |
| 随机种子扫描 | `rgbd` 稳健性 `seed ∈ 0..19` | 0–19 |
| 偏航扫描 | `yaw ∈ 0..7`（每 seed 8 个偏航） | 0–7 |
| 人因试次池 | `build_trial_pool.py`：`SEED = 20261218` | 20261218 |
| 池内块定序 | `np.random.default_rng(SEED * 100 + block)` | 2026121800–02 |
| Monte Carlo 腕视噪声 | 20 seeds × Test-120 | 论文表 `tab:noisy_wrist` |
| 配对 bootstrap | 父布局级重采样，`N = 40` parents | 见各表 95% CI |

**已知非确定性**：GPU 原子操作使重新生成**不能位级复现**，实测 117 条中 30 条在
`hidden.post_back.Rc_back[1][0]` 上差 1e-6（舍入边界）。投影角变化 <1e-6 rad，
不影响任何报告数字。此项记录于 `runs/check06-20261218/REPORT.md` §1。
