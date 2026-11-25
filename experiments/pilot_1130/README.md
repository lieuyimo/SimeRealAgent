# 11/21–11/28 统一实验日志说明 (`experiments/pilot_1130/`)

本目录保存 **11 月 30 日导师初稿**的真实实验日志：

- [pilot_trials.csv](pilot_trials.csv)：人工可直接查看/核对的统一 CSV 表（初始仅表头，零虚构数据）
- [pilot_trials.jsonl](pilot_trials.jsonl)：结构化 JSONL 日志（与 CSV 逐条同步追加，用于自动汇总与 11/28 冻结导出 LaTeX 表格）

## 统一记录字段约定

每条记录统一包含：
- 基础标识：`trial_id`, `date`, `source_backend` (`autobio_sim` | `camera_oblique` | `python_surrogate`), `tube_id`, `target_slot`
- 仿真/敏感性字段：`grasp_height_mm`, `failed_stage` (`none` | `approach` | `grasp` | `lift` | `transport` | `insert`), `approach_ok`, `tube_slipped`, `stable_insert`, `human_time_sec`, `sim_count`, `action_taken` (`initial` | `sweep` | `reverify` | `realign` | `repick`), `raw_score`, `trajectory_path`
- 斜拍相机标定字段：`true_height_mm`, `system_est_height_mm`（自动计算 `pointing_error_mm = system_est_height_mm - true_height_mm` 与 `abs_error_mm`）

---

## 按日期操作命令示例

### 11/22–23：记录 AutoBio 原版跨架移管复现（保存轨迹与原始评分）

```bash
PYTHONPATH=src python3 scripts/log_pilot_trial.py add \
  --trial-id autobio_base_001 \
  --date 2026-11-22 \
  --source-backend autobio_sim \
  --tube-id centrifuge_15ml \
  --target-slot rack_dst_A1 \
  --grasp-height-mm 70.0 \
  --failed-stage none \
  --approach-ok true --tube-slipped false --stable-insert true \
  --human-time-sec 10.0 --sim-count 1 --action-taken initial \
  --raw-score 1.0 \
  --trajectory-path experiments/pilot_1130/trajectories/autobio_base_001.npz \
  --notes "Vanilla AutoBio cross-rack transfer baseline"
```

### 11/24–25：记录 1D `grasp_height` 扫描（成功与失败记录必须全部保留）

```bash
PYTHONPATH=src python3 scripts/log_pilot_trial.py add \
  --trial-id sweep_h_045 \
  --date 2026-11-24 \
  --source-backend autobio_sim \
  --tube-id centrifuge_15ml \
  --target-slot rack_dst_A1 \
  --grasp-height-mm 45.0 \
  --failed-stage grasp \
  --approach-ok true --tube-slipped true --stable-insert false \
  --human-time-sec 8.0 --sim-count 1 --action-taken sweep \
  --raw-score 0.0 \
  --notes "Too low on tube body; slipped at lift-off"
```

### 11/26–27：记录摄像头斜拍带刻度空管偏差（及 `realign` vs `repick` 对比）

```bash
PYTHONPATH=src python3 scripts/log_pilot_trial.py add \
  --trial-id cam_pt_001 \
  --date 2026-11-26 \
  --source-backend camera_oblique \
  --tube-id graduated_empty_tube \
  --target-slot rack_dst_A1 \
  --true-height-mm 70.0 \
  --system-est-height-mm 73.8 \
  --human-time-sec 14.5 --sim-count 0 --action-taken realign \
  --notes "Oblique webcam click at 70mm ruler mark"
```

### 11/28：数据冻结并导出可粘贴 LaTeX 实测表

```bash
PYTHONPATH=src python3 scripts/log_pilot_trial.py summarize \
  --export-latex experiments/pilot_1130/frozen_tables_1128.tex
```

> 若仅需自检 `1D grasp_height` 扫描与汇总流程而不污染真实日志，可运行隔离自检命令（写入 `surrogate_sanity_check.*`，不会写入 `pilot_trials.*`）：
> `PYTHONPATH=src python3 scripts/log_pilot_trial.py surrogate-check`
