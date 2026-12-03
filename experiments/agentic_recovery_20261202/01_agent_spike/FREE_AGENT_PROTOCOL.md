# Free-orchestration recovery agent — pilot protocol

## 目标

让 agent 自己决定**观察什么、何时再采集、何时执行**，而不是按固定顺序执行 rule。先做 12 个 scene 的 replay pilot，验证 free orchestration 是否能超过 rule。

## 工具集

### 观察

- `get_belief_state()`：bottleneck、grounding residual、stage/WM 摘要、可用动作
- `get_telemetry()`：latest trial 的物理 cues、scalars、recent trials
- `query_world_model()`：WM surprise、drift/bad-suggestion flags、cue 列表
- `check_registration()`：决策时独立参考读数（offset、markers、spread、availability、6 mm tolerance）
- `get_history()`：最近 trial 的失败阶段与 cues

### 控制

- `request_reacquisition()`：请求一次清晰 marker 的再采集；返回独立 offset；预算 1 次
- `fallback_recovery()`：读数不可用且不再采集时的确定性 stage-gated fallback
- `apply_recovery(action)`：执行 REALIGN/REPICK，只允许一次；返回记录的动作结果
- 未来全系统版本：`compile_instruction`、`set_stage_bounds`、`propose_candidates`、`run_rollout`、`ask_human`、`stop`

### 输出

`RecoveryDecision(action, used_check, reason)`，action 必须与 `apply_recovery` 一致。

## 编排与预算

- **不规定工具顺序**；agent 自己选择。
- 总工具调用上限 8；`check_registration` ≤ 1，`request_reacquisition` ≤ 1，`apply_recovery` = 1。
- 不允许看 fault label、oracle、隐藏动作结果；工具返回的只是测量/执行结果。
- 所有 tool call、参数、返回值、latency、token 记录到 JSONL。
- 失败重试：`apply_recovery` 重复调用返回错误，不执行第二次。

## 12-scene pilot

- 6 个 rack pair × 2 causes：
  - 424, 426, 431, 436（near-threshold / nominal，含 424 的阈值假阳性）
  - 437, 453（occluded）
- `request_reacquisition` 返回该 scene 已记录的 clear-marker acquisition（`execution_calibration`）；这是 replay，不是新的物理采集。
- 对照：
  - rule_check（论文 35/48；本 12 子集另算）
  - qwen_check selector（论文 31/48；本 12 子集另算）
  - constrained agent（48-scene，等于 rule）
  - **free agent（本 pilot）**
- 指标：first-action、placement completion、false REALIGN、check/reacq/apply 次数、unnecessary reacq、latency、tokens。
- 关键区分：first-action 正确但物理失败（如 424 true drift）不算 policy 错误，单独报告。

## 预期与边界

- free agent 有机会通过 reacquisition 修掉 424 wrong-click（诊断 +6.557 mm 假阳性）和 437/453 occluded wrong-click；rule 在这些 case 会 fallback 到 REALIGN。
- 424 true drift 的 REALIGN 本身物理失败（prescribed-action failure），free agent 无法修复，单独报告。
- 这是 replay + simulated reacquisition；不能替代真实 MuJoCo。下一步在 4070 上用真实 AutoBio 跑 12-scene 子集。
