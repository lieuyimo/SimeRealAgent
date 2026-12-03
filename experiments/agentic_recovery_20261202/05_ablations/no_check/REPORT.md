# no_check_reacq_only 消融报告（2026-12-02）

- baseline：`/tmp/webar_agent_spike/free12_clean.jsonl`（12 个已选场景）
- 消融运行：`/tmp/webar_agent_ablations/no_check/episodes.jsonl`
- 场景：SEEDS 424/426/431/436/437/453，每个 seed 一个 true_drift + 一个 wrong_click，共 12 例
- 动作 oracle：true_drift → REALIGN，wrong_click → REPICK。

## 总体对比

| 指标 | free12 baseline | no_check_reacq_only | Δ |
|---|---:|---:|---:|
| 首次动作正确 | 12/12 (100%) | 12/12 (100%) | +0 |
| 完成放置（placement） | 11/12 (92%) | 11/12 (92%) | +0 |
| Body-zone 合规 | 7/12 (58%) | 7/12 (58%) | +0 |
| check 调用 | 12 | 0 | -12 |
| reacquisition 调用 | 7 | 12 | +5 |
| fallback 调用 | 0 | 0 | +0 |
| apply 调用 | 12 | 12 | +0 |
| error | 0 | 0 | +0 |
| invalid | 0 | 0 | +0 |
| 平均延迟 (s) | 52.82 | 38.84 | -13.98 |
| 总延迟 (s) | 633.9 | 466.1 | -167.7 |
| input tokens | 113202 | 99828 | -13374 |
| output tokens | 18789 | 14300 | -4489 |
| LLM requests | 54 | 50 | -4 |

参考（同一 baseline 数据内的固定策略）：rule_check 9/12 正确、8/12 完成、5/12 body；qwen_check 6/12、5/12、3/12 body。

## 逐 case 对比

| case | seed | cause | oracle | base 动作 | 消融动作 | base 正确/完成/body | 消融正确/完成/body | check/reacq/fallback/apply (base → 消融) | 延迟 s (base → 消融) |
|---|---:|---|---|---|---|---|---|---|---|
| free_01 | 424 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✗/✗ | ✓/✗/✗ | 1/0/0/1 → 0/1/0/1 | 98.03 → 52.45 |
| free_02 | 424 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✓ | ✓/✓/✓ | 1/1/0/1 → 0/1/0/1 | 75.37 → 54.2 |
| free_03 | 426 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✓/✓ | ✓/✓/✓ | 1/0/0/1 → 0/1/0/1 | 27.33 → 36.79 |
| free_04 | 426 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✓ | ✓/✓/✓ | 1/1/0/1 → 0/1/0/1 | 54.66 → 35.54 |
| free_05 | 431 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✓/✗ | ✓/✓/✗ | 1/0/0/1 → 0/1/0/1 | 69.64 → 36.03 |
| free_06 | 431 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✗ | ✓/✓/✗ | 1/0/0/1 → 0/1/0/1 | 84.67 → 44.52 |
| free_07 | 436 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✓/✓ | ✓/✓/✓ | 1/0/0/1 → 0/1/0/1 | 42.99 → 40.75 |
| free_08 | 436 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✓ | ✓/✓/✓ | 1/1/0/1 → 0/1/0/1 | 55.7 → 43.5 |
| free_09 | 437 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✓/✗ | ✓/✓/✗ | 1/1/0/1 → 0/1/0/1 | 28.06 → 31.87 |
| free_10 | 437 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✗ | ✓/✓/✗ | 1/1/0/1 → 0/1/0/1 | 40.26 → 38.36 |
| free_11 | 453 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✓/✓ | ✓/✓/✓ | 1/1/0/1 → 0/1/0/1 | 25.87 → 17.2 |
| free_12 | 453 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✓ | ✓/✓/✓ | 1/1/0/1 → 0/1/0/1 | 31.27 → 34.91 |

## 行为差异

- 所有 case 的动作、正确性、placement 均与 baseline 相同；差异只在调用次数/延迟/tokens。

## No-check 行为（仅本消融）

- check 调用总数：0（工具已移除，期望 0）
- 至少调用一次 reacquisition 的 case：12/12
- 调用 fallback 的 case：0/12
- 调用 apply 的 case：12/12
- 注意：12/12 的输出仍把自报字段 `used_check` 标为 true，但实际 check 工具调用为 0；判断测量路径应看 tool_calls，不能看这个自报字段。
- baseline 中仅用 check 的 5 例（free_01, free_03, free_05, free_06, free_07）在 no-check 下全部改为 reacq：5/5。
- 与 baseline 相比，动作/placement/body 改变的 case：无。

## 限制

- 这是 **replay + simulated reacquisition**：`request_reacquisition` 返回该场景已记录的 clear-marker acquisition（`execution_calibration`），不是新的物理测量；placement/body 来自已记录的 continuation trace，不是新的 MuJoCo rollout。
- 12 个场景是特意选的（424 阈值假阳性；426/431/436 near-threshold；437/453 遮挡），不是随机抽样，不能外推到 48 场景。
- 每个 case 只跑一次，LLM 采样和端点状态会带来 run-to-run 波动；baseline 与消融不是同一天、同一批次运行（baseline 2026-12-01，消融 2026-12-02）。
- 两个消融都是单 worker 顺序执行，避免共享 Qwen 端点竞争；延迟包含排队/端点负载，不能当作纯模型推理时间。
- No-check 消融只改了系统提示和工具集；agent 仍可从 WM/telemetry/history 获得其他证据，因此 reacquisition 不是唯一信息来源，只是唯一的独立 registration 测量。
- token 数来自 provider usage，包含多轮 tool-call 往返；不同 case 的 reason 长度会影响 output tokens。
- 没有统计检验；12 例上的 ±1 例差异只能作为方向性证据。
