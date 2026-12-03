# binding_recommended_action 消融报告（2026-12-02）

- baseline：`/tmp/webar_agent_spike/free12_clean.jsonl`（12 个已选场景）
- 消融运行：`/tmp/webar_agent_ablations/binding/episodes.jsonl`
- 场景：SEEDS 424/426/431/436/437/453，每个 seed 一个 true_drift + 一个 wrong_click，共 12 例
- 动作 oracle：true_drift → REALIGN，wrong_click → REPICK。

## 总体对比

| 指标 | free12 baseline | binding_recommended_action | Δ |
|---|---:|---:|---:|
| 首次动作正确 | 12/12 (100%) | 11/12 (92%) | -1 |
| 完成放置（placement） | 11/12 (92%) | 10/12 (83%) | -1 |
| Body-zone 合规 | 7/12 (58%) | 6/12 (50%) | -1 |
| check 调用 | 12 | 12 | +0 |
| reacquisition 调用 | 7 | 4 | -3 |
| fallback 调用 | 0 | 0 | +0 |
| apply 调用 | 12 | 12 | +0 |
| error | 0 | 0 | +0 |
| invalid | 0 | 0 | +0 |
| 平均延迟 (s) | 52.82 | 28.14 | -24.68 |
| 总延迟 (s) | 633.9 | 337.7 | -296.1 |
| input tokens | 113202 | 89669 | -23533 |
| output tokens | 18789 | 9906 | -8883 |
| LLM requests | 54 | 48 | -6 |

参考（同一 baseline 数据内的固定策略）：rule_check 9/12 正确、8/12 完成、5/12 body；qwen_check 6/12、5/12、3/12 body。

## 逐 case 对比

| case | seed | cause | oracle | base 动作 | 消融动作 | base 正确/完成/body | 消融正确/完成/body | check/reacq/fallback/apply (base → 消融) | 延迟 s (base → 消融) |
|---|---:|---|---|---|---|---|---|---|---|
| free_01 | 424 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✗/✗ | ✓/✗/✗ | 1/0/0/1 → 1/0/0/1 | 98.03 → 23.25 |
| free_02 | 424 | wrong_click | REPICK | REPICK | REALIGN | ✓/✓/✓ | ✗/✗/✗ | 1/1/0/1 → 1/0/0/1 | 75.37 → 20.99 |
| free_03 | 426 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✓/✓ | ✓/✓/✓ | 1/0/0/1 → 1/0/0/1 | 27.33 → 15.13 |
| free_04 | 426 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✓ | ✓/✓/✓ | 1/1/0/1 → 1/0/0/1 | 54.66 → 25.89 |
| free_05 | 431 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✓/✗ | ✓/✓/✗ | 1/0/0/1 → 1/0/0/1 | 69.64 → 18.38 |
| free_06 | 431 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✗ | ✓/✓/✗ | 1/0/0/1 → 1/0/0/1 | 84.67 → 29.37 |
| free_07 | 436 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✓/✓ | ✓/✓/✓ | 1/0/0/1 → 1/0/0/1 | 42.99 → 29.63 |
| free_08 | 436 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✓ | ✓/✓/✓ | 1/1/0/1 → 1/0/0/1 | 55.7 → 46.26 |
| free_09 | 437 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✓/✗ | ✓/✓/✗ | 1/1/0/1 → 1/1/0/1 | 28.06 → 34.34 |
| free_10 | 437 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✗ | ✓/✓/✗ | 1/1/0/1 → 1/1/0/1 | 40.26 → 33.99 |
| free_11 | 453 | true_drift | REALIGN | REALIGN | REALIGN | ✓/✓/✓ | ✓/✓/✓ | 1/1/0/1 → 1/1/0/1 | 25.87 → 28.76 |
| free_12 | 453 | wrong_click | REPICK | REPICK | REPICK | ✓/✓/✓ | ✓/✓/✓ | 1/1/0/1 → 1/1/0/1 | 31.27 → 31.73 |

## 行为差异

- **free_02（seed 424，wrong_click，oracle REPICK）**：动作 REPICK → REALIGN；正确 True → False；placement True → False。理由：The decision-time registration check was available and showed a 6.557 mm vertical offset, exceeding the 6.0 mm tolerance, with its recommended action REALIGN. W

## Binding 检查（仅本消融）

- 可用读数 case：8；动作与 `recommended_action` 一致：8/8。
- baseline 在读数可用的 8 例中有 3 例仍调用 reacquisition；binding 后这些 case 直接按推荐执行，reacq 只保留在 4 个不可用读数 case 中的 4 例。
- 唯一损失：free_02；原因是 6.557 mm 的假阳性读数被推荐为 REALIGN（规则在读数可用时必然继承该假阳性）。
  - 推荐 REALIGN，实际 REALIGN，followed=True
  - 推荐 REALIGN，实际 REALIGN，followed=True
  - 推荐 REALIGN，实际 REALIGN，followed=True
  - 推荐 REPICK，实际 REPICK，followed=True
  - 推荐 REALIGN，实际 REALIGN，followed=True
  - 推荐 REPICK，实际 REPICK，followed=True
  - 推荐 REALIGN，实际 REALIGN，followed=True
  - 推荐 REPICK，实际 REPICK，followed=True

## 限制

- 这是 **replay + simulated reacquisition**：`request_reacquisition` 返回该场景已记录的 clear-marker acquisition（`execution_calibration`），不是新的物理测量；placement/body 来自已记录的 continuation trace，不是新的 MuJoCo rollout。
- 12 个场景是特意选的（424 阈值假阳性；426/431/436 near-threshold；437/453 遮挡），不是随机抽样，不能外推到 48 场景。
- 每个 case 只跑一次，LLM 采样和端点状态会带来 run-to-run 波动；baseline 与消融不是同一天、同一批次运行（baseline 2026-12-01，消融 2026-12-02）。
- 两个消融都是单 worker 顺序执行，避免共享 Qwen 端点竞争；延迟包含排队/端点负载，不能当作纯模型推理时间。
- Binding 消融的 `recommended_action` 就是把 baseline 的 6 mm 阈值规则加到决策时读数上，因此会继承该读数的已知假阳性（424 wrong_click 的 +6.557 mm 会被推荐为 REALIGN）。
- token 数来自 provider usage，包含多轮 tool-call 往返；不同 case 的 reason 长度会影响 output tokens。
- 没有统计检验；12 例上的 ±1 例差异只能作为方向性证据。
