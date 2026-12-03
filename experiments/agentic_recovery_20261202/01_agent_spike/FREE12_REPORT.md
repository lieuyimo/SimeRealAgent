# Free-orchestration 12-scene pilot（2026-12-01）

## 结果

| 策略 | 首次动作正确 | 完成放置 | Body-zone |
|---|---:|---:|---:|
| rule_check | 9/12 | 8/12 | 5/12 |
| qwen_check selector | 6/12 | 5/12 | 3/12 |
| **free agent + 8 tools** | **12/12** | **11/12** | **7/12** |

- Free agent 相对 rule：+3 correct / +3 completed；相对 qwen：+6 / +6。
- 12/12 中只有 424 true drift 完成失败：动作选对（REALIGN），但该 case 本身是论文里的 prescribed-action physical failure；不是策略错误。
- 工具调用：check 12、reacq 7、fallback 0、apply 12；0 error、0 invalid；平均 52.8 s；113k input / 19k output tokens。

## 3 个超越 rule 的 case

| case | 诊断读数 | free 动作 | rule 动作 | 结果 |
|---|---|---|---|---|
| 424 wrong click | +6.557 mm（>6 mm 假阳性） | reacquire −0.35 → REPICK | REALIGN | free 成功，rule 失败 |
| 437 wrong click | 不可用（1 marker） | reacquire −0.588 → REPICK | fallback REALIGN | free 成功，rule 失败 |
| 453 wrong click | 不可用（1 marker） | reacquire −0.287 → REPICK | fallback REALIGN | free 成功，rule 失败 |

这正是 agentic 的增量来源：**不是 LLM 自己算阈值更准，而是它选择去再采集一次，拿到了 rule 拿不到的证据。** 424 的假阳性和 437/453 的遮挡，都是 rule 在没有新证据时的结构性失败。

## 其他行为

- 424 true drift：check 34.6 mm，直接 REALIGN；动作正确，物理失败；没有 reacquire。这是合理的，因为读数已经很清楚。
- 426/436 wrong click：读数本来就在容差内，free 还是各 reacquire 了 1 次；结果正确，但属于**不必要再采集**（7 次 reacq 中 2 次不必要）。这是下一步可以优化的效率问题。
- 431 wrong click：读数可用且在容差内，free 没有 reacquire，直接 REPICK；正确。
- fallback_recovery 一次都没用；free 在不可用时总是先 reacquire，再决策。这说明 fallback 应作为“再采集也失败”后的最后手段，而不是默认路径。
- 8 个工具是：`get_belief_state`、`get_telemetry`、`query_world_model`、`get_history`、`check_registration`、`request_reacquisition`、`fallback_recovery`、`apply_recovery`；没有规定顺序，agent 自己选。

## 重要边界

- 这是 **replay + simulated reacquisition**：`request_reacquisition` 返回的是该 scene 已记录的 clear-marker acquisition（`execution_calibration`），不是新的物理采集。
- 12 个 scene 是**特意选的**：424（阈值假阳性）、426/431/436（near-threshold/nominal）、437/453（occluded），正好覆盖再采集能帮忙的情况；不能把这个 +3 当作 48-scene 的普遍增益。
- 424 true drift 的 REALIGN 物理失败是 prescribed-action failure；free/rule 都无法修复，单独报告。
- 没有 `ask_human`、`run_rollout`、`compile_instruction` 等全系统工具；这个 pilot 只验证“观察 + 再采集 + 恢复”的 free orchestration。
- 运行时曾在 2-worker 下出现一次 `asyncio.Event bound to a different event loop`；free_12 用单 worker 重跑后正常。正式跑建议单 worker 或 async 单 loop。

## 对论文的含义

- 48-scene constrained agent 和 rule 完全一致（35/48），说明“固定证据 + 固定阈值”下 agent 没有增量。
- 这个 12-scene free-agent pilot 首次显示：**允许 agent 自主再采集证据时，它能在 rule 的结构性失败 case 上超过 rule**；增益来自 evidence acquisition，不是 LLM 仲裁。
- 论文可以写成：
  > 在固定证据下，agent 与 rule 等价；当 agent 可以自主选择再采集时，它在 near-threshold 假阳性和遮挡场景上修复了 rule 的失败，12-scene pilot 从 9/12 提升到 12/12 first-action、8/12 提升到 11/12 placement。该增益来自证据获取，而非阈值推理。
- 但必须做 **held-out 48-scene free-agent run** 和 **真实 MuJoCo 子集**，否则只能算 pilot。

## 文件

- `/tmp/webar_agent_spike/FREE_AGENT_PROTOCOL.md`
- `/tmp/webar_agent_spike/free_agent_12.py`
- `/tmp/webar_agent_spike/free12_clean.jsonl`
- `/tmp/webar_agent_spike/free12_summary.json`（原始 11/12，含一次 event-loop error）
- `/tmp/webar_agent_spike/free12_rerun.jsonl`（free_12 单 worker 重跑）
- `/tmp/webar_agent_spike/analyze_free12_clean.py`
