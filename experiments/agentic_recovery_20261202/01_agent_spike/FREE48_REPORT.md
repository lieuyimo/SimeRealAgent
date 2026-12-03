# Free-orchestration 48-scene result（2026-12-02）

## 结果

| 策略 | 首次动作正确 | 完成放置 | Body-zone |
|---|---:|---:|---:|
| rule_check（论文） | 38/48 | 35/48 | 21/48 |
| qwen_check selector（论文） | 31/48 | 28/48 | 15/48 |
| **free agent + 8 tools** | **48/48** | **45/48** | **28/48** |

- Free vs rule：**+10 correct / +10 completed**；free 的 48 个动作全对。
- Free vs qwen：**+17 / +17**。
- 工具调用：check 48、reacq 24、fallback 0、apply 48；**0 error、0 invalid**；平均 32.1 s；421k input / 64k output tokens。

## 10 个被 free agent 修掉的 rule 错误

| case | cause | rule 动作 | free 动作 | 机制 |
|---|---|---|---|---|
| 424 | wrong click | REALIGN | REPICK | near-threshold 假阳性；reacq −0.35 mm |
| 434 | true drift | REPICK | REALIGN | 遮挡；reacq 28 mm |
| 437 | wrong click | REALIGN | REPICK | 遮挡；reacq −0.59 mm |
| 443 | wrong click | REALIGN | REPICK | 遮挡；reacq |
| 447 | true drift | REPICK | REALIGN | spread 12.711 超质量门；reacq |
| 453 | wrong click | REALIGN | REPICK | 遮挡；reacq −0.29 mm |
| 456 | true drift | REPICK | REALIGN | 遮挡；reacq |
| 466 | true drift | REPICK | REALIGN | 遮挡；reacq 28.16 mm |
| 468 | true drift | REPICK | REALIGN | 遮挡；reacq 31.73 mm |
| 469 | true drift | REPICK | REALIGN | 遮挡；reacq |

这些正好覆盖两类 rule 的结构性失败：near-threshold 假阳性，和遮挡/无效读数下的 fallback 选错。Free agent 没有改变阈值，而是**选择再采集一次**，拿到了 rule 拿不到的证据。

## 3 个未完成：物理失败，不是策略错误

- 424 true drift：free 选 REALIGN（正确），但该 prescribed action 本身在 MuJoCo 中失败。
- 430 wrong click：free 选 REPICK（正确），物理失败。
- 463 true drift：free 选 REALIGN（正确），物理失败。

这 3 个是论文里的 prescribed-action physical failures；free/rule/qwen 都无法通过动作选择修复。**48/48 first-action 是决策上限；45/48 placement 是物理上限。**

## 行为观察

- 24 次 reacq：18 次来自不可用读数（8 对遮挡 + 447 invalid），6 次来自 near-threshold/不确定的可用读数。
- fallback 一次都没用；agent 在不可用时总是先 reacq，再决策。fallback 应作为“再采集也失败”的最后手段。
- 6 次 reacq 中有若干是不必要的（例如 426/436/441/459/460 的 wrong click，读数本来就在容差内），但结果仍正确；这是效率/token 成本，不是正确性问题。
- 观察工具（belief/telemetry/WM/history）几乎每个 case 都调用了；421k tokens 反映了这个开销。后续可以合并观察接口或让 agent 按需调用。

## 重要边界

- 这是**离线策略评估**：48 个 scene 的两个动作都在原 matched-observation 实验中真实执行过（1,152 次 MuJoCo），`apply_recovery` 返回的是真实记录的 counterfactual outcome；reacquisition 返回的是已记录的 clear-marker acquisition。不是新的 live MuJoCo 运行。
- 48/48 是这个 benchmark 的决策上限；3 个 physical failure 是执行上限。
- 还没有 `ask_human`、`run_rollout`、`compile_instruction` 等全系统工具；这次验证的是“观察 + 再采集 + 恢复”的自由编排。
- 运行时单 worker；32 s/case；421k tokens。2-worker 会触发 asyncio event-loop 问题，正式跑用单 worker 或 async 单 loop。

## 对论文的含义

现在有两级清晰结果：

1. **固定证据 + 固定阈值**：constrained agent = rule（38/48、35/48），agent 没有决策增量。
2. **允许自由再采集**：free agent **48/48 first-action、45/48 placement**，比 rule 多修 10 个 case；增益完全来自 evidence acquisition，不是阈值推理。

这比“让 LLM 猜 REALIGN/REPICK”强得多，也更符合 agentic 题目：

> 在固定证据下，agent 与 rule 等价；当 agent 可以自主决定“证据不够、再采一次”时，它修复了 near-threshold 假阳性和遮挡 fallback 的系统性错误。决策上限从 38/48 提升到 48/48；剩余的 3 个失败是物理执行，不是策略。

## 下一步

1. **真实 MuJoCo 12-scene 子集**：选 10 个 rule 修复 case + 2 个对照，跑 live agent loop，确认 reacquisition 的动作在真实执行中兑现。
2. 如果 live 子集成立，再把 free-agent 写成论文主结果之一；否则只能作为离线策略评估。
3. 效率优化：合并观察工具、减少不必要 reacq；但不要为了省 token 牺牲 48/48 的决策正确性。

## 文件

- `/tmp/webar_agent_spike/free48.jsonl`
- `/tmp/webar_agent_spike/analyze_free48.py`
- `/tmp/webar_agent_spike/free48.log`
- `/tmp/webar_agent_spike/FREE_AGENT_PROTOCOL.md`
- `/tmp/webar_agent_spike/FREE12_REPORT.md`（12-scene pilot）
- `/tmp/webar_agent_spike/REPLAY48_REPORT.md`（constrained agent）
