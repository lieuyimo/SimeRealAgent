# PydanticAI + Qwen3.8-27B spike（2026-12-01）

## 结论先说

**PydanticAI 可以作为主运行时。** Qwen3.8-27B 的 native tool calling 通过 PydanticAI 正常工作；5 个 replay case 中没有 schema 错误、没有 fallback，`check_registration` 和 `apply_recovery` 都恰好调用一次。

但 spike 也暴露了一个设计点：**可用读数可以交给 check 做 binding；读数不可用时，不能让 LLM 自己“凭先验”兜底，必须再给一个确定性的 fallback skill。**

## 设置

- Runtime：PydanticAI 2.77.0
- Model：`qwen38`（Qwen3.8-27B），OpenAI-compatible `http://100.64.0.64:8001/v1`
- 5 个 replay case（来自 matched-observation 正式批）：
  - c1：432 true drift，可用读数 +30.468 mm
  - c2：426 true drift，可用读数 +35.236 mm
  - c3：431 wrong click，可用读数 +2.742 mm（原 Qwen 失败型）
  - c4：433 wrong click，可用读数 +1.630 mm（原 Qwen 失败型）
  - c5：437 true drift，遮挡，读数不可用
- `apply_recovery` 返回**已记录的动作反事实结果**；这是 replay，不是新的 MuJoCo 执行。
- 两个 prompt 变体：
  - **advisory**：check 只给证据，prompt 明确“可用读数优先，不要用抓取失败 telemetry 覆盖”
  - **binding**：可用读数额外返回 `recommended_action`，并指示 agent 遵循

## 结果

| 变体 | 正确 | 可用读数 4 例 | 遮挡 1 例 | check/apply 调用 | schema 错误 | fallback |
|---|---:|---:|---:|---|---:|---:|
| advisory | **5/5** | 4/4 | REALIGN（对） | 1/1 每例 | 0 | 0 |
| binding | 4/5 | 4/4 | REPICK（错） | 1/1 每例 | 0 | 0 |

延迟与 token：

- advisory：可用 case 约 10–17 s；遮挡 case 82.6 s；输入 4.9k–8.4k tokens
- binding：可用 case 约 9–11 s；遮挡 case 27.9 s；输入约 5k tokens

工具调用序列（所有 case 一致）：

```text
get_recovery_context -> check_registration -> apply_recovery -> final_result
```

## 说明了什么

1. **PydanticAI + Qwen3.8 的 tool calling 是可靠的**：5 例 × 2 变体，没有 schema 错误，没有多调/漏调。
2. **可用读数确实能修掉容差内误点**：c3/c4 在原 Qwen selector 里会选 REALIGN；加上 check 和“不要覆盖可用读数”的 prompt 后，advisory 和 binding 都选 REPICK，反事实也成功。
3. **遮挡/不可用读数仍然需要确定性 fallback**：c5 两个变体给出相反动作；binding 的理由是“repeated air-grasp without WM drift -> 参数问题”，advisory 的理由是“4.2 mm residual + 系统性别名 -> 漂移”。两者都能自圆其说，说明**不可用时 LLM 的先验不可靠**。正确做法是再加一个 `fallback_recovery` skill（stage-gated rule），由 agent 在 `available=false` 时调用，而不是让 LLM 自由发挥。
4. 这不是“LLM 比规则强”的证据；它说明 **agent + evidence tool + deterministic fallback** 的结构可以把可用证据用对，同时把不可用证据交给规则。

## 下一步建议

1. 增加 `fallback_recovery` 工具：输入 bottleneck、residual、last-two WM drift、latest bad-suggestion；输出 REALIGN/REPICK。`check_registration` 不可用时，agent 必须调用它。
2. 在 48 个 matched-observation scene 上做 **replay** 对照：rule、Qwen selector、Qwen agent+tools（advisory/binding）。这是诊断，不是最终 MuJoCo 结果。
3. 如果 replay 通过，再在 4070 上用真实 MuJoCo 跑一个小子集（例如 12 个 scene），确认工具返回的 action 与真实执行一致。
4. 论文里把 5-case spike 放附录/工程验证，不当作统计结果；主结果仍用 48-scene 或新的 held-out。

## 文件

- `/tmp/webar_agent_spike/spike_agent.py`
- `/tmp/webar_agent_spike/advisory.jsonl`
- `/tmp/webar_agent_spike/binding.jsonl`
- `/tmp/webar_agent_spike/.venv`（PydanticAI 2.77.0）
- `/tmp/webar_agent_spike/qwen38.key`（临时 key，mode 600；spike 结束后可删除）

仓库未修改。
