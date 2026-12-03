# 48-scene PydanticAI replay（2026-12-01）

## 结果

| 策略 | 首次动作正确 | 完成放置 | Body-zone |
|---|---:|---:|---:|
| rule_check（论文） | 38/48 | 35/48 | 21/48 |
| qwen_check selector（论文） | 31/48 | 28/48 | 15/48 |
| **PydanticAI agent + tools** | **38/48** | **35/48** | **21/48** |

- Agent 与 rule_check **动作差异 0 例**，完成差异 +0/−0，exact McNemar p=1。
- Agent 相对 qwen_check：完成 +10/−3，净 +7；case-level exact McNemar p=0.0923，24 个 rack pair 的 sign-flip p≈0.015（20k MC；论文精确值 0.015625）。
- 分测量层完成数：
  - nominal：agent 14 / rule 14 / qwen 13
  - near_tolerance：agent 13 / rule 13 / qwen 7
  - occluded：agent 8 / rule 8 / qwen 8

工具调用：

- check_registration：48 次（每例 1 次）
- fallback_recovery：18 次（正好是 18 个不可用读数场景）
- apply_recovery：48 次（每例 1 次）
- rejected / invalid / errors：0 / 0 / 0
- 平均延迟 34.2 s；253,281 input tokens / 21,162 output tokens

## 这说明了什么

1. **PydanticAI + Qwen3.8-27B 的 agent 运行时是可靠的**：48 例没有 schema 错误、没有漏调/多调，fallback 在 18 个不可用场景全部被调用。
2. **Agent 能修掉 selector 的 7 个容差内误点**：near_tolerance 层完成数从 qwen 的 7 升到 13，和 rule 的 13 相同；nominal 从 13 升到 14；occluded 三层相同（8）。这正是 `check_registration` + “不要覆盖可用读数”的收益。
3. **但 agent 没有超过 rule**：它的动作和 rule 完全一致（38/48、35/48、21/48）。因为当前 prompt + tools 本质上就是把 rule 工具化；agent 负责调用、顺序和解释，不负责改变阈值。
4. **剩余错误是 rule 的错误，不是 LLM 新错误**：
   - 424 的 near-threshold 假阳性：+6.557 mm > 6 mm，但零漂移；agent 和 rule 都选 REALIGN。
   - 9 个不可用读数的 fallback 错误：agent 忠实执行 `fallback_recovery`，和 rule 一样错。
5. **要超过 rule，必须增加“获取更好证据”的能力，而不是继续优化仲裁**：例如 near-threshold 触发 `request_reacquisition`，或把质量/不确定度纳入 skill；当前 48 个 scene 的 occluded 读数按设计不可用，没有再采集动作，所以 agent 只能和 rule 打平。

## 对论文的含义

- 这是一个 **agentic engineering validation**，不是“agent 比 rule 强”的结果。可以写：
  > 把固定阈值和 fallback 封装成工具后，agent 在 48/48 个场景中正确调用证据和恢复工具，达到 rule-level 的 35/48 完成，并修复 selector 的 7 个容差内误点；在固定证据下，agent 不优于 rule，剩余错误来自阈值假阳性和不可用读数，而不是 LLM 仲裁。
- 如果要主张 agentic 的**正面增量**，下一步必须加入 `request_reacquisition` / 质量感知 skill，并在新 held-out 或真实 MuJoCo 子集上验证。否则审稿人会说“agent 只是 rule 的 wrapper”。
- 这个结果也解释了为什么之前的 selector 失败：selector 没有工具，无法查证据、无法 fallback；agent+tools 把这两件事变成了可调用、可审计的动作。

## 文件

- `/tmp/webar_agent_spike/replay48.jsonl`（48 行）
- `/tmp/webar_agent_spike/replay48_summary.json`
- `/tmp/webar_agent_spike/analyze_replay48.py`
- `/tmp/webar_agent_spike/spike_agent.py`（5-case）
- `/tmp/webar_agent_spike/REPLAY48_REPORT.md`

仓库未修改；`qwen38.key` 仅临时放在 `/tmp/webar_agent_spike/`（mode 600）。
