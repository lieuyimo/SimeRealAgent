# Live MuJoCo 12-scene confirmation（2026-12-02）

## 结果

**12/12 个被选 scene 的 free-agent 动作在 live MuJoCo 中完全兑现；44/44 个 counterfactual outcome 与记录一致；11/11 个 decision-input hash 一致。**

- 运行规模：11 个 held-out seed × 2 causes × 2 actions × 12 attempts = **528 次 live MuJoCo attempt**，6 workers。
- 选择覆盖：10 个 free-agent 修复 case + 2 个物理失败对照（424 true drift、463 true drift）。
- 结果：
  - 10 个修复 case 全部成功（424 WC、434 TD、437 WC、443 WC、447 TD、453 WC、456 TD、466 TD、468 TD、469 TD）。
  - 2 个对照按预期物理失败（424 TD、463 TD）；agent 的动作都是正确的，失败来自执行。
  - 424 wrong click 的阈值假阳性在 live 中确认：REPICK 成功，REALIGN 失败。
  - 437/443/453/466/468/469 的遮挡 case 在 live 中确认：reacquire 后 REPICK/REALIGN 成功，rule 的 fallback 失败。

## 这确认了什么

1. matched-observation 的 recorded counterfactual 是**可复现的**：live 重跑 11 个 pair，decision-input hash 11/11 一致，44/44 个 cause×action 结果一致。
2. 48-scene free agent 的 10 个 reacquisition 增益在 live 子集上**全部兑现**；不是 replay lookup 的伪影。
3. 3 个物理失败中的 2 个（424 TD、463 TD）在 live 中仍然失败；动作选择正确，失败在执行层。第三个 430 WC 不在这个 12-scene 子集里，未 live 重跑。
4. 这还不是“live agent loop”：agent 的动作是在 offline 48-scene 运行时选好的；live 跑的是这些动作的真实 MuJoCo 执行。要验证 agent 在 live 中调用工具、等待 MuJoCo、再决策，需要下一步做 live tool loop。

## 对论文的含义

- 现在可以说：**free-agent 的 48/48 first-action、45/48 placement 是 offline policy evaluation；其中 10 个 reacquisition 增益和 2 个物理失败已经在 live MuJoCo 子集中确认。**
- 不能直接把 48/48 说成 48 个 live episode；但 live 子集证明关键 case 的物理结果与记录一致。
- 3 个物理失败是 controller/执行上限，不是 agent 决策错误；这与论文的 prescribed-action failure 叙事一致。

## 文件

- `/tmp/webar_live12/physical_pairs.jsonl`（11 行）
- `/tmp/webar_live12/manifest_remote.json`
- `/tmp/webar_live12/run.log`
- `/tmp/webar_live12/compare_live12.py`
- `/tmp/webar_live12/LIVE12_REPORT.md`
- 远端：`webar4070:/tmp/webar_live12/`

仓库未修改。
