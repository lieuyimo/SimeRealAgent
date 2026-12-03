# HANDOFF — Agentic recovery experiments (2026-12-02)

## 0. 这份 handoff 要你判断什么

- 实验数据已从 `/tmp` 收集到本目录：`experiments/agentic_recovery_20261202/`，共 304 个文件、约 9.4 MB；不含任何 API key、虚拟环境或 `.git`。
- 请判断：**现在是否/如何写论文**，以及主结果应该用哪一版、能主张什么、不能主张什么。
- **重要边界：** 原 *Virtual Reality* 投稿仍缺真实 human operator study（N=0）、IRB/伦理、作者/funding/CRediT 元数据；这些不能伪造。物理桌面标定此前已完成（v10 稿 N=120），但 agent 实验是另一套模拟/原型证据。
- 仓库源码没有修改，只新增了本目录；当前是 untracked，未 commit。

## 1. 一句话结论

- **固定证据下 agent = rule**：constrained agent 38/48 first action、35/48 placement，与 stage-gated rule 完全相同。
- **允许自由再采集后 agent 超过 rule**：offline free agent 48/48 first action、45/48 placement；比 rule 多修 10 个 case，增益全部来自 `request_reacquisition`，不是阈值推理。
- **完整 48 live**：raw agent 47/48 action、42/48 live、46/48 match（2 次漏 `apply_recovery`、1 次 426 阈值错误）；guarded 48/48、45/48、48/48；skill-only（无 guard）48/48、45/48、48/48。
- **3 个物理失败仍存在**：424 TD、430 WC、463 TD；动作正确、执行失败，不是决策错误。
- 物理修复原型：424/463 可修，463 policy C/430 policy B 达到 **protocol body-zone** true，但 **pure-body 是负结果**（cryo-collar 几何不允许）。

## 2. 实验矩阵

| # | 实验 | 关键结果 | 子目录 |
|---|---|---|---|
| 1 | 5-case PydanticAI spike | advisory 5/5；binding 4/5；native tool calling 可用 | `01_agent_spike/` |
| 2 | Constrained 48-scene replay（4 工具） | 38/48 action、35/48 placement；= rule | `01_agent_spike/` |
| 3 | Free-agent 12-scene pilot（8 工具） | 12/12、11/12；+3 over rule | `01_agent_spike/` |
| 4 | Free-agent 48-scene offline eval | 48/48、45/48；+10 over rule | `01_agent_spike/` |
| 5 | 11-pair live counterfactual rerun | 44/44 outcomes、11/11 hashes match | `02_live_counterfactual_11pairs/` |
| 6 | 12-scene live tool loop | 12/12 action、10/12 live、12/12 match | `03_live_tool_loop_12/` |
| 7 | Full 48 raw / guarded | raw 47/48、42/48、46/48；guarded 48/48、45/48、48/48 | `04_full48_raw_guarded/` |
| 8 | No-WM ablation（12） | 12/12、11/12，与完整版一致；tokens −14.6% | `05_ablations/no_wm/` |
| 9 | Minimal-tools ablation（4 工具，12） | 11/12、10/12；−1 未在 2 次重跑复现；tokens −38.2% | `05_ablations/minimal/` |
| 10 | Binding recommended_action（12） | 11/12、10/12；8/8 按推荐执行；继承 424 WC 的 6.557 mm 假阳性 | `05_ablations/binding/` |
| 11 | No-check / reacq-only（12） | 12/12、11/12；check 0、reacq 12；结果同完整版 | `05_ablations/no_check/` |
| 12 | compile_instruction + rank/propose | 3/3 compiles 正确；WM rank-1 精确复现 benchmark t=1 | `06_tools/compile_rank/` |
| 13 | run_rollout / bounds / trust / human / stop | live rollout 本地 + 4070 成功；bounds/trust 验证；human 为模拟；stop 幂等 | `06_tools/runtime/` |
| 14 | 16-tool PydanticAI smoke | 16 个注册，13 个实际调用，全部 PASS；1 次 live rollout 成功 | `06_tools/full_agent/` |
| 15 | Deterministic insertion repair 424/463 | baseline 0/12 both；424 first 6 body true；463 first 10 body false | `07_repairs/` |
| 16 | LLM-in-the-loop repair 424/463 | 两例完成；424 与 deterministic A 逐 trial 一致；463 一次 cue-driven transport | `07_repairs/llm_loop/` |
| 17 | 463 policy C + 430 WC policy B | 463 placement true, official body true, first 5, 7/12；430 placement true, first 6, 4/12；pure-body false | `07_repairs/slip_430/` |
| 18 | Pure-body relaxed window（负结果） | 0/12 both；0.068–0.082 m 在 cryo-collar 0.058–0.092 m 内；需新 action/scene/gripper | `07_repairs/pure_body/` |
| 19 | PydanticAI tool-calling repair 424/463 | stepwise runner PASS；两例 placement 完成；424 body false 因 early stop；0 tool errors | `07_repairs/tool_agent/` |
| 20 | Body-aware stop tool agent | 424 body 8、463 body 7；official body true；0 tool errors | `07_repairs/tool_agent_body/` |
| 21 | Skill-only 3-case test | 3/3 action、live、match；skill SOP 修掉 2 次漏 apply + 426 阈值 | `08_skill/skill_only/` |
| 22 | Full 48 skill-only on 4070（最终） | **48/48 action、45/48 live、48/48 match；0 error/invalid；3 physical failures** | `09_remote_full48_skill/results/` |

主索引/总报告：`00_master/README.md`、`00_master/FINAL_REPORT.md`；本目录根也有副本。

## 3. 关键数字（最终 48 live skill-only）

- n=48；first action 48/48；live placement 45/48；match 48/48；errors/invalid 0/0
- live body 28/48
- check 48、reacq 27、fallback 0、apply 48
- mean latency 107.0 s；tokens 389,242 input / 48,610 output
- 3 physical failures：424 TD（REALIGN）、430 WC（REPICK）、463 TD（REALIGN）
- 与 raw/guarded 对比：raw 47/48、42/48、46/48；guarded 48/48、45/48、48/48；skill-only 48/48、45/48、48/48

## 4. 工具/skill 结论

- 8 个 recovery 工具：`get_belief_state`、`get_telemetry`、`query_world_model`、`get_history`、`check_registration`、`request_reacquisition`、`fallback_recovery`、`apply_recovery`。
- 全系统工具：`compile_instruction`、`propose_candidates`/`rank_candidates`、`run_rollout`、`set_stage_bounds`、`set_trust`、`ask_human`（模拟）、`stop`。
- `compile_instruction` 3/3 正确；`rank_candidates` WM top-1 精确复现 benchmark t=1；`run_rollout` live AutoBio MuJoCo 在本地和 4070 都成功。
- `ask_human` 是脚本模拟，**不是** HRI/human study。
- Skill SOP：`RECOVERY_AGENT_SKILL.md`。skill-only 3-case 3/3；full 48 skill-only 与 guarded 完全一致，且没有 runtime guard。结论：**skill 可以引导流程，但部署仍应保留 guard 作为硬约束**（final apply、threshold、body stop/restore）。

## 5. 物理修复

- 424/463：deterministic policy A 把 baseline 0/12 修为完成（424 first 6 body true；463 first 10 body false）。
- LLM repair：424/463 完成；424 与 deterministic A 逐 trial 一致；463 一次 cue-driven `repair_transport`。
- 463 policy C：placement true，official body true（first 5，7/12），但 pure-body false（mixed contact）。
- 430 WC policy B：placement true（first 6，4/12），official body true at first success，pure-body false。
- pure-body relaxed window 0.068–0.082 m：0/12 both；原因是 cryo-collar 0.058–0.092 m，只剩 ~7 mm gap；pure-body 需要新 action/scene/gripper（例如 `include_cryo_collar=False`）。
- PydanticAI tool-calling repair：stepwise runner PASS；424/463 placement 完成；body-aware stop 后 424 body 8、463 body 7；均为单次 run。

## 6. 不能写/不能声称的

- **不能写“48 个 live episode 全部成功”**：raw 是 47/48 action、42/48 live；guarded/skill 是 48/48、45/48。3 个物理失败是真实执行失败。
- **不能写“pure-body 成功”**：463/430 只是 protocol body-zone true，实际 contact 是 mixed；pure-body 0/12。
- **不能写“human study 已完成”**：N=0；operator study 仍是协议/PENDING。
- **不能把 ablations 当统计结果**：12-case、单次 run；minimal 的 −1 未复现；binding 的 424 失败是已知假阳性；no-WM 只说明该 panel 上显式 WM 观察冗余，不能推出真实系统 WM 无用。
- **不能把 offline 48 当 live 48**：48-scene offline 使用记录的真实 MuJoCo counterfactual；live 只在 12/48 及最终 skill-only 48 上逐步做。
- **不能声称 skill 可以替代 guard**：raw 47/42/46 与 skill/guard 48/45/48 的对比说明 skill 是软引导；部署需硬 guard。
- **不能声称 full 48 live skill-only 是多 seed/重复实验**：每个 scene 一次 run，无统计主张。

## 7. 论文现状

- 当前仓库论文：`paper/revision_20261126/`（main_revised.tex、sections、supplement_revised.tex；主文当前编译约 41 页，补充约 29 页）。
- 之前 v6 草稿（含 v2 5-arm recovery 表）在 `/tmp/webar_revision/v6_v2_update/`；v10 advisor 版在 `paper/latex_v3/v10/`。
- **本目录的 agent 结果尚未整合进任何稿件。**
- 原 VR 稿仍缺 human study/IRB + author/funding/ethics/CRediT；主文 41 页需压到 18–22 页。
- 物理标定已完成（v10 Section 5，N=120），与本目录的 agent 修复是两套证据。
- 本目录新增是 untracked；仓库源码未改；无 key。

## 8. 建议你判断的三条路线

**A. 先写 agent 章节/补充材料（推荐，最快）**
- 在现有 VR 稿或 v6/v7 草稿中加 “From one-shot selector to tool-orchestrating agent”。
- 主表：rule / constrained / free / live raw / guarded / skill-only。
- 补充：工具规格、ablations、repair prototypes、full48 raw/guarded/skill。
- 明确 PENDING human study/metadata；不解决 VR 人因缺口。

**B. 单独写一篇 agent/tool 论文**
- 故事：stage-decomposed WM + budgeted optimizer + agentic tool layer；固定证据=rule，自由证据=48/48；skill+guard；物理修复。
- 不背 VR human study 的包袱；但需要选定 venue/定位。
- 需要把 “simulation/offline/live 48/单次 run” 讲清楚。

**C. 继续原 VR 投稿**
- 必须先做 human study（IRB、N=24、2×3）和 metadata，并把主文压到 18–22 页。
- 本目录结果只能作为补充/系统能力证据，不能替代 human study。

## 9. 关键问题（请判断）

1. 走 A、B 还是 C？
2. 主结果以 **skill-only 48/45/48** 为主，还是 raw 47/42/46 + guarded/skill 并排？我建议两者并排，明确 raw reliability。
3. 48-scene 是否必须多 seed/重复才够 systems claim？当前是每 scene 一次 run。
4. pure-body 负结果是否要写进论文？如果论文用 protocol body-zone，必须明确不是纯 body。
5. 原 VR 稿 41 页 → 18–22 页的压缩方案；是否把 Stage I/II 细节全部移补充。
6. 是否需要把 `RECOVERY_AGENT_SKILL.md` 作为方法/补充的正式 artifact。

## 10. 文件地图

```
experiments/agentic_recovery_20261202/
  HANDOFF.md
  README.md / FINAL_REPORT.md          # master summaries (copies)
  RECOVERY_AGENT_SKILL.md
  DATA_MANIFEST.json                   # SHA-256 of every file
  00_master/                           # original master dir
  01_agent_spike/                      # 5-case, constrained 48, free 12/48
  02_live_counterfactual_11pairs/      # 11-pair live rerun
  03_live_tool_loop_12/                # 12-scene live tool loop + remote actions
  04_full48_raw_guarded/               # full48 raw + guarded + reports
  05_ablations/                        # no_wm, minimal, binding, no_check
  06_tools/                            # compile_rank, runtime, full_agent
  07_repairs/                          # deterministic, llm_loop, slip_430, pure_body,
                                       # tool_agent, tool_agent_body
  08_skill/                            # skill doc, skill-only 3-case, partial full48
  09_remote_full48_skill/              # remote full48 skill-only results + script
```

## 11. 复现信息

- Model: `qwen38` = Qwen3.8-27B, Q4_K_M, llama.cpp OpenAI-compatible endpoint.
- Agent runtime: PydanticAI 2.77.0.
- Physics: AutoBio MuJoCo 3.3.0; live actions on `webar4070` (4070).
- Matched ledger: `09_remote_full48_skill/physical_pairs.jsonl` (24 seeds), same as `07_repairs/slip_430/physical_pairs.jsonl`.
- API key **not included**. Re-copy from `webar4070:~/.config/webar-bbo/qwen38.key` if rerunning.
- Key reports:
  - `09_remote_full48_skill/results/FULL48_SKILL_ONLY_REPORT.md` — final skill-only 48
  - `04_full48_raw_guarded/FULL48_LIVE_REPORT.md` — raw vs guarded
  - `05_ablations/*/REPORT*` — ablations
  - `06_tools/*/REPORT*` — tools
  - `07_repairs/*/REPORT*` — repairs
  - `08_skill/SKILL_TEST_REPORT.md` — skill-only 3-case
- Remote full48 logs/raw: `webar4070:/tmp/webar_remote_agent/skill_full48/`; local copies in `09_remote_full48_skill/results/`.
- 仓库源文件未修改；本目录是新数据。没有 key/venv；`DATA_MANIFEST.json` 记录了每个文件的 SHA-256。
