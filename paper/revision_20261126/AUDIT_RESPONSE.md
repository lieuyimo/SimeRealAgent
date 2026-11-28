# 审计发现 → 处理记录

## HRI 审计（P0/P1）

| 审计问题 | 处理 | 证据 |
|---|---|---|
| P0-1 无可运行 18 轮路径 | 新后端 `study/hri_study.py` + `server.py` + `study/web/`；HTTP API 端到端 20 轮通过 | `study/api_selftest.py`；`study/server.py` |
| P0-2 场景真值不一致/泄漏 | oracle 评估三动作；S1 true 76/displayed 102；S2 60→REPICK 76；S3 CONTINUE 唯一成功；反馈中性化 | `SCENARIO_SPECS`、`test_unique_success`、`test_feedback_neutral` |
| P0-3 `status()` 泄漏答案 | 客户端 payload 删除 `correct_action`/`oracle`；C2 无推荐/星标 | `public_round`、`test_public_payload_no_key` |
| P0-4 belief 引擎与 key 矛盾 | C2 使用脚本化面板，与 oracle 一致；不调用 repo 的启发式引擎 | `SCENARIO_SPECS["panel"]`、`rev_04_study.tex` |
| P1-5 平衡/随机/重复 vignette | 4 序列 block（ABBA/BAAB/ABAB/BABA）；seeded 场景随机；C1/C2 各 3 个不重叠 vignette；2 练习 | `assignment`、`test_variants_disjoint_between_conditions` |
| P1-6 功效与设计不匹配 | 改为 pooled 参与者级 permutation 主分析；Holm 分场景；1000 reps；报告 MC CI；删除 GLMM 主分析表述 | `analysis/power_sim.py`、`power_results.json` |
| P1-7 分析不 join/丢 trust | 重写 `analyze_study.py`：join start/choice/timeout/ratings；pooled + Holm + 次要指标；自检驱动 24 人 | `analysis/analyze_study.py --self-test` |
| P1-8 状态机/计时/幂等 | 服务端 90 s、timeout、round 校验、request_id 幂等、文件锁、`final_success`、Jian/post | 15 项单元测试；`test_timeout_then_rating`、`test_duplicate_request_id_ignored` |
| P2 伦理/预注册 | `IRB_PACKET.md`；OSF 仍 PENDING；预注册前需人工确认 | `IRB_PACKET.md` |

**仍剩**：浏览器人工验收（UI 由 subagent 生成，API 已通过）；真实被试数据。

## 相机/4070 审计

| 审计问题 | 处理 | 证据 |
|---|---|---|
| 分析器只读 `h_sys_mm` | 新 `analyze_camera_paired.py`：两估计器 + paired diff + 分层 + 低 PnP 尾部 + 失败分母 | `analysis/analyze_camera_paired.py --self-test` |
| 125 mm 超过管帽顶 | 高度改 70/82/95/107/115；125 需更高试管 | `CAMERA_PROTOCOL.md`、`rev_05` |
| 真值锚定/系统估计当真值 | 盲测标尺；第二名实验者；明确禁止系统/仿真当真值 | `CAMERA_PROTOCOL.md` §1 |
| ≥3 markers/holdout | 协议要求 2 fit + 1 holdout；失败日志 | `CAMERA_PROTOCOL.md` §2 |
| RQ3/12 界面 trials 未实现 | 删除 RQ3/12 trials；Sec. 5 只保留 RQ1/RQ2 | `rev_05_calibration.tex` |
| LMM 错设 | 改为 per-click paired difference + 固定效应；60 次标描述性 | `rev_05_calibration.tex` §5.4 |
| 4070 `wm=None` 截断 64 | `rank_prior` 按 prior 排序后取 top-64；24 布局 live：planar 512 = 0/24，p=1.0 | `patches/stage_iii_agent.py`；`remote/pool_24/` |
| summary 缺 pool 比较/design | 加 `PLANAR_512_ARM` 配对、`design` 元数据、6 臂 | `patches/eval_cumulative_tube_recovery.py` |
| evaluator 未跟踪 | patch README 改为复制文件，不用 git apply | `patches/README.md` |

**仍剩**：现场采集；capture 页的 K/畸变与 provenance 字段需按协议补齐（sidecar 或页面 patch）。

**4070 进展**：Qwen 仅本地可达，已用反向隧道 4070:18001 → 本地 .64:8001；live 烟测 full 臂 2 calls/0 fallback/0 API error/0 runtime error；`pool_specific` 12 布局六臂已完成：0/0/7/7/10/12，full 27 calls/0 fallback/0 API error，**planar 512 = 0/12（p=1.0）**；`prompt_generic` 已完成：full 7/12 vs compiled 11/12（specific 12/12 vs 10/12），4/5 失败无 fallback，说明任务示例贡献显著；`pool_24` 24 布局已完成：0/0/11/13/21/23，full 49 calls/0 fallback/0 API error，**planar 512 = 0/24**；full vs RGB 10/0 p=0.00195，Impact vs compiled 3/1 p=0.625。另修了 `_post_json` 未捕获 `ConnectionResetError` 导致整 run 崩溃的问题。

## Desk review 审计

| 审计指出的 overclaim | 处理 |
|---|---|
| “adds a preregistered study” / “adds empirical sections” | 改为 “specifies a preregistered protocol / results pending”；正文用 “is designed to test” |
| “46→23 pages” | 改为主稿 24 页（正文 20）+ 独立 19 页补充 |
| “logistic GLMM primary” | 改为 pooled permutation primary；GLMM 仅敏感性 |
| “Latin square / randomized” | 改为 4 block 序列 + seeded 随机，代码已实现 |
| “fresh layouts main evidence” | 改为当前仍为 overlap80 descriptive；fresh run 未执行 |
| “Eleven @misc” | 改为 11 entries（10 @misc + 1 @inproceedings） |
| Hart “???” | bib 加 address=Amsterdam；PDF 0 `???` |
| Supplement Qwen38 | 源文件改为 Qwen3-8B；S17 扩充 tag 映射 |
| 页/表/图计数 | 明确主稿 7 表 3 图，补充 17 表 10 图，二者分开 |

**仍剩**：作者/基金/伦理/CRediT/数据链接；Belief View 图重拍；浏览器人工验收。

## 统计审计

| 审计问题 | 处理 |
|---|---|
| Stage II 12/18 是 4-stage WM，不是 Stage I rule | 改为 “rule-based four-stage world model”；补上 Stage I rule 3/18（layout sign-flip p=0.03125） |
| Stage III p=0.0703 只属于 17 vs 11 | 拆开：17 vs 11 p=0.0703；17 vs 3 p=0.000122 |
| 85/85 只是 full-agent | 改为 “85/85 full-agent calls”；补 literal-Qwen 30 calls / 1 fallback / 1 API error，总 115 |
| trial-level p 是 Monte Carlo | 改为 exact sign-flip：编译 0.0273，full 0.00537，Impact 0.21875，planar-RGB 0.015625；Holm 调整 full 0.0161、编译 0.0547 |
| 5.413 是 h_sys_mm，不是纯 cylinder | 改为 “direct system estimate (cylinder geometry plus injected residual)” |
| thermal 对照 | 补 scheduled interactive BO 6/6 at 3.5 trials / 2 queries；优势仅对较慢基线 |
| intro 仍写 “preregistered” | 改为 “protocols for a preregistered operator study” |
| Stage II p 不在 stats JSON / 候选数是配置 / 30/54 是 composite | 正文加 “recomputed from four per-suite summaries”；表题/正文标注 composite |

所有请求数值均可从归档日志复现；preregistration 检查通过（trial-level 标 post hoc，24 布局确认分析已执行但尚未 OSF 注册）。
