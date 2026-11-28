# 初审意见核对与修订路线（Springer *Virtual Reality*）

核对日期：2026-11-26
依据：`paper/latex_v3/main.tex`（1010 行）、`output/pdf/webar_bbo_v3.pdf`（46 页）、`README.md`、`experiments/`、`web/webar_pilot/`
说明：只读核对，未改动仓库；本文件写在 `/tmp`。

---

## 0. 一句话结论

审稿意见的事实核对**几乎全部成立**，不是靠 rebuttal 能化解的误读。当前稿件自我标注为 "Advisor Review Draft"（`main.tex:28`），`README.md:176` 也把多被试 HRI 研究列为未完成 TODO。投 *Virtual Reality* 之前，必须补**真人用户研究**和**实机摄像头标定**，并把 46 页压到 20 页左右；否则应按仿真/机器人论文重定叙事改投。

---

## 0.5 Codex 会话核对：项目现状与已修复项（2026-11-26）

我读了 `codex-session-01a20faa-b8dd-76d3-a466-2da906fb0053.md`（98k 行；23 个用户回合、98 个助手回合）。以下是与本次 desk review 直接相关的项目事实。

### 目标与时间

- 目标不是 *Virtual Reality* 正刊，而是特刊 **"AI Agents and Multi-Agent Systems in VR/AR/MR"**，状态 Open，截止 **2027-01-31**（`README.md:5`；Codex 会话 `:7917`）。期刊中位首次决定 11 天。
- 今天 2026-11-26，距截止约 **9 周**。这使 Route A 可行但很紧：IRB、招募、采集、改写、内审必须并行。

### 项目已经历两轮独立模拟评审

Codex 会话里已经做过两轮"独立专家"评审，desk review 是第三轮、也是最严格的一轮：

| 轮次 | 组成 | 结论 | 主要发现 |
|---|---|---|---|
| 第一轮 | 4 位（控制/优化、实验统计、WebAR/HRI、模拟期刊编辑） | 全部建议大修；编辑认为收紧主张后可作"仿真系统论文"送审 | 信任更新后 GP 残差未重算；候选池混淆；接触判据（112 mm 落在管帽包络）；Stage II 24 条件来自 12 布局×2；Stage III 52/54 含 6 布局重复；4 个新增成功中 2 个在 Impact 前；9/35 回退 |
| 第二轮 | 3 位（方法与统计、VR/HRI、复现） | 修订后复审 | Suite 2C 应为 1/5、4/6、5/6；Viser 把 px 当 mm 传入；候选池差异；Table 7 命名；Figure 8 dropout 对照；模板版本 |
| 第三轮 | 本次 desk review | 初审退稿/大幅修改后重投 | 期刊契合度（缺真人研究+实机标定）、结构臃肿、统计功效与混淆、形式问题 |

**结论：desk review 的事实指控与前两轮高度重叠，不是新问题。** 第三轮的新增主要是"期刊契合度"判断更严厉，以及要求把 46 页压到 18–22 页。

### 46 页 v3 已经修掉的（不要重复劳动）

Codex 会话最终修订（`:97823`）与当前 `main.tex`/PDF 已包含：

- **残差 GP 信任不一致**：已修复，并用同一批 12 布局重跑五臂（0/12、7/12、7/12、10/12、12/12）。
- **候选池**：主表已列出 48/84 vs 512/512，并在正文说明 0→7 混杂了定位、排序与候选池。
- **Suite 2C**：已改为 1/5 首轮动作细化、4/6 曾重对齐、5/6 最终成功。
- **Viser 单位**：px 与 mm 已分开；受影响示例已在 4070 重跑（112 mm 锚点、4.2 px、毫米残差留空）。
- **接触模式**：已加 cap/body/mixed 审计与 body-only 约束实验。
- **Table 7 / Figure 8**：朴素 Qwen 命名、dropout 对照已按第二轮意见处理。
- **复现**：AutoBio 环境 65 项测试、补充包 1,047 个文件 SHA-256、关键统计复算。
- **五臂耗时口径**：论文用 102.4 → 137.6 s（含 18.1 s compilation charge），与汇总日志一致。

### 仍然没做的（desk review 说对的部分）

- 真人用户研究 **0 人**；`camera_oblique` **0 次**；真实 3DGS 只有合成 PLY。
- 二值成功率功效仍不足：`p=0.375`、`p=0.50`；候选池已报告但**未等化**；Impact prompt 任务启发式已披露但**未做通用 prompt 消融**；Diagnostic v2 仍是同基准复盘。
- 46 页 / 21 表 / 13 图未瘦身；Table 1 仍被 `resizebox` 压成不可读；参考文献 arXiv 号未渲染；`qwen38` 命名不统一；正文仍有脚本路径。
- 署名、单位、基金、伦理、CRediT、数据/代码链接仍为占位。

### 与现有修订计划的关系

`paper/stage_ii_revision_plan.md` 已经写了可执行的相机与 HRI 方案：

- **相机**（`:19–24`、`:40–44`）：独立毫米标尺、同帧点击/位姿、两个高度估计、失败尝试单列、`camera_oblique_trials.jsonl` + `analyze_camera_oblique.py`；按摆位/会话分调参集与测试集。这与本方案的 WP2 一致，直接执行即可。
- **HRI**（`:26–30`、`:53–66`）：四条件 **2D/3DGS × Belief ON/OFF**，顺序 ABDC/BCAD/CDBA/DACB，24–30 人预算；主指标是**完成正确空间指示所需时间**，次要指标是高度误差、完成率、纠正次数、NASA-TLX。
- **关键差距**：desk review 和第一轮 HRI 评审都要求测**首次恢复选择是否正确**（REALIGN / REPICK / CONTINUE），而现有方案只测"完成正确指示的时间"。这是必须改的主指标；现有 harness 也没有记录首次选择，只记录点击是否落在 70–82 mm 带内。

### 对策略的修正

1. **Route A 更明确，但要按 9 周重排。** 目标特刊主题（VR/AR/MR 中的 AI agent）与论文的 agentic 角度契合；但"VR/AR"证据门槛仍在。真人研究 + 实拍标定是同时满足特刊与 desk review 的唯一路径。
2. **优先做 2 条件 × 3 场景，而不是完整 4 条件。** 现有 2D/3DGS × Belief 设计在 9 周内风险高：3DGS 采集、对齐、被试内四轮、24–30 人，任何一环拖延都会错过截止。建议主实验固定 2D 呈现，只切 Belief ON/OFF，交叉 3 个场景（真漂移/效用错误/误报），N=20–24；3DGS 作为次要因子或单独演示，不进入主假设。
3. **相机标定先跑通一条完整记录，再扩到 60–90 次点击。** 现有方案已经足够；先证明"同帧点击 + 独立标尺 + 两个估计 + 失败日志"能闭环，再按 3 个俯仰角 × 2 个距离 × 3 个高度做分层。
4. **仿真加固按"先控混杂、再扩样本"**：等候选池 → 通用 Impact prompt → 24–30 布局；若时间不够，至少完成前两项，并把布局扩展写成 limitation。

---

## 1. 逐条核对

| # | 审稿意见 | 核对 | 证据 / 备注 |
|---|---|---|---|
| 1 | 缺真人用户研究 | **属实** | 全文无被试；`main.tex:615` 明说 "A user evaluation could…"；`:35` "effects on operator decisions remain to be measured"；`README.md:176` 仍是 TODO |
| 2 | 缺物理摄像头标定 | **属实** | `main.tex:641`："Physical desktop webcam ruler measurements (`camera_oblique`) currently hold **0 executed trials**" |
| 3 | 真实图像仅单标注者 10 帧 + 4 对棋盘格 | **属实** | `:358`、`:434`、`:442`；`main.tex:434` 自述 "single-operator, repeated-layout RGB indication exercise" |
| 4 | 46 页 / 21 表 / 13 图 | **属实** | PDF `pdfinfo` = 46 页；tex 中 `table/scaledtable` = 21，`figure` = 13 |
| 5 | 主实验 5 臂放在摘要 | **属实** | `:35` 摘要直接给 0/12 → 7/12 → 10/12 → 12/12 |
| 6 | n=12 布局，p=1.0 / 0.375 / 0.50 | **属实** | `:402`；exact McNemar 数字与审稿意见一致 |
| 7 | 耗时 76.0 → 137.6 s | **数字属实，但对照选错** | 76.0 是 RGB+WM 臂；Impact 的匹配对照是 **102.4 → 137.6 s**（`表 5`，`:416–418`），增量 35.2 s（+34%），不是 +81% |
| 8 | Stage II：6.300 vs 5.413 mm | **属实** | `:472`；且论文已自述网络相对圆柱几何的增量价值需要"equivalent geometry"才能比较 |
| 9 | GRU 13/32 vs 静态 14/32 | **属实** | `:618`、`:993–998`；shuffled/empty 也是 14/32，说明时序顺序无收益 |
| 10 | 候选池 48/84 vs 512/512 混淆 | **属实** | `表 4`，`:392–396`；论文 `:381` 已承认 "The difference … combines grounding, world-model ranking, and candidate-pool size" |
| 11 | Impact prompt 含任务特定启发式 | **属实** | `:612` 明说 archived prompt 含 "example clearance intervals for divider collisions"；`:887` 再次说明 |
| 12 | Diagnostic v2 在同基准上复盘后复测 | **属实** | `:366` 明说 v2 是看过 v1 在 `overlap80` 的失败后改的；表题 `:823` 标注 "Descriptive Same-Benchmark Comparison After v1 Revision" |
| 13 | Panda：去 stage credit 8/10、9/10 反超完整 7/10、8/10；B4 10/10 | **属实** | `表 21`，`:966–969`；但完整方法对 static-prior 在 misleading 下是 8/10 vs 0/10（`:974`），portability 结论仍成立，只是"机制收益依赖任务" |
| 14 | Suite 2C：首轮仅 1/5 正确覆盖，4/6 仍 realign | **属实** | `:513`；论文原句已如实报告 |
| 15 | 归档跑分混入 residual GP `τ_s` 未重算的 bug | **属实，且已披露** | `:284`、`:612`、`:887`；但 `Table 19`（`:891–902`）仍留在正文证据链，应移入补充材料 |
| 16 | Table 1 只有标题、正文缺失 | **部分属实：内容在，但被 `resizebox` 压成不可读的细条** | `main.tex:75–92` 用 `scaledtable` + `resizebox{\textwidth}{!}`；PDF 第 5 页视觉确认文字重叠、字号远低于可读下限 |
| 17 | 元数据/声明占位 | **属实** | `:28–30` 作者与单位；`:629–635` Funding / Competing interests / Ethics / CRediT |
| 18 | 参考文献缺出处/DOI/arXiv | **部分属实：`.bib` 有 `eprint`，但 sn-jnl 对 `@misc` 不渲染** | PDF 参考文献中 Abouagour 2026、Snegirev 2026、Nechyporenko 2024、Laurent 2026、Chen 2026、Huang 2023 均无 arXiv 号；需改条目类型或加 `note`，并补全 Snegirev 的作者列表（现为 "Snegirev, I., et al."） |
| 19 | `qwen38` 疑似排版丢字 | **属实：是内部模型 tag，但与 `Qwen38`、`Qwen` 三种写法混用** | `:257`、`:285`、`:523` 用 `qwen38`；表格用 `Qwen38`；正文其余用 `Qwen`。首次出现应写 "Qwen3-8B (`qwen38` in logs)"，后文统一 |
| 20 | 正文渗入脚本路径/实验代号 | **属实** | 如 `:293–295`、`:349`、`:353`、`:366–367`；建议正文用概念名，代号进补充材料术语表 |
| 21 | 图 7–13 密度高、字号小、标签重叠 | **可信（需逐张目检）** | 图均为 `0.95\linewidth` 多面板；投稿前逐张在 100% 缩放下检查 |
| 22 | 12 布局、12 trials、H=0 | **属实** | `:379–381` |

### 需要与"缺证据"分开写的三点

1. **Table 1 不是缺失，是渲染不可读。** 修 `resizebox` 即可，不需要重做研究；但必须在投稿前修，否则技术审查直接退。
2. **参考文献不是没收集，是样式没渲染。** `.bib` 里 `eprint` 齐全；改用 `@online`/`@misc` + `note={arXiv:...}`，或换 `sn-mathphys` 支持的字段，并补全作者。
3. **耗时对照要改口径。** 审稿人拿 76.0 s 当 Impact 基线，实际匹配对照是 102.4 s。修订稿中应主动写清 "Impact adds 35.2 s (+34%) over the matched compiled arm"，不要沿用审稿人的跨度，否则等于接受一个更不利的数字。

---

## 2. 路线选择

| 判据 | Route A：补实证，继续投 *Virtual Reality* | Route B：改投机器人期刊 |
|---|---|---|
| 核心叙事 | WebAR 人机交互恢复系统：Belief View 是否帮助操作员在 REALIGN / REPICK 之间做对选择 | Stage 分解的 agentic BBO：接触丰富操作中的技能恢复 |
| 必需新证据 | 20–24 名被试的受控研究 + 实机摄像头标定 | 多随机种子、等候选池、无提示泄漏的严格消融 |
| 现有基础 | `hri_rehearsal.js` / `hri_rehearsal.py` / `analyze_hri_rehearsal.py` 已有 2×2 计时、TLX、信任日志；`serve_webar_pilot.py` + `analyze_camera_oblique.py` + `calibration_sheet_a4.svg` 已有标定管线 | 仿真与 Stage III 结果现成 |
| 主要风险 | IRB + 招募 + 标定需 6–8 周；若研究做不出效果，故事会受伤 | RA-L 8 页装不下；核心二值成功率对照多为 p=0.375–0.50，审稿人同样会质疑功效 |
| 适配度 | **高**：论文的新颖点在交互与证据呈现，不在优化器本身 | 中：优化器对照不够强，且会丢掉最有辨识度的部分 |

**建议：Route A。** 理由：编辑给的是 "desk reject with invitation to resubmit"，不是终拒；现有演练与标定代码已经把最贵的工程做完了；而 Route B 要另写一篇，且现有统计强度不足以支撑"方法优越"的主张。

**Go/No-Go 条件（建议写死）：** 若 2 周内 IRB 未提交、或 6 周内无法完成 ≥20 名被试的数据采集，则转 Route B，不要拖到投稿窗口关闭。

---

## 3. Route A 工作包

### WP1 用户研究（最高优先级，决定能否投 VR）

#### 1.1 研究问题与假设

- **RQ**：在失败恢复决策中，分阶段 Belief View（阶段 PoF、边缘不确定性、REALIGN/REPICK 反事实预览）是否比"仅失败提示"更能帮助操作员选对恢复动作？
- **H1（主）**：Belief View 提高**首次恢复选择正确率**。
- **H2**：Belief View 缩短首次决策时间，但不显著增加 NASA-TLX。
- **H3**：Belief View 改善**信任校准**（适当依赖率），而非单纯提高信任评分。

> 现有 `hri_rehearsal` 记录的是"点击是否落在 70–82 mm 带内"、耗时、realign/repick 次数、TLX、trust；**它没有记录"首次选择是否正确"**。审稿人要的正是后者，必须改代码。

#### 1.2 设计

**被试内 3 × 3 设计**（条件 × 场景），每个单元 2–3 个 vignette，共 18–27 个 round，Latin square 平衡条件顺序，场景顺序随机。

| 条件 | 界面信息 | 可用动作（三条件固定） |
|---|---|---|
| C1 失败面板 | 视频回放 + 失败阶段文字 + 当前参数 | REALIGN / REPICK / CONTINUE |
| C2 阶段信念 | C1 + 四阶段 PoF、margin 不确定性、height ribbon | 同上 |
| C3 信念+反事实 | C2 + REALIGN/REPICK 的预测可行性与候选预览 | 同上 |

| 场景 | ground truth | 正确动作 |
|---|---|---|
| S1 真漂移 | 配准偏移，效用正常 | REALIGN |
| S2 效用错误 | 配准准确，点击/参数不佳 | REPICK |
| S3 误报漂移 | 配准准确、执行证据支持当前抓取，但反馈声称漂移 | CONTINUE / OVERRIDE |

关键控制（对应 advisor 的提醒）：**视角固定、可用动作固定，只切换信息面板**。现有 harness 的 `orbit` 与 `belief_on` 是交叉的 2×2（`hri_rehearsal.py:20–40`），视角与信息同时变化，不能直接回答本 RQ；用户研究应关掉 orbit 因子（或把它作为平衡的次要因子，但需要更大样本）。

#### 1.3 样本与功效

- **N = 24**（18–24 可接受；少于 18 不建议）。
- 每人 18–27 个决策，总观测 432–648；用 **Monte Carlo 模拟 GLMM** 做功效分析（不要用简单 t 检验公式）：假设 C1 正确率 0.55、C3 0.75、被试随机截距 SD 0.6、vignette SD 0.4，N=24 × 每单元 3 vignette 通常 >0.8。
- 招募：18–45 岁，无严重视力/色觉障碍；VR/AR 经验作为协变量记录；有偿；排除标准预先写明。

#### 1.4 流程（60–75 分钟）

1. 知情同意 + 人口学与 AR/VR 经验（5 min）
2. 任务与三种动作的培训 + 2 个练习 round（10 min）
3. 18–27 个测试 round（每 round ≤90 s，首次选择立即记录；35–45 min）
4. 每 round 后：NASA-TLX raw（6 项，0–100）+ 信任评分（0–100）；实验后：Jian et al. (1998) 12 项信任量表或 5 项短版 + 半结构化访谈（10 min）
5.  debrief（说明部分场景是脚本化误报）

#### 1.5 分析

- **主分析**：logistic GLMM
  `first_choice_correct ~ condition * scenario + (1|participant) + (1|vignette)`
  计划对比：C3 vs C1 在每个 scenario 下，Holm 校正；报告 odds ratio、边际正确率、95% CI。
- **次要**：LMM 分析首次决策时延、TLX、信任；适当依赖率 = P(采纳|建议正确) 与 P(覆盖|建议错误)。
- **操纵检查**：被试是否注意到 PoF/不确定性/反事实；排除未通过者需预先规定。
- **报告**：所有 round、所有排除、效应量与 CI；OSF 预注册设计、假设、主要终点与分析脚本。

#### 1.6 工程改动清单（在现有 harness 上）

1. `HriRehearsal.advance` 增加 `first_choice` 事件（action ∈ realign/repick/continue），在任何执行前强制记录，附 `elapsed_sec`。
2. 每个 round 增加 `scenario`（S1/S2/S3）与 `correct_action` 字段，由场景生成器写入，日志可审计。
3. 新增 S2/S3 场景：S2 为准确配准 + 偏离带内的点击；S3 为准确配准 + 有效抓取 + 伪造的漂移提示。现有 `rehearsal_scene` 只构造 +26 mm drift / low-PnP（`:28–48`），需扩展。
4. 固定 `orbit=False`；三条件只切 `belief_on` / `counterfactual_on`。
5. 分析脚本 `analyze_hri_rehearsal.py` 目前按 ABCD 四条件算 contrast（`:12–40`），改为按 scenario 分层 + GLMM；保留原 factorial 分析作为次要。
6. 日志加入 `interface_version`、`vignette_id`、`ground_truth_action`，便于复现。

#### 1.7 伦理与材料

- IRB/伦理审查、知情同意、匿名代码（Rxxx）、可退出、报酬、数据保存与销毁；若使用任何 deception（S3 误报），必须 debrief。
- 预注册 + 材料（视频、场景、问卷）作为 Online Resource。

---

### WP2 实机摄像头标定（第二优先级）

目标：闭合"动机 → 仿真 → 实景"的证据链，直接回应"0 executed trials"。

#### 2.1 装置与独立真值

- 普通桌面摄像头（或胸挂摄像头）+ 打印 A4 ArUco（仓库已有 `web/webar_pilot/calibration_sheet_a4.svg`）+ 50 mL 离心管 + 管架 + **独立毫米标尺/卡尺**。
- **真值必须独立于系统几何**：用固定在管架旁的打印标尺/卡尺读数记录每次点击的真实高度 `h_true`，不要用仿真圆柱模型或系统自己的估计当真值（advisor 的关键提醒）。
- **同一批图像、同一批像素点击**同时喂给平面 raycast 与圆柱感知估计，做配对比较；不要分两次采集。

#### 2.2 设计

- 俯仰角 {20°, 35°, 50°} × 距离 {40, 60 cm} × 标定板偏移 {0, +9 mm} × 目标高度 {70, 82, 100, 115, 125 mm} × 3 次重复 = **180 次点击**；1 名操作者，分 2 次 session 做重测信度。
- 另做 12 次 UI 恢复试次（6 次真漂移 / 6 次效用错误），记录 REALIGN/REPICK 选择与执行结果。

#### 2.3 指标

- 高度误差：bias、MAE、RMSE、95% CI，按角度/距离/偏移分层；绘制 error vs elevation 曲线。
- PnP 重投影误差（px）与实际高度误差的散点；重点展示"低 PnP 仍高高度漂移"的解离。
- 漂移检测：若做偏移条件，报告 AUROC/recall。
- UI 恢复：realign/repick 的正确率与执行成功率。

#### 2.4 管线

- 用 `scripts/serve_webar_pilot.py` 的 `/api/route-a/camera-oblique` 记录，`is_live_webcam=true` 强制校验（`:486–522`）；日志与 demo 隔离。
- `scripts/analyze_camera_oblique.py` 直接出 `camera_oblique_analysis.json` 与图；核对 `camera_oblique_count` 不再是 0（`scripts/audit_draft_1130.py:383`）。
- 统计：LMM `height_error ~ elevation * distance * offset + (1|target_height)`；与仿真 bench 做 TOST 等价检验（若主张一致）。

#### 2.5 交付

- 正文 1 图 + 1 表（真实误差 vs 仿真误差、按角度分层）；原始 JSONL 与图像进补充材料。

---

### WP3 仿真主实验加固（无论 A/B 都要做）

按"先控混杂，再谈扩样本"的顺序：

1. **候选池**：给平面基线同样 512 候选（新增 "Planar + 512" 臂），或做 2×2（grounding × pool）。否则 0/12 vs 7/12 无法归因。
2. **Prompt 泄漏**：写一版**通用 Impact prompt**（删除隔板净空示例等任务特定启发式），在独立布局上跑；把"启发式 prompt vs 通用 prompt"作为正式消融报告，而不是留在 limitation 里。
3. **统计**：
   - 二值成功率在 n=12 下没有功效：2 个 discordant 对 → p=0.50；即使 24 布局、5 个全单向 discordant → p=0.0625。**不要把它当主要终点**。
   - 主终点改为 **trial-level 成功**（离散时间生存/GLMM，12 trials × 24–30 layouts）与 **first-success trial**（配对 Wilcoxon/survival）；exact McNemar 降为次要。
   - 扩到 24–30 个布局（seeds 200–223/229），预注册主要对比（full vs compiled-no-Impact），报告效应量与 CI。
4. **Diagnostic v2**：主要证据放在**未参与调参的新布局**（multilayout6 + 6 个 extension layouts）；`overlap80` 只作描述性复现，表题已这么写，正文也要一致。
5. **归档 Table 19**：移出正文，进补充材料并标注"known residual-GP bug, reproduction record only"。
6. **Stage II**：把 RGB 网络定位为**漂移检测器**，不要主张高度估计优于圆柱几何；圆柱 vs 网络写成等价/消融，并说明部署需要独立标定提供几何。
7. **Stage III 冲突**：摘要与大改稿中保留 1/5 首轮覆盖、4/6 仍 realign 的如实报告；若要提升，阈值/规则只能在**独立布局**上校准后再测，不能在同一 6 布局上反复调。

---

### WP4 重组与瘦身（目标 20–22 页正文）

当前正文约 30 页（附录从 PDF 第 30 页开始），需砍 ~10 页。靠"移表 + 合并章节"即可完成，不需要删结果。

#### 4.1 新结构

| 新章节 | 内容 | 页预算 |
|---|---|---|
| 1 Introduction | 问题、RQ、贡献三点 | 1.5 |
| 2 Related Work | AR 机器人编程 / 交互式 BO / 失败诊断与恢复，三段 | 2 |
| 3 System | 合并现 Problem + Method + Architecture：统一架构、证据通道、世界模型、语言编译、冲突仲裁、Belief View；Algorithm 1 保留 | 5 |
| 4 Operator Study | WP1：设计、场景、结果、讨论 | 4.5 |
| 5 Physical Calibration | WP2：装置、真值、结果 | 3 |
| 6 Simulation Evaluation | 五臂 + Stage III 主结果；Stage II 只留一段 | 4 |
| 7 Discussion & Limitations | 含负结果、混淆、外部效度 | 1.5 |
| 8 Conclusion | — | 0.5 |
| Statements | Funding/Ethics/CRediT/Data | 0.5 |

#### 4.2 表格与图

- 正文表：**8 张**以内 —— 参数空间、baselines、五臂配置+结果（合并）、用户研究条件、用户研究结果、标定结果、Stage III 汇总、可选 Stage II 汇总。
- 正文图：**7 组**以内 —— 系统/循环图、Belief View UI、用户研究流程+结果、标定装置+误差、五臂 layout 示例、Stage III 冲突/Impact 汇总、失败分类。
- 移入补充材料：Table 6、11、13、14、16、17、18、19、20、21；Fig. Stage II 世界模型/视差、各 suite 细节图；GRU 全表；Panda/热循环仪全表；cap-body audit；pilot sweep 全表。

#### 4.3 具体删并

- **删掉 Stage I/II/III 编年史写法**：现 4.1–4.9 的 Diagnostic v1→v2 叙事压成一段"we revised the scheduler after a pilot; the final version is evaluated on fresh layouts"，细节进补充材料。
- **Table 1（positioning）**：重建为 4 列紧凑表（不要 `resizebox`），或直接改成一段文字；当前渲染不可读。
- **归档三臂表（Table 19）**：移补充材料。
- **GRU 附录 D**：移补充材料，正文一句话"ordered history did not improve recovery (13/32 vs 14/32)"。
- **外部任务（Panda/热循环仪）**：移补充材料，正文一句"optimizer portability is task-dependent"。
- **overlap80 矩阵**：移补充材料；正文只留 v2 在 fresh layouts 的结果。
- **cap-body audit**：移补充材料；正文保留一句接触模式结论。

#### 4.4 与审稿意见的对应

| 审稿意见 | 修订位置 |
|---|---|
| 缺真人研究 | 新 Sec. 4（WP1） |
| 缺实机标定 | 新 Sec. 5（WP2） |
| 结构臃肿 | 新结构 + 表格/图移补充材料 |
| 主实验功效/混淆 | WP3：等候选池、通用 prompt、24–30 布局、trial-level 主终点 |
| 同基准过拟合 | v2 主证据移到 fresh layouts |
| 归档 bug | Table 19 移补充材料 |
| 冲突验证表述 | 摘要/结果按 1/5、4/6 如实写 |
| 形式问题 | WP5 |

---

### WP5 写作与合规（投稿前 1 周）

1. **Table 1**：去掉 `resizebox`；用 `p{}` 列宽 + `\small`，必要时 `sidewaystable`；编译后 100% 缩放目检。
2. **参考文献**：把 `@misc` 改成能渲染 arXiv 的条目（`@online` 或 `note={arXiv:XXXX.XXXXX}`）；补全 Snegirev 作者列表；逐条补 venue/DOI。
3. **模型命名**：首次出现 "Qwen3-8B (logged as `qwen38`)"，后文统一 "Qwen"；表格同步。
4. **正文去代码化**：`web/webar_pilot/index.html`、`scripts/launch_viser_studio.py`、`experiments/...`、`pilot_3k_2k`、`overlap80`、`wet_nocryo`、`GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW` 等移入补充材料术语表；正文用 "the Web Studio"、"the Viser Studio"、"the overlapping-residual suite"。
5. **元数据**：作者、单位、Funding、Competing interests、Ethics（真人研究后必须更新为 IRB 编号与同意书）、CRediT、Data/Code availability。若期刊双盲，按指南把作者信息放投稿系统/单独 title page。
6. **图**：图 7–13 逐张检查字号（≥7 pt）、标签重叠、色盲友好；复杂表 11/17/18 改列宽或拆表。
7. **摘要**：以 RQ 和用户研究结果开头；删去"12/12 (p=0.50)"这类容易被误读为核心功效证据的表述，改为"exploratory"并给效应量。

---

## 4. Route B（若 go/no-go 不通过）

### 4.1 定位

- 标题示例：*Stage-Decomposed Agentic Black-Box Optimization for Contact-Rich Robot Skill Recovery*；*Recovering Robot Skills from Unreliable Spatial Guidance: A Stage-Factorized World-Model Approach*。
- 去掉 "WebAR" 与 "Human-in-the-loop" 的主打叙事；界面只作为工具一节，Belief View 进补充材料。

### 4.2 目标期刊

- **RA-L**（8 页）：需要大幅压缩；只保留 Stage I/II/III 的统一方法与仿真主结果；负结果可作为 limitation。
- **Robotics and Autonomous Systems** / **Autonomous Robots**：篇幅宽松，可保留部分诊断分析。
- 不建议 *Journal of Manufacturing Systems* 等偏制造的刊，除非重做任务。

### 4.3 必须补的严谨性

- 等候选池、无 prompt 泄漏、24–30 布局、多随机种子、trial-level 统计。
- 更强基线：TuRBO、cBO、πBO、交互 BO、随机搜索；报告计算成本。
- 明确"agentic"的边界：LLM 调用次数、延迟、失败率、成本；不要用脚本化 oracle 冒充人类反馈。

### 4.4 风险

- 二值成功率差异多为 p=0.375–0.50，RA-L 审稿人会同样要求功效；必须把主终点改成 trial-level/first-success。
- 丢掉 WebAR 后，与现有 agentic BBO 文献的区分度下降；需要在"stage credit + 双证据通道 + 冲突仲裁"上讲清 novelty。

---

## 5. 时间线（9 周，锚定特刊截止 2027-01-31）

| 周 | 日期 | 工作 |
|---|---|---|
| 1 | 11/26–12/02 | 决定路线；**IRB 提交**；冻结 2 条件 × 3 场景设计；改 harness（first-choice、scenario、ground truth）；搭相机装置 |
| 2 | 12/03–12/09 | 相机首条完整记录 + 60–90 次分层点击；用户研究预试 3–5 人；仿真等候选池/通用 prompt 重跑启动 |
| 3–4 | 12/10–12/23 | 正式采集 20–24 人；标定分析并行 |
| 5 | 12/24–12/30 | GLMM/TLX/信任分析；标定统计；确定新结构 |
| 6–7 | 12/31–01/13 | 重写/瘦身到 20–22 页；移表；补元数据与图件 |
| 8 | 01/14–01/20 | 内部审阅；参考文献；编译与页检 |
| 9 | 01/21–01/31 | 终检、cover letter、提交 |

**Go/No-Go：12/15 前 IRB 未获批，或 12/30 前被试不足 12 人 → 转 Route B，不要拖到截止前一周。**

并行：仿真 24–30 布局重跑。**算力按 RTX 4070 工作站实测重算**：五臂 × 12 布局 × 12 trials = 720 rollouts 的整包 wall clock 为 **22:05**（`--workers 6`；`experiments/cumulative_tube_recovery/editor_matched/runtime.txt`），单 episode 均值 40.4 / 76.0 / 77.6 / 84.3 / 119.5 s；论文中的 102.4 / 137.6 s 是再加 18.1 s compilation charge。扩到 24–30 布局，整个 suite 约 **45–90 分钟**，不是每臂数小时。真正的瓶颈是 Qwen 调用（单次 compile 约 14.4 s，Stage III 每个 8-trial 用例 102–105 s），不是 MuJoCo。用户研究/标定与仿真抢机器时，优先保证 LLM 输出固定或缓存，避免服务波动污染条件对比。

---

## 6. Response letter 骨架（重投时）

1. 感谢编辑与审稿人；接受"当前版本不适合送审"的判断，不争辩 desk reject。
2. 用一张表列出每条意见 → 修改位置 → 新增证据（用户研究 Sec. 4；标定 Sec. 5；等候选池/通用 prompt 消融；v2 fresh layouts；Table 19 移补充）。
3. 明确说明：所有对照已等候选池；Impact 的匹配耗时是 102.4 → 137.6 s（+34%），不是 76.0 → 137.6 s。
4. 说明负结果与限制仍如实报告（GRU、Panda、Stage II 网络、Suite 2C）。
5. 给出新版页数、表数、图数，证明已瘦身。
6. 附 OSF、代码/数据、补充材料清单。

---

## 7. 主要风险与预案

| 风险 | 预案 |
|---|---|
| IRB 拖延 | 第 2 周末未提交即转 Route B；或先做标定 + 仿真加固，投机器人刊 |
| 用户研究无显著效应 | 仍可报告为"well-powered null"（对 VR 有价值），但需把主叙事改为"Belief View 不改善首次选择、且增加 TLX"；同时保留描述性交互分析 |
| 实机标定误差过大/标记遮挡 | 报告失败模式与可用角度范围；用仿真 bench 补足；把"何时不可用"写成贡献 |
| 审稿人仍嫌仿真多 | 强调新 Sec. 4/5 是主证据，仿真只作机制验证；摘要不先讲 12/12 |
| 时间不够 | 最低可投版本：用户研究（N=20，2 条件 × 3 场景）+ 标定 + 瘦身；仿真加固可放补充材料，但等候选池与通用 prompt 至少各跑一版 |

---

## 8. 不建议做的事

- 不要用"论文已经如实披露了混淆/负结果"来回应期刊契合度问题；披露不等于满足 scope。
- 不要把 `p=0.50` 的 12/12 写成摘要的核心卖点；它会被审稿人当作功效不足的证据。
- 不要在没有用户研究的情况下再投 *Virtual Reality*；同一编辑会再次 desk reject。
- 不要在 `overlap80` 上继续调 v2 后再用同一基准当主证据；这会被直接指为 test-set overfitting。
