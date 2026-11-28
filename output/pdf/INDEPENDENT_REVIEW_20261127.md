# 独立第三方对抗式审阅报告：Advisor Review Bundle（2026-11-27）

> **审阅立场**：严格独立的对抗式评审（零作者偏见，仅采信直接抽取的 PDF 全文、渲染页图像、视频抽帧与原始 JSON/JSONL/源码证据，不盲信既有摘要或自查文档）。  
> **审阅对象**：
> - 主稿修订版（Route A）：`output/pdf/webar_bbo_v4_advisor_review.pdf`（24 页，702,738 B）
> - 独立补充材料：`output/pdf/webar_bbo_v4_supplement.pdf`（19 页，731,705 B）
> - 备选纯仿真稿（Route B）：`output/pdf/webar_bbo_v4_sim_only.pdf`（19 页，665,913 B）
> - 导师简报：`output/pdf/ADVISOR_REVIEW_BRIEF_20261127.md`
> - 全流程演示视频：`output/video/advisor_full_demo_20261127.mp4`（124.21 s，1440×860，24 fps，6.45 MB）
> - 原始数据与协议基线：`paper/revision_20261126/`、`experiments/cumulative_tube_recovery/revision_20261126/`、`experiments/stage_iii_agentic/report/`、`experiments/external_robosuite/`、`output/roadmap-20261125/temporal_closed_loop/`

---

## 一、执行结论（Executive Verdict）

**结论：暂不建议“原样”立即发送导师（Conditional Hold — 需约 1 小时 P0 热修后再发）；修完 4 项 P0 硬伤后，可于今日作为“中期审阅与路线拍板包”提交导师。**

底层仿真工程与学术诚实度是扎实的：4070 上 24 布局 1,728 次 MuJoCo rollout、等候选池对照（Planar 512 = 0/24）以及通用 prompt 负向消融（7/12 vs 12/12）均经原始 `episodes.jsonl` 核验属实，Stage III（52/54）、robosuite（1,440 rollouts）与 GRU 负结果（13/32 vs 14/32）数值与原始日志 100% 对齐，且首页已清除刺眼的红色 `DO NOT SUBMIT` 横幅，替换为克制的灰蓝色内部审阅提示。

**但当前版本存在 4 项导师在 5 分钟内就会抓包的 P0 级可见硬伤**，若原样寄出，会直接分散导师对核心科研进展的注意力，甚至引发对整份审阅包可信度的怀疑：

1. **【P0-1】主稿与 Route B 稿存在大面积陈旧“12 布局/尚未重跑”段落，与 Abstract 及 Table 6 直接自相矛盾**（Sec. 1.3 p. 3、Sec. 7 p. 19–20、Sec. 8 p. 21 全部停留在 4070 确认跑之前）。
2. **【P0-2】演示视频 Part 4 标题卡与字幕将“Operator Study”机翻为“2×3 算子用户研究界面”**（`t=103.5–107.0 s`），且 Part 1/2 画面内存在 3D 浮标与右侧 Belief Panel 状态矛盾。
3. **【P0-3】用户研究前端存在致命语义反转（把 `PoF = Probability of Feasibility` 标成 `Stage probability of failure`）且无任何视频/3D 画面**，与论文 Table 3/Sec. 4.3 及简报“前端已就绪”的说法严重不符——**绝不能让导师在不知情的情况下据此批准直接上人招募**。
4. **【P0-4】参考文献漏引 NASA-TLX（Hart & Staveland 1988）、Snegirev 条目直接印出占位注释 `(full author list in the arXiv record)`**，且存在字母排序异常及 2026 年 arXiv 编号待人工核验风险。

---

## 二、分层缺陷清单（P0 / P1 / P2）

### 【P0】发给导师前必须立刻修复（Blockers Before Sending to Advisor）

| 编号 | 位置与实证 | 问题详情 | 建议修复动作 |
|---|---|---|---|
| **P0-1** | `webar_bbo_v4_advisor_review.pdf` **p. 3 (Sec. 1.3)**、**p. 19–20 (Sec. 7)**、**p. 21 (Sec. 8)**；`webar_bbo_v4_sim_only.pdf` **p. 3, 14–16** | **全稿 24 布局结果未同步，前后严重自相矛盾**：<br>• **p. 3 (Sec. 1.3)** 仍写 `"compares five matched configurations on 12 held-out simulator layouts"`（实为 6 臂、24 布局）。<br>• **p. 19–20 (Sec. 7 Discussion)** 整段仍在讨论旧 12 布局，写着 `"0/12 to 7/12"`、`"10/12 to 12/12, p = 0.50, with mean time increasing from 102.4 to 137.6 s"`，甚至明写 **`"The planned generic-prompt and matched-candidate reruns address this directly; until they complete, the integrated result is exploratory."`** 及 **`"The revision protocol therefore adds 24–30 fresh layouts"`**——直接推翻了本稿 Abstract 与 Table 6！<br>• **p. 21 (Sec. 8 Conclusion)** 仍写 `"On 12 matched tube-transfer layouts, the full policy solves 12, ... 10, ... 7. The direct cylinder and learned grounding arms tie on success"`（实为 24 布局 23/21/13/11/0/0，cylinder 11/24 与 RGB 13/24 在布局级并未打平）。<br>• `sim_only.pdf` 除上述全部矛盾外，**p. 3 Contribution 4** 仍宣称包含操作员研究与实拍标定协议，**p. 15** 仍写 `"The calibration study uses one tube... The operator study uses..."`，**p. 16** 仍提 `"anonymized operator-study logs"`，与顶部“omitted”声明冲突。 | 同步更新 `sections/rev_01_intro.tex`、`rev_07_discussion.tex`、`rev_08_conclusion.tex`（以及 `sim_only` 的 `\ifwithstudy` 条件分支）至 24 布局 6 臂事实，重新编译两份 PDF。 |
| **P0-2** | `output/video/advisor_full_demo_20261127.mp4` **t = 103.54–104.75 s**（Part 4 章节卡）、**t = 104.75–107.04 s**（字幕）；**t = 9.5 s**（Part 1）；**t = 72.0 s**（Part 2）；`ADVISOR_REVIEW_BRIEF_20261127.md` 第 14 行 | **视频术语误译 + 画面内状态打架**：<br>• 抽帧验证 Part 4 标题卡大字印着 **`2×3 算子用户研究界面（C1 vs C2）`**，首条字幕亦写 `“2×3 算子对照用户研究界面”`。“算子”是数学/算子库术语，应为**“操作员”**。<br>• 抽帧验证 **Part 1 (`t=9.5 s`)**：3D 试管上方浮标显示 `Belief REPICK \| PoF=0.02 std=0.14`，但右侧面板同时显示 `Action: REALIGN \| Joint PoF=0.09 std=0.15`，出现同一帧内相反建议。<br>• 抽帧验证 **Part 2 (`t=72.0 s`)**：点完 `Apply REALIGN` 后右侧面板已显示 `drift=0.0mm`，但左侧画布下方状态栏仍残留 `drift 26.0 mm`，且右侧仍高亮 `REALIGN ★ PoF 1% (-7%)`。<br>• 简报第 14 行描述视频内容时遗漏了 Part 4（只提了前 3 部分）。 | 立即修正 Part 4 字卡与字幕（“算子”→“操作员”）重混流输出（无需重录全片）；简报补全 Part 4 说明；如时间允许，给 Part 1/2 加注或重录对齐浮标状态。 |
| **P0-3** | `paper/revision_20261126/study/web/app.js:1280`；`study/hri_study.py:72,78,94,116`；主稿 **Table 3 (p. 11)** & **Sec. 4.3 (p. 12)**；视频 **t = 107–124 s**；简报第 43 行 | **用户研究前端 180° 语义反转 + 缺失视觉刺激，简报过度宣称“已就绪”**：<br>• 论文 Sec. 3.2 与 `study/hri_study.py` 均定义 `stage_pof` 为 **Probability of Feasibility**（越高越可行，例如 S3 中 `grasp=0.85, insert=0.45`）。但前端 `app.js:1280` 却将其渲染标题写成了 **`"Stage probability of failure"`**！这会彻底误导人类被试把 85% 成功率理解成 85% 失败率。<br>• 论文 Table 3 (p. 11) 承诺 C1/C2 展示 `"Video replay"`，Sec. 4.3 (p. 12) 承诺 `"presents the rendered scene"`，且 `hri_study.py:78` 的模型注释明确写道 `"The displayed height conflicts with the visible barrel"`。但实测前端与视频 Part 4（`t=107–124 s`）完全是**无视频、无 3D 渲染画面的纯文本数字表单**——页面上根本没有“visible barrel”，而 C2 直接把 `REALIGN DELTA +0.45` vs `REPICK DELTA -0.1` 端在纯文本卡片上，把 WebAR 认知实验退化成了读数选择题。 | **发导师前**：立即下调简报第 43 行表述，诚实标明“研究后端状态机与分析脚本已就绪，但浏览器前端当前为无视频骨架版且刚审出 `PoF` 标签反转 bug，**在修复标签并嵌入冻结视频/渲染帧前不可启动预试与招募**”。**上人前（P1）**：修正 `app.js:1280` 文案并接入冻结视频/图像刺激。 |
| **P0-4** | `webar_bbo_v4_advisor_review.pdf` **p. 12 (Sec. 4.4)**、**p. 23–24 (References)**；`paper/revision_20261126/references_revised.bib:64-72, 318-328` | **参考文献可见硬伤**：<br>• **p. 23**：`Snegirev, I., et al.: ORCESTRA... arXiv:2608.00775 (full author list in the arXiv record) (2026)`——将作者待补注释原样印进参考文献，未真正修复 `DESK_REVIEW.md` 点名问题。<br>• **p. 12 & p. 21–24**：Sec. 4.4 使用了 NASA-TLX，`references_revised.bib:318` 已备好 `hart1988nasa`，`RESPONSE_TO_REVIEW.md` 也宣称已加入，但 `rev_04_study.tex` **遗漏 `\citep{hart1988nasa}`**，导致主稿 References 中没有 Hart & Staveland (1988)。<br>• **p. 23–24 排序异常**：`Liu, T.` 排在 `Lan, Z.` 前面（p. 23），`Yi, B.` 排在 `Yang, C.` 前面（p. 24）。<br>• **2026 arXiv 编号核查**：`2608.00775`、`2610.19262`、`2610.12183`、`2601.07723` 需由作者人工核验真实存在性与完整作者列表，严防预印本编号错误。 | 在 `rev_04_study.tex` 补 `\citep{hart1988nasa}`；补全 Snegirev 作者列表并删除括号占位文字；核查 `sn-mathphys-ay.bst` 排序异常及全部 2026 年 arXiv 条目真实性。 |

---

### 【P1】提交 IRB / 采集数据或正式投稿前必修（Important Scientific & Presentation Issues）

1. **统计检验：Monte Carlo 零 $p$ 值漏洞与 `Holm < 0.0001` 越界（`experiments/cumulative_tube_recovery/revision_20261126/pool_24/reanalysis.json` & `paper/revision_20261126/analysis/reanalyze_cumulative.py:72-74`）**
   - `reanalyze_cumulative.py:74` 用 `k / B`（而非 Phipson–Smyth `(k+1)/(B+1)`）做 $B=20{,}000$ 次 Monte Carlo sign-flip，导致 `Full vs RGB+WM` 在 `reanalysis.json` 中输出字面 `0.0`（Holm 亦为 `0.0`）。在 $B=20{,}000$ 且 3 组主比较做 Holm 校正时，MC 分辨率下界为 $3/20001 \approx 0.00015$，据此报告 `Holm < 0.0001`（主稿 p. 16）在方法学上不成立。
   - **独立精确复算**：该对比仅 21 个非零差值，采用整数和动态规划可在 5 ms 内完成精确 $2^{21}$ 枚举（主稿 p. 16 声称 `"because 24 layouts exceed exact enumeration"` 并不准确）。精确结果如下：

   | 24 布局 trial 级对比（/288） | JSON MC $p$ | JSON Holm | 主稿 p. 16 写法 | 独立精确 $2^k$ $p$ | 独立精确 Holm |
   |---|---:|---:|---|---:|---:|
   | `RGB+WM` → `Compiled + Impact`（+29.5 pp） | `0.00000` | `0.0` | `p < 0.0001, Holm < 0.0001` | **`1.05e-5`** | **`3.15e-5`** |
   | `RGB+WM` → `Compiled, no Impact`（+24.0 pp） | `0.00010` | `0.0002` | `p = 0.0001, Holm 0.0002` | **`0.000143`** | **`0.000286`** |
   | `Compiled` → `Compiled + Impact`（+5.6 pp） | `0.21965` | `0.21965` | `p = 0.2197, Holm 0.2197` | **`0.2227`** | **`0.2227`** |
   | `Planar` → `RGB+WM`（+14.9 pp） | `0.00030` | — | `p = 0.0003` | **`0.000244`** | — |

   - 结论方向不变，且精确 Holm (`3.15e-5`) 确实 `< 0.0001`，但强烈建议把 `reanalyze_cumulative.py` 改为精确 DP 枚举并回填精确值，避免统计审稿人抓住 `p = 0.0` 与 MC 分辨率矛盾。

2. **关键科学发现：`pool_24` 拆半核查显示 Impact 增益 100% 来自旧 12 种子，在新增 12 布局（212–223）上零增益甚至试次率倒退**
   - 直接比对 `pool_24/episodes.jsonl` 与 `pool_specific/episodes.jsonl` 发现：前 12 个种子（200–211）逐 trial 100% 完全一致；拆开前后两半统计如下：

   | 臂配置 | 前 12 种子 (200–211，复用) | 后 12 种子 (212–223，全新) | 合并 24 布局 |
   |---|---|---|---|
   | `Planar` / `Planar 512` | 0/12 (0.0%) | 0/12 (0.0%) | 0/24 (0.0%) |
   | `Cylinder + WM` | 7/12 (24/144 = 16.7%) | 4/12 (19/144 = 13.2%) | 11/24 (14.9%) |
   | `RGB + geometry + WM` | 7/12 (20/144 = 13.9%) | 6/12 (23/144 = 16.0%) | 13/24 (14.9%) |
   | **`Compiled, no Impact`** | **10/12 (47/144 = 32.6%)** | **11/12 (65/144 = 45.1%)** | **21/24 (38.9%)** |
   | **`Compiled + Impact`** | **12/12 (69/144 = 47.9%)** | **11/12 (59/144 = 41.0%)** | **23/24 (44.4%)** |

   - **含义非常清晰**：**世界模型（0→11/13）与语义编译（13→21）在全新 12 布局上稳健复现**；而 **Impact 模块**在全新 12 布局上仅为 11/12 vs 11/12（1 胜 seed 221，1 负 seed 223），trial 成功率反而从 45.1% 降到 41.0%（**-4.2 pp**），同时每局多耗 26.2 s。此外，主稿 p. 16 仅提及 seed 202（首次成功由 t3 延后至 t8），却未披露唯一布局净亏损案例 **seed 223**（`Compiled` 第 4 轮成功，`Full` 经历 5 次 Impact 修订反而全程失败）。

3. **通用 Prompt 负向消融披露尚欠彻底（`prompt_generic/summary.json` & `prompt_compare.json` vs 主稿 p. 16–17）**
   - 原始日志证实：通用 prompt 下 `Compiled, no Impact` 解决 **11/12**，加入通用 Impact 后反跌至 **7/12**（**1 胜 5 负**：仅 seed 211 胜，seeds `200, 204, 206, 207, 208` 全部被通用 Impact 搞崩，单局耗时从 74.6 s 翻倍至 142.1 s），说明无特定示例的 Impact **不是“无收益”，而是“产生显著负向干扰”**。
   - 主稿 p. 17 写 `"(2 fallbacks, 2 API errors)"` 指代不清——原始 `episodes.jsonl` 显示这 2 次均发生在 seeds 204 和 205 的**共享初始 `semlang_compile` 调用**（两条臂共享同一编译结果故各自计入 2 次；34 次通用 Impact 调用本身 0 fallback）。同时，简报引用了 `prompt_compare.json` 的试次级 exact sign-flip $p = 0.0156$（47.9% → 23.6%），但主稿正文未写入该 $p$ 值。

4. **Table 6 耗时注记需核查（主稿 p. 16）**
   - Table 6 表注称 `"the initial compiler call is excluded"`，但 `pool_24/episodes.jsonl` 中 `Compiled, no Impact` 的 `wall_sec`（82.01 s）比 `RGB + WM`（68.84 s）高出 **+13.17 s**，与 `semlang_compile` 平均延迟 **12.39 s** 几乎重合。尽管成功轨迹跑完四阶段物理仿真也会比中途失败更耗时，仍建议核查 `wall_sec` 计时起点并在表注中拆列“仿真耗时 vs LLM 调用耗时”。

5. **补充材料（`webar_bbo_v4_supplement.pdf`）视觉与结构硬伤**
   - **Table S1（p. 2）严重压缩不可读**：视觉检查确认，原主稿 Table 1 的 `\resizebox` 微缩排版缺陷被原封不动搬进了 Supplement p. 2，表格文字约 4 pt，几乎无法肉眼阅读。
   - **编号与结构混乱**：`supplement_revised.tex` 在 p. 1 顶部连续堆叠了 8 个无正文的 `\section*{S1}`–`\section*{S8}` 标题（其浮动体全部漂移到 p. 2–5），随后才进入 `\section{1}`、`1.1` 并在首段直接引用 Table S6–S8；同时主稿 p. 10 写 `"Supplementary Section Nomenclature"`（缺编号），简报称 `"S17"`，实际为 Section 5 / Table S17。

6. **主稿排版与图件细节（p. 10, 13, 15, 17）**
   - **Fig. 2（p. 10）**：(a) Web Studio 面板缩放后字体偏小、可读性差，且界面中带 `★` 推荐星标，易与 Sec. 4 C2 的“无推荐/无星标”设计产生视觉混淆；(b) Viser 图偏灰且浮标极小，仍待硬件 WebGL 重拍。
   - **Table 4（p. 13）与 Table 5（p. 15）**：两张 PENDING 表格均浮动至页面顶部，而下方 Sec. 4.6 与 Sec. 5.5 的占位句均写着 `"The table below fixes the reporting format."`——文字指“下表”，表格却在“上方”。
   - **Fig. 3（p. 17）**：Layout 206 逐轮轨迹经 `pool_24/episodes.jsonl` 核验 **100% 准确**（包括 103.9 / 112.0 / 111.4 mm、0.4 N → 9.5 N、τ 0.85→0.15、195→195.4 mm），但图中仅绘出 5 行，遗漏了 Table 6 新增的第 6 臂 `Planar + 512 pool`，建议补齐或于图注说明。

7. **Route B 纯仿真稿（`webar_bbo_v4_sim_only.pdf`）尚未达到“立即可投”标准**
   - 仅用 `\withstudyfalse` 隐藏了 Sec. 4/5，但标题仍叫 `A WebAR Belief-View System`、关键词仍主打 WebAR/HITL，且未按 `DESK_REVIEW.md` 要求重构为机器人仿真期刊故事线（详见第四节 Lens B）。

---

### 【P2】次要打磨项（Polish）

- **主稿与原始数据高度一致的核验通过项（无需改动）**：Stage III Table 7（52/54 vs 30/54, A/B=23/1, McNemar $2.98\times 10^{-6}$, 6 布局 sign-flip $p=0.03125$, 85/85 full calls 0 fallback + 30 literal calls 1 fallback, 2C 1/5 & 4/6 & 5/6）与 `experiments/stage_iii_agentic/report/stage_iii_{stats,paired_stats}.json` **100% 吻合**；robosuite（misleading 8/10 vs 0/10 $p=0.0078125$, 去 stage credit 8/10 & 9/10, B4 10/10）与 `experiments/external_robosuite/robosuite_bbo_summary.json` **100% 吻合**；时序 GRU 负结果（13/32 vs 14/32, Brier 0.0773 vs 0.0904）与 `output/roadmap-20261125/temporal_closed_loop/summary.json` **100% 吻合**。
- **跨运行种子复用标注**：Sec. 6.1 应明确说明 `pool_24`（seeds 200–223）包含先前 12 布局（200–211）加 12 个新增布局（212–223），避免审稿人误读为相互独立的 12 + 24 = 36 个布局。
- **零星工程词与视频 UI 标签**：主稿 p. 19 残留 `wet-no-collar`；视频中 Viser/Web Studio 下拉框仍可见 `Live Qwen (qwen38)`（作为内部原型演示可接受，如对外发布视频建议统一改为 `Qwen3-8B`）；视频 Part 1/2 底部中文字幕略遮挡右下角日志/JSON 末行。

---

## 三、演示视频专项评估（多界面结构与叙事连贯性）

对 `output/video/advisor_full_demo_20261127.mp4` 执行 `ffprobe` 及 7 帧关键帧抽查（覆盖 Part 1–4 及 Part 4 章节卡），评估如下：

- **技术与说服力亮点**：1440×860 清晰流畅，Part 1 真实展示 Viser 中注入 +26 mm / PnP 1.6 px 隐蔽漂移、实时调用 Qwen3-8B 编译出结构化 7D 区间与 $\tau_s$（12.17 s，0 fallback）并驱动真实 MuJoCo UR5e 完成跨障抓放回放；Part 3 基准看板清晰直观，Layout 206 逐轮回放与主稿 Fig. 3 强呼应。
- **面向导师汇报的结构性困惑风险（高）**：
  1. **2 分钟连切 5 套独立界面**：Viser 3D Studio（Part 1）→ Three.js Web 3D Studio（Part 2a）→ Web Pilot 2D/ArUco 标定页（Part 2b）→ 24 布局结果看板（Part 3）→ 独立纯文本用户研究页（Part 4）。在缺乏 1 张总览架构图串联的情况下，导师极易产生困惑：**“为什么 Viser 和 Web Studio 重复演示同一套漂移+Qwen 编译？论文的 WebAR 系统到底是哪一个？用户研究界面怎么既不是 Viser 也不是 Web Studio，甚至连 3D 画面都没有？”**
  2. **Part 1 真实耗时与早停疑问**：视频显示单次 8 轮闭环 `wall=255172 ms`（4.25 分钟），且 Trial 1 已经成功却继续跑满 8 轮并穿插多次 4x 快进，容易引发导师追问“为什么成功后不停下来？在线交互等 4 分钟现实吗？”（汇报时需提前解释固定预算 BBO 需继续寻优与验证 incumbent，真实交互仅需 1 次编译 ~12 s + 实时世界模型预筛）。
  3. **硬伤项**：除前述 P0-2（“算子”误译、3D 浮标 vs 侧栏建议打架、Web 端 `drift 26.0 mm` 残留）外，Part 4 直接暴露了前端无画面纯文本形态（P0-3）。

---

## 四、双视角深度评估

### 视角 A：严格学术导师（Strict Academic Advisor）

#### 1. 今天能否直接交给导师？
**不能原样交，但修完 P0-1/P0-2/P0-3（简报纠偏）/P0-4 后（工作量约 1 小时）今天即可交。** 作为“中期进度汇报 + 路线拍板包”，保留诚实的 `PENDING` 占位完全没问题，反而是学术规范加分项；真正不能容忍的是正文各章节自相矛盾和视频标题卡低级翻译错误。

#### 2. 最容易让导师认可的 4 个亮点
1. **极高的实验严谨度与罕见的反面结果坦诚度**：面对 Desk Review 质疑，没有回避或粉饰，而是直接用 4070 跑出 Planar 512 = 0/24 干净排除候选池混淆，用通用 prompt 消融坦诚证明提示词示例的实质贡献（7/12 vs 12/12），并保留 GRU（13/32 vs 14/32）、RGB 高度 MAE（6.300 vs 5.413 mm）和 robosuite 去 stage credit 反而更高（9/10 vs 8/10）等负结果。
2. **核心问题定义清晰有辨识度**：将失败后的“空间定位误差 $E_{\text{ground}}$（REALIGN）”与“参数效用误差 $E_{\text{util}}$（REPICK）”明确拆分为双证据通道，是整篇工作最有学术价值的支点。
3. **可审计的真实闭环工程底座**：从 MuJoCo 3.3.0 物理回放、50 Hz 接触力遥测、Live Qwen3-8B 0-fallback 推理到 SHA256 归档，系统完整度远超一般原型论文。
4. **文档瘦身与协议设计意识成熟**：主稿正文压到 20 页（7 表 3 图），并提前准备了功效模拟、配对分析器、A4 标定板与 IRB 草案。

#### 3. 导师最可能抛出的 5 个最尖锐问题
1. **“Sec. 1.3、Sec. 7、Sec. 8 还在写 12 布局和‘等重跑完成’，为什么和摘要、Table 6 完全对不上？”**  
   *应对*：务必在发稿前通过 P0-1 彻底消灭，切勿带病上会。
2. **“Impact 模块在 24 布局中 $p=0.625$（trial Holm $p=0.223$）不显著，拆开新增 12 布局甚至倒退 4.2 pp，换通用 prompt 还把 11/12 搞跌到 7/12——那你们论文到底还该不该把 Impact 当核心卖点？”**  
   *应对*：主动收缩主张——把核心贡献锚定在“双证据通道 + 4 阶段世界模型 + 语义编译（21/24，Holm $p=0.00029$）”，将 Impact 诚实定位为“依赖领域示例、在特定未建模障碍物上有效但增加耗时且边际增益未达显著的探索性闭环修订机制”。
3. **“视频里切了 5 套界面，而且用户研究界面根本没有 3D/视频画面、还把 PoF 写成 probability of failure、还直接展示 `REALIGN +0.45` 文本提示——这个实验到底是在测 WebAR Belief View，还是在测被试看数字选最大项？”**  
   *应对*：坦承前端当前只是后端状态机验证骨架，承诺在提交 IRB 附件与预试前：（a）修正 `PoF` 标签反转；（b）接入固定视角的 MuJoCo 失败回放视频 + 管体高度可视化叠加；（c）审查 `notes` 文案，避免 C2 出现变相泄露答案的诱导性措辞。
4. **“今天已经 11 月 27 日，离 *Virtual Reality* 特刊 2027-01-31 截稿只剩 65 天（且横跨期末、元旦、寒假前）：IRB + 修 HRI 前端 + 招满 24 人每人 75 分钟（约 30 小时人时）+ 实体桌面 120 次盲测标定 + 统计回填润色，进度真来得及吗？”**  
   *应对*：提出**立即并行的去风险计划**——实体桌面标定不需要 IRB，本周即可开工在 5–7 天内完成 120 次实拍，先拿下一半实证；同时立刻递交 IRB 并设定 12/15 硬止损门，若受阻果断止损。
5. **“如果 12/15 切到 Route B（`sim_only.pdf`）改投 RA-L/RAS/AuRo，你们现在这篇纯仿真稿连标题都没去掉 WebAR，且 Stage II/III 只在一个仿真任务上测过，robosuite 上完整算法还打不过 B4（8/10 vs 10/10）和去 stage credit（8/10 vs 9/10）——凭什么让机器人期刊接收？”**  
   *应对*：承认当前 `sim_only.pdf` 只是底稿而非可投版，若切换 Route B 必须预留 2–3 周重写故事、重跑无泄漏 Diagnostic v2 新布局并补强第二任务的迁移/对比实验。

---

### 视角 B：Springer *Virtual Reality* 特刊副主编（Associate Editor）

#### 1. 对照 `paper/revision_20261126/DESK_REVIEW.md` 逐项独立复审

| # | `DESK_REVIEW.md` 原始硬伤 | 独立复审状态 | 事实依据（不采信作者自评） |
|---|---|---|---|
| 1 | 物理 WebAR 标定 0 次（`camera_oblique`） | **Still Blocking** | Sec. 5 仍为 `[PENDING]`，0 次物理实拍；仅协议、A4 标定板与合成自检分析脚本就绪。 |
| 2 | 真实图像仅 1 标注员 10 帧 RoboCOIN + 4 对棋盘格，无真实桌面圆柱注册 | **Still Blocking** | 与原稿相比无新增真实桌面采集数据，仍完全依赖待执行的 Sec. 5。 |
| 3 | 真人因素 0 被试，Belief View 仅冒烟测试，交互均脚本化 | **Still Blocking** | Sec. 4 仍为 $N=0$；**且实查发现前端 `app.js` 缺失视频/渲染刺激并存在 `PoF` 语义反转 bug**，甚至尚未达到可开测状态。 |
| 4 | 结构冗长（30 页正文/46 页总计，21 表 13 图，像三阶段研发日志） | **Resolved** | 主稿压缩至 24 页（正文 20 页，7 表 3 图），19 页独立补充材料；叙事改按“问题→系统→研究→标定→仿真”组织。 |
| 5 | 主实验 12 布局功效不足（$p=1.0, 0.375, 0.50$） | **Partially Resolved** | 4070 已跑完 24 布局确认跑（Full vs RGB $p=0.00195$，trial 精确 Holm $3.15\times 10^{-5}$；Compiled vs RGB $p=0.0215$，trial 精确 Holm $0.000286$）；但 **Impact 仍不显著（$p=0.625$ / trial $p=0.223$，新增 12 布局 -4.2 pp）**，且 **Sec. 1.3/7/8 正文漏更新**，MC $p=0.0$ 需换精确枚举。 |
| 6 | 候选池 48/84 vs 512/512 混淆 | **Resolved** | 新增 `Planar + 512 pool` 臂在 24 布局与 12 布局均为 0/24、0/12（exact $p=1.0$），彻底排除候选池混淆。 |
| 7 | Impact prompt 含任务特定净空示例 | **Resolved (honest negative)** | 已在 12 布局完成通用 prompt 对照（Full 7/12 vs 12/12，trial exact $p=0.0156$；同跑 Compiled 11/12），并诚实承认示例有实质贡献；仅需在正文补全 $p$ 值与 5 例回退事实、理清 fallback 归属。 |
| 8 | Diagnostic v2 检视 overlap80 失败后仍在同基准测试 | **Partially Resolved** | 已将 overlap80 移入补充材料 Table S12 并标为 `Descriptive Same-Benchmark Comparison`，但全新布局确认跑仍未执行。 |
| 9 | Panda / thermal cycler 外部任务局限（去 stage credit 更高，B4 10/10） | **Resolved** | 主稿 Sec. 6.4 与补充材料 Table S15 诚实保留并明确定位为“Stage I 优化器可移植性且机制收益依赖任务”，不再夸大。 |
| 10 | Suite 2C 宣称过强（首反馈 1/5、最终 4/6 realign、5/6 成功） | **Resolved** | 主稿 Sec. 6.3（p. 18）准确报告 1/5、4/6、5/6 并明确定性为“partial”。 |
| 11 | 归档残差 GP 跑分混杂 bug 修复与服务波动（移除原 Table 19） | **Resolved** | 已移出主证据链，归档至补充材料 Table S14（p. 11）并附透明说明。 |
| 12 | 接触模式非 body-only | **Resolved** | 主稿 Sec. 6.4（p. 19）明确定位主基准为 placement-success 基准，披露 112 mm 处于 cap envelope，并单列 body-only 审计（Table S5）。 |
| 13 | Stage II 视觉网络 MAE 差于圆柱估计（6.300 vs 5.413 mm） | **Resolved** | 诚实重新定位为“低 PnP 漂移检测器（36/36 recall）”而非替代几何估计器。 |
| 14 | 缺失作者/基金/利益冲突/CRediT/伦理批号 | **Still Blocking** | 主稿保留 35 处 `[PENDING]` 元数据/数据占位（对内部审阅合理，但对期刊投稿仍属阻塞项）。 |
| 15 | Table 1 压扁不可读 | **Partially Resolved** | 主稿已删，但原封不动移至补充材料 **Table S1（p. 2）仍被压成 ~4 pt 不可读**。 |
| 16 | 图表过密/列宽/视觉质量（Fig. 7–13, Table 11/17/18） | **Partially Resolved** | 诊断大图已移入补充材料，主稿 Table 6/7、Fig. 3 清晰；但主稿 **Fig. 2 仍偏小偏灰**，Table 4/5 与“the table below”浮位错配，Supplement p. 1 标题堆叠。 |
| 17 | 正文代码路径/内部标识符与 `qwen38` 不一致 | **Resolved** | 主稿已实现 0 `qwen38`、0 代码路径（统一映射到 Supplement Table S17），仅 p. 19 残存一处 `wet-no-collar`。 |
| 18 | 参考文献缺少会议/DOI/arXiv，Snegirev 作者不全 | **Partially Resolved** | 11 条 arXiv 编号已渲染、0 `???`；但 **Snegirev 仍印着 `(full author list in the arXiv record)`**、**正文漏引 Hart & Staveland (1988) NASA-TLX**、参考文献排序异常（Liu/Lan, Yi/Yang）。 |

#### 2. 诚实评估：Route A（2027-01-31 *Virtual Reality* 特刊）vs Route B（RA-L / RAS / AuRo）

- **当前状态若直接投 *Virtual Reality*（Route A）**：**100% 仍会被 Desk Reject**。副主编最核心的三条期刊适配性硬门槛（真人研究 $N=0$、物理桌面实拍 0 次、伦理与元数据缺失）目前一条都还没有实证数据；且审出的 HRI 前端无视频+PoF 标签反转意味着距离开测还差一轮工程闭环。
- **Route A 是否值得冲刺（以及如何才能成功）**：**学术契合度最高（强烈推荐作为第一优先，前提是严守硬止损门）**。原因在于，本文最独特的学术贡献——**区分 $E_{\text{ground}}$ 与 $E_{\text{util}}$ 并通过 Belief View 支撑人机恢复决策**——正是 *Virtual Reality* / XR-HRI 社区最看重的交叉问题。距离 2027-01-31 还剩 9 周，**成败取决于能否立刻把两条实证线拆开并行**：
  - **物理标定（Sec. 5）无需 IRB**：只需 A4 ArUco 打印板 + 50 mL 离心管 + 管架 + 游标卡尺/独立标尺 + 固定机位相机，**本周即可启动、1 周内收齐 120 次盲测点击**，先解决一半核心阻塞。
  - **真人研究（Sec. 4）受限于 IRB 与前端修复**：必须先修 `app.js` 的 PoF 反转与视觉刺激（预计 2–3 天），再按 12/15 硬门槛推进 IRB；同时须现实评估 24 人 × 75 分钟在期末/寒假前的招募可行性（若 12/30 实收不足 16 人，可按功效曲线重新核算或切换）。
- **Route B（`webar_bbo_v4_sim_only.pdf` → IEEE RA-L / RAS / Autonomous Robots）的现实评估**：
  - **切勿低估 Route B 的改写成本与审稿阻力**。当前 `webar_bbo_v4_sim_only.pdf` 远不是“随时可投的备选稿”。机器人顶刊（尤其 RA-L 8 页硬限幅、RAS/AuRo 重真实物理实验或强多任务泛化）对纯仿真投稿极其苛刻：
    1. 必须彻底去 WebAR/HITL 化，改题聚焦为 *Stage-Decomposed World Models & Language-Compiled Black-Box Skill Recovery*；
    2. 必须正面消化“Impact 在 24 布局不显著（新增 12 布局 -4.2 pp）且依赖特定 prompt 示例”的软肋，否则会被质疑方法复杂却主要靠编译先验与 prompt 工程；
    3. 仅在 AutoBio 单一仿真任务上验证 Stage II/III，而外部任务（robosuite）仅验证了 Stage I 且出现“去 stage credit 更高（9/10 vs 8/10）、B4 做到 10/10”的弱势，在纯机器人期刊审稿人眼中分量明显弱于“有真人决策实验 + 真实桌面单目标定”的 *Virtual Reality* 版本。
- **综合路线建议**：**全力冲刺 Route A（本周立刻先做完无需 IRB 的物理标定 + 修复 HRI 前端；12/15 严守 IRB 决策门）**；仅当 IRB 在 12/15 确定卡死或 12/30 招募严重受阻时，再启动 Route B，并为其预留 2–3 周的彻底重构与补实验窗口（而非直接拿现有 `sim_only.pdf` 硬投）。

---

## 五、给团队的最短修复行动清单（发导师前 ~1 小时闭环）

1. **同步主稿与 Route B 稿过时文本（P0-1）**：更新 Sec. 1.3、Sec. 7、Sec. 8 的全部 12 布局旧数与“planned rerun”措辞，并清理 `sim_only.pdf` 中残留的协议/日志表述；重新编译。
2. **修复视频 Part 4 “算子”误译与简报遗漏（P0-2）**：将 Part 4 字卡和字幕中的“算子”改为“操作员”并更新 `advisor_full_demo_20261127.mp4`；在简报中补提 Part 4。
3. **如实更新简报中的 HRI 前端状态（P0-3）**：在 `ADVISOR_REVIEW_BRIEF_20261127.md` 第 43 行明确注明前端待修 `PoF` 标签反转与嵌入渲染/视频刺激后再开测，避免误导导师拍板。
4. **修复参考文献可见硬伤（P0-4）**：补加 `\citep{hart1988nasa}`、补全 Snegirev 作者列表并删除占位括号、修正排序问题，并人工复核 2026 年 arXiv 编号。
5. **发导师后、开测/投稿前推进（P1）**：改用精确 DP 枚举替代 `reanalyze_cumulative.py` 的 MC 零 $p$ 值；如实披露 24 布局前后半拆解及 seed 223 / 通用 prompt 5 例回退；修复 Supplement Table S1 排版与章节编号；重拍硬件 WebGL Fig. 2 并修正 Table 4/5 浮动指向。

---

## 复核更新（P0 热修验收，2026-11-27）

基于 `#30`（`@video-fix`）、`#31`（`@pdf-prep`）、`#32`（`@archiver`）及 `#33`（`@verifier`）的交付物，本独立审阅人直接对更新后的 3 份 PDF（全文抽取 + 5 页高分辨率渲染目检）、`study/web/app.js` 源码、`ADVISOR_REVIEW_BRIEF_20261127.md` 全文以及重编码视频 `advisor_full_demo_20261127.mp4` 的 4 帧实抽画面执行了独立抽查，逐项验收结论如下：

| 缺陷编号 | 复核状态 | 独立核验实证 |
|---|---|---|
| **P0-1**（主稿 & Route B 陈旧 12 布局矛盾） | **CLOSED** | `webar_bbo_v4_advisor_review.pdf`（24 页）Sec. 1.3（p. 3）、Sec. 7（p. 19–20）、Sec. 8（p. 21）已全部同步至 24 布局 6 臂结果（0/0/11/13/21/23），完整纳入 `200–211` vs 新增 `212–223` 拆半边界（含 seed 221 胜 / seed 223 负）与精确 $2^k$ DP 检验值（Full vs. RGB+WM $p=1.05\times 10^{-5}$, Holm $3.15\times 10^{-5}$）；`webar_bbo_v4_sim_only.pdf`（19 页）零陈旧 12 布局文本，且 Contrib. 4（p. 3）、Deployment limits（p. 16）及 Data availability 已清除操作员研究/实拍残留宣称。 |
| **P0-2**（视频“算子”误译、Part 1/2 画面状态与简报漏记 Part 4） | **CLOSED** | 实抽视频帧目检确认：`t=103.7 s` Part 4 标题卡已清晰渲染 **`2×3 操作员恢复决策研究界面原型（C1 vs C2）`**，`t=119.8 s` 顶部标签与底部字幕均准确使用“操作员”与“界面原型”（全程 0 处“算子”）；`t=9.5 s` Part 1 的 3D 浮标与右侧 Belief Panel 已 100% 同步为 `REALIGN \| PoF=0.09 std=0.15`；`t=71.7 s` Part 2 字幕已加注 Body-Only 约束说明；`ADVISOR_REVIEW_BRIEF_20261127.md` 第 14 行已补齐 Part 4 描述。 |
| **P0-3**（HRI 前端 `PoF` 语义反转与简报过度宣称就绪） | **CLOSED（发导师门槛关闭；视觉刺激嵌入转列开测前 P1）** | `paper/revision_20261126/study/web/app.js` 已彻底清除 `"probability of failure"`（0 命中），lines 1280/1283/1351 全部修正为 `"probability of feasibility"`；`ADVISOR_REVIEW_BRIEF_20261127.md` 第 43、52 行已如实声明当前前端为无画面骨架版，明确将“嵌入冻结 3D/RGB 渲染刺激与失败回放帧”列为招募人类被试前硬前置条件，无误导风险。 |
| **P0-4**（参考文献漏引 NASA-TLX、Snegirev 占位词与排序核查） | **CLOSED（发导师门槛关闭；投稿前 P1 留痕）** | 主稿 p. 23 目检确认 `Hart, S.G., Staveland, L.E. (1988)` 已完整渲染且附 DOI；p. 24 目检确认 `Snegirev, I., et al. ... arXiv:2608.00775 (2026)` 已清除字面占位括号；`Liu/Lan`、`Yi/Yang` 排序经核实系 Springer 官方 `sn-mathphys-ay.bst` 三作者首字母 presort 样式规则所致（非 bib 错误）。**注**：正式期刊投稿前仍需补全 Snegirev 完整作者列表并逐条人工核验 2026 年 arXiv 编号真实性。 |
| **额外关闭项（原 P1-5 部分）** | **BONUS CLOSED** | 独立目检 `webar_bbo_v4_supplement.pdf` p. 2 确认 **Table S1** 已由原先 ~4 pt 压扁 `\resizebox` 重排为清晰可读的自动换行 `tabularx`。 |

### 最终导师交付裁定（Final Advisor-Handoff Verdict）

**READY TO SEND TO ADVISOR TODAY（4/4 P0 全部关闭，今日可正式发送导师审阅与路线拍板）。**

- **当前包定位**：一份数据可核验、口径前后自洽、诚实暴露局限与 `[PENDING]` 边界的高质量**导师中期审阅与路线拍板包**。
- **留待导师拍板后、开测/正式投稿前关闭的剩余 P1 项**：（1）在 HRI 前端 `app.js` 中补齐冻结 3D/RGB 渲染帧与失败回放视频刺激并审查 C2 `notes` 文案后再提交 IRB 附件与招募；（2）将主稿 Sec. 6.1（p. 16）内联 MC $p$ 值统一替换为与 Sec. 7（p. 20）一致的精确 $2^k$ DP 值；（3）投稿前补全 Snegirev 完整作者并人工核验 2026 年 arXiv 编号、修正 Table 4/5 浮动指向与 Supplement p. 1 节标题排布、硬件 WebGL 重拍 Fig. 2；（4）若 12/15 切换 Route B，须预留 2–3 周去 WebAR 化重写与补实验。
