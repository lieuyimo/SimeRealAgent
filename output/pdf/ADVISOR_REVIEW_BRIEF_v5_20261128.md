# 导师审阅简报（v5 Major Revision 闭环版，2026-11-28）

本审阅包面向 *Virtual Reality* 特刊大修重投（截稿 **2027-01-31**）。针对前序独立审稿提出的所有 **7 项核心 Major Revision 质询**，v5 修订版（主稿 **`webar_bbo_v5_advisor_review.pdf`**, 42 页，9 表 6 图；补充材料 **`webar_bbo_v5_supplement.pdf`**, 28 页，22 表 10 图，全篇 **`0 [PENDING]`**）已全部技术闭环。目前整篇稿件中，**唯一剩余待补齐项仅剩第 4 节真人操作员研究（外部招募与 IRB 批复）及投稿行政元数据**。

---

## 一、7 项 Major Revision 质询全闭环总览（v5）

| # | 核心审稿质询 | v5 闭环方案与验证结果 | 对应稿件与证据位置 |
|---|---|---|---|
| **1** | **引言直觉可视化不足**：读者难以一眼看懂"相同失败表象为何需要相反恢复动作" | 新增 4 层矢量双栏对比图（`fig_intro_same_failure_contrast.pdf`），严格基于 Table S8 的 $2\times 2$ MuJoCo 配对回放：Case A 漂移下 `REALIGN` 2/2 vs. `REPICK` 0/2，Case B 错点下完全翻转（`REPICK` 2/2 vs. `REALIGN` 0/2）。 | 主稿 Sec. 1 **Fig. 1** (`make_intro_contrast_figure.py`) |
| **2** | **Table 7 消融归因混淆**：候选池大小、纯圆柱几何、纯世界模型、手写规则 vs. LLM 语义编译、Impact 增量未完全拆开 | 扩展至 **8 臂配对归因梯子**（24 个未见布局 200–223，**2,304 次 MuJoCo 3.3.0 rollout，0 运行错误**）：<br>• 平面 48/84 与 512 池均 `0/24`；无 WM 纯圆柱仅 `2/24`（`0/24` body-zone）；<br>• 相同圆柱下开启 4 阶段 WM 跃升至 **`11/24`**（McNemar $p=0.0117$，trial $+13.9\text{ pp}$，精确 DP $p=0.0015$，Holm $p=0.0059$）；<br>• 0-LLM 手写约束达 **`22/24`**（`11/24` body-zone），证明结构化约束是主要跃升源；<br>• `Qwen3-8B` 语义编译自动匹配放置 **`21/24`**（vs. 手写 $p=1.000$）并将 body-zone 合规率升至 **`13/24`**（`45/288` body trials，vs. `RGB+WM` `4/24`, $p=0.0039$）；<br>• Impact 达 **`23/24`**（`15/24` body-zone，`60/288` body trials），但相对编译提示的独立增量温和且不显著（3 胜 1 负，$p=0.625$，$+26.2\text{ s}$/布局；通用 Prompt 消融降至 `7/12`）。 | 主稿 Sec. 6.1 **Table 7**、Sec. 7；补充材料 **Table S21**；`experiments/cumulative_tube_recovery/revision_20261126/table7_attribution/`（含 `SHA256SUMS`） |
| **3** | **抓取接触模式透明化**：未区分总放置成功与严格螺帽下缘 `body_zone` 合规抓取 | 全量审计 2,304 次 rollout 真实指垫接触：在 Table 7 中并行汇报 **Placed (/24)** 与 **Body-Zone (<107.25 mm, /24 & /288)**，并诚实披露因 2F-85 指垫高 `37.5 mm`（$\pm 18.75\text{ mm}$），基准点击附近的 `body_zone` 成功实现的是 `mixed` 筒身+螺帽接触（全臂 `0/288` 纯 `body` 接触），严格零帽接触另见 Table S5（`6/6`）。 | 主稿 Sec. 6.1 **Table 7**、Sec. 6.4；补充材料 **Table S5 / S21** |
| **4** | **未见布局冻结策略恢复动作选择基准（新增 LIVE `Qwen3-8B` 全闭环！）** | 构建零重叠 **12 个全新未见布局（seeds 300–311）× 3 故障机制 = 36 配对回合/臂（144 回合，1,728 次 MuJoCo rollout，0 错误）**，对比 4 个冻结策略，其中 **`full_policy` 实测 `36/36` 在线 `Qwen3-8B` 调用（0 fallback、0 API 错误、0 schema 降级；85,417 prompt / 9,566 completion tokens）**：<br>• **首恢复动作准确率**：`full_policy` **`83.3% (30/36)`** vs. `simple_rule` `63.9% (23/36)`（精确 McNemar & $2^{12}$ 布局置换 **$p=0.0391$**）vs. `fixed_realign` & `fixed_repick` `33.3% (12/36)`（**$p<0.001$**）；<br>• **非漂移误重标（False Realigns /24）**：由 `fixed_realign` `24/24 (100%)` 与 `simple_rule` `12/24 (50.0%)` 降至 **`5/24 (20.8%)`**（vs. `simple_rule` **$p=0.0156$**）；<br>• **12-rollout 任务完成与 body-zone 合规机制披露**：与 `simple_rule` 在无约束完成率打平（**`30/36` vs. `30/36`**, $p=1.00$）；`full_policy` 取得最高 body-zone 合规率 **`20/36 (55.6%)`**，其中 `wrong_click` 的 `12/12` vs. `6/12` 增益源自三臂均选 `REPICK` (`12/12`) 后的**口语 `[100,116]` mm 边界抽取 + `grasp` WM 信任折扣（`0.85`）**（对比 `simple_rule`/`fixed_repick` 固定 `[98,120]` mm、`trust=1.0`），而非离散动作差异；对称地，`simple_rule`/`fixed_realign` 在 `false_alarm` 的 `2/12` body-zone 源自误重标后 `_relax_grasp_hints_after_realign()` 向下放宽边界；<br>• **Abstract 与 Sec. 6.3/7 双重透明披露**：在真正抓起离心管并撞击 192 mm 隔板的 **`7/7`** 布局（`300,303,305,306,307,310,311`）上，在线 `full_policy` 取得 **`7/7 (100%)` `PHYSICAL_REFINE`** 与 **`7/7` 完成**；全部 **`5/5` 误重标**（`301,302,304,308,309`）均源自恢复前 `t=1,2` 在 `grasp` 即出现 `0.0 N` 空抓与 `21.6–87.3 mm` `APPROACH_Z_ERR_HIGH`。**主稿 Abstract 与 Sec. 6.3/7 均明确披露**：在相同 Table 9 日志上事后回放单行阶段门控规则（`bottleneck == grasp`，`0 LLM calls`）同样达到 **`30/36`（`5/24` 误重标）**，且当前 Table 9 机制采用固定残差档位（`1.5 / 1.6 / 4.2 mm`）与固定反馈模板，故 `full_policy` 的独立贡献在于开放自然语言冲突核验与口语边界/信任塑形，并将后续重叠残差+多样口语基准明确列为下一步验证。 | 主稿 Abstract、Sec. 6.3 **Table 9 & Fig. 6**、Sec. 7–8；补充材料 **Table S22**；`experiments/recovery_action_selection/revision_20261128_unseen12/`（含 `SHA256SUMS`） |
| **5** | **物理标定相机模型与机位聚类审慎性**：单点击 Wilcoxon 忽略同机位相关性，且浏览器针孔与 OpenCV 去畸变下 RQ1 方向反转 | 主稿 **Table 6** 与 **Fig. 4** 并排呈现浏览器针孔与 5 参数 OpenCV 去畸变双流水线，并升级 **12 机位聚类精确 $2^{12}$ 符号翻转检验**：<br>• **跨相机模型不变主结论（RQ2）**：即便留一码 Marker 3 RMS $\le 2.0\text{ px}$，仍有 `40/61 (65.6%)` 圆柱 / `51/61 (83.6%)` 平面点击（浏览器针孔）及 `92/104 (88.5%)` 圆柱 / `55/104 (52.9%)` 平面点击（5 参数 OpenCV）超过 `2.5 mm` 单布局裕度，直接证实低 PnP 误差无法排除毫米级高度漂移；<br>• **诚实披露 RQ1 边界**：浏览器针孔下圆柱 MAE 更优（`4.28 → 3.23 mm`，点击 $p=0.0021$，12 机位 $p=0.1714$），但 5 参数 OpenCV 下因主点与畸变校正叠加 `+3 mm` 模体正向残差而反转（`3.39` vs. `4.37 mm`，12 机位 $p=0.0771$）。 | 主稿 Abstract、Sec. 5 **Table 6 & Fig. 4**、Sec. 7–8；补充材料 **Table S18–S20**；`experiments/route_a_validation/camera_oblique_real/`（含 `SHA256SUMS`） |
| **6** | **HRI 实验开轮前盲控、等高反例对、抗捷径与防泄漏**：消除开轮前预览偏差、单一高度查表捷径、URL 编码绕过与标量 $\arg\max(\Delta)$ 捷径 | 在 `paper/revision_20261126/study/` 与分析管线中实现（拟在协议冻结后、正式招募前于 OSF 预注册，全稿统一未来时态）：<br>• **服务端+前端开轮前盲控（Pre-Start Ready-State Blinding）**：点击 Start（`/api/start`）前，`public_round(started=False)` 严格隐藏 `stimulus_url` / `feedback` / `displayed_height_mm` / `failure_stage` / `panel`，浏览器 `ready` 状态仅渲染干净 Ready Card（零刺激图 `<img>`、零高度读数、零反馈、零信念视图）；点击开始后瞬间呈现题目并统一启动决策时钟 `roundStartPerfMs = performance.now()`；<br>• **等显示高度反例对（Matched Displayed-Height Counter-Pairs）+ MuJoCo 3.3.0 重绘 20 张刺激图**：`{60, 76, 102} mm` 每一显示高度均配对两个相反 Oracle 动作（S1 含 `102 mm` +26 漂移与 `60 mm` -16 漂移；S2 含 `60 mm` 低点、`102 mm` 高点、`76 mm` 窄夹爪开合；S3 全 `76 mm` 误报），全 4 套平衡序列下单靠高度分类器最高仅 **`8/12 (66.7%)`**（彻底杜绝 `12/12` 捷径）；<br>• **Scheme A 平衡一致/冲突 $\Delta$ 题项**（`v0,2,4` 一致 vs. `v1,3,5` 冲突）+ **路径归一化 404 防护**（`posixpath.normpath(unquote(...))` 拦截 `/%73timuli/...`、`/./stimuli/...`、`/stimuli%2f...` 均返回 404）+ **首击/提交遥测分离与 `sessionStorage` F5 刷新保护**；<br>• 全稿 Sec. 4 **Table 3–5** 与中文主试手册同步更新，并通过 Playwright 无头 Chrome 端到端预开轮盲控实测。 | 主稿 Sec. 4 **Table 3–5**；`paper/revision_20261126/study/`（含预开轮盲控、等高反例对、路径归一化与 E2E 验证 OK） |
| **7** | **全仓库回归一致性、永久审计门禁与零冻结区改动** | 全部核心与研究单元测试及稿件审计 100% 通过（核心 **`66/66`** OK、HRI **`26/26`** OK、`api_selftest.py` OK、`audit_draft_1130.py` 0 错误、`audit_v3_manuscript.py` 0 错误、`audit_v5_package.py --strict --run-tests` `p0=0, p1=0`）；零冻结文件改动；v5 主稿与补充材料均已通过多轮 pdflatex + BibTeX 编译校验（`0 ??`、`0` 未定义引用、`0` 警告），且三大证据目录 `SHA256SUMS` 100% 校验通过。 | `scripts/audit_v5_package.py`<br>`paper/revision_20261126/SHA256SUMS`<br>`experiments/.../table7_attribution/SHA256SUMS`<br>`experiments/.../revision_20261128_unseen12/SHA256SUMS` |

---

## 二、v5 交付资产清单

| 产物 | 路径 | 规格与校验状态 |
|---|---|---|
| **v5 主稿（导师审阅版）** | `output/pdf/webar_bbo_v5_advisor_review.pdf` | **42 页**（9 表 6 图）；`0 ??`、`0` 未定义引用、`0` BibTeX 警告；**Sec. 5/6/7/8 全部 `0 [PENDING]`**，仅余 Sec. 4 真人研究与投稿行政元数据 `[PENDING]`。 |
| **v5 独立补充材料（S1–S15）** | `output/pdf/webar_bbo_v5_supplement.pdf` | **28 页**（22 表 10 图，含完整 Table S18–S22）；**全篇 `0 [PENDING]`**、`0 ??`。 |
| **新增恢复选择双面板矢量图** | `paper/revision_20261126/figures/fig_recovery_action_selection.pdf` | 由 `tools/plot_recovery_action_selection.py` 直接读取 `summary.json` 生成，视觉 QA 无遮挡重叠。 |
| **新增引言对比矢量图** | `paper/revision_20261126/figures/fig_intro_same_failure_contrast.pdf` | 由 `tools/make_intro_contrast_figure.py` 生成（Table S8 $2\times 2$ 实测数据）。 |
| **历史 v4 / 纯仿真备选底稿** | `output/pdf/webar_bbo_v4_*.pdf` | 完整保留未修改（含 `webar_bbo_v4_sim_only.pdf`）。 |

---

## 三、唯一剩余待办与建议时间门

1. **外部独立真人被试研究（Section 4，Table 5）**：在修订协议冻结后于 OSF 完成预注册并取得 IRB 批复/豁免确认，随后招募 **`12–24` 名外部独立被试**（严格排除作者自测），通过 `paper/revision_20261126/study/`（含开轮前盲控、等显示高度反例对、Scheme A 冲突 $\Delta$ 控制与首击/提交双遥测）采集并由 `analysis/analyze_study.py` 一键生成 Table 5。
2. **投稿行政元数据**：按 `paper/revision_20261126/METADATA_TEMPLATE.md` 补全作者、单位、基金号、伦理批号与 CRediT 贡献声明。

---

## 四、独立红队自查闭环（`INDEPENDENT_AUDIT_v5_20261128.md`）

在交付导师前，我们对 v5 审阅包执行了零信任独立红队复核（原始报告见 `output/pdf/INDEPENDENT_AUDIT_v5_20261128.md`），并在本次修订中将报告列出的 **全部 3 项 P0、6 项 P1 及可执行 P2 问题 100% 闭环**：
- **P0-1 (`false_alarm` 7/7 vs. 5/5 拆解)**：已在主稿 Abstract、Sec. 6.3、Table 9 脚注、Sec. 7–8 及 Table S22 如实拆解（7/7 真正触及隔板布局 100% 选对 `PHYSICAL_REFINE` 并完成；全部 5/5 误重标源自恢复前 `grasp` 阶段 `0.0 N` 空抓与 `21.6–87.3 mm` `APPROACH_Z_ERR_HIGH`），并移除 Sec. 7 中不准确的“高隔板接触下”归因。
- **P0-2 (后 `REPICK` 与误 `REALIGN` 机制透明化)**：已在主稿与 Table S22 明确披露 `wrong_click` `12/12` vs. `6/12` 源自 `REPICK` + 口语 `[100,116]` mm 边界抽取 + `grasp` 信任 `0.85` 折扣，并披露 `false_alarm` `2/12` body-zone 源自误重标后 `_relax_grasp_hints_after_realign()` 向下放宽边界。
- **P0-3 & P2-3 (HRI 防泄漏与 F5 刷新持久化)**：`public_round()` 彻底移除 `scenario` / `vignette_id`，改用确定性 SHA-256 不透明路由 `/api/stimulus/<token>.png` 并封禁 `/stimuli/*`（返回 404）；前端 `app.js` 使用 `sessionStorage` 持久化轮内 `initialChoice` / `initialChoiceTimeS` / `choiceHistory`，并补充严格反泄漏 HTTP 单测。
- **P1-1 ~ P1-6 & P2-1 ~ P2-2**：重绘 **Fig. 6**（拓宽至 `12.4×4.4 in`、紧凑 6.8 pt 标签、零文字碰撞、移除交叉引线）与 **Fig. 4(b)/(c)**（数值移至 95% CI 上帽上方、增大危险区标签留白），并逐页目视验证重编译后的 v5 PDF；修正简报 `Fig. 3 → Fig. 4`；在 Sec. 1.3 补充 `Fig. 2` 正文引用；主动披露 1 行阶段门控规则与 `full_policy` 离散动作打平（`30/36`）；在指南与简报补充 `hri_operator_training_zh.mp4` 早于 Scheme A 的说明；统一 `1360×840` 视口规格；修复 Table 5 空 `\pending{TBD}` 与浮动体位置、对齐 Table 7 标题（11/9 对比）并消除 Table S21 `-0.0` 负零。
