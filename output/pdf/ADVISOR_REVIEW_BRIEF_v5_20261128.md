# 导师审阅简报（v5 Major Revision 闭环版，2026-11-28）

本审阅包面向 *Virtual Reality* 特刊大修重投（截稿 **2027-01-31**）。针对前序独立审稿提出的所有 **7 项核心 Major Revision 质询**，v5 修订版（主稿 **`webar_bbo_v5_advisor_review.pdf`**, 38 页，9 表 6 图；补充材料 **`webar_bbo_v5_supplement.pdf`**, 28 页，22 表 10 图，全篇 **`0 [PENDING]`**）已全部技术闭环。目前整篇稿件中，**唯一剩余待补齐项仅剩第 4 节真人操作员研究（外部招募与 IRB 批复）及投稿行政元数据**。

---

## 一、7 项 Major Revision 质询全闭环总览（v5）

| # | 核心审稿质询 | v5 闭环方案与验证结果 | 对应稿件与证据位置 |
|---|---|---|---|
| **1** | **引言直觉可视化不足**：读者难以一眼看懂"相同失败表象为何需要相反恢复动作" | 新增 4 层矢量双栏对比图（`fig_intro_same_failure_contrast.pdf`），严格基于 Table S8 的 $2\times 2$ MuJoCo 配对回放：Case A 漂移下 `REALIGN` 2/2 vs. `REPICK` 0/2，Case B 错点下完全翻转（`REPICK` 2/2 vs. `REALIGN` 0/2）。 | 主稿 Sec. 1 **Fig. 1** (`make_intro_contrast_figure.py`) |
| **2** | **Table 7 消融归因混淆**：候选池大小、纯圆柱几何、纯世界模型、手写规则 vs. LLM 语义编译、Impact 增量未完全拆开 | 扩展至 **8 臂配对归因梯子**（24 个未见布局 200–223，**2,304 次 MuJoCo 3.3.0 rollout，0 运行错误**）：<br>• 平面 48/84 与 512 池均 `0/24`；无 WM 纯圆柱仅 `2/24`（`0/24` body-zone）；<br>• 相同圆柱下开启 4 阶段 WM 跃升至 **`11/24`**（McNemar $p=0.0117$，trial $+13.9\text{ pp}$，精确 DP $p=0.0015$，Holm $p=0.0059$）；<br>• 0-LLM 手写约束达 **`22/24`**（`11/24` body-zone），证明结构化约束是主要跃升源；<br>• `Qwen3-8B` 语义编译自动匹配放置 **`21/24`**（vs. 手写 $p=1.000$）并将 body-zone 合规率升至 **`13/24`**（`45/288` body trials，vs. `RGB+WM` `4/24`, $p=0.0039$）；<br>• Impact 达 **`23/24`**（`15/24` body-zone，`60/288` body trials），但相对编译提示的独立增量温和且不显著（3 胜 1 负，$p=0.625$，$+26.2\text{ s}$/布局；通用 Prompt 消融降至 `7/12`）。 | 主稿 Sec. 6.1 **Table 7**、Sec. 7；补充材料 **Table S21**；`experiments/cumulative_tube_recovery/revision_20261126/table7_attribution/`（含 `SHA256SUMS`） |
| **3** | **抓取接触模式透明化**：未区分总放置成功与严格螺帽下缘 `body_zone` 合规抓取 | 全量审计 2,304 次 rollout 真实指垫接触：在 Table 7 中并行汇报 **Placed (/24)** 与 **Body-Zone (<107.25 mm, /24 & /288)**，并诚实披露因 2F-85 指垫高 `37.5 mm`（$\pm 18.75\text{ mm}$），基准点击附近的 `body_zone` 成功实现的是 `mixed` 筒身+螺帽接触（全臂 `0/288` 纯 `body` 接触），严格零帽接触另见 Table S5（`6/6`）。 | 主稿 Sec. 6.1 **Table 7**、Sec. 6.4；补充材料 **Table S5 / S21** |
| **4** | **未见布局冻结策略恢复动作选择基准（新增 LIVE `Qwen3-8B` 全闭环！）** | 构建零重叠 **12 个全新未见布局（seeds 300–311）× 3 故障机制 = 36 配对回合/臂（144 回合，1,728 次 MuJoCo rollout，0 错误）**，对比 4 个冻结策略，其中 **`full_policy` 实测 `36/36` 在线 `Qwen3-8B` 调用（0 fallback、0 API 错误、0 schema 降级；85,417 prompt / 9,566 completion tokens）**：<br>• **首恢复动作准确率**：`full_policy` **`83.3% (30/36)`** vs. `simple_rule` `63.9% (23/36)`（精确 McNemar & $2^{12}$ 布局置换 **$p=0.0391$**）vs. `fixed_realign` & `fixed_repick` `33.3% (12/36)`（**$p<0.001$**）；<br>• **非漂移误重标（False Realigns /24）**：由 `fixed_realign` `24/24 (100%)` 与 `simple_rule` `12/24 (50.0%)` 降至 **`5/24 (20.8%)`**（vs. `simple_rule` **$p=0.0156$**）；<br>• **12-rollout 任务完成与 body-zone 合规**：与 `simple_rule` 在无约束完成率上打平（**`30/36` vs. `30/36`**, $p=1.00$）——直接证明**仅看最终完成率会掩盖诊断准确率与多余重标**——同时 `full_policy` 取得最高 body-zone 合规率 **`20/36 (55.6%)`**（`wrong_click` 达 **`12/12`**）；<br>• **诚实披露瓶颈**：`false_alarm` 仍是最难机制（`full_policy` 选对 `7/12` `PHYSICAL_REFINE`，仍有 `5/12` 误重标、`0/12` body-zone）。 | 主稿 Abstract、Sec. 6.3 **Table 9 & Fig. 6**、Sec. 7–8；补充材料 **Table S22**；`experiments/recovery_action_selection/revision_20261128_unseen12/`（含 `SHA256SUMS`） |
| **5** | **物理标定相机模型与机位聚类审慎性**：单点击 Wilcoxon 忽略同机位相关性，且浏览器针孔与 OpenCV 去畸变下 RQ1 方向反转 | 主稿 **Table 6** 与 **Fig. 3** 并排呈现浏览器针孔与 5 参数 OpenCV 去畸变双流水线，并升级 **12 机位聚类精确 $2^{12}$ 符号翻转检验**：<br>• **跨相机模型不变主结论（RQ2）**：即便留一码 Marker 3 RMS $\le 2.0\text{ px}$，仍有 `40/61 (65.6%)` 圆柱 / `51/61 (83.6%)` 平面点击（浏览器针孔）及 `92/104 (88.5%)` 圆柱 / `55/104 (52.9%)` 平面点击（5 参数 OpenCV）超过 `2.5 mm` 单布局裕度，直接证实低 PnP 误差无法排除毫米级高度漂移；<br>• **诚实披露 RQ1 边界**：浏览器针孔下圆柱 MAE 更优（`4.28 → 3.23 mm`，点击 $p=0.0021$，12 机位 $p=0.1714$），但 5 参数 OpenCV 下因主点与畸变校正叠加 `+3 mm` 模体正向残差而反转（`3.39` vs. `4.37 mm`，12 机位 $p=0.0771$）。 | 主稿 Abstract、Sec. 5 **Table 6 & Fig. 3**、Sec. 7–8；补充材料 **Table S18–S20**；`experiments/route_a_validation/camera_oblique_real/`（含 `SHA256SUMS`） |
| **6** | **HRI 实验抗捷径与首念/提交遥测分离**：防止被试依赖标量 $\arg\max(\Delta)$ 捷径或隐藏犹豫修改 | 在 `paper/revision_20261126/study/` 与分析管线中实现：<br>• **Scheme A 平衡一致/冲突 $\Delta$ 题项**（`v0,2,4` 一致 vs. `v1,3,5` 冲突），击破单纯取最大增益的捷径；<br>• **首击与提交遥测完全分离**（`initial_choice` / `initial_decision_time_s` vs. `final_choice` / `submit_time_s`）；<br>• 完整更新主稿 Sec. 4 **Table 4–5**、中文主试防剧透指南与 `25/25` 自动化单元测试。 | 主稿 Sec. 4 **Table 4–5**；`paper/revision_20261126/study/`（`25/25` tests OK） |
| **7** | **全仓库回归一致性、可复现封存与零冻结区改动** | 全部核心与研究单元测试及稿件审计 100% 通过（核心 `65/65` OK、HRI `25/25` OK、`audit_draft_1130.py` 0 错误、`audit_v3_manuscript.py` 0 错误）；零冻结文件改动；v5 主稿与补充材料均已通过 4 轮 TinyTeX + BibTeX 编译校验（`0 ??`、`0` 未定义引用、`0` BibTeX 警告），且三大证据目录已刷新 `SHA256SUMS` 校验通过。 | `paper/revision_20261126/SHA256SUMS`<br>`experiments/.../table7_attribution/SHA256SUMS`<br>`experiments/.../revision_20261128_unseen12/SHA256SUMS` |

---

## 二、v5 交付资产清单

| 产物 | 路径 | 规格与校验状态 |
|---|---|---|
| **v5 主稿（导师审阅版）** | `output/pdf/webar_bbo_v5_advisor_review.pdf` | **38 页**（9 表 6 图）；`0 ??`、`0` 未定义引用、`0` BibTeX 警告；**Sec. 5/6/7/8 全部 `0 [PENDING]`**，仅余 Sec. 4 真人研究与投稿行政元数据 `[PENDING]`。 |
| **v5 独立补充材料（S1–S15）** | `output/pdf/webar_bbo_v5_supplement.pdf` | **28 页**（22 表 10 图，含完整 Table S18–S22）；**全篇 `0 [PENDING]`**、`0 ??`。 |
| **新增恢复选择双面板矢量图** | `paper/revision_20261126/figures/fig_recovery_action_selection.pdf` | 由 `tools/plot_recovery_action_selection.py` 直接读取 `summary.json` 生成，视觉 QA 无遮挡重叠。 |
| **新增引言对比矢量图** | `paper/revision_20261126/figures/fig_intro_same_failure_contrast.pdf` | 由 `tools/make_intro_contrast_figure.py` 生成（Table S8 $2\times 2$ 实测数据）。 |
| **历史 v4 / 纯仿真备选底稿** | `output/pdf/webar_bbo_v4_*.pdf` | 完整保留未修改（含 `webar_bbo_v4_sim_only.pdf`）。 |

---

## 三、唯一剩余待办与建议时间门

1. **外部独立真人被试研究（Section 4，Table 5）**：在 IRB 批复/豁免确认后招募 **`12–24` 名外部独立被试**（严格排除作者自测），通过 `paper/revision_20261126/study/`（含 Scheme A 冲突 $\Delta$ 控制与首击/提交双遥测）采集并由 `analysis/analyze_study.py` 一键生成 Table 5。
2. **投稿行政元数据**：按 `paper/revision_20261126/METADATA_TEMPLATE.md` 补全作者、单位、基金号、伦理批号与 CRediT 贡献声明。
