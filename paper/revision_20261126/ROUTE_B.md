# Route B：纯仿真/机器人期刊重定位（备选）

触发条件：12/15 前 IRB 未获批，或 12/30 前被试不足 12 人，或现场标定无法开展。此时不要硬投 *Virtual Reality*；把同一工作重定位为“stage-decomposed agentic BBO for contact-rich manipulation”。

## 1. 标题候选

- *Stage-Decomposed Agentic Black-Box Optimization for Contact-Rich Robot Skill Recovery*
- *Recovering Robot Skills from Unreliable Spatial Guidance with Stage-Factorized World Models*
- *When to Re-Align, Re-Pick, or Re-Tune: Stage-Credited Recovery for Robot Manipulation*

## 2. 目标期刊

| 期刊 | 篇幅 | 适配点 | 风险 |
|---|---|---|---|
| IEEE RA-L | 8 页 | 快速、机器人社区、接受系统+仿真 | 8 页很紧；二值成功率弱 |
| Robotics and Autonomous Systems | 20–25 页 | 可保留诊断/消融 | 审稿慢 |
| Autonomous Robots | 20–25 页 | 方法+实验平衡 | 需要更强基线 |
| IEEE T-RO | 长文 | 理论/系统深度 | 当前理论深度不足 |

## 3. 必须删/改

- 删 WebAR/HITL 主打叙事；标题/摘要不出现 “WebAR”“human-in-the-loop” 作为核心主张。
- Belief View 保留为“system/tool”一节，不进入主假设。
- 删 Operator Study / Physical Calibration 两节（或用 `\withstudyfalse`）。
- 删/移 Stage I/II/III 编年史；统一为方法+实验。
- 删 RoboCOIN/3DGS/浏览器细节到补充材料。

## 4. 必须补

1. **等候选池**（`SIM_HARDENING_4070.md` 补丁）。
2. **通用 Impact prompt**（同上）。
3. **24–30 布局**，trial-level 主终点。
4. **更强基线**：TuRBO、cBO、πBO、交互 BO、随机搜索；报告计算成本。
5. **多随机种子**：至少 3 个优化种子/布局。
6. **无泄漏消融**：Impact prompt、Diagnostic v2、Stage II 特征。
7. **统计**：GLMM/离散时间生存；Holm；效应量+CI。

## 5. 结构（RA-L 8 页版）

1. Intro（1 页）：恢复决策问题；贡献 3 点。
2. Related（1 页）：stage-decomposed BO、failure diagnosis、agentic BBO。
3. Method（2 页）：7D 空间、双证据、阶段 GP、协调器、语言/Impact。
4. Experiments（3 页）：五臂 + Stage II/III + 消融；trial-level 主表。
5. Discussion/Limitation（0.5 页）。
6. Conclusion（0.25 页）。
补充：完整表、日志、外部任务、负结果。

## 6. 风险

- “agentic BBO” 赛道拥挤；novelty 必须落在 **stage credit + 双证据 + 冲突仲裁**，而不是“用 LLM 调 BO”。
- 二值成功率差异弱；必须用 trial-level/first-success 作为主终点，并如实报告 Impact 增量不确定。
- 跨任务只到 Stage I；不要暗示 Stage II/III 可迁移。

## 7. 切换方式

- `main_revised.tex` 顶部 `\withstudyfalse`，并修正 intro/conclusion 对 Sec. 4/5 的引用（已加 `\ifwithstudy`）。
- 摘要用 `\else` 分支（已写）。
- 标题/关键词另存 `main_ral.tex`。
