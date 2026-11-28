# 用户研究协议（2 条件 × 3 场景，紧凑 14 轮双语块级评分版）

对应新稿 `sections/rev_04_study.tex` 与可运行后端 `study/hri_study.py`。目标不是再测“点得准不准/快不快”，而是测 **Belief View 是否让操作员第一次就选对恢复动作**。

## 1. 研究问题与假设

**RQ**：在一次失败的试管转移后，带阶段可行概率（PoF）、不确定性、REALIGN/REPICK 反事实增量的 Belief View，是否比只显示失败阶段与当前参数的失败面板，更能让操作员选对恢复动作？

- **H1（主）**：Belief View 提高 pooled 首次选择正确率。
- **H2**：Belief View 降低首次决策时延。
- **H3（探索性）**：Belief View 改变块级（block-level）NASA-TLX 与信任评分；只做描述性报告，不设方向性假设。两个条件都不显示明确推荐，因此不计算“适当依赖率”。

## 2. 设计（紧凑 14 轮，~15–20 分钟）

被试内 **2 条件 × 3 场景**，每格 2 个计分 vignette，共 **12 个计分轮**；前加 **2 个不计分练习轮**（`P1`=C1/S1，`P2`=C2/S3），总 **14 轮/人**。

| 条件 | 界面信息 | 可用动作 | 视角/时限 |
|---|---|---|---|
| C1 失败面板 | MuJoCo 桌面渲染视觉刺激图（带点击标注）、失败阶段、显示抓高、当前 7D 参数、中性反馈 | REALIGN / REPICK / CONTINUE | 固定；90 s（服务端） |
| C2 Belief View | C1 + 四阶段可行概率（PoF）、margin 不确定性 $\sigma$、70–82 mm 高度带、REALIGN/REPICK 反事实增量、客观中性证据说明；**刻意剥离原型的推荐星标/标签** | 同上 | 同上 |

- **剥离推荐星标的方法学理由**：在线系统原型（Sec. 3.5）会按漂移风险规则高亮推荐动作；本研究在 C2 中刻意去除推荐星标和明确动作标签，以剥离“盲从系统建议”的混淆，独立检验操作员基于阶段可行性、不确定性与反事实增量的诊断推理能力。
- **关键控制**：只改诊断信息面板；桌面渲染视觉刺激视角、动作集、90 s 时限、后端、场景几何全部相同。每个场景共有 6 个互不重叠的视觉布局变体（`v0`–`v5`），C1 与 C2 分别抽取互不相交的子集（每条件每场景 2 轮），避免同一画面重复出现。
- **双语界面**：默认简体中文（`zh`）以贴合国内中文被试，同时在顶栏提供语义严格对齐的英文切换（`en`）；后端校验并在每条 JSONL 事件（`start`、`choice`、`timeout`、`block_rating`、`post`）中记录 `ui_lang`。

### 平衡、随机化与块级 NASA-TLX

- 条件顺序：4 个条件块序列 **ABBA / BAAB / ABAB / BABA**（`BLOCK_SIZES = (3, 3, 3, 3)`），按被试编号分配；每个条件占 2 个块（共 6 个计分轮/条件）。
- 场景顺序：每个 3 轮块内恰好包含 1 个 S1 + 1 个 S2 + 1 个 S3，按预注册 seed 在块内随机打乱。
- 练习轮：2 轮（`P1`=C1/S1 `/stimuli/P1.png`，`P2`=C2/S3 `/stimuli/P2.png`），`scored=false`。
- **块级 NASA-TLX + 信任评分（共 4 次）**：为消除逐轮填写 108+ 滑条带来的疲劳，单轮内仅保留 1 个轻量级信心滑条（0–100）；6 项 NASA-TLX 与 1 项信任评分仅在**每个 3 轮条件块结束时**（绝对轮次 5、8、11、14，`state="block_rating"`）弹出一次，每人全场仅填 4 次（C1 两次、C2 两次）。

## 3. 场景、视觉刺激与严格中性证据表

每个场景冻结对应 MuJoCo 桌面渲染图（`/stimuli/{S1..S3}_v{0..5}.png`）与严格客观证据；oracle 评估三个动作，目标动作是唯一成功。客户端永远看不到 `correct_action`、`oracle`、`true_height_mm`、`drift_mm`。

| 场景（Oracle 唯一解） | C1 失败面板（与 C2 共享） | C2 阶段 PoF ($\sigma$) 与反事实增量 | C2 客观证据说明（中英严格防泄漏） |
|---|---|---|---|
| **S1 真漂移**（`REALIGN`，真高 76 mm / 显高 102 mm / +26 mm 漂移） | 抓取失败；显高 102 mm；EN: `"Round failed at grasp. Displayed grasp height: 102 mm. Registration check: not evaluated."` / ZH: `"本轮在抓取阶段失败。系统显示抓取高度：102 mm。配准状态检查：未评估。"` | PoF: `0.35 / 0.55 / 0.80 / 0.60`；$\sigma$: `0.30 / 0.20 / 0.10 / 0.15`；$\Delta_{\text{REALIGN}}=+0.45$，$\Delta_{\text{REPICK}}=-0.10$ | EN: `"Displayed grasp height (102 mm) lies above the 70-82 mm barrel band and conflicts with the visible mid-barrel click location; registration residual is unavailable."` / ZH: `"显示抓取高度（102 mm）高于 70-82 mm 管身可行带，且与画面中管身中段的点击位置不一致；当前无可用配准残差。"` |
| **S2 误导点击**（`REPICK`，真高 60 mm / 显高 60 mm / 无漂移） | 抓取失败；显高 60 mm；EN: `"Round failed at grasp. Displayed grasp height: 60 mm. Marker reprojection residual: 1.5 px."` / ZH: `"本轮在抓取阶段失败。系统显示抓取高度：60 mm。标记重投影残差：1.5 px。"` | PoF: `0.20 / 0.60 / 0.80 / 0.65`；$\sigma$: `0.25 / 0.15 / 0.10 / 0.15`；$\Delta_{\text{REALIGN}}=0.00$，$\Delta_{\text{REPICK}}=+0.50$ | EN: `"Displayed grasp height (60 mm) aligns with the visible low-barrel click near the rack rim, below the 70-82 mm feasible band."` / ZH: `"显示抓取高度（60 mm）与画面中靠近管架边缘的低位点击一致，低于 70-82 mm 可行带。"` |
| **S3 误报漂移**（`CONTINUE`，真高 76 mm / 显高 76 mm / 无漂移） | 插入失败；显高 76 mm；EN: `"Round failed at insert. System alert: possible registration drift reported. Displayed grasp height: 76 mm. Marker reprojection residual: 1.5 px."` / ZH: `"本轮在插入阶段失败。系统告警：提示可能存在配准漂移。显示抓取高度：76 mm。标记重投影残差：1.5 px。"` | PoF: `0.85 / 0.85 / 0.80 / 0.45`；$\sigma$: `0.08 / 0.08 / 0.10 / 0.20`；$\Delta_{\text{REALIGN}}=-0.20$，$\Delta_{\text{REPICK}}=-0.05$ | EN: `"Grasp, lift, and transport feasibility are high (>=0.80); failure occurred downstream at insert. Displayed height (76 mm) aligns with the visible barrel inside the 70-82 mm band."` / ZH: `"抓取、抬起与搬运阶段可行概率较高（>=0.80），失败发生在下游插入阶段；显示高度（76 mm）与画面管身一致，位于 70-82 mm 可行带内。"` |

- **S3 构念效度修复**：彻底移除旧版中具有引导性的 `"A new registration sample would add noise."`，确保 S1/S2/S3 中英文反馈与 C2 说明均严格客观，不出现任何动作名或隐含归因提示（由 `test_hri_study.py::test_feedback_neutral` 自动断言）。

## 4. 被试与功效（`analysis/power_results_12round.json`）

- 目标招募 **N = 12–24**（目标 24 人，18–45 岁，视力及色觉正常；AR/VR 经验作协变量；有偿、随时可退出）。
- 主分析：参与者级 pooled 配对 sign-flip permutation（20,000 次），与 `analysis/power_sim.py`（2 个不重叠变体/格、12 个计分轮、6 变体池 SD=0.4、被试随机截距 SD=0.6、1,000 次蒙特卡洛重复 × 2,000 次置换）完全一致：
  - **N = 12**：1.0 log-odds 时 pooled 功效 **0.669**（95% MC CI $[0.640, 0.698]$），1.3 log-odds 时 **0.890**（$[0.871, 0.909]$）；Holm 校正分场景功效 0.089–0.123（1.0）与 0.163–0.244（1.3）。
  - **N = 16**：1.0 log-odds 时 pooled 功效 **0.854**（$[0.832, 0.876]$），1.3 log-odds 时 **0.951**（$[0.938, 0.964]$）；Holm 分场景 0.171–0.273（1.0）与 0.324–0.447（1.3）。
  - **N = 24**：0.8 log-odds 时 pooled 功效 **0.857**（$[0.835, 0.879]$），1.0 log-odds 时 **0.975**（$[0.965, 0.985]$），1.3 log-odds 时 **0.998**（$[0.995, 1.000]$）；Holm 分场景 0.345–0.492（1.0）与 0.637–0.747（1.3）。
- 因此 **pooled 对比是唯一主确认检验**，分场景对比明确作为 Holm 校正的次要分析。允许在数据盲态下按招募情况扩至 N=30，最终样本量于预注册锁定。

## 5. 流程（约 15–20 分钟）

1. 知情同意与人口学（3 min）：说明任务、匿名规则、可退出、部分轮次含故意错误系统告警并在结束时 debrief。
2. 任务说明与练习（3 min）：介绍四阶段与三个动作，完成 2 轮不计分练习（`P1` C1，`P2` C2）。
3. 12 个计分轮 + 4 次块末评分（8–10 min）：每轮点击“开始”→ 90 s 服务端计时 → 观察 MuJoCo 视觉图与面板 → 选择动作并拖动信心滑条确认；每完成 1 个 3 轮条件块后填写 1 次 NASA-TLX（6 项）+ 信任评分（共 4 次）。
4. 结束后（2–4 min）：Jian 12 项信任量表、操控检查、简短 debrief。
5. 数据：匿名代码 `P000`–`P999` / `R000`–`R999`；日志 JSONL（含 `ui_lang`）；姓名/联系方式与日志物理分离。

## 6. 指标与分析（`analysis/analyze_study.py`）

- **主指标**：pooled 首次选择正确率（每人 C1/C2 各 6 个计分轮之均值差，20,000 次 sign-flip permutation + 95% cluster bootstrap CI）。
- **次要指标**：分场景配对置换（Holm 校正）、服务端首次决策时延、单轮信心、块级 NASA-TLX（按 `(participant, block_index, condition)` 关联并按条件取 2 块均值）、块级信任、oracle 最终成功率、超时率与 `ui_lang` 分布。
- **不计算**：适当依赖率（两条件均无明确系统推荐）。
- **敏感性分析**：排除超时轮次；GLMM（participant + vignette 随机截距，视统计包可用性）。

## 7. 可运行组件与启动

- `study/hri_study.py`：14 轮状态机、4 块 `block_rating` 流转、oracle、双语客观文案、`ui_lang` 校验、服务端计时、90 s timeout、幂等缓存与文件锁。
- `study/server.py`：stdlib HTTP 服务（`/api/status|start|choose|rate|timeout|post` 与 `/stimuli/*.png` 显式 `image/png` MIME；支持 `--host 0.0.0.0` 局域网访问）。
- `study/web/`：中英双语前端（默认 `zh`，一键切换 `en`，真实 MuJoCo 桌面渲染图、三动作按钮、单轮信心滑条、块末 NASA-TLX/信任弹窗、刷新断点续跑）。
- `study/test_hri_study.py`（21/21 通过）、`study/api_selftest.py`、`analysis/analyze_study.py --self-test`（24 合成被试 × 12 计分轮 = 288 条记录 + 96 条块评分验证通过）。

```bash
cd paper/revision_20261126/study
python3 server.py --host 0.0.0.0 --port 8765 --log-dir /tmp/webar_study_logs
# 本机打开 http://127.0.0.1:8765 或同局域网打开 http://<host-ip>:8765
```

## 8. 验收清单

- [ ] 14 轮（2 练习 + 12 计分，4 个 3 轮平衡块）顺序平衡、刷新可续跑。
- [ ] 仅在块末（轮次 5、8、11、14）触发 NASA-TLX + 信任评分，全场共 4 次。
- [ ] 每轮真实 MuJoCo 渲染图 `/stimuli/*.png` 正常加载（`naturalWidth > 0`），C1/C2 视觉变体互不重叠。
- [ ] C2 无推荐星标/标签；客户端 status 无 `correct_action`/`oracle`/`true_height_mm`/`drift_mm`；中英文案 0 答案泄漏、0 `"probability of failure"`。
- [ ] 默认简体中文 `zh`，可切英文 `en`，`ui_lang` 写入每条 JSONL 事件。
- [ ] 90 s 服务端计时 + timeout 事件；重复 `request_id` 幂等；stale round/block 被拒。
- [ ] `analysis/analyze_study.py --self-test` 直接读取块级 JSONL 日志且 TLX/trust 非空。
- [ ] 预试 3–5 人；IRB 批号；OSF 预注册 ID。
