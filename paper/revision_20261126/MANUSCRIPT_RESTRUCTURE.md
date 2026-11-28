# 稿件重组说明（46 页 → 23 页）

## 1. 结果

| 版本 | 正文页 | 总页 | 表 | 图 |
|---|---:|---:|---:|---:|
| 原稿 `main.tex` | ~30 | 46 | 21 | 13 |
| 新稿 `main_revised.tex` | ~20 | 24 | 7 | 3 |
| 补充材料 `supplement_revised.tex` | — | 18 | 17 | 10 |

新稿正文页数按“References 之前”计；总 23 页含参考文献 3 页。符合 desk review 的 18–22 页目标（正文 20 页，略超 22 的总页数由参考文献造成，可在终稿用 `\small` 参考文献再压 1 页）。

## 2. 新结构

| 新章节 | 内容 | 来源 | 页预算 |
|---|---|---|---|
| 1 Introduction | 问题、恢复决策、贡献 | 原 Sec. 1 重写 | 1.5 |
| 2 Related Work | 三段：WebAR/AR 编程；prior BO/输入不确定性；失败诊断/agentic | 原 Sec. 2 压缩，删 Table 1 | 2 |
| 3 System | 任务/7D 空间、双证据、阶段 GP、协调器、语言/冲突/Impact、Studios、范围 | 原 Sec. 3+4+5 合并 | 5 |
| 4 Operator Study | 2×3 设计、被试、流程、指标、分析、结果占位 | 新增 | 4 |
| 5 Physical Calibration | 装置、独立真值、设计、指标、分析、结果占位 | 新增 | 3 |
| 6 Simulation Evaluation | 五臂、Stage II 一段、Stage III、可移植/负结果/接触模式 | 原 Sec. 6+7 压缩 | 4 |
| 7 Discussion & Limitations | 解释、统计范围、真实/操作员证据、部署 | 原 Sec. 8 重写 | 1.5 |
| 8 Conclusion | — | 原 Sec. 9 压缩 | 0.5 |

## 3. 浮动体迁移

### 正文保留（7 表 + 3 图）

| 新编号 | 标签 | 来源 |
|---|---|---|
| Table 1 | `tab:params` | 原 Table 2，重排 |
| Table 2 | `tab:baselines` | 原 Table 3 |
| Table 3 | `tab:study_design` | 新增 |
| Table 4 | `tab:study_results` | 新增（占位） |
| Table 5 | `tab:calibration_results` | 新增（占位） |
| Table 6 | `tab:cumulative` | 原 Table 4+5 合并，加 trial success 列 |
| Table 7 | `tab:stage_iii` | 原 Table 12 |
| Figure 1 | `fig:webar_bbo_loop` | 原 Fig. 1 |
| Figure 2 | `fig:belief_view` | 原 Fig. 4（Belief View） |
| Figure 3 | `fig:cumulative` | 原 Fig. 5（layout 206） |

### 移入补充材料（S1–S17）

| S 编号 | 内容 | 原位置 |
|---|---|---|
| Table S1 | positioning | 原 Table 1（不可读的 resizebox） |
| Table S2 | controlled recovery | 原 Table 6 |
| Table S3 | Stage II master | 原 Table 11 |
| Table S4 | Stage III extension | 原 Table 13 |
| Table S5 | contact-mode audit | 原 Table 16 |
| Table S6–S13 | pilot sweep / magnitude / 2×2 / 7D nominal / cluttered / Exp A / overlap80 / multilayout6 | 附录 A |
| Table S14 | archived three-arm | 原 Table 19 |
| Table S15 | external robosuite | 附录 C |
| Table S16 | temporal closed loop | 附录 D |
| Table S17 | nomenclature | 新增 |
| Figure S1 | stage credit | 原 Fig. 2 |
| Figure S2 | Viser walkthrough | 原 Fig. 3 |
| Figure S3 | RoboCOIN replay | 原 Fig. 6 |
| Figure S4–S10 | Stage II/III per-suite figures | 附录 B |

## 4. 删/并清单

- 删除原 Table 1（定位表）的 `resizebox` 渲染；改为正文一段 + 补充 S1。
- 原 4.6 Diagnostic v1/v2 的逐条修订史：压成一段，细节进补充材料。
- 原 7.1 五臂：保留，补充 trial-level 重算；候选池列保留。
- 原 7.2 受控恢复 / RoboCOIN：压缩为一段，表/图进补充。
- 原 7.3 overlap80：正文只留一句；矩阵进补充。
- 原 7.4 Stage II：一段 + 补充表 S3。
- 原 7.5 Stage III：保留主表；extension 表进补充。
- 原 7.6 接触模式：一段 + 补充表 S5。
- 原 8 讨论：重写为“解释 / 统计范围 / 真实与操作员证据 / 部署限制”。
- 附录 A–D：整体进补充材料。
- 原 Table 19 归档跑分：进补充，标注 known residual-GP bug。
- GRU 负结果：正文一段 + 补充表 S16。
- Panda/热循环仪：正文一段 + 补充表 S15。

## 5. 文本修正

- 摘要：先讲恢复问题、系统、五臂、trial-level；用户研究与标定放在后两句；所有 PENDING 红色。
- 统计：所有二值比较标 exploratory；新增 trial-level 结果；Impact 增量按 102.4→137.6 s 写。
- Stage II：RGB 网络定位为 drift detector，不主张优于 cylinder。
- Suite 2C：1/5、4/6、5/6。
- 接触模式：明说主实验是 placement-success，不是 body-only。
- 模型命名：Qwen3-8B；正文无 `qwen38`。
- 代码路径/实验代号：正文无；补充 S17 术语表。
- 参考文献：11 条 arXiv note；新增 Jian 2000、NASA-TLX。

## 6. 编译与页检

```bash
export PATH=/tmp/webar-springer-build/texlive/.TinyTeX/bin/x86_64-linux:$PATH
cd /tmp/webar_revision
pdflatex -interaction=nonstopmode -halt-on-error main_revised.tex
bibtex main_revised
pdflatex ... (×2)
pdflatex -interaction=nonstopmode -halt-on-error supplement_revised.tex
bibtex supplement_revised
pdflatex ... (×2)
```

当前 `main_revised.pdf` 24 页（正文约 20 页）；`supplement_revised.pdf` 19 页。剩余 overfull 均为 3–11 pt 的 `\texttt{REALIGN}` 等窄列，可在终稿用 `\small`/调整列宽修掉。

## 7. 仍需人工处理

- 用户研究/标定结果回填（红色 PENDING）。
- Belief View 截图在硬件 WebGL 下重拍（当前 Web 面板字小，且 Viser 截图有 Software WebGL 提示）。
- 作者/基金/伦理/CRediT/数据链接。
- 终稿参考文献压到 2 页以内（可 `\small` 或删未引用条目）。
