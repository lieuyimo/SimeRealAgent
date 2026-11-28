# WebAR 论文修订包（对应 desk review，2026-11-26）

本目录是只读修订产物：不改仓库源文件，所有新稿、协议、补丁与统计脚本都在 `/tmp/webar_revision/`。仓库原稿保持不动，便于对照与回滚。

## 1. 先看结论

| 评审要求 | 产物 | 状态 |
|---|---|---|
| 期刊契合度：真人用户研究 | `HRI_PROTOCOL.md` + 新稿 Sec. 4（方法完整）+ `study/` 可运行后端/HTTP API（15 项单元测试 + API 端到端） | **协议/后端/分析就绪；数据待 IRB 与招募** |
| 期刊契合度：真实桌面标定 | `CAMERA_PROTOCOL.md` + 新稿 Sec. 5（方法完整）+ `analysis/analyze_camera_paired.py` | **协议/配对分析器就绪；数据待现场采集** |
| 结构臃肿 18--22 页 | `main_revised.pdf`（24 页，正文约 20 页）+ `supplement_revised.pdf`（19 页）；Playwright 走查通过 | **完成草稿** |
| 统计功效/混淆 | 24 布局 live 确认跑：0/0/11/13/21/23；full vs RGB 10/0 p=0.00195；Impact vs compiled 3/1 p=0.625 | **完成** |
| 候选池混淆 | `SIM_HARDENING_4070.md` 的 equal-pool 补丁 | **补丁就绪；重跑待 4070** |
| Impact prompt 泄漏 | `SIM_HARDENING_4070.md` 的 generic-prompt 补丁 | **补丁就绪；重跑待 4070** |
| Diagnostic v2 同基准 | 新稿已标注为 descriptive；fresh-layout 协议在 `SIM_HARDENING_4070.md` | **文本完成；新布局评估待 4070** |
| 归档 bug 跑分 | `tab:cumulative_tube_archived` 已移入补充材料 | **完成** |
| Suite 2C 表述 | 新稿 Sec. 6 已改为 1/5、4/6、5/6 | **完成** |
| Table 1 渲染 | 删除被 `resizebox` 压扁的定位表，改为正文段落 + 补充表 S1 | **完成** |
| 参考文献 arXiv/DOI | `references_revised.bib` 为 11 条 `@misc` 加 `note={arXiv:...}` | **完成，PDF 已核对** |
| `qwen38` 命名 | 正文统一 Qwen3-8B；补充材料 S17 术语表保留日志 tag | **完成** |
| 代码路径渗入正文 | 正文无 `scripts/`、`experiments/`、`overlap80` 等；补充材料 S17 术语表 | **完成** |
| 元数据/伦理/CRediT | 新稿保留红色 PENDING；需作者与 IRB 填写 | **阻塞于作者/伦理** |

## 2. 文件地图

```
main_revised.tex             重组后的主稿（可编译）
main_revised.pdf             24 页；正文约 20 页，参考文献 3 页
supplement_revised.tex       补充材料（S1--S17）
supplement_revised.pdf       19 页
references_revised.bib       已修 arXiv 渲染；新增 Jian 2000 / NASA-TLX
sections/rev_*.tex           新稿各节（可单独编辑）
floats/                      从原稿拆出的浮动体（补充材料使用）
HRI_PROTOCOL.md              2 条件 × 3 场景用户研究协议 + harness 改动
CAMERA_PROTOCOL.md           真实桌面标定协议 + 采集/分析步骤
SIM_HARDENING_4070.md        4070 上的等候选池/通用 prompt/24 布局方案与结果
RESPONSE_TO_REVIEW.md        逐条回复草稿
MANUSCRIPT_RESTRUCTURE.md    页预算、删并清单、图表迁移表
analysis/                    统计复算、功效模拟、研究分析、相机配对分析
study/                       2×3 研究后端 + HTTP server + 15 项测试 + API 自检 + 合成日志
patches/                     4070 补丁说明 + 补丁后的完整文件（不自动应用到仓库）
IRB_PACKET.md                知情同意/伦理提交材料
METADATA_TEMPLATE.md         作者/基金/伦理/CRediT 模板
RUNBOOK.md                   9 周执行顺序与决策门
FIGURE_REVIEW.md             图件重拍与终检
ROUTE_B.md                   纯仿真重定位方案
COVER_LETTER.md              重投 cover letter 草稿
build/                       编译日志与页面渲染
```

## 3. 编译

本机只用 TinyTeX 排版，不跑 MuJoCo：

```bash
export PATH=/tmp/webar-springer-build/texlive/.TinyTeX/bin/x86_64-linux:$PATH
cd /tmp/webar_revision
pdflatex -interaction=nonstopmode -halt-on-error main_revised.tex
bibtex main_revised
pdflatex -interaction=nonstopmode -halt-on-error main_revised.tex
pdflatex -interaction=nonstopmode -halt-on-error main_revised.tex

pdflatex -interaction=nonstopmode -halt-on-error supplement_revised.tex
bibtex supplement_revised
pdflatex -interaction=nonstopmode -halt-on-error supplement_revised.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement_revised.tex
```

`main_revised.tex` 顶部的 `\withstudytrue/false` 控制是否编译用户研究与标定章节。`false` 得到纯仿真版本（Route B 的起点）。

## 4. 本地 / 4070 分工

| 工作 | 地点 | 说明 |
|---|---|---|
| 稿件编辑、LaTeX 编译、页检 | 本机 | 已完成 |
| 现有日志的统计复算（trial-level、配对置换） | 本机 | 已完成，只读日志 |
| 功效模拟 | 本机 | 已完成（400 reps/格） |
| 等候选池 / 通用 Impact prompt / 24 布局 | **webar4070** | 已完成；见 `SIM_HARDENING_4070.md` 与 `remote/pool_24/` |
| 用户研究浏览器后端 | 本机或 4070 均可 | 建议 4070 托管，避免与写作抢内存 |
| 实拍标定 | 现场笔记本 + 摄像头 | 不需要 4070 GPU |

## 5. 提交前必须替换的 PENDING

1. 用户研究结果（Sec. 4.6）：N、准确率、CI、GLMM 输出、TLX、信任。
2. 标定结果（Sec. 5.5）：bias/MAE/RMSE、按角度分层、低 PnP 尾部案例。
3. 作者、单位、基金、伦理批号、CRediT、数据/代码链接。
4. 24 布局结果已回填（Sec. 6.1）；30 布局为可选扩展。
5. 图 2（Belief View）建议在硬件 WebGL 下重拍，避免 "Software WebGL rendering detected" 弹窗。

## 6. 不要做的事

- 不要把 `main_revised.pdf` 直接投稿：带红色 PENDING。
- `remote/pool_24/reanalysis.json` 是 24 布局确认跑的 trial-level 统计；`remote/pool_specific/reanalysis.json` 是 12 布局复现。不要把两者混用。
- 不要在本机跑 MuJoCo/LLM 重活：一律 `ssh webar4070`。
