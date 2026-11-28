# 修订包最终状态（2026-11-26）

## 1. 产物与验证

| 产物 | 状态 | 验证 |
|---|---|---|
| `main_revised.pdf` | 24 页；正文到 p20，References p21–24；7 表 3 图 | 0 undefined refs；0 `???`；正文 0 `qwen38`/代码路径 |
| `supplement_revised.pdf` | 19 页；S1–S17（含 nomenclature） | 0 undefined；arXiv 号渲染 |
| `main_routeb.pdf` | 19 页；`\withstudyfalse` 纯仿真版 | 0 undefined refs |
| `study/hri_study.py` + `server.py` + `study/web/` | 2×3 状态机 + HTTP API + 浏览器 UI | 15 项单元测试；API 端到端 20 轮；Playwright 走查 C1/C2/TLX/trust，无答案泄漏 |
| `analysis/analyze_study.py` | join start/choice/ratings；pooled permutation + Holm + 次要指标 | 24 个合成被试 self-test 通过；trust/TLX 非空 |
| `analysis/power_sim.py` | 1000 reps；pooled + Holm per-scenario | N=24：pooled 0.996 [0.992,1.0]；Holm 0.62–0.76 @1.0 |
| `analysis/analyze_camera_paired.py` | bias/MAE/RMSE/CI、paired diff、分层、低 PnP 尾部 | 合成 36 次自检通过 |
| `analysis/reanalyze_cumulative.py` | trial-level + layout permutation | 现有 720 rollouts 复算完成 |
| `patches/*.py` | 等候选池（rank_prior）+ 通用 prompt + design 元数据 | `py_compile` 通过；diff 生成 |

## 2. Desk review 逐项状态

| 要求 | 产物 | 状态 |
|---|---|---|
| 真人用户研究 | `HRI_PROTOCOL.md`、Sec. 4、`study/` 后端/API/UI | **协议/代码就绪；数据待 IRB/招募** |
| 真实桌面标定 | `CAMERA_PROTOCOL.md`、Sec. 5、`analyze_camera_paired.py` | **协议/分析器就绪；数据待现场采集** |
| 18–22 页结构 | 主稿 24 页（正文 20）+ 独立 19 页补充 | **主稿达标；补充独立** |
| 统计功效/混淆 | 24 布局 live 确认跑：0/0/11/13/21/23；full vs RGB 10/0 p=0.00195；Impact vs compiled 3/1 p=0.625 | **完成** |
| 候选池混淆 | 24 布局 live：planar 512 = 0/24（0/288），exact p=1.0；12 布局复现 0/12 | **完成；候选池混淆排除** |
| Impact prompt 泄漏 | 12 布局 live：generic full 7/12 vs compiled 11/12；specific full 12/12 vs compiled 10/12；4/5 失败无 fallback | **完成；示例贡献显著，已改写** |
| Diagnostic v2 同基准 | 正文标 descriptive；fresh-layout 方案 | **文本完成；确认跑待执行** |
| 归档 bug 跑分 | Table 19 移补充 S14 | **完成** |
| Suite 2C | 1/5、4/6、5/6 | **完成** |
| 接触模式 | cap/body/mixed + body-only 审计 | **完成** |
| Table 1 渲染 | 删除不可读定位表；补充 S1 | **完成** |
| 参考文献 | 11 条 arXiv note；Hart 地址；Snegirev note | **完成；PDF 0 `???`** |
| qwen38 命名 | 正文 Qwen3-8B；补充 S17 映射 | **完成（PDF 提取偶见连字符丢失，源文件正确）** |
| 代码路径 | 正文无；补充 S17 术语表 | **完成** |
| 元数据/伦理 | PENDING 明确标注 | **阻塞于作者/IRB** |

## 3. 审计驱动的修复

### HRI（P0）
- 场景 oracle 评估三动作，S1/S2/S3 唯一成功；S1 改为 true 76 / displayed 102，REALIGN 后入带。
- 反馈中性化；客户端 status 删除 `correct_action`/`oracle`。
- C1/C2 面板同几何；C2 仅证据，无推荐/星标；脚本化面板与 oracle 一致。
- 2 练习 + 18 计分；4 序列 block 平衡；seeded 场景/vignette 随机；C1/C2 vignette 不重叠。
- 服务端 90 s、timeout、服务端 latency、round 校验、request_id 幂等、文件锁、`final_success`、Jian/post。
- 主分析改为参与者级 pooled permutation（与功效模拟一致）；分场景 Holm；GLMM 仅敏感性。
- 删除不可定义的 reliance/H3 方向性主张；H3 改探索性。

### 相机（P0/P1）
- 目标高度改 70/82/95/107/115 mm（避免 125 mm 超过管帽顶）。
- 盲标尺读数；≥3 markers（2 fit + holdout）；标定 K/畸变；点击限制在管内。
- 新增配对分析器，报告两估计器 + paired diff + 分层 + 低 PnP 尾部 + 失败分母。
- 删除未实现的 RQ3/12 次界面试次；LMM 改为 per-click paired difference。
- 60 次标为描述性；仿真对照默认描述性。

### 4070（P0/P1）
- `wm=None` 时按 prior 排序后再取 top-64，避免只取前 64 个全局候选。
- `--pool-control` 臂、`--impact-prompt specific|generic`、summary `design` 元数据、planar-vs-pool 配对。
- `proposal_pool`/`prompt_variant` 校验；evaluator 未跟踪文件用复制而非 git apply。

## 4. 仍阻塞

1. **IRB + 招募**：用户研究数据（N=0）。
2. **现场采集**：`camera_oblique`（0 trials）。
3. **4070**：已完成；30 布局为可选扩展。
4. **作者/基金/伦理/CRediT/数据链接**：PENDING。
5. **浏览器人工验收**：UI 已生成，需在真实浏览器走一遍 20 轮并截图；API 已通过。
6. **Belief View 图重拍**：硬件 WebGL、去 Software WebGL 提示。
7. **Stage II 追踪性**：p=0.00391 需从四个 per-suite summary 复算；候选数是 sampler 配置；30/54 是三个基线 composite（正文已注明）。

## 5. 最终验证（2026-11-26）

| 检查 | 结果 |
|---|---|
| `main_revised.pdf` | 24 页；0 undefined；0 `???`；0 `qwen38`；0 代码路径；36 处红色 PENDING（数据/元数据占位） |
| `supplement_revised.pdf` | 19 页；S1–S17；0 undefined |
| `main_routeb.pdf` | 19 页；0 undefined |
| `study/test_hri_study.py` | 15/15 通过 |
| `study/api_selftest.py` | 20 轮 HTTP API 通过 |
| Playwright 浏览器走查 | 初版：P900 → practice → 90 s → C1 失败面板 → REALIGN → TLX/trust → 提交 → C2 belief 面板；更新版 app.js：P901 → 1/20 → C1/C2 面板正常；无推荐/星标/答案泄漏 |
| `analysis/analyze_study.py --self-test` | 24 个合成被试通过；trust/TLX 非空 |
| `analysis/power_sim.py` | N=24 pooled 0.996 [0.992,1.0]；Holm 0.62–0.76 @1.0 |
| `analysis/analyze_camera_paired.py --self-test` | 通过；两估计器 + paired diff + 分层 |
| `analysis/reanalyze_cumulative.py` | exact sign-flip：0.0273 / 0.00537 / 0.21875 / 0.015625；Holm 0.0161 / 0.0547 |
| `patches/*.py` | `py_compile` 通过 |
| 统计审计 | 所有请求数值可从归档日志复现；归因/分母/标签问题已修 |

## 5.1 4070 live run（2026-11-26）

- Qwen `.64:8001` 仅本地可达；已开 SSH 反向隧道 → 4070 `127.0.0.1:18001`。
- `smoke_live`（layout 206，6 臂）：full 臂 2 次 Qwen 调用、0 fallback、0 API error、0 runtime error。
- `pool_specific`（12 布局、6 臂、2 workers）完成：0 / 0 / 7 / 7 / 10 / 12；full 27 calls、0 fallback、0 API error；**planar 512 = 0/12**，exact p=1.0 vs planar 84。
- `pool_24`（24 布局、6 臂、2 workers、直连 .64）完成：**0 / 0 / 11 / 13 / 21 / 23**；full 49 calls、0 fallback、0 API error；planar 512 = 0/24；full vs RGB 10/0 p=0.00195；Impact vs compiled 3/1 p=0.625。
- 修复：`_QwenJsonClient._post_json` 捕获 `ConnectionError/OSError` 并 1 s 重试，避免一次 reset 打崩整 run。
- 已完成：`prompt_generic`（specific vs generic，12 布局）→ `pool_24`（24 布局六臂，0/0/11/13/21/23，49 calls/0 fallback）。
- 回传后本机 `reanalyze_cumulative.py` / `compare_prompt_variants.py` 复算。

## 6. 复现命令

```bash
export PATH=/tmp/webar-springer-build/texlive/.TinyTeX/bin/x86_64-linux:$PATH
cd /tmp/webar_revision
pdflatex main_revised.tex && bibtex main_revised && pdflatex main_revised.tex && pdflatex main_revised.tex
pdflatex supplement_revised.tex && bibtex supplement_revised && pdflatex supplement_revised.tex && pdflatex supplement_revised.tex

cd study && python3 -m unittest -v test_hri_study.py && python3 api_selftest.py
cd .. && third_party/.venv_autobio/bin/python analysis/analyze_study.py --self-test --out analysis/study_selftest.json
third_party/.venv_autobio/bin/python analysis/power_sim.py --out analysis/power_results.json --n-rep 1000
third_party/.venv_autobio/bin/python analysis/analyze_camera_paired.py --self-test --out analysis/camera_selftest.json
```
