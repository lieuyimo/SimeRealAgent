# 修订执行 Runbook（锚定 2027-01-31）

## 0. 现在的状态

- 新稿、补充材料、HRI 协议/后端、相机协议、4070 补丁、统计复算、回复信均已完成。
- 剩余：IRB、招募、实拍、4070 重跑、结果回填、图件重拍、元数据。

## 1. 第 1 周（11/26–12/02）

- [ ] 决定 Route A；把 `IRB_PACKET.md` 交给伦理办公室；确认是否需要 deception 豁免。
- [ ] 预订摄像头/三脚架/打印 ArUco/空管/管架/卡尺。
- [ ] 在 4070 上应用 `patches/`，先跑 12 布局的 equal-pool + generic-prompt 烟测。
- [ ] 把 `study/hri_study.py` 的状态机接到浏览器（按 `HRI_PROTOCOL.md` §7–§8）。
- [ ] 冻结 18 个 vignette 与 UI 文案。

## 2. 第 2 周（12/03–12/09）

- [ ] 相机首条完整记录：点击 → 同帧 PnP → 两个估计 → 独立标尺 → 保存。
- [ ] 相机 60–120 次分层采集（3 角度 × 2 距离 × 2 偏移 × 5 高度）。
- [ ] 用户研究预试 3–5 人；检查时长、floor/ceiling、按钮理解。
- [ ] 4070：equal-pool + generic-prompt 正式跑（12 布局）。
- [ ] OSF 预注册提交。

## 3. 第 3–4 周（12/10–12/23）

- [ ] 正式采集 20–24 人；每人 18 轮；日志每日备份。
- [ ] 4070：24 布局主实验（200–223）。
- [ ] 相机分析：bias/MAE/RMSE、按角度分层、低 PnP 尾部。
- [ ] 每周检查被试数；12/15 IRB 未批 → 启动 Route B。

## 4. 第 5 周（12/24–12/30）

- [ ] 用户研究分析：GLMM（或 permutation 回退）、TLX、信任、适当依赖。
- [ ] 4070 trial-level 复算；三组计划对比 Holm。
- [ ] 把结果填入 `main_revised.tex` 的 PENDING（Sec. 4.6、5.5、6.1）。
- [ ] 12/30 被试 <12 → Route B。

## 5. 第 6–7 周（12/31–01/13）

- [ ] 按 `MANUSCRIPT_RESTRUCTURE.md` 完成瘦身与图表迁移。
- [ ] 重拍 Belief View 图（硬件 WebGL；去掉 Software WebGL 提示）。
- [ ] 补作者/基金/伦理/CRediT/数据链接（`METADATA_TEMPLATE.md`）。
- [ ] 参考文献页压到 2 页；检查所有 arXiv/DOI。

## 6. 第 8 周（01/14–01/20）

- [ ] 内部审阅：请 2 位不同背景的同事按 `DESK_REVIEW.md` 复核。
- [ ] 用 `reviews/` 的审计报告逐条关闭。
- [ ] 编译主稿 + 补充材料；页数、表数、图数、PENDING 终检。

## 7. 第 9 周（01/21–01/31）

- [ ] Cover letter（`COVER_LETTER.md`）+ response letter 定稿。
- [ ] 上传 Overleaf/Springer 系统；确认模板版本与 SHA-256。
- [ ] 提交；保存 submission ID 与时间戳。

## 8. 决策门

| 日期 | 条件 | 动作 |
|---|---|---|
| 12/15 | IRB 未提交/未批 | Route B |
| 12/30 | 被试 <12 | Route B |
| 01/10 | 相机数据 <60 次 | 论文只写“feasibility + 低 PnP 案例”，不主张毫米精度 |
| 01/20 | 主稿仍 >24 页 | 再移 2 张表到补充材料 |

## 9. 每次 4070 运行的固定检查

- [ ] `git rev-parse HEAD` 记录。
- [ ] 输出目录新且空。
- [ ] `--workers 4–6`，不与用户研究/训练同时跑。
- [ ] 回传 `episodes.jsonl`、`summary.json`、`frames/`（可选）。
- [ ] 本机跑 `analysis/reanalyze_cumulative.py` 复核。
