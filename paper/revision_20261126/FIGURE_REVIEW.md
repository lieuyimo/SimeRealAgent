# 图件终检与重拍清单

## 正文 3 图

| 图 | 来源 | 状态 | 动作 |
|---|---|---|---|
| Fig. 1 循环图 | `figures/fig1_webar_bbo_loop.tex` | 矢量，可读 | 终检文字与箭头；确认 “Live physical-camera grounding” 指向 Sec. 5 |
| Fig. 2 Belief View | `figures/belief_web.png` + `belief_viser.png` | 截图偏小；Viser 有 “Software WebGL rendering detected” 弹窗；Reason 文本截断 | **重拍**：硬件 WebGL；关闭提示；Web 面板放大；两面板同高；导出 2x PNG |
| Fig. 3 Layout 206 | `figures/cumulative_tube_recovery.pdf` | 矢量 | 确认 Impact 橙色描边与首次成功黑框不重叠；图例字号 ≥7 pt |

## 重拍 Fig. 2 步骤

1. 在硬件 WebGL 的 Chrome 打开 Web Studio 与 Viser Studio；加载 +26 mm drift、PnP 1.6 px 的同一虚拟场景。
2. 点击试管，等待 Belief View 出现；关闭 “Software WebGL” 提示；把窗口设为 1440×900 或更高。
3. 截图时保留完整卡片：阶段 PoF、margin、height ribbon、REALIGN/REPICK 两个按钮与 Reason 文本。
4. Web 与 Viser 各导出一张 2x PNG；裁掉浏览器边框；保持两图同高。
5. 替换 `paper/latex_v3/figures/belief_web.png` / `belief_viser.png`（仓库改动由作者执行）。
6. 在新稿中检查 Fig. 2 的两面板在 100% 缩放下文字 ≥7 pt。

## 补充材料图（S4–S10）

- 逐张检查：字号 ≥7 pt；标签不重叠；色盲友好；误差棒/样本量写清。
- 若单图 >6 面板，拆成两张或移到补充材料。
- 图注写清 N、条件、误差定义；不要只写“见正文”。

## 表格

- Table 1 参数表：确认 `\texttt{pre\_place\_height}` 不溢出；当前 3–11 pt overfull 可接受，终稿用 `\small` 或调列宽。
- Table 3/6 五臂：已加 trial success 列；确认 10 列版没有溢出（已改为 6 列）。
- 补充表 S6–S16：列宽/数字换行检查；S15 external 表用 `\resizebox` 时确认字号不小于 6.5 pt。

## 终检命令

```bash
cd /tmp/webar_revision
export PATH=/tmp/webar-springer-build/texlive/.TinyTeX/bin/x86_64-linux:$PATH
pdflatex ... && bibtex ... && pdflatex ... && pdflatex ...
pdfinfo main_revised.pdf | grep Pages
pdftoppm -f 1 -l 24 -r 110 -png main_revised.pdf /tmp/qa
```
