# Level 0 执行清单（只用电脑/手机）

## 1. 启动用户研究（电脑）

```bash
cd /tmp/webar_revision/study
python3 server.py --port 8765 --log-dir ~/webar_study_pilot
```

浏览器打开 `http://127.0.0.1:8765`，输入试点代码（如 `P900`），确认：
- 练习轮有 “PRACTICE (not scored)” 提示；
- 90 秒计时；
- C1 只显示失败面板，C2 显示 Belief 面板；
- 三按钮 REALIGN / REPICK / CONTINUE；
- 每轮后 6 项 TLX + 信任；
- 20 轮后完成。

## 2. 2–3 名同事试点（不是正式数据）

- 每人 60–75 分钟；用 `P900`、`P901`、`P902`，不要用主试代码段。
- 记录：是否理解任务、是否觉得 C2 信息太多、哪一轮最难、是否有按钮误触。
- 试点数据只用于改流程，不进入论文主分析。

## 3. 分析试点日志

```bash
cd /tmp/webar_revision
third_party/.venv_autobio/bin/python analysis/analyze_study.py \
  --input ~/webar_study_pilot/hri_study.jsonl \
  --out ~/webar_study_pilot/analysis.json
```

检查：`n_records` 是否 = 人数 × 18（计分轮）；`trust`/`tlx` 是否有值；是否有 timeout。

## 4. 打印 A4 标定板（Level 1 准备）

- 文件：`web/webar_pilot/calibration_sheet_a4.svg`
- 打印设置：A4、100% 比例、关闭“适合页面/Fit-to-Page”。
- 打印后核对：棋盘格单格 20 mm；ArUco 边长 24 mm；用尺子量。
- 如果打印店只能出 PDF，用浏览器/Inkscape 打开 SVG 另存 PDF，再按 100% 打印。

## 5. 填 IRB / 同意书

- 用 `IRB_PACKET.md`；替换姓名、单位、联系方式、报酬。
- 同意书必须说明：部分轮次含故意错误的反馈；结束 debrief。
- 先提交 IRB，再招募正式被试；试点同事也要签简化同意/口头说明。

## 6. 数据与设备

- 用户研究日志单独目录：`~/webar_study_pilot`（试点）、`~/webar_study_main`（正式）。
- 不要暴露 `http://0.0.0.0:8765` 到公网；远程被试使用私有网络/受控链接。
- 标定采集日志：`experiments/route_a_validation/camera_oblique/`（或你指定的目录）。

## 7. 这一步不要做

- 不要把试点数据当正式结果。
- 不要在没有打印板/试管时伪造标定数据。
- 不要声称真机 sim-to-real。
