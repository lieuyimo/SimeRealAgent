# DexBioLab × XHand 预发布分支实验（2026-12-05）

> **状态：环境阻塞，任务一/任务二均未执行。**
> 本目录并非原仓库的一部分：工作站上并不存在 `/home/yimo/Proj/My/VR-webAR`。
> 本文件是为如实记录阻塞点而创建，**不含任何实验结论或残差数值**。

## 1. 环境核查（已用工具实测）

| 检查项 | 结果 |
| --- | --- |
| 工作站仓库 `/home/yimo/Proj/My/VR-webAR` | **不存在**（`/home/yimo/Proj`、`/home/yimo/Proj/My` 均不存在） |
| 工作站 `experiments/dexbiolab_xhand_pre_release_branch_20261205/` | **不存在** |
| 工作站全盘 `fixture_observation.py` / `run_branches.py` | **无任何副本**（`find / -maxdepth 9` 仅命中 `/tmp/v100/v100-run`） |
| V100 可达性 | 可达（`/tmp/v100/v100-run`，host `aiab-scifn`） |
| V100 仓库 | `/home/user/Proj/VR-webAR`（git remote `github.com/lieuyimo/SimeRealAgent`，仅 `main` 分支） |
| V100 `experiments/` 下该实验目录 | **不存在**（15 个实验目录，无 xhand / pre_release） |
| V100 `git log --all -- "*dexbiolab_xhand_pre_release*"` | 空（从未提交） |
| V100 运行目录 `~/.local/share/vr-webar/runs/xhand-pre-release-branch-20261205/` | 存在 |
| 该运行目录 `code/` | 仅 3 个文件：`capture_parents.py`、`parent_state.py`、`protocol.json` |
| `fixture_observation.py` / `run_branches.py` | **全机不存在**；字符串 `"Fixture marker corner residual"` 在 fedora 与 V100 均无命中 |
| `parents/` | **16** 个 `parent-00.pt` … `parent-15.pt` + `nominal_tape.npz` + `parents.json`（任务描述称 18 个，实际 16 个） |
| `parents.log` | 末尾 `exit_code=0` |
| 是否有进程正在写同一运行目录 | 无（`ps aux` 未命中 capture/run/fixture/collect） |

关键校验和：
- `protocol.json` sha256 = `1e6613ffb39a9f5a299374f3c5c6bcffe3b74abfcdd8b793e9798ed481763e93`
- `parents.json` sha256 = `7b3a079b6f0066af89a3855906c591d97613087b1039bdce6d070c6cfed734ed`

## 2. 为什么无法执行任务一

任务一要求“复现 128 px 残差并修到 <1.0 px”。但产生该残差的 `fixture_observation.py` **在 fedora 与 V100 上都不存在**，因此：

- 无法运行它复现 `ValueError: Fixture marker corner residual 128.07 px`；
- 无法读取它所用的内参/外参/坐标约定；
- 磁盘上也没有 fixture 渲染图像或俯视相机定义可供独立复测。

补充事实（静态核查，非结论）：
- `protocol.json.camera_calibration` **没有任何内参**（无 `fx/fy/cx/cy`，无 `fovy`），只有 `tag_id=3 / tag_side_m=0.036 / DICT_4X4_50 / 640×480 / nominal_lookat_m / distance_m=0.46`。因此“640×480 与 FOV/焦距是否自洽”这一项在现有协议上**无法评估**。
- DexBioLab 的 MJCF 中只有 `wrist_cam`，**没有俯视相机**；该 fixture 相机应是脚本内动态创建，其内参随缺失脚本一起消失。

因此任务一的残差“前后数值”只能记为未知，**不编造**。

## 3. 任务二状态

未执行。原因同上：`run_branches.py` 不存在；`protocol.json` 中 C 分支依赖的任务一观测链路不可信。按协议“C 若测量无效必须记 unknown”，本应如此记录，但由于脚本缺失，连 unknown 结果也无法产出。

`parents.json` 显示 lane 0–15 全部存在且 `hand_tube_pairs>0`；按 `validation_parent` 规则，**最低可用 lane 应为 0（`parent-00.pt`）**，但该选择未实际运行，仅作待办记录。

## 4. 本次改动

- **未修改** `protocol.json`（含 `camera_calibration` 段），未改任何阈值、策略、horizon。
- 未启动任何 GPU 作业。
- 仅新增本 README 与 `smoke-results.json`（全 null）。

## 5. 协议回顾（来自唯一权威副本）

冻结决策（未改动）：
- 父状态：native 首个张开指令前、最后完成的控制边界，且闭合抓持、有 LIFT 证据、边界处 hand–tube 对数非零。
- B：首个张开掌位 + 最后闭合指位保持 12 步，再接原后缀。
- C：俯视 RGB ArUco + 编码器 FK + 名义 tube-to-palm 抓持变换；只修 XY 与摆角，掌 Z 固定；8 步斜坡 + 4 步保持；不使用管架/试管真值位姿。
- 评分窗 64 控制步 + 1.0 s；槽位轮换 `(slot+parent_lane+gpu) % 4`。
- P2 阈值：横向 2.0 mm、轴向 1.0 mm、倾角 2.0°、漂移 1.0 mm、窗 1.0 s。

## 6. 未知项 / 恢复所需输入

1. `fixture_observation.py` 与 `run_branches.py` 的源码（或含它们的仓库工作副本）。
2. 该 fixture 的俯视 RGB 图像或可复现的渲染入口。
3. fixture 相机的内参来源（`camera_calibration` 段缺失 `fx/fy/cx/cy/fovy`）。
4. 任务描述称 18 个父状态，实际 16 个：需确认是描述错误还是父状态采集不全。

在拿到 1–3 之前，任何“残差已降到 X px”“四支冒烟已通过”的说法都不可验证。
