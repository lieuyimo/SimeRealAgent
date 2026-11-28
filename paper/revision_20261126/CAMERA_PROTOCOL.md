# 真实桌面摄像头标定协议（按 camera/sim 审计与 2nd-round 审稿修订）

对应新稿 `sections/rev_05_calibration.tex`。目标是回答两个问题：
RQ1 两个高度估计器相对独立游标卡尺预标定目标环的 bias/MAE/RMSE；RQ2 低 PnP 是否可能与高高度误差共存。

## 1. 装置与独立真值（预标定目标环 + 盲测卡尺查表）

- 桌面摄像头（优先 1280×720；记录处理分辨率）、三脚架/夹具、按 100% 打印的 A4 ArUco 板（`web/webar_pilot/calibration_sheet_a4.svg`）、空 50 mL 离心管、管架、**游标卡尺**、刚性毫米标尺、**9 mm 校准刚性垫块（用于正对照偏移）**。
- **消除同步读尺歧义的预标定环方案**：
  1. 在空 50 mL 离心管外壁沿周向预标 5 道高对比度目标环（`ring_1`–`ring_5`），名义高度分别为 **70, 82, 95, 107, 115 mm**（均低于实测管帽顶约 119.65 mm；若测更高目标需换更高试管）。
  2. 采集前，由**第二名实验者**使用游标卡尺（并以刚性毫米标尺复核）独立测量每道目标环距管底基准面的真实垂直高度 `h_true_mm`，记录为按 `ring_id` 索引的**盲测参考查表**（`ring_reference.json`）。真值绝不取自系统估计或仿真圆柱模型。
  3. 采集过程中，操作者在遮蔽系统高度估计且不知晓卡尺精确读数的前提下，依次在相机画面中点击每道目标环，采集端记录点击像素坐标、检测到的 ArUco 角点、相机位姿及 `ring_id`。
  4. 离线分析脚本将**同一像素点击**同时输入平面射线与圆柱感知估计器得到 `h_planar` 与 `h_cylinder`，再按 `ring_id` 与盲测卡尺真值 `h_true` 配对计算误差。
- 点击必须在管内：`0 <= click_height <= measured_tube_top`；无限圆柱交点不能接受管外点击。
- 记录实测管半径、管顶、板边长/缩放、相机内参/畸变；不要用硬编码 14.0 mm / 24.0 mm 作为唯一来源。

## 2. 相机标定

1. 用棋盘格或多视角 ArUco 标定内参 `fx,fy,cx,cy` 与 `k1,k2,p1,p2,k3`，保存 `calibration_id` 与哈希；采集分辨率必须与标定一致。
2. PnP 使用标定后的 `K` 与畸变（或先去畸变角点）；不要用 FOV 推导 `fx=fy` 作为唯一内参。
3. 至少 3 个 marker 可见：2 个参与拟合，1 个 holdout；报告 holdout `rms_px`。少于 3 个的记录进入失败日志，不进入成功测量。
4. 页面在**点击时**计算 PnP 与两个高度估计；保存同帧点击、角点、位姿、两个估计、标尺读数。

## 3. 设计

| 因子 | 水平 |
|---|---|
| 俯仰角 | 20°, 35°, 50° |
| 距离 | 40, 60 cm |
| 板-管偏移 | 0, +9 mm（低 PnP/高误差物理正对照：在管架与定位止挡间插入校准的 9 mm 刚性垫块，使管架相对静止的 A4 ArUco 板产生已知 9 mm 平移，同时保持 ArUco 板自身 PnP 重投影误差不变；记录平移轴向与符号） |
| 预标定目标环 | `ring_1`–`ring_5`（名义 70, 82, 95, 107, 115 mm，卡尺实测盲查表） |
| 重复 | 2 个 session |

- 12 个 elevation×distance×offset 单元 × 5 个预标定目标环 × 2 session = **120 次测量**。
- 只做 1 个 session = **60 次**，属描述性单次采集，不能估计 session 方差；正文必须写清。
- 同一像素点击离线喂给 planar 与 cylinder 两个估计器，并与盲测卡尺真值表按 `ring_id` 配对；不要分两次采集。

## 4. 采集与元数据

```bash
PYTHONPATH=src third_party/.venv_autobio/bin/python scripts/serve_webar_pilot.py --open
```

每次保存需要：
- `capture_id`、`timestamp`、`source_backend="camera_oblique"`、`is_live_webcam=true`；
- `view_tag`（如 `elev_20`）、`elev_deg`（实测/名义值，不只用 PnP 推导）、`distance_cm`、`offset_mm`；
- `session_id`、`layout_id`、`ring_id`（`ring_1`–`ring_5`）、`target_id`、`target_height_mm`、`tube_radius_mm`、`tube_top_mm`、`board_scale`、`calibration_id`、`offset_axis_sign`；
- `click_px`、`frame_size_px`、`fovy_deg`、`markers`、`pnp_reproj_err_px`、`holdout_marker.rms_px`；
- `h_true_mm`（离线按 `ring_id` 从第二实验者的盲测卡尺查表合并）、`planar_mm`、`cylinder_mm`。

若采集页面不直接写上述字段，用 **sidecar JSON**（键为 `capture_id`）补齐；分析器会合并。失败尝试单独写 `camera_oblique_failed_attempts.jsonl`，记录 `failure_reason`、`marker_id_count`、`view_tag`。

## 5. 分析

```bash
third_party/.venv_autobio/bin/python /tmp/webar_revision/analysis/analyze_camera_paired.py \
  --input <dir>/camera_oblique_trials.jsonl \
  --meta <dir>/layout_meta.json \
  --failed <dir>/camera_oblique_failed_attempts.jsonl \
  --out <dir>/camera_paired_analysis.json
```

报告：
- 每个估计器的 n、bias、MAE、MAE 95% CI（bootstrap）、RMSE、median、p95、max、>2.5 mm 计数；
- 配对差 `d = |e_planar| - |e_cylinder|` 的均值、95% CI、Wilcoxon p、planar/cylinder 更差计数；
- 按 elevation/distance/offset/target/session 分层；
- 与 holdout `rms_px`（优先）或 PnP 误差的 Spearman/Pearson；低 PnP（≤2 px）但误差 >2.5 mm 的尾部；
- 失败分母：`attempted = measured + failures`、检测成功率、失败原因。

**统计模型**：配对差 `d_c = |e_planar,c| - |e_cylinder,c|`，固定效应 elevation/distance/offset/target，session 作为固定或随机效应（2 个 session 时随机效应很弱，优先固定）；因为每个点击是配对单位，不需要再加 click 随机截距。若只做描述性 60 次，只报告均值/CI，不做确认性检验。

## 6. 与仿真 bench 的对照

仿真侧 240 次投影（planar 7.69 mm、cylinder-aware 2.55 mm）与真实侧的角度/高度/分辨率不完全匹配。默认**描述性对照**；若要做 TOST，必须先匹配条件、预注册 margin 并给功效，否则不要写“等价”。

## 7. 验收清单

- [ ] 标定文件 `K`/畸变 + `calibration_id`；分辨率一致。
- [ ] 每次点击 ≥3 markers（2 fit + 1 holdout）。
- [ ] 管壁预标 5 道高对比度目标环（`ring_1`–`ring_5`），由第二名实验者卡尺独立实测并生成盲测查表；`h_true_mm` 不来自系统/仿真。
- [ ] 9 mm 刚性垫块正对照偏移已记录平移轴向与符号（保持 A4 ArUco 板静止）。
- [ ] 高度 ≤ 实测管顶；点击在管内。
- [ ] 120 次（或 60 次描述性）覆盖 3 个俯仰角、2 距离、2 偏移。
- [ ] 失败日志完整，报告 `attempted` 分母。
- [ ] 同一像素两个估计器离线与卡尺真值表配对。
- [ ] 结果填入 `tab:calibration_results`：两估计器 + 配对差。
- [ ] 原始 JSONL、sidecar、盲测卡尺查表、标定参数、脚本版本进补充材料。

## 8. 常见坑

- 边点击屏幕边肉眼读旁侧标尺会产生视差与锚定歧义：必须采用“管壁预标高对比度目标环 + 第二实验者提前卡尺盲测查表 + 操作者盲测点击”的解耦流程。
- 点击在管外仍被无限圆柱接受：服务端/分析器都要拒绝。
- 管高 125 mm 超过管帽顶：改用 115 mm 或更高试管。
- 单 marker 或全 marker 拟合后报同一个残差：至少留一个 holdout。
- 失败被静默丢弃：分母会虚高。
- 把 session 当随机效应但只有 2 个水平：优先固定效应，或明确这是描述性。

## 9. 只有手机/电脑时怎么做

- **摄像头**：优先笔记本摄像头；要更高分辨率就把手机当 USB 摄像头（DroidCam/Iriun）。不要用手机浏览器直接开 `http://<laptop-ip>` 的页面——`getUserMedia` 在非 HTTPS 的非 localhost 页面会被浏览器拦截。
- **打印**：`web/webar_pilot/calibration_sheet_a4.svg` 按 A4、100%、关闭 Fit-to-Page 打印；核对 20 mm 格、24 mm ArUco。没有打印机就去打印店。
- **试管/管架/目标环**：50 mL 离心管 + 任意孔架（没有管架用纸盒打孔），用黑色细胶带或记号笔在外壁预标 5 道高对比度目标环，由游标卡尺或刚性钢尺实测每环距管底高度；9 mm 正对照偏移可用 9 mm 刚性垫块（或叠放厚卡片经卡尺实测至 9.0 mm）平移管架而保持 A4 板不动。试管直径/高度与 AutoBio 不同时，必须在备注写清，分析时不能直接和仿真几何等价。
- **标尺**：钢尺最好；没有就打印一条 100 mm 刻度纸，贴在管架旁。
- **内参**：当前采集页用 FOV 推导 `fx=fy`，没有畸变模型。A4 板上自带 8×6 棋盘格，可用 OpenCV 标定；本机 AutoBio venv 没有 `cv2`，需要单独 `pip install opencv-python-headless` 或接受 FOV 近似并在论文中写明。
- **最小可行**：先用 1 个俯仰角、1 个距离、5 个高度、10 次点击跑通流程；再扩到 3×2×2×5。
