# ABPP-Shadow-Centrifuge-Insert 复现卡

- 仓库提交：`8e0ddd88c465fe3dbb01aa08e3f94b35e93d15d0`
- 场景：lab1.ply
- 相机：gs_front_cam_rgb / gs_left_cam_rgb / gs_wrist_cam_rgb（240×320）
- 状态：**完成**（采集回合 + 判定正反例 + 视频）

## 判据

沿 slot 轴度量：radial≤15mm、insertion_depth∈(50,100)mm；非世界 z 窗口

## 实测（同一官方 success term）

见 `grading.json`：

- `positive_*` → **True**
- `neg_radial_20mm` → **False**
- 两个轴向/深度反例 → **False**

## 产物

- `grading.json`：判据参数、目标位姿、四个用例的判定
- `rollout_40steps.mp4` / `frame_gs_front_cam_rgb.png`：40 步视频与首帧
- `video.json`：相机名、帧数、分辨率

## 待补

`scripts/collect.py ABPP-Shadow-Centrifuge-Insert --num-envs 1 --no-balance-goals --num-episodes 1 --seed 0`
