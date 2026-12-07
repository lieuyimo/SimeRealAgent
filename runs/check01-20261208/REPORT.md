# 检查 01 · 12/8 周二 · 锁版本，跑出官方第一帧

- 目标仓库：`AutoBio-Plus/AutoBioPlus-Benchmark`
- 提交：`8e0ddd88c465fe3dbb01aa08e3f94b35e93d15d0`（"first commit", 2026-10-12）
- 执行：V100（aiab-scifn），单卡 `CUDA_VISIBLE_DEVICES=1`
- 状态：**A 项核心交付完成**（三任务注册 + 物理步 + 高斯一帧 + 版本记录）

## 一、交付清单

| 交付 | 状态 | 证据 |
|---|---|---|
| 仓库固定提交 | ✅ | `git rev-parse HEAD` = `8e0ddd88c465fe3dbb01aa08e3f94b35e93d15d0` |
| 三任务注册日志 | ✅ | 14 个 `ABPP-` 任务全部注册，三个关键任务均在 |
| 单卡物理步 | ✅ | 20 步，无异常终止 |
| **高斯第一帧** | ✅ | `frame01.png` 480×640×3 uint8，均值 169.2，非黑图 |
| 版本记录 | ✅ | `versions.tsv`，五件套锁定版本逐项一致 |
| 七个 PLY | ⚠️ **5/7** | lab1–5 已到位；lab6、table 仍在传输 |

## 二、三任务注册（`scripts/list_envs.py` 实测输出）

```
| 1  | ABPP-Aloha-Screw-Tighten         |     | 8  | ABPP-Wuji-HeatingPlate-Rotate    |
| 2  | ABPP-Shadow-Centrifuge-Insert    | ✅  | 9  | ABPP-Wuji-Tweezers-Manipulate    |
| 3  | ABPP-Shadow-Pipette-Insert       |     | 10 | ABPP-XHand-Bunsen-Manipulate     |
| 4  | ABPP-Shadow-Pipette-Manipulate   |     | 11 | ABPP-XHand-MixerPanel-Manipulate |
| 5  | ABPP-Shadow-Tube-Insert          | ✅  | 12 | ABPP-XHand-ThermalCycler-Close   |
| 6  | ABPP-Shadow-Tube-Rotate          |     | 13 | ABPP-XHand-ThermalCycler-Open    |
| 7  | ABPP-Wuji-Centrifuge-Close       |     | 14 | ABPP-XHand-Tube-Insert           | ✅
```

**三个关键任务全部在**：`ABPP-XHand-Tube-Insert`（主实验）、`ABPP-Shadow-Tube-Insert`（外测）、
`ABPP-Shadow-Centrifuge-Insert`（关系探针）。

## 三、官方第一帧（实测数据）

```json
{
  "git": "8e0ddd88c465fe3dbb01aa08e3f94b35e93d15d0",
  "task": "ABPP-XHand-Tube-Insert",
  "num_envs": 1,
  "physics_steps": 20,
  "frame_key": "gs_front_cam_rgb",
  "frame_shape": [480, 640, 3],
  "peak_alloc_MiB": 138.9,
  "peak_reserved_MiB": 154.0,
  "t_setup_and_phys_s": 20.38,
  "t_total_s": 20.38,
  "torch": "2.10.0+cu128"
}
```

- 观测键：`current_qpos`、`gs_front_cam_rgb`、`gs_wrist_cam_rgb`、`pinch_site_pose_w`、
  `slot1_site_pose_w`、`target_tube_pose_w`、`tube_body_pose_w`、`tube_cap_pose_w`
- 两路高斯相机均为 **480×640×3**（`gs_front_cam_rgb` 与 `gs_wrist_cam_rgb`）
- 图像内容：UR5e + XHand、台面两个 2×5 管架、右侧架内一支带橙色盖的试管、高斯背景为真实实验室

**峰值显存 138.9 MiB / 保留 154.0 MiB**，单卡单 world 从建环境到 20 物理步 + 取帧共 **20.4 s**。

## 四、与文档锁定版本的对照

| 组件 | 锁定 | 实测 | |
|---|---|---|---|
| Torch | 2.10.0 | 2.10.0+cu128 | ✅ |
| MuJoCo | 3.6.0 | 3.6.0 | ✅ |
| mjlab | 1.2.0 | 1.2.0 | ✅ |
| mujoco-warp | 3.6.0 | 3.6.0 | ✅ |
| gsplat | 1.5.3 | 1.5.3 | ✅ |
| 驱动 | 未给定 | 580.126.09 | 已记录 |
| 系统 nvcc | 未给定 | **12.9**（torch 编译于 12.8） | ⚠️ 见下 |

**唯一偏差**：系统 `nvcc` 为 12.9，Torch 编译于 CUDA 12.8。本帧的 gsplat CUDA 扩展由 torch
在运行时 JIT 编译，未依赖系统 nvcc 主版本，不影响结果；若后续需手工编译需注意。

## 五、过程中排除的阻塞（对后续检查有用）

| 阻塞 | 现象 | 解决 |
|---|---|---|
| V100 直连 GitHub | `git clone` 两次 GnuTLS recv error (-110) | **本机 clone → tar → rsync → 远端解包**，`git rev-parse` 核实 |
| V100 直连 Google Drive | 无法下 7 个 PLY | 本机已有 `/tmp/scenes/`，rsync 过去（**lab6/table 仍在传**） |
| `uv run python` 超时 | `list_envs.py` 等 120 s 无输出 | 不走 `uv run`（会触发依赖 sync），改用现有 venv 直接执行 |
| `KeyError: 'ABPP-XHand-Tube-Insert'` | `load_env_cfg` 找不到任务 | 必须先 `import src.tasks` 触发注册 |
| `ValueError: too many values to unpack` | `env.step()` 返回非 4 元组 | 改为 `out[0]` / `out[2]` 索引取用 |
| `RuntimeError: Ninja is required` | gsplat JIT 编译 | `export PATH=$(dirname $WEBAR_DEXBIO_PYTHON):$PATH`（venv bin 内有 ninja 二进制） |

## 六、遗留项

1. **lab6.ply（171 MB）与 table.ply（55 MB）仍在传输**——不影响 XHand 主实验（用 lab2），
   但 Shadow 外测（lab3）与关系探针（lab1）所需场景已就位。
2. **`uv sync --frozen` 未执行**，venv 为复用现有 dexbiolab 环境；目标锁定版本五件套已逐项核验一致，
   但 `uv.lock` 与现有 venv 的**逐包**差异未核验。
3. 工程 B 的 AR.js / aiortc 示例与远端视频链路**未开始**（不属于 A 项）。
4. 三任务中仅 `ABPP-XHand-Tube-Insert` 跑了物理步与取帧；另两个任务只验证了注册，
   **未逐个跑通**（检查 02 要求每任务一条完整脚本回合）。

## 七、结论

**A 项「锁版本，跑出官方第一帧」已达成。** 五件套版本与文档锁定完全一致，
高斯渲染在 V100 sm_70 上正常出图（非黑图、显存占用仅 139 MiB），单 world 从零到取帧 20.4 s。

检查 02（12/10）可以在本环境上直接推进：每任务一条完整脚本回合 + 回放 + 视频 + 正反例判定。
