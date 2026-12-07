# 上游调研与「不换基底」决定

- 日期：2026-12-07
- 结论：**不换上游**，继续基于 DexBioLab；补一层 conformance 测试；把 LabDex 列入相关工作
- 触发原因：连续多轮实验反复被坐标系/单位/约定类 bug 污染，怀疑基底选错

## 当前基底确认

```
git remote : https://github.com/CumulusAlpha/DexBioLab.git
git HEAD   : ecc6eb394f93e8ed718f6b526e5f261702e488f8   ("add hugging face datasets")
论文       : Benchmarking Dexterous Manipulation with Dynamic Experimental Phenomena
             in Realistic Laboratories (arXiv 2610.13643)
```

**不是 DexAutoBio+。** 本地全仓 `grep -ri dexautobio` 零命中。
若记忆中另有仓库，需重新确认——当前跑的所有结果都基于 DexBioLab。

## 候选上游盘点（2026-12-07 查证）

| 上游 | XHand | 试管-管架任务 | GPU 并行 | 判定 |
|---|---|---|---|---|
| **DexBioLab**（现用） | ✅ | ✅ | ✅ mjlab + mujoco_warp | — |
| LabDex（Zhipeng-Tang/LabDex） | ✅ Franka FR3 + XHand | ✅ 含 insertion | 未知 | ❌ 仓库仅 docs（HTML/CSS），代码 "Coming Soon" |
| DexGen（lixiaolong04/rotate_dexgen） | ✅ 有资产与 `README_xhand.md` | ❌ 手中旋转 | ✅ | ⚠️ 任务不对，可借资产 |
| ManiSkill 3 | ❌ Allegro / Inspire / Ability / D'Claw | ❌ | ✅ SAPIEN | ❌ 需换手 |
| RoboTwin 2.0 | ❌ 平行夹爪 | ❌ | ✅ | ❌ |
| Isaac Lab | ❌ | ❌ | ✅ | ❌ |
| BEHAVIOR-1K | ❌ | ❌ | ✅ | ❌ |

### 为什么换不了

本实验同时要求四件事：

1. **XHand 资产**（12 自由度，`robot/xhand:*` 碰撞体命名被 `SubstepCapture` 硬依赖）
2. **试管-管架任务**（`centrifuge_10slot` 的 10 个孔位与 `seat_z=-24mm` / `entry_z=+30mm` 几何）
3. **脚本策略产出的父状态**（`nominal_tape.npz` 来自上游 `xhand_tube_insert.py` 的阶段化脚本策略）
4. **GPU 并行 + 亚步接触采集**（16 world 同进程，每控制步 25 子步）

只有 DexBioLab 同时满足。换任何一家都等于换手、换任务、换策略、重采父状态——实验从头再来。

### 更关键：换上游不解决痛点

2026-12-07 定位的 8 个 bug **全部在我们自己写的模块里**（见 `AUDIT-20261207-measurement-bugs.md`）。
上游本来就不提供分支重放设施——ManiSkill 也只有 `get_state_dict/set_state_dict`，
而我们的 `restore_boundary` 已等价且验证到 5e-6 观测误差。

**换上游 = 丢掉任务与 16 个父状态，同时保留同样的 harness 问题。**

## 必须处理的相关工作：LabDex

- 标题：*LabDex: A Hierarchical Benchmark for Dexterous Manipulation in Laboratories*
- 单位：中国科学技术大学 + 香港中文大学 + 科大讯飞
- 首次提交 2026-08-18，代码未放出

与我们的重合点：

| 维度 | LabDex | 我们 |
|---|---|---|
| 具身 | Franka Research 3 + XHand | 同 |
| 领域 | 化学实验室器皿操作 | 同 |
| 任务分解 | Atomic / Compositional / Long-Horizon 三层 | 阶段边界 + 动作分支 |
| 原子技能 | 含 insertion | 试管插入管架 |
| 平台 | 真机 + 仿真 | 目前仅仿真，真机待硬件 |

**这是最近的邻居，且发表在先。** 审稿人必然追问关系。我们的区分点：

> LabDex 提供**数据集与分层评测**，评的是「给定示范，策略能不能学」。
> 我们提供**零人工示范下的动作分支重放机制**，问的是「一次失败之后，系统怎么自己找出成功条件」。

这个区分站得住，但必须写进相关工作，并建议把它的 atomic skill 定义作为我们动作分解的外部对照。

## 决定与后续

1. **不换上游**，继续 DexBioLab（理由如上，且已无现成可选）
2. **补 `conformance.py`**：把测量层钉成断言，每次改代码先跑（见 AUDIT 文件末尾的清单）
3. **借 DexGen 的 XHand 资产做交叉核对**：若 MJCF 与我们一致，佐证资产未被改坏；若不一致，查是谁的错
4. **LabDex 列入相关工作**，明确差异
5. 之后回到 E4（张开斜坡）

---

# 追加：导师要求对齐 AutoBio+（= DexBioLab）

导师明确要求对齐 DexBioLab，理由是它具备 GPU 加速。本条比前面的「不换上游」调研优先级更高，
且调研结论与之相容：DexBioLab 正是唯一满足全部依赖的上游。

## 导师要求是可核验的

| 需求 | DexBioLab 现状 |
|---|---|
| GPU 加速 | `mjlab>=1.2.0` + `mujoco-warp`（`thirdparty/mujoco_warp`，editable 安装） |
| 实验室任务 | 15 个已注册任务，见 `src/tasks/config/` |
| 具身覆盖 | 四类：`xhand_*`（灵巧手）/ `shadow_*`（ShadowHand）/ `wuji_*` / `aloha_*` |
| 官方成功判据 | 每个任务自带 `TerminationTermCfg`，可引用、可复现 |

任务清单（`src/tasks/config/`）：

```
xhand_tube_insert          xhand_bunsen_manipulate       xhand_mixerpanel_manipulate
xhand_thermalcycler_close  xhand_thermalcycler_open
shadow_tube_insert         shadow_tube_rotate            shadow_centrifuge_insert
shadow_pipette_insert      shadow_pipette_manipulate
wuji_centrifuge_close      wuji_heating_plate_rotate     wuji_tweezers_manipulate
aloha_screw_tighten
```

**更正（同日）**：`wuji_*` 不是平行夹爪族，而是**五指灵巧手**。
`assets/mjcf/hand/wuji_right.xml` 为 5 指 × 4 关节 = 20 个手指关节（21 joints 总数）。

DexBioLab 的三种手：

| 手 | joints | 类型 | 任务 |
|---|---|---|---|
| `xhand_right` | 13 | 灵巧手（12 DOF + 耦合） | `xhand_tube_insert`、bunsen、mixerpanel、thermalcycler ×2 |
| `wuji_right` | 21 | 五指灵巧手（5×4） | `wuji_centrifuge_close`、heating_plate_rotate、tweezers_manipulate |
| `shadow_left` | 45 | ShadowHand（左手） | `shadow_tube_insert`、tube_rotate、centrifuge_insert、pipette ×2 |

**第二次更正（同日，前一条写错了）**：DexBioLab **有**平行夹爪，是 ALOHA。

证据：

```
src/tasks/config/aloha_screw_tighten/env_cfgs.py:91
    "aloha_1/rightfinger", "aloha_1/leftfinger",
    "aloha_2/rightfinger", "aloha_2/leftfinger",
assets/mjcf/robot/aloha_left.xml
    joint: left/left_finger, left/right_finger     两根对开指
    geom : leftfinger z=0.060 / rightfinger z=0.0597
```

ALOHA 为双臂 + 平行夹爪，每侧一个夹爪（`aloha_1`/`aloha_2`），19 个关节含 2 个夹爪开度关节。

另：`assets/mjcf/robot/2f85.xml`（Robotiq 2F-85）也在仓库里，
但 `grep -rln 2f85 src/ scripts/` 零命中 —— **有资产、无任务**。

另：`wuji_right.xml` 头部只有 `<mujoco model="wujihand-right">`，
**没有 license / 厂商 / 来源说明**。若要把它作为第二具身引用，来源需先查证。

## 三条可行路径对照

任务用哪个机器人，见 `grep -ho "from assets.mjcf.robot.[a-z_0-9]*" src/tasks/config/*/env_cfgs.py`。

| 路径 | 现有任务 | 末端执行器 | 与主稿 7D 参数的关系 | 工作量 |
|---|---|---|---|---|
| **A. ALOHA** | `aloha_screw_tighten`（拧螺丝，双臂） | 平行夹爪（`left_finger`/`right_finger`） | `w_grip` 直接对应夹爪开度关节，语义连续 | 需在 ALOHA 上重建试管-管架场景；双臂改单臂；演示与父状态重采 |
| **B. UR5e + 2F-85** | 无（`2f85.xml` 闲置） | Robotiq 2F-85，与主稿 AutoBio **完全同构** | 7D 参数可原样沿用 | 需自建任务、拼 MJCF、写策略；但资产与几何都在 |
| **C. XHand** | `xhand_tube_insert`（试管插入，现成） | 灵巧手 12 DOF | `w_grip` 无直接对应，需改写为抓持构型 | 实验线已跑通，官方判据下 E 臂 64/64 |

取舍：

- 选 **A**：最省「参数语义重写」的力气，但要重建场景，且双臂问题未解
- 选 **B**：主稿 7D 参数与 12 layout 结论**可能可以直接平移**，代价是自建任务
- 选 **C**：现成任务 + 已有结果，但参数空间要重写，且与主稿构型差异最大

**尚未查证**：`centrifuge_10slot` 管架能否在 ALOHA / 2F-85 构型下直接复用（夹爪行程 0.056 m，
试管外径 26 mm，抓取几何是否可行未验证）。

## 与主稿（AutoBio）的关系

- 主稿 `paper/latex_v3/main.tex` 的实验基底是 **AutoBio**（`lan2025autobio`，UR5e + Robotiq 2F-85，2×5 管架，验收 < 15 mm）
- DexBioLab 的代码与文档里**没有引用 AutoBio**（grep 零命中）
- 两者是同一领域（数字生物实验室）的不同上游，不能假设前者的结论可平移到后者

**因此「对齐 DexBioLab」不是换个后端，而是换任务、换具身、换判据，实验需重做。**

## 对齐后必须首先确定的三件事

1. **主指标换成官方 `check_success`**（横向 15 mm + 轴向 5–7 mm），不再用自定的 P2
2. **判据口径统一**：P2（横向 2 mm / 倾角 2° / 漂移 1 mm）只能作为次级严格审计，
   并须报告它与官方口径的通过率差
3. **具身选择**：XHand 灵巧手（现在的实验线）或 Wuji 平行夹爪（更接近主稿 AutoBio）
