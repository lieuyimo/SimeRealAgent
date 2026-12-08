# 母文（DexBioLab / AutoBio+）复现边界

- 日期：2026-12-07
- 目的：明确「母文复现到什么程度」，以及哪些数字是我们跑的、哪些只能引用
- 关联：`UPSTREAM-survey-20261207.md`（上游调研）、`AUDIT-20261207-measurement-bugs.md`（测量层审计）

## 一、母文身份

```
标题：DexBioLab: Benchmarking Dexterous Manipulation with Dynamic Experimental
      Phenomena in Realistic Laboratories
arXiv：2610.13643（v1 2026-10-09，v4 2026-10-16）
作者单位：上海人工智能实验室 / 中国科学技术大学 / 上海交通大学 / 南加州大学
GitHub：github.com/CumulusAlpha/DexBioLab
数据集：HF autobioplus/DexBioLab（13 个任务）、22364yiqun/DexBioLab
模型：无（autobioplus 组织 models: 无）
```

**「AutoBio+」是母文自己使用的名字**。摘要原文：

> Real-world experiments further demonstrate a reduced sim-to-real gap, supporting the validity of **AutoBio+** for realistic manipulation evaluation.

### 与 AutoBio 的关系（母文 TABLE I + Sec IV-A）

- TABLE I 把 **AutoBio** 作为对照基准之一（"Biolab ✓ / Dexterous ✓ / Realistic ✓ / Parallelization ✗"）
- Sec IV-A 原文：*"Some of the tasks are adapted from **AutoBio** and redesigned for dexterous hands."*

所以 **AutoBio → AutoBio+/DexBioLab 是演进关系**：同一实验室领域，从平行夹爪扩展到四种灵巧具身，并补上并行化与高斯渲染。导师说「对齐 AutoBio+（DexBioLab）」在母文里是自洽的。

## 二、母文的四条贡献（原文措辞）

1. **Multi-Embodiment Benchmark for Dexterous Laboratory Manipulation** — 14 个任务、4 种具身，覆盖四类能力
2. **Dynamic Experimental Phenomena** — 可控火焰、蒸汽、气泡，制造随时间变化的视觉条件
3. **Photorealistic Hybrid Rendering** — MuJoCo 前景 + 6 个真实实验室场景重建的高斯泼溅背景
4. **Parallel Data Generation and Evaluation** — 基于 mjlab 的 PFSM（Parallel Finite-State Machine）、批量渲染、解耦轨迹回放

四类任务能力（Sec IV-A）：

| 能力类别 | 定义 |
|---|---|
| Functional Tool Use | 要用工具的功能，不只是抓起来搬走 |
| Precision Manipulation | 接触密集，需要精确手指协同 |
| Language-Conditioned Visual Grounding | 把语言指令对应到当前观测里的空间实体（如"第 2 行第 3 列"） |
| Instrument Operation | 操作仪器（铰链盖、旋钮等） |

## 三、母文评测协议（Table II 的真实结构）

```
12 个代表任务 × 4 个策略（DP / π0.5 / GR00T-N1.7 / Fast-WAM）
每格：3 个 seed × 100 rollouts = 300 rollouts，报 mean ± SEM
所有任务用二值奖励，仅 Operate Mixer Panel 用进度奖励
```

Table II 抄录（%，mean ± SEM）：

| 类别 | 任务 | DP | π0.5 | GR00T-N1.7 | Fast-WAM |
|---|---|---|---|---|---|
| Functional Tool Use | Aspirate with Pipette (Shadow) | 0.3±0.3 | 0.0±0.0 | 1.0±0.0 | **4.7±1.5** |
| | Manipulate Tweezers (Wuji) | 0.7±0.3 | **6.7±2.0** | 4.0±1.7 | 1.0±0.6 |
| Precision Manipulation | Tighten Tube Cap (Aloha) | 0.0±0.0 | **0.7±0.7** | 0.0±0.0 | 0.0±0.0 |
| | Attach Pipette Tip (Shadow) | 5.0±1.2 | 12.0±0.0 | 2.7±0.7 | **20.7±1.8** |
| Language-Conditioned Visual Grounding | Load Centrifuge (Shadow) | 0.0±0.0 | **1.0±0.6** | 0.3±0.3 | 0.7±0.3 |
| | **Transfer Tube (Shadow)** | 2.7±0.9 | 1.3±0.3 | **12.0±1.5** | 0.0±0.0 |
| | Operate Mixer Panel (XHand) | 0.0±0.0 | 5.5±2.0 | **5.7±1.4** | 0.0±0.0 |
| Instrument Operation | Ignite Bunsen Burner (XHand) | 60.7±5.4 | **77.7±4.8** | 40.0±7.4 | 23.3±3.7 |
| | Close Centrifuge Lid (Wuji) | 30.0±0.6 | 81.7±1.2 | **100.0±0.0** | 43.3±29.7 |
| | Heat & Stir Agar Solution (Wuji) | 1.7±0.7 | **7.3±1.8** | **7.3±2.9** | 2.3±0.9 |
| | Close Thermal Cycler Lid (XHand) | 87.0±1.0 | 5.3±0.9 | 49.7±0.7 | **99.7±0.3** |
| | Open Thermal Cycler Lid (XHand) | 14.3±2.2 | **56.7±1.2** | 18.0±4.0 | 5.7±3.7 |

**关键读数：试管任务（Transfer Tube, Shadow）最强策略只有 12.0%，π0.5 仅 1.3%。**
语言条件视觉 grounding 这一类整体很低，母文自己的 Discussion 也承认"none of the tasks is solved reliably"。

## 四、我们跑的任务在母文里的位置

**`XHand-Tube-Insert` 不在 Table II 的 12 个任务里。**

| 证据 | 结论 |
|---|---|
| `src/tasks/config/` 有 14 个任务目录 | Code 里有这个任务 |
| Table II 只评 12 个，试管任务用的是 **Shadow** 版本 | XHand 版试管任务未被评测 |
| HF 发布 13 个数据集，`ABPP-XHand-Tube-Insert` **不在其中** | 演示数据也没发布 |

**即：Code 有、论文未评、数据未发布——这是第 14 个任务里唯一三者都缺的那个。**

后果：
- 我们无法对任何论文数字
- 我们的结果不能叫"复现"，只能叫"母文未评任务上的新实验"

### 发布数据集与 Table II 的对照（已用 `meta/tasks.parquet` 的 `task` 字段坐实）

下载每个目录的 `meta/tasks.parquet` 读 `__index_level_0__` 字段，逐条核对如下：

| 发布的 HF 目录 | `task` 字段原文（截断） | Table II 里的任务名 | 状态 |
|---|---|---|---|
| ABPP-Shadow-Pipette-Insert | "Attach the pipette tip with the Shadow hand." | Attach Pipette Tip (Shadow) | ✅ 坐实 |
| ABPP-Shadow-Pipette-Manipulate | "Pick up the pipette and move it directly above the cryovial to perform the pipetting operation." | Aspirate with Pipette (Shadow) | ✅ 坐实 |
| ABPP-Shadow-Centrifuge-Insert | "Insert the tube into the centrifuge slot symmetrically opposite the already placed tube…" | Load Centrifuge (Shadow) | ✅ 坐实 |
| ABPP-Shadow-Tube-Insert | "Insert the tube into rack row R, column C with the Shadow hand."（10 个目标） | Transfer Tube (Shadow) | ✅ 坐实 |
| ABPP-Shadow-Tube-Rotate | "dual-Shadow unscrewing centrifuge tube cap: one stabilizes tube while the other twists cap" | — | ✅ 确认 Table II 无此项 |
| ABPP-Wuji-Tweezers-Manipulate | "Pick up the tweezers, move them to the cryovial, grasp it with the tweezers…" | Manipulate Tweezers (Wuji) | ✅ 坐实 |
| ABPP-Wuji-Centrifuge-Close | "Close the centrifuge lid with the Wuji hand." | Close Centrifuge Lid (Wuji) | ✅ 坐实 |
| ABPP-Wuji-HeatingPlate-Rotate | "Place the beaker on the heating plate, turn the knob on, then return the knob to its home position with the Wuji hand." | Heat & Stir Agar Solution (Wuji) | ⚠️ 措辞是"放烧杯+拧旋钮"，与"Heat & Stir"语义最接近，但**引脚未逐字对应** |
| ABPP-Aloha-Screw-Tighten | "dual-Aloha arms screwing on centrifuge tube cap: one grasp the tube from the rack and then grips tube while the other twists cap" | Tighten Tube Cap (Aloha) | ✅ 坐实 |
| ABPP-XHand-MixerPanel-Manipulate | "Set the mixer to 75 seconds, 23 degrees Celsius, and 1000 RPM with the XHand." | Operate Mixer Panel (XHand) | ✅ 坐实 |
| ABPP-XHand-Bunsen-Manipulate | "Rotate the Bunsen burner's silver ring to turn it on, then rotate the yellow ring to increase the flame…" | Ignite Bunsen Burner (XHand) | ✅ 坐实 |
| ABPP-XHand-ThermalCycler-Close | "Close the thermal cycler with the XHand." | Close Thermal Cycler Lid (XHand) | ✅ 坐实 |
| ABPP-XHand-ThermalCycler-Open | "Open the thermal cycler with the XHand." | Open Thermal Cycler Lid (XHand) | ✅ 坐实 |
| **ABPP-XHand-Tube-Insert** | — | — | ❌ **HTTP 404，目录不存在** |

三条重要更正（相对本文档上一版的推测）：

1. **两个 Pipette 任务的对应关系反了**：`Pipette-Insert` 是 "Attach the pipette tip"（= Attach Pipette Tip），
   `Pipette-Manipulate` 才是 "perform the pipetting operation"（= Aspirate with Pipette），不是按目录名的 insert/manipulate 字面猜。
2. **`ABPP-Shadow-Tube-Rotate` 确认不在 Table II**：它是双臂拧下管盖（unscrewing），
   而 Table II 的 Precision Manipulation 只有 Aloha 的双臂拧上管盖（Tighten Tube Cap）。
   13 个发布目录 = Table II 的 12 个任务 + 这 1 个未评任务。
3. **`XHand-Tube-Insert` 数据集 404 确认不存在**，不是"漏看"。

## 五、我们已经原样复现的部分（带数字）

| 步骤 | 官方命令 | 结果 |
|---|---|---|
| 环境 | `git rev-parse --short HEAD` | `ecc6eb3`，源码未改（仅两个未跟踪的 `egg-info`） |
| 场景资产 | `assets/scenes/download_scenes.sh` | 7 个 PLY 共 465 MB，md5 与本机副本一致 |
| 3. `play.py` | `uv run python scripts/play.py XHand-Tube-Insert --viewer viser` | Viser 监听 `*:8080`；`gs_front_cam_rgb`/`gs_wrist_cam_rgb` (480,640,3) 生效 |
| 4. `collect.py` | `--num-envs 256 --num-episodes 100` | 保存 100 + 丢弃 116（全为成功、配额溢出），**time_out 0**，zarr 2.3 GB |
| 5. `render_lerobot.py` | `--input-zarr … --format openpi --num-envs 256 --width 224 --height 224` | 100 episode / **36,753 帧** / 30 fps / 224×224 / 228 MB |

### 只有跑官方入口才会暴露的两个协议细节

1. **collect 按目标孔配额配平采样**（`goal=[0,0]` 12 个、`goal=[1,1]` 9 个…），
   进度条显示的是"已保存/配额"，不是成功率。216 次尝试全成功、0 超时。
2. **render_lerobot 对每个 episode 加相机域随机化**：
   `Camera domain randomization: per-episode rotation=(1.0, 5.0) degrees, seed=…`
   README 完全没写。

### 环境上必须打的两个补丁（不改上游源码）

| 问题 | 原因 | 处置 |
|---|---|---|
| `RuntimeError: Ninja is required to load C++ extensions` | venv 里只有 `ninja_syntax.py`（纯 Python 模块），无 ninja 二进制；且 venv 无 `pip` | `uv pip install --python $WEBAR_DEXBIO_PYTHON --reinstall ninja` → 1.13.2 带二进制，并把 venv `bin` 加进 PATH |
| `FileNotFoundError: assets/scenes/lab2.ply` | 3DGS 场景未随仓库发布，需从 Google Drive 下载；V100 连不上 drive.google.com | 本机 `uvx gdown` 下载 7 个 PLY，rsync 到 V100 |

gsplat 的 CUDA 扩展在 sm_70 上**现场 JIT 编译成功**。

## 六、为什么不重新训练

三条互证的理由：

1. **Table II 的复现成本 = 4 策略 × 12 任务 = 48 次训练**，不是"复现"，是重做一个 benchmark
2. **我们跑的任务不在 Table II**，训出来也没有对标数字
3. **没有官方 checkpoint**（`autobioplus` 零模型）。从 `lerobot/pi05_base`（14.47 GB）自训，得到的只能是"我们的数"，论文里只能写 `we retrained`，不能写 `reproduced`

补充约束（V100 硬件）：
- `dexbiolab_configs.py:698` 默认 `pytorch_training_precision: "bfloat16"`
- **V100 是 sm_70，不支持原生 bf16** → 只能 fp32 → 权重 ~29 GB + Adam 状态 ~87 GB → 必须 FSDP 切 4 卡
- 训练配置：`batch_size 32`、`single_arm_steps 30000`、`save_interval 10000`
- V100 连不上 HF，14.47 GB 权重需经本机中转
  - **2026-12-08 更正**：本机→V100 有局域网直连 `192.168.8.137`，实测 **16.5 MB/s**（不是 108 KB/s）
  - 14.47 GB 约 **15 分钟**，不再是 37 小时

**估计：传权重 ~1.5 天 + 训练（fp32, 30k 步）~2–4 天 = 3.5–5.5 天**，且结果不可与论文比较。

## 七、论文里怎么写（三段分离）

1. **我们复现的**：环境（`ecc6eb3`）+ 3DGS 场景 + 数据链路（collect 216/216、36753 帧）+ 官方判据原文 + 官方诊断字段
2. **我们引用的**：Table II 的分数，`\citep{wu2026dexbiolab}`，明确标注"引自原文，未复现"
3. **我们新增的**：`XHand-Tube-Insert`（母文未评任务）上的分支实验，独立标注

**这个区分本身是加分项**——审稿人最反感把引用数字当成自己跑出来的。

## 八、待办

- [ ] 读 `meta/tasks.parquet` 的 `task` 字段，坐实上表三个"推测"映射
- [ ] 核对 `ABPP-Shadow-Tube-Rotate` 为何不在 Table II
- [ ] 母文 TABLE I 里其余 7 个基准（Bi-DexHands、DexVerse、DexJoCo、Chemistry3D、LabUtopia、Labimus、AutoBio）纳入我们自己的相关工作
- [ ] 论文相关工作需补 LabDex（见 `UPSTREAM-survey-20261207.md`）
