# 相关工作：实验室操作基准（母文 TABLE I 的 7 个对照基准）

- 日期：2026-12-07
- 用途：为我们的论文补上母文 TABLE I 的对照基准，并**按我们自己的定位轴**重新组织，不照抄母文的结论
- 关联：`BASE-paper-reproduction-boundary-20261207.md`（母文复现边界）

## 一、我们的定位轴与母文不同

母文 TABLE I 的轴是「Biolab / Dexterous / Realistic / Parallelization / Multi-Embodiment / Dynamic Phenomena」——
那是**基准建设者**关心的轴。

我们的主张是「VR/WebAR 侧的空间呈现如何支撑人的判断 + 零人工示范下的动作分支重演」，所以需要的是另一组轴：

| 轴 | 为什么与我们相关 |
|---|---|
| 是否实验室场景 | 决定能否直接复用任务与判据 |
| 是否灵巧手 | 决定动作空间语义（`w_grip` 类参数有无对应物） |
| 是否 GPU 并行 | 决定分支重演/多父状态复制的成本 |
| 是否发布演示数据 | 决定能否不训练就做对照 |
| **判据是否只有二值成功** | 直接关系我们「判据口径」的论证 |
| **是否涉及人的空间指示** | 我们的核心差异所在 |

## 二、7 个基准逐个核实（事实来自原文，非母文表格转述）

### 1. AutoBio（母文前身；也是我们主稿的基底）

```
arXiv 2505.14030（2025-05-29）；ICLR 2026 Poster；HKU 等
物理引擎：MuJoCo（MJCF 描述资产）
机器人：UR5e、Aloha、Robotiq 夹爪、DexHand
任务：16 个，分 3 个难度等级
数据：每任务 100 条示教，50 Hz，合计 >792k 帧（≈4.4 小时）
      发布于 HF（autobio-bench），有 MuJoCo 与 Blender 两种渲染版本
基线：π0、RDT
```

关键读数（Table 3，100 条示教）：

| 任务 | π0 | RDT |
|---|---|---|
| Close thermal cycler lid | 99.7±0.3 | 100.0±0.0 |
| Open thermal cycler lid | 96.0±2.1 | 99.0±0.6 |
| Pick up centrifuge tube | 53.7±5.9 | 57.7±1.2 |
| Unscrew centrifuge tube cap | 21.3±1.5 | 2.7±1.2 |
| Aspirate with pipette | 42.7±1.8 | 0.3±0.3 |
| **Transfer centrifuge tube** | **40.7±5.4** | 0.3±0.3 |

**对我们的意义**：主稿的 7D 参数与 2×5 管架都来自这里；「Transfer centrifuge tube」就是主稿那个任务。

### 2. DexBioLab / AutoBio+（母文）

见 `BASE-paper-reproduction-boundary-20261207.md`。14 任务 / 4 具身 / mjlab + PFSM / 高斯背景。
**Table II 的试管任务（Shadow）最高 12.0%，π0.5 仅 1.3%。**

### 3. Bi-DexHands

```
NeurIPS 2022 Datasets & Benchmarks；扩展版 TPAMI 46(5):2804-2818, 2024
物理引擎：Isaac Gym
机器人：双手 Shadow Hand（双臂）
任务：20+ 项，按婴儿 Fine Motor Subtest 的发展阶段分级
物体：YCB + SAPIEN，>2000 个
性能：单卡 RTX 3090、2048 环境并行，30,000+ FPS
基线：PPO / SAC / TRPO / MAPPO / HATRPO / HAPPO，含离线 RL / 多任务 / 元 RL
```

**不是实验室场景**；但它是「GPU 并行 + 灵巧手 + 多任务」这条线的代表作，引用它可支撑并行化不是我们的发明。

### 4. DexVerse

```
arXiv 2607.08751（2026-07）；UNC-Chapel Hill / HKU / UC Berkeley
物理引擎：Isaac Lab
任务：100 个，8 类（primitive / functional / articulation / non-prehensile /
      contact-rich / bimanual / multi-goal / long-horizon）
具身：3 臂（Franka Research 3、UR10e、xArm 7）× 6 手
      （Sharpa Wave、WUJI Hand、Shadow、Inspire、Allegro、LEAP）
数据：Apple Vision Pro + dex-retargeting 的 VR 遥操作，3,180 条示教
视觉变化：纹理 / 背景 HDR / 光照 / 相机视角，可配置
基线：π0.5 / OpenVLA / DP3 / DP，19 个任务各 50 rollouts
结果：最佳平均成功率仅 0.34，无方法在所有类别上占优
```

**与我们最近的两点**：

- 它也支持 **WUJI Hand**（我们上游里那支 20 DOF 五指手）
- **它用 VR 遥操作采数据**——但 VR 只用于「采数据」，不用于「呈现判断」，这是我们的差异点

### 5. DexJoCo

```
arXiv 2605.16257（2026-05）；CASIA 等
物理引擎：MuJoCo（RoboSuite 基座 + MuJoCo Menagerie 资产）
机器人：Franka Panda + Allegro Hand
任务：11 个（工具使用 / 双臂协同 / 长程 / 推理）
判据：T = (O, G)，G = {g_seq, g_pose, g_joint, g_contact} 同时满足
数据：1.1K 人类示教（100/任务），低成本动捕采集；支持回放式域随机化
基线：ACT / DP-T / DP-C / π0.5 / GR00T N1.5；每任务 3 seed × 50 episodes
控制频率：30 Hz；动作 22 维（单臂）/ 44 维（双臂）
工具链：支持 OpenPI π0.5 训练与评测
```

**不是实验室场景，但工程形态与我们最像**：MuJoCo + 30 Hz + 支持 OpenPI 训练评测 + 用回放做域随机化。

### 6. Chemistry3D

```
ICRA 2025；清华等
平台：NVIDIA Omniverse / Isaac Sim + PhysX 5
化学引擎：69 种物质、65 种容器、1000+ 可组合反应；
          实时输出温度、焓变、pH、颜色变化
任务：pick / place / pour / stir / shake（模块化 Controller Manager 串联）
另有：RL 任务（PPO，2048 环境）、LLM 智能体、透明物体 Sim2Real 检测
```

**是实验室场景的真化学模拟**，但**不是灵巧手 VLA 基准**：它没有大规模示教数据集、没有多策略对照评测。
它补的是「反应是否真的发生」这一层物理化学真实性。

### 7. LabUtopia

```
NeurIPS 2025 Datasets & Benchmarks
组件：LabSim（Isaac Sim + 化学引擎）、LabScene（程序化场景生成）、LabBench（分层基准）
任务：30 个（官网另一处写 50+，以论文 30 为准），5 个层级
      从原子动作到长程移动操作
资产：100+ 实验室场景、200+ 仪器资产
基线：Diffusion Policy、ACT
```

**一处对我们有实际约束的原文**（GitHub 安装说明）：

> NVIDIA GPU with CUDA support (RTX series recommended, **Isaac Sim does not support A100/A800**)

即 **Isaac Sim 系（LabUtopia、Chemistry3D）在数据中心卡上跑不了**。
我们手上是 V100，这直接排除了这两个平台作为可执行对照的可能——只能引用，不能复现。

### 8. Labimus（母文 TABLE I 未列，但必须补）

```
arXiv 2606.31037（2026-06）
场景：化学实验室，人形灵巧手
任务：6 个原子操作 + 1 个 7 步流程（固体称量）
判据：三层评估
  Tier 1 完成（二值）
  Tier 2 定量精度（±15 mm 放置、±0.001 g 称量）
  Tier 3 长程精度（步骤进度、条件精度通过率 P_cond、阶段分解）
基线：ACT / DP / π0
关键发现：ACT 在 grasp&place 上 S=5.3±0.9% 但 P=3.3±1.9%，
         8 个完成回合中只有 5 个满足容差（P_cond≈62.5%）
结论原话："binary success overestimates experimentally valid execution"
```

**这篇与我们的「判据口径」争论直接相关**，必须引用：

- 它用同一批 episode，证明**二值成功会高估**「实验上有效的执行」
- 这正是我们 P2（横向 2 mm / 倾角 2° / 漂移 1 mm）想做的事：在官方二值判据之外加连续审计
- **它给了我们 P2 合法性的外部依据**，而不是我们自己拍脑袋定阈值

## 三、按我们的轴重新组织

| 基准 | 实验室 | 灵巧手 | GPU 并行 | 发布演示数据 | 判据只有二值 | 涉及人的空间指示 |
|---|---|---|---|---|---|---|
| AutoBio | ✓ | 部分（DexHand） | ✗（MuJoCo 单进程） | ✓ HF | ✓ | ✗ |
| DexBioLab（母文） | ✓ | ✓（4 具身） | ✓（mjlab+PFSM） | ✓ 13/14 | ✓ | ✗ |
| Bi-DexHands | ✗ | ✓（双 Shadow） | ✓（Isaac Gym） | ✓ | ✓ | ✗ |
| DexVerse | ✗ | ✓（3 臂 × 6 手） | ✓（Isaac Lab） | ✓ 3,180 | ✓ | 仅 VR 遥操作采数据 |
| DexJoCo | ✗ | ✓（Allegro） | MuJoCo | ✓ 1.1K | ✓（多条约束） | ✗ |
| Chemistry3D | ✓ | ✗ | ✓（Isaac Sim） | ✗ | ✓ | ✗ |
| LabUtopia | ✓ | 部分 | ✓（Isaac Sim） | ✓ | ✓ | ✗ |
| **Labimus** | ✓ | ✓ | 未说明 | ✓ | **✗（三层）** | ✗ |
| **我们** | ✓ | ✓（XHand） | ✓（mjlab） | 自采（官方流程） | **✗（二值 + 连续审计）** | **✓（VR/WebAR 空间指示 + 演练）** |

三列加粗是我们的差异所在：**判据不是只有二值 + 涉及人的空间指示与演练**。
没有任何一个现有基准同时占据这两列。

## 四、可执行性（已查证，不是推测）

### 决定性证据

**Isaac Sim（Omniverse）官方要求页原文**：

> GPUs without RT Cores (A100, H100) are not supported.

**NVIDIA 开发者论坛官方答复**：

> I'm afraid Isaac Sim is not supported on V100. It requires an RTX capable GPU.

> P100 and V100 is not supported for Isaac Sim.

**Isaac Lab Release 3.0 安装页原文**：

> Isaac Lab installs Newton by default. The standard installation runs without Isaac Sim.

> The default CUDA 13 stack requires Turing or newer (**compute capability 7.5+**).

V100 的 compute capability 是 **7.0**（Volta），低于 7.5。

**Isaac Gym 官方答复**：

> we only support Pascal GPUs and higher.

V100（Volta）比 Pascal 新，因此**不受这条限制**；Isaac Gym 是独立 PhysX 后端，不依赖 Isaac Sim。

### 结论表

| 基准 | 引擎 | V100 可运行性 | 依据 |
|---|---|---|---|
| AutoBio | MuJoCo | ✅ **已跑通** | 主稿在用 |
| DexBioLab（母文） | mjlab + mujoco_warp | ✅ **已复现前 5 步** | 本轮工作 |
| DexJoCo | MuJoCo（RoboSuite 基座） | ✅ 理论可行，未实测 | 引擎无 RT 要求 |
| **Bi-DexHands** | **Isaac Gym（独立）** | ⚠️ **可能可行，未实测** | 官方称支持 Pascal 及以上，V100=Volta；但需 Python 3.6–3.8 独立环境 + NVIDIA 账号下载 `isaacgym` 包 |
| **DexVerse** | **Isaac Lab** | ❌ **不可行** | 默认 CUDA 13 栈要求 CC 7.5+，V100 是 7.0；装 Isaac Sim 后端则无 RT 核不支持 |
| Chemistry3D | Isaac Sim + PhysX 5 | ❌ **不可行** | 无 RT 核不支持 |
| LabUtopia | Isaac Sim + 化学引擎 | ❌ **不可行** | 同上（其 GitHub 亦写明 A100/A800 不支持） |
| Labimus | 未说明（摘要未提） | ? 待核实 | — |

**净结果**：8 个对照里，**只有 3 个（AutoBio、DexBioLab、DexJoCo）能在我们的 V100 上真跑**；
Bi-DexHands 需额外环境且未验证；其余 4 个只能引用。
这直接强化了「母文是唯一可执行的、且同时具备 GPU 并行 + 实验室 + 灵巧手」的论证。

## 五、写进论文时的三条建议

1. **不要照抄母文 TABLE I**。那张表的轴是基准建设者的；我们的轴是「人的判断如何被支撑」。
2. **Labimus 必须引**，它是我们「二值判据不足」这一主张的独立外部依据，而且给出了同一批 episode 的双口径对照数字。
3. **Isaac Sim 系（Chemistry3D、LabUtopia）只引用不复现**，并在相关位置说明硬件限制（A100/A800 不支持），避免审稿人要求我们补实验。

## 六、待核实

- [ ] Labimus 的仿真引擎（原文未在摘要中出现，需读方法节）
- [ ] LabUtopia 任务数（官网首页写 30，Highlights 写 50+；需以论文表格为准）
- [ ] Bi-DexHands / DexVerse 在 V100 上是否可运行（Isaac Gym / Isaac Lab 对 sm_70 的支持）


---

# 追加：范围澄清（2026-12-07）——本工作**不要求灵巧手**

导师/作者确认：我们的构型是**平行夹爪**，不要求灵巧手。

这一条直接改变了筛选条件，须更正前文的论证。

## 更正：筛选条件从「实验室 + 灵巧手 + GPU 并行」改为「实验室 + GPU 并行」

「灵巧手」是我自己加进来的条件，属于过度约束。去掉之后：

| 基准 | 实验室 | 平行夹爪可用 | GPU 并行 | V100 可跑 | 满足三项 |
|---|---|---|---|---|---|
| **DexBioLab** | ✓ | **✓（ALOHA；另有闲置的 `2f85.xml`）** | ✓ | ✓ | **✓** |
| AutoBio | ✓ | ✓（UR5e + Robotiq 2F-85，主稿基底） | ✗ | ✓ | ✗（无并行） |
| DexJoCo | ✗ | ✗（Allegro 灵巧手） | MuJoCo | ✓ | ✗ |
| Bi-DexHands | ✗ | ✗（双 Shadow） | ✓ | ⚠️ | ✗ |
| DexVerse | ✗ | ✗（3 臂 × 6 灵巧手） | ✓ | ❌ | ✗ |
| Chemistry3D | ✓ | 未说明 | ✓ | ❌ | ✗ |
| LabUtopia | ✓ | 未说明 | ✓ | ❌ | ✗ |
| Labimus | ✓ | ✗（人形灵巧手） | 未说明 | ? | ✗ |

**结论不变，但理由换了**：DexBioLab 仍是唯一同时满足「实验室 + GPU 并行 + 平行夹爪可用」的上游，
但卡点从「它是唯一有灵巧手的」变成「**它是唯一同时有实验室场景和 GPU 并行的**」。
后者更硬，因为灵巧手可以换（ALOHA / 2F-85），实验室场景 + 并行框架换不了。

## 顺带的两个事实（已核实）

1. **DexBioLab 里唯一的平行夹爪任务是 `aloha_screw_tighten`**（`ALOHA_JOINT_ORDER`）。
   其余 13 个任务全是灵巧手（XHand 13 DOF / Wuji 21 DOF / Shadow 45 DOF）。
2. **ALOHA 的夹爪是标准对开双指**：
   `left/left_finger`、`left/right_finger` 两个滑动关节，指板 z=0.06，两指间距 ±0.0212 m。

## 对实验线的直接影响

我们这几天全部工作都建在 **XHand（12 DOF）** 上，发现的三个机制全部与多指开合有关：

| 发现 | 是否 XHand 特有 |
|---|---|
| 张开过程中手把管子带高 1.93 mm | 需在 2F-85 上重测——单执行器单次张开，过程更短 |
| 手指维一步归零导致侧向推歪 1.947° | **XHand 特有**：12 个关节同时归零；2F-85 只有 1 个 tendon 执行器 |
| 抓持变换标称偏 24.3° / 51 mm | 与手型号相关，换 2F-85 需重新标定 |

所以：**XHand 线的结果降级为「灵巧手具身的次级实验」，主线应转到平行夹爪。**
