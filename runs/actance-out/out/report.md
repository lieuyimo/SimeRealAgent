# actance-skill V100 验证报告

## 1. 环境

- 执行节点：V100 主机；CPU 为 Intel(R) Xeon(R) CPU E5-2698B v3 @ 2.00GHz，x86_64，32 核。运行在 CPU，未将推理指向 GPU。
- Python：3.12.3（`/usr/bin/python3.12`）。
- 主环境 PyTorch：2.14.0+cpu，`torch.version.cuda=None`。LIBERO 子环境 PyTorch：2.11.0+cpu。
- 依赖索引：先按 brief 尝试 `--index-url https://download.pytorch.org/whl/cpu`，失败原因是该索引没有 `absl-py==2.5.0`。回退为 `--index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match`。
- 原 `requirements.lock.txt` 明确锁了 CUDA 13、NVIDIA runtime 和 Triton 包。没有改仓库文件；在 `out/requirements.cpu.lock.txt` 生成临时 CPU 清单，过滤 CUDA 专属依赖后安装。`torch==2.14.0` 从 CPU index 解析为 `2.14.0+cpu`，实际核验无 CUDA。
- 第一次 extra-index 回退直接安装原锁时选择了 CUDA wheel，拉取 `nvidia-cufile` 超时；见 `install-main-fallback.log`。此后改用上述临时清单。

## 2. LIBERO 成功率与 README

| 项目 | 结果 |
|---|---|
| README 设定 | LIBERO-goal task 3 顶部抽屉，10 个初始状态；目标开 15 cm，LIBERO 成功判据为超过 14 cm（README.md:81，`slide/tools/eval_slide.sh`:3） |
| README 声称成功率数字 | README 未公布成功率数值；因此没有可直接对照的 README 百分比 |
| V100 实测成功率 | **未测得**。10 个 episode 均未完成可用模拟，不能当作 0/10，也不能据此声称复现或不复现 |
| 逐位一致 | **未验证**。本机确为 README 指定的 Intel x86 CPU，但环境资产缺失，未产生可比较的完整 episode |

评测命令：从 `slide/` 执行 `JOBS=2 PY=../.venv/bin/python LIBERO_PY=../.venv-libero/bin/python LIBERO_CONFIG_PATH=$PWD/../.libero bash tools/eval_slide.sh ../checkpoints/slide.pt ../out libero`。日志位于 `out/logs/libero_i*.log`。失败发生在场景初始化：`FileNotFoundError: .../libero/assets/scenes/libero_tabletop_base_style.xml`。`setup_libero.py` 尝试从 Hugging Face 下载 LIBERO assets 时遇到 `[Errno 101] Network is unreachable`，包内没有相应场景文件。对应证据：`setup-libero.log`、`logs/libero_i0.log`、`logs/libero_i1.log`。无 `summary_libero.txt`，所以没有 summary 数字可报。

README 的回归测试 `tests/compare_eval.py:28` 所列 10 个 `EXPECTED_LIBERO` 数字是接触力（单位 N），不是成功率，不能拿来冒充成功率基线。

## 3. Actance 接口（slide57 checkpoint）

这里的“actance”是该滑动策略对机构的几何与运动状态描述；它不是图像输入，也不包含任务类别 embedding。字段定义及拼装见 `slide/slide_rl/slide_env.py:10-18,331-346`；LIBERO 侧适配见 `slide/tools/libero_drawer_gui.py:148-154,171-186`。

| 字段 | 维数 | 含义 / 单位 / 范围 | 源码 |
|---|---:|---|---|
| `handle - TCP` | 3（base）+3（EEF） | 把手中心相对指尖中点的位置；米，坐标分量无固定 [-1,1] 限幅 | `slide_env.py:14-16,337-345`；LIBERO 计算 `libero_drawer_gui.py:179-186` |
| `approach` | 3+3 | 把手表面朝外的接近方向；单位方向向量，旋转到 base / EEF 坐标系，分量在 [-1,1] | 同上；LIBERO 中等于抽屉开向 `libero_drawer_gui.py:178-180` |
| `slide axis` | 3+3 | 正向滑动轴；单位方向向量。通用环境可独立于 approach；LIBERO 抽屉适配中二者都是开向 | `slide_env.py:14-16,337-345`；`libero_drawer_gui.py:178-180` |
| `bar axis` | 3+3 | 把手横杆方向；方向向量，符号选为更接近夹爪 +y 的方向 | `libero_drawer_gui.py:175-180` |
| 几何合计 | **24** | 4 个 3D 向量各自以 base 与 EEF 表示 | `slide_env.py:337-345` |
| `s, target s*, travel L, ds/dt` | 4 | 当前机构位移、目标位移、行程、沿轴速度；米/米/米/米每秒 | `slide_env.py:17,344-345`；LIBERO 开度字段 `libero_drawer_gui.py:185` |
| 本体状态 | 19 | 7 关节角（归一化到 margin-adjusted limits，[-1,1]）+7 关节速度 + 夹爪宽度与速度 + TCP 线速度（base frame） | `slide_env.py:11-14,339-343` |
| 前一动作 | 8 | 上一时刻完整动作向量；索引 47–54 | `slide_env.py:17,64,344-345` |
| 夹爪内部状态 | 1 | gripper command state | `slide_env.py:17,345` |
| push-to-end 标记 | 1 | 1 表示目标是止挡并继续推；LIBERO 抽屉此值为 0 | `slide_env.py:18,345`；`libero_drawer_gui.py:21-22,148-154` |
| 总观测 | **57** | 19 proprio + 24 geometry + 4 mechanism/goal + 8 previous action + 1 gripper state + 1 mode flag | `slide_env.py:63-65,339-346` |

范围说明：方向向量每个分量因单位长度而在 [-1,1]；关节角归一化到 [-1,1]；动作输入裁剪到 [-1,1]。相对位置、速度、开度、目标和行程以 SI 单位输入，没有统一的 [-1,1] 截断（`slide_env.py:10-18,339-345`；`ee_control.py:35-42`）。

动作向量为 **8 维**：0–2 TCP 线速度指令，3–5 TCP 角速度指令，6 Panda 单个冗余自由度的 null-space 速度，7 夹爪开/合符号。它不是仅 6D twist 加单一夹爪：7-DOF Panda 的 1 个冗余控制维也显式输出。尺度分别为 1 m/s、2.5 rad/s、2 rad/s；动作范围 [-1,1]。源码：`slide/slide_rl/ee_control.py:1-13,22-24,35-62`。

## 4. 策略网络

- Actor 为全连接 MLP，输入 57 维，隐藏层 256 → 256 → 128，ELU，输出 8 维 Gaussian policy；scalar 初始标准差 0.25，带冻结观测归一化器。前一动作特征 47–54 在 DAgger 阶段可屏蔽。源码：`slide/slide_rl/actor.py:1-5,16-18,21-41`。
- 按线性层权重和 bias 计算 actor mean 网络参数量：`(57×256+256) + (256×256+256) + (256×128+128) + (128×8+8) = 114,568`。另有 1 个 Gaussian scalar std 参数（若按策略分布一起计为 114,569）；观测归一化器的统计 buffer 不计为可训练参数。
- 检查点元数据应以 `checkpoints/slide.pt` 中 `observation_layout=slide57`、`observation_dim=57` 为准；网络定义的隐藏层来自 `actor.py`。

## 5. 试管插入 10 孔离心管架的可用性判断

**结论：现有表示可复用为末端姿态与低层控制的骨架，但不足以表达插入几何和逐孔约束。** 当前 checkpoint 专门建模单一滑动机构及一根把手横杆，缺少管、孔和孔阵列关系；不能直接作为试管插孔的完整 actance。

可直接复用：

- base / EEF 双坐标系 3D 几何向量的表示方法，以及 TCP 相对目标的位移表达。
- approach 单位方向向量可承载孔轴方向；TCP/工具方向控制与 Panda IK、null-space、夹爪命令可继续复用。
- proprio、上一动作、20 Hz 闭环策略接口，以及 8D 末端动作执行器。

需新增或重定义的字段：

- 孔口中心位置（相对 TCP，至少 3D；若要选孔则是 10 个孔各自位置或选中孔位置 + 孔索引/目标编码）。
- 每个孔的轴方向（3D 单位向量；当前 `slide axis` 在抽屉任务代表平移方向，不表示插入轴语义）。
- 座深/目标插入深度（标量，m），以及当前管尖进入深度（标量，m）。
- 孔内单边余隙（m）或孔内径/试管外径，用于估计径向误差容忍度与碰撞风险。
- 试管几何：外径、有效插入长度、管尖/底部形状；夹持点到管尖的工具几何偏移与姿态标定。
- 10 孔阵列布局及逐孔占用/可用状态；若孔距较小，还需相邻孔避障或目标选择约束。
- 接触/卡滞观测（插入力、侧向力/力矩或接触状态）与插入阶段状态；当前观测没有力觉维度，privileged critic 的力值不是 actor 输入。
- 把 `s,target,travel,ds/dt` 改为插入深度、目标深度、余隙/深度误差和插入速度等任务状态；`bar axis` 可删除或替换为管体轴/绕轴姿态信息。

上述是字段层面的缺口判断，不涉及实现或效果保证。

## 6. 受阻项与产物

- 受阻项：V100 网络不可达，LIBERO assets 没有预装；缺失 `libero_tabletop_base_style.xml`。必须先让 V100 获得 LIBERO assets，或在其可访问位置提供完整且版本匹配的资产，然后重跑相同 CPU 命令，才能给出逐任务成功率和逐位一致结论。
- 仓库源码未修改；仅在仓库 `out/` 写了安装日志、临时 CPU lock、评测日志和本报告。GemBench、CALVIN 未运行。
- 证据文件：`out/install-main.log`、`out/install-main-fallback.log`、`out/install-main-cpu.log`、`out/install-libero.log`、`out/setup-libero.log`、`out/eval-libero-run.log`、`out/logs/libero_i*.log`。
