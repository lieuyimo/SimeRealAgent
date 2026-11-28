# 11 月 25 日路线图进展

## A · 工作台与复现

- Web 和 Viser 都从当前仿真场景渲染 RGB，并在点击试管后运行 DualHeadGroundingNet。在注入 +26 mm 漂移、PnP 残差 1.6 px 的例子中，漂移概率分别为 0.638 和 0.6353，两端均建议 REALIGN。[Web 截图](web_belief.png) · [Viser 截图](viser_belief.png) · [Web 响应](web_belief.json) · [Viser 点击日志](viser_belief_sessions.jsonl)
- Stage II 原始目录已恢复到项目数据目录。3,000 条物理回合、2,400 条视觉记录、800 张不同图像以及清单共 803 个文件逐项通过远端 SHA-256 对照。[数据清单](../../experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/manifest.json)
- 私有 SSH 远端 `backup4070` 已配置（`ssh://webar4070/home/yimo/Proj/.git-backups/VR-webAR.git`），原始数据由独立快照保存，本轮合并并核验后已提交并准备随本批扩展结果一并推送至 `backup4070/main`。

## B · 4070 实验

- 复合 OOD、(B=3) 预检使用 12 组不同的源位与目标位。SemLang 成功 11/12，点击基线 2/12，正则基线 1/12。12 次 Qwen 调用无回退。每次调用的耗时和 Token 见试验汇总。[逐条件结果](layout_preflight/stage_iii_eval_summary.json) · [几何核验](layout_preflight/scene_geometry.json)
- 两布局 `body_only` 初试设置 (B=4)。三组均为 0/2 合规成功。所有 24 次试验的指令高度都落在 68–82 mm，实际接触中有 7 次仅管帽、1 次混合、16 次无合格管身接触。下一轮应分层比较有无冷冻套筒。[接触与调用日志](body_only/stage_iii_eval_summary.json)
- 新增六个布局已在 4070 完成复合 OOD 的 SemLang 场景（`negated_combined`，`B=12`）。Qwen、点击、正则成功数分别为 6/6、3/6 和 1/6。六次 Qwen 调用均无回退。新增队列中，Qwen 与点击基线的精确 McNemar 检验为 `p=0.25`。与同场景、同预算的原六个布局合并后，成功数分别为 12/12、6/12 和 1/12，和点击基线的配对检验为 `p=0.03125`。合并统计属于单场景探索性扩展。[新增布局原始结果](suite1_new_layouts_b12/stage_iii_eval_summary.json) · [逐队列配对比较](suite1_new_layouts_b12/paired_extension.json)
- 4070 已完成同六个布局的 Impact 复合漂移场景 `combined_190_0105_75x`（`B=12`）。Qwen、阶段世界模型基线和规则基线分别为 5/6、2/6、1/6。Qwen 使用 13 次调用，无回退。新增队列中 Qwen 对阶段世界模型基线的精确 McNemar 检验为 `p=0.25`，合并同场景的原六个布局后为 `p=0.125`。远端输出有一条 MuJoCo QACC 不稳定警告，按接口返回的成功判据汇总。[逐条件结果](suite3_new_layouts_b12/stage_iii_eval_summary.json) · [配对比较](suite3_new_layouts_b12/paired_extension.json)
- 4070 已完成两布局、`B=12` 的管身夹持约束对照。144 次试验均满足指令高度 68–82 mm。套筒保留时三组均为 0/2 合规成功，Qwen 24 次试验中 14 次仅管帽、4 次混合、6 次无合格接触。移除套筒后，Qwen 和点击基线均为 2/2，正则为 0/2。该对照只覆盖原初试的两个布局。 [接触汇总](body_only_b12_comparison.json) · [保留套筒逐次结果](body_only_b12_on/stage_iii_eval_summary.json) · [移除套筒逐次结果](body_only_b12_off/stage_iii_eval_summary.json)
- 第二模型在相同六布局、指令和 `B=12` 下完成闭环。SmolLM3-3B Q4_K_M 为 3/6，Qwen 为 6/6，配对 `p=0.25`。两者各六次调用均无回退，平均封顶试验数为 9.00 和 1.50。响应中位数为 3.88 s 和 15.74 s，记录了两套推理部署的实际用时。SmolLM3 量化模型和 llama.cpp CUDA 12.8 发行包均通过上游 SHA-256 校验。 [第二模型逐条件结果](suite1_smollm3_b12/stage_iii_eval_summary.json) · [配对结果](suite1_smollm3_b12/paired_models.json) · [量化模型](https://huggingface.co/ggml-org/SmolLM3-3B-GGUF/tree/4965cb60b150737b68a0408c36aeefb65078f894)
- AutoBio 原始专家扫测记录了 21 次运行、9 次返回成功。其中 `centrifuge_5430` 和 `centrifuge_mini` 的上游 `check()` 恒真。复测改用模型铰链闭合角，`5430`、`5910` 和 `mini` 均为 **3/3**。`5430` 和 `5910` 同时满足锁扣激活判据，`mini` 到达闭合角时锁扣未激活。`thermal_cycler` 通过上游闭合判据 **3/3**。`5910` 的录制依赖由轻量回调适配。 [铰链和锁扣复测](autobio_lid_reference.json) · [原始扫测](autobio_manipulation_references.json)
- robosuite 1.5.1 / MuJoCo 3.3.7 的 Panda 圆螺母装配已完成 Stage I 优化器迁移对照。种子 0–9 保持相同的放置场景，两种先验条件共 120 轮优化和 1,440 次仿真，运行错误 0。完整协调器成功 **7/10、8/10**，固定追问的 B4 均为 **10/10**，每轮用满两次追问。初版参考控制器的 5/6 留作历史记录。 [全量对照和复现](../../experiments/external_robosuite/README.md) · [初版参考](robosuite_round_reference.json)
- AutoBio 热循环仪在六个额外的机械臂复位种子上完成 72 轮优化、864 次仿真，运行错误 0。噪声先验下六组均为 **6/6**。误导先验下静态先验为 **4/6**，其余五组均为 **6/6**。完整协调器平均在第 4 次试验首次成功，用一次追问。固定追问为第 3.5 次、两次追问，普通 CBO 为第 5.5 次、零追问。 [对照表、逐次结果和复现](../../experiments/external_autobio_lid/README.md)
- AutoBio 专家参考核验补入 thermal mixer 和 pipette，各 **3/3**。Vortex 的三条脚本均执行完毕，终止判据尚未实现，记为未判定。 [Thermal mixer](autobio_other_references.json) · [Pipette 和 vortex](autobio_liquid_references.json)
- 针对共享场景编码与跨试次信念，已重渲染配对完整 **500 场景**（`train=400 / val=50 / ood_test=50`）并在 4070 CUDA 上完成 4 臂 × 3 种子（`17 / 37 / 57`）全量训练与消融（`rollouts_after_first=250`，`observed_stages=554`，`clicks=400`）：`features_gru` OOD stage Brier **`0.1242`**、margin MAE **`0.3967`**、joint AUROC **`0.9295`**（静态基线 `features_static` 为 `0.1743 / 0.5432 / 0.9053`）；`fused_gru` 为 **`0.1307`**（静态 `fused_static` 为 `0.1782`；清空历史 `none` 退化至 `0.1895`，换用错配场景 `other_scenes` 恶化至 `0.2824`）。两项局限需明确保留：（1）同场景乱序 `shuffled_order` 结果与原序几乎持平（`features_gru`: `0.1239` vs `0.1242`；`fused_gru`: `0.1280` vs `0.1307`），表明当前收益主要来自同场景历史试次集合辨识，尚未检验严格有序新采轨迹；（2）直接拼接 RGB+20D 特征的 `fused_*` 在高度 MAE（`10.78 mm` vs `features_gru` `7.50 mm` 及独立 `DualHeadGroundingNet` `6.300 mm`）和物理预测上均略逊于纯 20D 特征。[配对样本](paired_examples/manifest.json) · [CUDA 烟测](paired_examples/cuda_smoke.json) · [全量训练报告](temporal_train/report.json) · [训练日志](temporal_train/temporal_train.log)

- 4070 上完成 32 个留出布局、六组各 12 次试验，共 **2,304** 次新仿真，运行错误 0。20D 原序 GRU 成功 **13/32**，静态、空历史、乱序各 **14/32**，两个 RGB 融合组也各 **14/32**。原序 GRU 的已选试验联合 Brier 为 0.0773，静态为 0.0904，乱序为 0.0772。各 Brier 值由该策略选中的试验计算。原序 GRU 未提高本次闭环恢复率，工作台继续使用已有模型。 [逐试验结果、选样与复现](temporal_closed_loop/README.md)

- 三阶段累积消融已在 4070 完成。12 个留出试管布局共享物理扰动与试验预算，三组共 432 次仿真。Stage I 核心、I+II 和 I+II+III 的成功数为 **0/12、7/12、11/12**。完整系统较 I+II 多完成 4 个布局，配对 `p=0.125`。35 次模型决策中有 9 次回退，全部纳入结果。v3 收录布局 206 的点击、接触异常、搜索调整和插入结果。 [结果与复现](../../experiments/cumulative_tube_recovery/README.md)

## C · 真实采集与 HRI

集成摄像头视频流已验证。实体采集模式记录同帧点击、ArUco 角点、PnP 姿态、两个高度估计和手工输入的独立标尺读数，失败尝试单列。Chrome 用测试流和受控姿态夹具验证了一个测量样例、三种失败分支、两个导出文件及对实际采集目录的隔离。真实桌面、3DGS 原片及正式被试数据待现场条件。伦理与作者声明由实际获批和署名信息填充。 [采集和四条件对照草案](../../paper/stage_ii_revision_plan.md) · [浏览器验收](hri_capture_qa/browser_result.json)

3DGS 度量对齐工具已实现，基于拟合点估计桌面坐标变换，用留出点报告毫米误差。合成测试覆盖桌面平面点拟合、离面点验收和留出误差超阈值。[对齐工具](../../scripts/fit_splat_alignment.py)

Chrome 已自动走完 `A → B → D → C` 四轮合成 HRI 演练，验证同尺寸画布、Belief View 显隐、视角锁定、刷新续跑、纠正动作和逐轮评分。超时与重试幂等在单元测试覆盖。此处的时间和评分由自动化输入产生。[浏览器截图](hri_rehearsal/round_b.png) · [演练日志](hri_rehearsal/hri_rehearsal.jsonl) · [日志分析](hri_rehearsal/analysis.json)

新增信任项后，用同一四条件流程复验刷新续跑、必填评分、失败保留和被试内描述性对比。 [评分表截图](hri_capture_qa/hri_ratings.png) · [合成演练日志](hri_capture_qa/hri_rehearsal.jsonl) · [分析](hri_capture_qa/analysis.json)

同一四轮流程已在对齐后的合成 PLY 与固定图背景上通过 Chrome 验收。离面标记在相同初始视角下的屏幕质心差为 0.26 px，3DGS 缩放后标记移动 18.39 px，与该视图的解析投影偏差为 1.20 px。两种呈现均使用共享的虚拟工作区、抓取射线和 Belief View。 [固定图](hri_backdrop/fixed.png) · [3DGS](hri_backdrop/splat.png) · [投影核验](hri_backdrop/projection_check.json) · [验收日志](hri_backdrop/analysis.json)
