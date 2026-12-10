# 检查 06 前置：P7 / P8 补全（2026-12-10，提前于 12/18）

依据 `docs/GUIDELINE-Innov26-WebAR.md` 检查 06「预试后锁定正式协议」，以及
`docs/HUMAN-STUDY-PROTOCOL-IRB.md` 的前置清单 P7、P8。两项此前记为 **阻塞招募**，
本轮全部补上。

---

## 1. P7：PRE_GRASP 相机帧（完成）

**问题**：数据集只存 `post_front` / `post_back`，**PRE 阶段一张相机帧都没有**，因此
工作台的抓取前检查点只能呈现几何读数，不能呈现画面。

**关键发现**：PRE 帧在生成时**已经渲染过**（`generate_xhand_360.py:535`、`:571`），
只是从未写盘。所以这是一个纯增量改动，不需要重算任何东西。

**改动**：新增 `--save-pre-frames` 开关，写 `{ep}_pre_front.png` 与 `{ep}_pre_back.png`。
不消耗任何随机数，因此同一父布局的清单必须逐字段一致。

**封板核验**（pid 80–118，117 条）：

| 项 | 结果 |
|---|---|
| 与原封板清单重叠条数 | 117 / 117 |
| 排除路径字段后完全一致 | 87 / 117 |
| 不一致的字段 | **全部只有 `hidden.post_back.Rc_back[1][0]` 的 1e-6 舍入**（`0.419186` vs `0.419187`） |
| 影响 | 无。该差异来自 GPU 原子操作的非确定性，投影角变化 <1e-6 rad，裁剪位移 <1e-3 px |

**结论**：重新生成不是位级可复现，而是 **1e-6 级可复现**；30/117 条在舍入边界上翻了一位。
论文的任何数字都不依赖这一位。此项如实记录，不隐藏。

**产物**：144 张帧（36 条 × post/pre × front/back）落于
`web/webar_rack_agent/study_assets/`（**不进论文私有库**，避免污染）。

**目视核验**：`p080_test_moved_pre_front.png` 为完整工作台（双架、橙色管盖、机械臂）；
`p080_test_moved_pre_back.png` 为腕视特写（管盖清晰）。语义正确。

---

## 2. P8：试次调度（完成）

### 2.1 试次池（`build_trial_pool.py`）

按协议 §2.1 从 Test-120 抽 36 条，三块各 12 条，**三块 regime 组成完全相同**：

| regime | 每块 | 三块合计 | 池中可得 |
|---|---|---|---|
| clear | 6 | 18 | 54 |
| pre_occluded | 2 | 6 | 18 |
| post_target_occluded | 3 | 9 | 30 |
| post_nontarget_occluded | 1 | 3 | 18 |

配平策略：按「regime 稀缺度」排序处理，每槽设容量上限（36/10 ⇒ 七槽 4、三槽 3），
并优先选**本块尚未出现的父布局**，最后在块内定序：前两条练习**父布局不同、regime 不同**，
且全块无相邻同父。

**实得**：`[2,3,3,4,4,4,4,4,4,4]`（理想值 3.6），10/10 槽位覆盖，无重复 episode，
无孔位投影失败。

锁定哈希：`lock_sha256 = 750087a9...`（集合），`order_sha256 = 411541c3...`（顺序）。

`front_holes_uv` 由清单自己的 `est_holes_w` 与 `K/cp/Rc` 投影得到，用
`webar_agent.slot_classifier._project_point` 同一口径，**不读真值**。
概率与真值槽从冻结的 `episode_dump_v2.jsonl` 合并。

### 2.2 调度（`scheduler.py`）

Williams 设计六序列 `ABC / ACB / BAC / BCA / CAB / CBA`，三块按序列位置轮转到三个条件。

校验通过项：

| 项 | 结果 |
|---|---|
| 每条件每块跨六序列出现 | 24 试次（= 2 × 12）✓ |
| 每块在每个条件下恰好 2 次 | ✓ |
| 每条 episode 每条件跨六序列出现 | **2 次** |
| 每人每条件计分试次 | **10 / 12**（前 2 条为练习） |
| 三条件 regime 组成 | 完全相同 ✓ |
| 练习对父布局与 regime 不同、无相邻同父 | ✓ |

### 2.3 ⚠️ 协议自身一处数字矛盾（需在 12/18 锁协议前裁定）

协议 §2.1 写「跨 6 个序列，每条 episode 在每种条件下各出现 3 次（N=18）或 4 次（N=24）」。

按其**同时规定**的块结构核算，这个数不成立：

| N | 每序列人数 | 条件-试次总数 | (episode, 条件) 单元 | 实际每单元次数 |
|---|---|---|---|---|
| 18 | 3 | 18 × 12 = 216 | 36 × 3 = 108 | **2.00** |
| 24 | 4 | 24 × 12 = 288 | 108 | **2.67（非整数）** |

逐单元看：某 episode 属某一块，该块在六序列中映射到某条件恰好 **2 次**；N=18 时
2 × 3 人 = **6 次**，N=24 时 2 × 4 = **8 次**。都不是 3 或 4。

**这不影响设计本身**（块轮转与配平都成立），只影响协议里那句描述。建议锁协议时
改为「每条 episode 每条件出现 2 次（每序列）；N=18 累计 6 次」，或把 N 改为 6 的倍数
并显式写出推导。

### 2.4 工作台接入（`server.py`）

- `--trial-pool <path>` 加载锁定池，**在 clear-demo 之后合并**（池是这 36 条的权威来源；
  此前 `clear_skip_demo_sample.json` 复用 `episode_id: p096_test_moved` 会覆盖池条目，
  已修正顺序）
- `GET /api/schedule?sequence=0..5` 返回 36 条有序试次（含条件、块、序号、是否计分）
- `/api/frame` 按 `stage=pre|post` 返回对应帧；图像从 `study_assets/` 解析
- `pre_grasp` / `pre_back` 元数据随池带入，PRE 检查点因此可给出真实读数

**联调结果**：36 条 × 2 阶段 = **72 次请求全部成功**（0 失败）；
PRE 块 `available: true`，例：`shift_est_mm = 39.287`、`visible_ratio = 1.0`、
`should_relook = false`（`evoi_cost_exceeds_gain(max=-0.032)`）。

### 2.5 顺带修掉的既有 bug

`evaluate_scene` 中 `pol_post, budget_post = make_relook_policy(...)` 之后调用的是
`pol.decide(...)`，而 `pol` 在该作用域未定义 ⇒ **回放模式下任何 episode 都会抛
`NameError`**。已改为 `pol_post.decide(...)`，并保留实时路径（`:669`）与
`pre_grasp_block`（`:140`）各自的 `pol`。

---

## 3. 附带完成：论文 HSV 表述更正

论文第 114 行原写「In both the headless MuJoCo+3DGS digital-twin verifier and the
browser-ready RealSense pipeline ... Fast vectorized HSV segmentation isolates
foreground rack points」。核查代码：

| 路径 | 实际实现 |
|---|---|
| 数字孪生（数据集生成） | `segment_rack_blue_mask` —— **绝对 RGB 通道上限**（`b≥70, b-r>28, b-g>12, r<115, g<155`） |
| 实机实时流 | `segment_rack_hsv_mask` —— **真 HSV**（OpenCV `inRange`，色相 97–125，含 `b-r>20`） |

所以原句把两条路混为一谈。已改为分别陈述。消融表的「HSV Heuristic」一行**不动**：
`hsv_cap_pseudo_probs` 确实是 HSV/对比度判据，行名成立。

编译：31 页、0 error、0 未定义引用、0 overfull；审计 49 项逐字核对通过。

---

## 4. 状态

| 项 | 之前 | 现在 |
|---|---|---|
| P7（PRE 相机帧） | ❌ 缺失 | ✅ 完成（144 张 + 目视核验） |
| P8（拉丁方调度） | ❌ 缺失 | ✅ 完成（池锁定 + 六序列 + 工作台接口 + 72/72 联调） |
| 招募唯一硬前置 | **两项皆缺** | **两项皆清** |
| 协议文字 | 未锁 | ⚠️ 有一处数字矛盾待裁定 |

**招募的技术前置已清零。** 剩下的是协议文字裁定（§2.3）与伦理手续本身。
