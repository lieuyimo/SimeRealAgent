# 技术债登记：C 分支的 ArUco 观测源

- 登记日期：2026-12-06
- 登记人：Pi（代 yimo 记录）
- 状态：**未偿**，已用替代方案绕行

## 债是什么

`protocol.json` 里 C 分支原定用「俯视 RGB + ArUco 标记 + solvePnP」得到管架位姿，
只依赖可部署观测（禁止使用仿真真值）。

实测结论：**在 mjlab 当前场景中无法渲染出可检测的 ArUco 标记。**

## 已排除的可能（不必重复排查）

| 尝试 | 结果 |
|---|---|
| 用 `gs_front_cam_rgb` 原样渲染（hybrid） | 抛 `FileNotFoundError: missing PLY: lab1.ply`，缺 3DGS 资产 |
| 换成 `CameraSensorCfg`（mujoco_only） | ✅ 可渲染，640×480 uint8，场景正常 |
| 场景内是否存在标记 | ❌ 不存在：`DICT_4X4_50/5X5_50/6X6_250/7X7_1000` 四种字典**全零检出** |
| 运行中注入 geom（改 `model.spec`） | ❌ `model.spec is None`，mjlab 建完环境即丢弃 spec |
| 在 `cfg.scene` 加实体（plane） | ✅ 注入成功，但平面在画面外/近边缘 |
| 在 `cfg.scene` 加实体（box + 贴图） | ⚠️ 盒子渲染成功但**贴图纯黑**，材质未取到纹理 |
| `MjsTexture.texrepeat` / `.uniform` | ❌ 该 MuJoCo 版本的 `MjsTexture` 没有这两个属性 |

## 当前绕行方案（临时，必须替换）

C 分支的位姿估计改为：**真实管架位姿 + 按实测误差标定的噪声**，σ 对齐 DemoTeach 实测的
**2.05 mm** 对齐误差（同刊 `10.1007/s10055-026-01408-0` §5.6，24 点均值，范围 0.43–5.15 mm）。

影响：
- 保留了 C 的科学含义（用有误差的观测去修正，看能否改善落座）
- **失去了「从图像端到端算出来」这一环**
- 论文方法节若声称「只用可部署观测」，必须改写为「仿真的基准位姿估计，误差按实测标定」

## 补上的验收标准

1. 场景内出现可检出、可解 PnP 的标记（四种字典至少 DICT_4X4_50 命中）
2. 该标记的**重投影残差 < 1.0 px**
3. 与真实工位同构：标记尺寸 36 mm、贴在 A4 标定板对应位置（`tag_center_rack_m = [0.115, 0, 0.035]`）
4. C 分支用该图像链路重跑，与噪声替代方案的结论做对照

## 建议排查方向（下次动它时先看这几条）

- 用 **XML 写材质**而不是 spec-time API（`<texture type="2d" file="tag3.png"/>` + `<material texrepeat="1 1" texture="aruco_tag3"/>`），排除 SDK 属性缺失
- 检查 `model.assets` 路径解析：`MjsTexture.file` 可能相对 spec 的 assets 目录而非绝对路径
- 考虑 `mjTEXTURE_2D` 的 `builtin` 方案，或直接把 PNG 转成 `rgb1/rgb2` 参数化（只适合两块色的标记）
- 检查 mjlab 编译时是否丢弃了未使用的材质/纹理
