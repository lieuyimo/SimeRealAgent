# WebAR 双标记界面（真实渲染版）

## 文件

| 文件 | 作用 |
|---|---|
| `double-marker.html` | 主界面：环=Agent 缓存目标，点=试管实际位置，「补看一次」开关 |
| `align-tool.html` | 手动对齐标定工具（一次性） |
| `scene-data.json` | 四事件的真值/估计孔心、试管位姿、配准诊断、相机内外参 |
| `bg_normal.png` / `bg_neighbor.png` / `bg_moved.png` / `bg_moved_after.png` | **四个事件各自的真实渲染** |
| `../../runs/check04-20261215/rgbd/` | 配准实现与消融脚本 |

## 画面上只有两样东西

| 元素 | 含义 |
|---|---|
| **蓝色空心环** | 目标孔位 = Agent 首次观察后**缓存**的估计，移架后不更新 |
| **橙色实心点** | 试管实际位置（带一条竖线连到管盖，标明这个点属于那支管子） |

**要不要处置 = 这两个重不重合。** 环点间距显示在面板里。

## 「补看一次」按钮

把环从「首次观察的缓存估计」换成「当前态重新配准的估计」。这就是补看的收益：

| 事件 | 不补看 | 补看一次 |
|---|---|---|
| normal | 0.2 mm | 0.2 mm |
| neighbor | 35.9 mm | 35.6 mm |
| moved | 44.2 mm | **0 mm** |
| moved_after | 45.1 mm | **0.3 mm** |

**补看的收益恰好出现在"世界变了"的时候**——架子没动时补看是白看。

## 四个事件的语义

| 事件 | 发生了什么 | 环 | 点 |
|---|---|---|---|
| normal | 架子没动，管子在 R3C1 | 缓存 R3C1（对） | 试管在 R3C1 |
| neighbor | 架子没动，管子放进了 R4C1 | 缓存 R3C1（对） | 试管在 R4C1 → 差 36 mm |
| moved | 架子移 45 mm，**管子还没插** | 缓存老位置（**过期**） | 当前目标孔 |
| moved_after | 架子移 45 mm，管子跟着走 | 缓存老位置（**过期**） | 试管在新位置 |

`moved` 与 `moved_after` 的区别：前者还能补救（放之前），后者管子已经放对但**缓存位置过期**，
不补看会报错位置。

## 背景图与叠加层同源

四张背景图是**各自真实渲染**的（架子 mocap 与试管 qpos 真的被改了），不是同一张图换叠加层。
所以图里的试管位置可以和橙点互相印证。

出图路径（`mujoco.Renderer` 在这个 env 上渲染出错误场景，不能用）：

```python
env.sim.forward()
env.step(zero_action)                   # 传感器只在 step 时重渲染（带缓存）
img = env.obs_buf["gs_front_cam_rgb"]
```

## 自动化验证

```js
window.__webar.probe()        // {event, relook, ringScreen, dotScreen, gapMM, reg, tube, actualHole}
window.__webar.setEvent('moved_after')
window.__webar.setRelook(true)
```

实测（640×480）：

```
normal       ring [121,373]  dot [121,373]  sep  0 px   gap  0.2 mm
neighbor     ring [121,373]  dot [100,374]  sep 21 px   gap 35.9 mm
moved        ring [121,373]  dot [147,373]  sep 26 px   gap 44.2 mm → 补看后 0
moved_after  ring [121,373]  dot [148,373]  sep 26 px   gap 45.1 mm → 补看后 0.3
```

## 已知限制

1. **点（试管位置）用的是仿真真值**，真机上应由试管检测给出——那是另一条感知链路。
2. **环的 P95 是 5.2–6.8 mm**；孔距 36 mm，所以不会画到邻孔上。
3. **「±P95」默认不画**：10 mm 在 1.05 m 处只有 ≈6 px，真实比例画不出来；勾选后放大 3× 并标注倍数。
4. **配准的 ROI 仍由真值投影限定**——"怎么找到架子"还没做。
