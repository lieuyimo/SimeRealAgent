# WebAR 双标记界面（估计孔心版）

## 文件

| 文件 | 作用 |
|---|---|
| `double-marker.html` | 主界面：点孔 → 逻辑目标 → 双标记（空心环=目标，实心点=实际）+ 不确定圈 |
| `align-tool.html` | 标定工具：手动对齐测偏移，读出后固化，不需要每次手动 |
| `scene-data.json` | 孔心真值 + **RGB-D 配准的估计孔心** + 相机内参/外参 |
| `bg_normal.png` | 背景（gs sensor 渲染） |
| `register_rack_icp.py` | RGB-D 配准（PCA+4候选+ICP），产出 `estimated` |

## 现在用的是估计，不是真值

界面默认 `window.__useEst = true`，孔心来自 **RGB-D 配准**（仅用观测）：

```
深度噪声 σ=2mm → P95 孔心误差 10.19 mm
```

点「切换 估计/真值」可对照两者差异。

## 不确定圈

蓝色环外的**淡蓝大圈**半径 = P95 误差（换算成像素）。这不是装饰——
它把「这个标记有多不确定」直接画出来，避免让人误以为标记精确。

## 四个事件

| 按钮 | 环（目标） | 点（实际） |
|---|---|---|
| 正常放置 | 目标孔心 | 同一孔 |
| 用户确认后移架 | **跟架移到新孔心** | 同一孔（管子待放到新孔心） |
| 放置后再移架 | 跟架移动 | **留在原处** → 分离 |
| 误入邻孔 | 目标孔心 | **邻孔** → 分离 |

## 验证（自动化）

```js
window.__webar.probe()      // {event, targetId, ringScreen, dotScreen, useEstimated, estP95mm}
window.__webar.pick('slot_2/3,1')
window.__webar.setEvent('moved_after')
window.__useEst             // true = 用估计，false = 用真值
```

实测四事件屏幕位置（640×480，估计模式）：

```
normal        ring [114,380]  dot [114,380]   重合
moved         ring [121,362]  dot [121,362]   跟架
moved_after   ring [121,362]  dot [113,376]   分离
neighbor      ring [114,380]  dot [ 92,380]   邻孔
```

## 启动

```bash
cd web/engineering-B && python3 -m http.server 8090
# http://127.0.0.1:8090/scene/double-marker.html
```

## 已知限制

1. **投影用 MuJoCo 内参**（fx/fy/cx/cy），不是 fovy —— 主点不在图像中心（cx=322.63, cy=242.50）
2. **孔口高度 0.060 m** 来自 MJCF 立柱顶面（架体 z 范围 0–60 mm）
3. 背景图与配准的相机位姿**同源**（同一次 reset 导出）；不同源会导致几十 px 的漂移
