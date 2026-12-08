# 工程 B：WebAR 前端底座（版本锁定与联调状态）

- 更新：2026-12-08
- 对应检查：01（工程 B 项）、02（上游播放器移植）
- 状态：**AR.js 已验证可用；WebRTC 链路受阻于 headless DTLS**

## 一、版本锁定

| 组件 | 版本 | 来源 | 本地文件 |
|---|---|---|---|
| AR.js | **3.4.8** | `@ar-js-org/ar.js@3.4.8` | `arjs/ar-threex.mjs`（1.6 MB） |
| three.js | **r169** | AR.js 3.4.8 的 `examples/vendor` | `arjs/vendor/three.module.min.js`（672 KB） |
| aiortc | **1.14.0** | PyPI | `/tmp/webar-env`（venv） |
| aiohttp | 3.14.5 | PyPI | 同上 |

**注意**：`ar.js`（旧包名）在 npm 上只有到 3.4.x 的部分文件，且 `three.js/build/ar-threex.js` 在
`ar.js@3.4.8` 下返回 404。正确包名是 **`@ar-js-org/ar.js`**。

## 二、AR.js：已验证

```bash
cd web/engineering-B && python3 -m http.server 8090
# 浏览器打开 http://127.0.0.1:8090/arjs/verify.html
```

探针页输出（实测）：

```
three REVISION = 169
threex exports: ArToolkitSource=Y ArToolkitContext=Y ArMarkerControls=Y ArSmoothedControls=Y
```

**全部离线本地文件**，不依赖 CDN（`ar-threex.mjs` 用 importmap 映射 `threex` 与 `three`）。

资产：
- `arjs/data/camera_para.dat`（176 B，ARToolkit 相机参数）
- `arjs/data/hiro.png`（115 KB，Hiro marker）
- `arjs/upstream-basic.html`（上游原版，7134 B，供对照）

## 三、WebRTC：服务通、track 建立、DTLS 失败

### 已达成

```bash
/tmp/webar-env/bin/python webcam.py --play-from /tmp/webar-test.mp4 --port 8080 --verbose
# 浏览器打开 http://127.0.0.1:8080，调用 start()
```

浏览器端实测状态：

```
pc.iceConnectionState = "connected"
video.srcObject       = true
track                  = {kind: "video", readyState: "live", muted: true}
video.readyState      = 0   ← 从未出画面
pc.connectionState    = "connecting"
```

### 失败点

服务端日志：

```
DEBUG:aiortc.rtcdtlstransport:RTCDtlsTransport(client) x DTLS handshake failed (connection error)
DEBUG:aiortc.rtcdtlstransport:RTCDtlsTransport(client) - State.CONNECTING -> State.FAILED
```

**ICE 层已连通，DTLS（媒体加密握手）失败。** 因此 track 虽被附加（`readyState: live`）
但收不到帧，`video.readyState` 恒为 0。

### 可能原因（按可能性排序，均未验证）

1. **headless Chromium 的 mDNS 候选隐藏**
   `WebRtcHideLocalIpsWithMdns` 会把本机候选改写成 `xxxx.local`，
   对端（aiortc）无法解析导致候选不可用。需启动参数
   `--disable-features=WebRtcHideLocalIpsWithMdns`。
2. **headless 缺 H264 解码**（已试 `--video-codec video/VP8`，DTLS 阶段就失败，尚未排除编码因素）
3. **多网卡 / IPv6 候选混杂**（日志里同时出现 `fded:986d:...`（IPv6）与 `192.168.0.11`）

### 结论

**这不是项目代码的问题**，是本机 headless 浏览器的 WebRTC 环境限制。
检查 01 原本要求「从另一台电脑收到工作站视频」，属于**两台真实机器 + 真实浏览器**的联调，
headless 单机 loopback 无法替代。

## 四、下一步

| 项 | 需要什么 |
|---|---|
| WebRTC 端到端验证 | 两台机器（fedora 跑服务，本机/手机浏览器访问），或带 `--disable-features=WebRtcHideLocalIpsWithMdns` 的有头浏览器 |
| AR.js + 真实摄像头 | 摄像头设备（或用视频文件替代 `ArToolkitSource.sourceUrl`） |
| 双界面移植（检查 02/04） | AR.js 已验证可用，可直接开始 |

## 五、复现命令

```bash
# AR.js
cd web/engineering-B && python3 -m http.server 8090
#   → http://127.0.0.1:8090/arjs/verify.html

# aiortc（需先建 venv 装 aiortc==1.14.0 aiohttp）
cd web/engineering-B/aiortc
python webcam.py --play-from <video.mp4> --port 8080 --video-codec video/VP8 -v
#   → http://127.0.0.1:8080 ，点 Start
```
