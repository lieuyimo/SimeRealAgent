# 跨机 WebRTC 联调诊断（12/8）

- 目标：检查 01 工程 B 的「从另一台电脑收到工作站视频」
- 拓扑：fedora `10.88.63.227`（wt0）/ `192.168.0.190`（WiFi） ←→ 本机 omarchy `192.168.0.11`（WiFi）/ `10.88.13.169`（wt0）
- 结果：**HTTP 信令与 UDP 均跨机可用，但 ICE 无法为对方 advertise 可达地址**

## 一、已证实的部分

| 层 | 结果 | 证据 |
|---|---|---|
| aiortc 1.14.0 服务 | ✅ 起在 fedora `0.0.0.0:8080` | `ss -tlnp` 显示 LISTEN，`localhost:8080` → 200 |
| 跨机 HTTP 信令 | ✅ | `curl http://10.88.63.227:8080` → 200；POST /offer 有响应 |
| **跨机 UDP** | ✅ | fedora `nc -ul 9999` 收到本机 `udp-hello-from-omarchy` |
| SDP 交换 | ✅ | client 收到 `ANSWER keys: ['sdp','type']` |
| **远端 track 建立** | ✅ | client 打印 `TRACK RECEIVED: video` |
| 视频帧 | ❌ | `frames = 0` |

## 二、根因：双方都只能 advertise 对方不可达的地址

### 本机侧

```
ip -br addr:  wlp3s0 192.168.0.11/24
              wt0    <POINTOPOINT,NOARP,UP,LOWER_UP>  ← 无普通地址列举，aioice/chromium 均跳过
ip route get 10.88.63.227 → dev wt0 src 10.88.13.169
```

- **chromium 候选**（加 `--disable-features=WebRtcHideLocalIpsWithMdns` 后）：
  `candidate:... 192.168.0.11 41728 typ host`（**只有 1 个**）
- **aiortc client 候选**：
  `192.168.0.11:59812`、`172.17.0.1:38599`、`172.20.0.1:35089`（**无 10.88.13.169**）

### fedora 侧

```
wlp2s0 192.168.0.190/24     ← 本机 ping 100% 丢包、ssh "No route to host"（AP 隔离）
wt0    10.88.63.227/16      ← 本机可达（ssh/UDP 均通）
```

### 结论

- 本机无法让对端看到 `10.88.13.169`
- fedora 无法让对端看到 `192.168.0.190`
- 即使 ICE 状态到 `completed`，也没有一条真正双向可用的候选对 → **DTLS 握手失败**

这与本机 headless 单机测试里发现的 mDNS 问题是**两个独立障碍**：
1. mDNS 隐藏（已用 `--disable-features=WebRtcHideLocalIpsWithMdns` 解决，候选恢复为真实 IP）
2. **POINTOPOINT 接口不被枚举**（未解决）

## 三、三条可解路径（按成本排序）

| 路径 | 做法 | 成本 | 备注 |
|---|---|---|---|
| **A. 同一无隔离子网** | 两台机器接同一交换机/同一 AP 且关闭 AP 隔离（或用有线） | 最低 | 一旦同子网，`192.168.0.x` 双向可达，现有代码直接能跑 |
| **B. 部署 TURN** | fedora 装 coturn，`webcam.py` 与 client 都配 `iceServers=[{urls:'turn:10.88.63.227:3478',...}]` | 中（~30 min） | 需修改示例的 RTCPeerConnection 配置；TURN 走 TCP 也能穿透 |
| **C. 手动候选注入** | 读 client SDP 端口，用 socat 在 wt0 上转发该 UDP 端口到实际绑定端口，再手改 SDP 注入 `10.88.13.169:cand_port` | 高（脆弱） | 仅适合一次性验证，不适合生产 |

**推荐 A**：检查 07 的真机联调本来也需要工作站与操作端在同一网络，这是最贴近真实的配置。

## 四、对项目的直接含义

1. **WebRTC 代码链路本身没问题**（服务、信令、track、UDP 都验证过），
   卡点纯粹是当前两台机器的网络拓扑。
2. 检查 01 的 B 项**不能标为已验证**，应标为「代码链路已验证，跨机视频待同子网环境」。
3. 若后续要做真实远程操作场景（操作员在另一地点），**TURN 是必需项**，不是可选优化。

## 五、复现命令

```bash
# fedora：起服务（已装 aiortc==1.14.0 + aiohttp 于 /tmp/webrtc-env）
ssh yimo@10.88.63.227 'bash /tmp/webrtc/run.sh'

# 本机：Python 接收端（自己 advertise 全部接口候选）
/tmp/webar-env/bin/python /tmp/wc-client.py http://10.88.63.227:8080 /tmp/wc-client

# 本机：浏览器端（需关 mDNS 隐藏）
#   chromium --disable-features=WebRtcHideLocalIpsWithMdns \
#            --force-webrtc-ip-handling-policy=default \
#            --autoplay-policy=no-user-gesture-required
```

关键脚本：`/tmp/wc-client.py`（已含 `addTransceiver("video", direction="recvonly")`，
缺少它服务端会报 `ValueError: None is not in list`）
