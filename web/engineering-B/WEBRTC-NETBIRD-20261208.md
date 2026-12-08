# netbird 路径下的 WebRTC 联调（12/8 第二轮）

- 手段：两机已在同一 **netbird** 网络（`omarchy` = `10.88.13.169`，`fedora` = `10.88.63.227`，接口 `wt0`）
- 结论：**网络层已打通到 STUN 与大包 UDP，DTLS 握手仍超时**

## 一、逐步验证结果

| 步骤 | 结果 | 证据 |
|---|---|---|
| netbird 状态 | ✅ 两机 Connected，同 10.88/16 网段 | 本机 `netbird status`：`NetBird IP: 10.88.13.169/16`，`Peers 4/8` |
| 跨机 HTTP 信令 | ✅ | `curl http://10.88.63.227:8080` → 200；POST /offer 正常返回 |
| **跨机 UDP 小包** | ✅ | fedora 收到 `udp-hello-from-omarchy` |
| **跨机 UDP 大包** | ✅ | 100 / 800 / 1200 / 1400 / **2000 字节全部收到**（Python 持续接收端） |
| SDP 交换 | ✅ | `setup: actpass`（offer）→ `setup: active`（answer） |
| 远端 track | ✅ | `TRACK RECEIVED: video` |
| **ICE 双向 STUN** | ✅ | fedora 日志：`< ('10.88.13.169', 45993) BINDING REQUEST`（controlling）与 `> ... REQUEST`（controlled）**双向都有响应** |
| DTLS 角色协商 | ✅ | 本机 `RTCDtlsTransport(server)`，fedora `RTCDtlsTransport(client)`，符合 `setup` 语义 |
| **DTLS 握手** | ❌ | 两端均 `DTLS handling timeout`；本机 `State.CONNECTING -> State.FAILED` |
| 视频帧 | ❌ | `frames = 0` |

## 二、排除的假设

| 假设 | 是否排除 | 依据 |
|---|---|---|
| mDNS 隐藏本地 IP | ✅ 已排除（已解决） | `--disable-features=WebRtcHideLocalIpsWithMdns` 后候选恢复真实 IP |
| 候选不含 netbird 地址 | ✅ 已排除 | 完整 SDP 含 `10.88.13.169:36402 typ host`（此前 `[:3]` 截断导致误判） |
| IPv6 单向导致失败 | ✅ 已排除 | 强制 IPv4-only 后 ICE 仍 completed、DTLS 仍超时；且 IPv4 STUN 双向成功 |
| MTU 1280 导致大包丢 | ✅ 已排除 | 2000 字节 UDP 双向可达 |
| DTLS 角色冲突 | ✅ 已排除 | 两端角色与 `setup` 属性一致（本机 server / fedora client） |
| 端口/候选对错误 | ⚠️ 部分排除 | 双方 STUN 在同一五元组上双向成功，DTLS 用同一 socket |

## 三、仍未定位的一点

**STUN 包（约 100 字节）双向通，DTLS 包却不达。**

用同样的 UDP socket，同样的地址对。剩下的可能：

1. **DTLS 首包被路径上的某种过滤丢弃**（按 payload 特征而非端口）
   netbird 的 WireGuard 隧道理论上不应区分 payload，但不排除中间有 QoS/DPI。
2. **netbird `Lazy connection: true`** 在 DTLS 多往返期间进入 idle，导致后续包丢失。
3. **aiortc 1.14.0 的 DTLS 实现与 webcam.py 示例的交互细节**
   （两端都报 timeout，而非 certificate/handshake error，指向"没收到包"而非"验签失败"）。

**未验证的原因**：本机无 `tcpdump`、无 sudo 免密，无法抓包确认 fedora 是否真的发出了 DTLS 包。

## 四、建议

| 方案 | 说明 | 成本 |
|---|---|---|
| **A. TURN over TCP** | fedora 装 coturn，`iceServers=[{urls:'turn:10.88.63.227:3478?transport=tcp'}]`，绕开 UDP payload 层 | ~30 min |
| **B. 检查 netbird lazy connection** | `netbird up --disable-lazy-connection` 或配置里关掉，然后重试 | ~10 min，**建议先试这个** |
| **C. 同子网直连** | 回到 192.168.0.x（需关 AP 隔离） | 最低，但有环境依赖 |
| D. 抓包定位 | 需 tcpdump 权限 | 需 sudo |

**推荐顺序：B → A → C。** B 成本最低且与已定位的可疑点直接对应。

## 五、结论定性

检查 01 的工程 B 项应记为：

> **WebRTC 代码链路已验证到 ICE/STUN 与大包 UDP 层；DTLS 握手在 netbird 路径上超时，未定位到具体环节（建议先关 lazy connection 再试 TURN over TCP）。跨机视频未成功。**

这比第一轮（"网络拓扑不可达"）进了一大步：**netbird 已经解决了地址可达问题**，剩下的是一层更细的传输问题。


---

# 追加：netbird 走的是 Relayed 路径，不是 P2P

## 一、决定性事实

`netbird status -d` 显示本机与 fedora 之间的连接：

```
fedora-200-163.netbird.selfhosted:
  NetBird IP: 10.88.63.227
  Status: Connected
  Connection type: **Relayed**
  Relay server address: rels://relay.yimolieu.top:28417
  Last WireGuard handshake: 53 seconds ago
  Transfer status (received/sent) 2.3 MiB / **4.5 MiB**
```

fedora 侧同样显示 `Connection type: Relayed`。

**两机是经中继服务器通信，不是点对点直连。**

原因：两机都在 `192.168.0.0/24` 但 WiFi AP 隔离（本机 ping `192.168.0.190` 100% 丢包），
内网地址不可互达；外网地址又需要 hairpin NAT 才能打洞。netbird 因此回落到 relay。

## 二、RTT 与抖动

```
ping 10.88.63.227:  min 21.5 / avg 59.2 / max 104.6 / mdev 28.1 ms
```

平均 59 ms，抖动 28 ms，峰值 105 ms。不是"超高延迟"（远低于常见 RTCP 超时），
但**抖动幅度是平均值的近半**。

## 三、排除 lazy connection 作为可配项

`netbird up --help` 中**没有** `--disable-lazy-connection`
（`Lazy connection: true` 是内部行为，不可通过 flag 关闭）。

可用但相关的 flags：

| flag | 说明 |
|---|---|
| `--disable-ipv6` | 禁用 IPv6 overlay（本轮已用 IPv4-only 方式等效验证） |
| `--mtu uint16` | 改 WireGuard MTU（默认 1280） |
| `--enable-local-metrics` | 暴露 `127.0.0.1:9191/metrics`，含 P2P vs relay 状态 |
| `--external-ip-map` | 指定公网映射 |

## 四、排除 consent freshness 作为原因

`aioice/ice.py:1302` 的 `query_consent()` 只在 `connect()` 成功后启动；
本轮 DTLS 失败发生在 ICE 成功后、媒体建立前，因此日志中的 `Consent to send expired`
是**后续**状态，不是 DTLS 失败的原因。

## 五、当前最可能的原因

**Relayed 路径上 DTLS 的多包往返不能稳定完成**。

支持这一判断的三点：

1. STUN（单请求-响应，可重传）双向成功；DTLS（连续多包握手）失败
2. 传输统计 **sent 4.5 MiB / received 2.3 MiB**，发送量是接收的近两倍 ——
   符合"持续重传但收不到响应"的模式
3. 两机 ICMP/UDP 大包均可达，说明不是 MTU 或基本连通性

## 六、建议（按成功率排序）

| 方案 | 做法 | 预期 |
|---|---|---|
| **A. 让 netbird 走 P2P** | 两台接同一交换机，或关闭 WiFi AP 隔离；或其中一台改有线 | 最可能直接解决——P2P 路径无 relay 的中转开销与抖动 |
| B. TURN over TCP | fedora 装 coturn，`iceServers` 加 `turn:10.88.63.227:3478?transport=tcp` | 绕开 UDP 层，TCP 有可靠传输 |
| C. 调小 MTU | `netbird up --mtu 1200`（两机） | 成本低，但本测试显示大包可达，收益不确定 |
| D. 抓包定位 | 需 `tcpdump` + sudo | 能给出确切丢包位置 |

**推荐 A。** 检查 07 的真机联调本就需要工作站与操作端在同一网络，
P2P 是更贴近真实的配置，而且不用改任何代码。
