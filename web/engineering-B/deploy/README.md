# 4070 部署包

三个文件 + 一个脚本：

```
setup-4070.sh   一键：建 venv、装 aiortc==1.14.0 + aiohttp、生成测试视频、写 run.sh
webcam.py       aiortc 1.14.0 的 examples/webcam（未改）
client.js       同上
index.html      同上
wc-client.py    Python 接收端（含 recvonly transceiver + netbird IPv4 限制，按需改 _NB_IP）
```

## 用法

```bash
scp setup-4070.sh webcam.py client.js index.html <user>@<4070-ip>:~/
ssh <user>@<4070-ip> 'bash setup-4070.sh'
ssh <user>@<4070-ip> 'bash ~/webrtc-test/run.sh'   # 前台跑，或 nohup
```

然后在本机浏览器打开 `http://<4070-ip>:8080`，点 **Start**。

## 预期

- 若两机在同一 LAN 且无 AP 隔离，ICE 应走 **P2P host 候选**，DTLS 能完成，画面出现
- 若仍走 relay，会复现 fedora 那次的现象（ICE completed / DTLS timeout）

## 判据

成功 = `video.videoWidth > 0` 且画面在动。
失败排查顺序见 `web/engineering-B/WEBRTC-NETBIRD-20261208.md`。
