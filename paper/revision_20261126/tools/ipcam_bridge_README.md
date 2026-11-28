# 手机 IP Webcam → 采集页桥（无 USB webcam 方案）

适用：手机只支持“文件传输/反向充电”，没有原生 USB webcam；电脑连手机热点。

已验证：mock 图片 → 采集页 `webcamVideo` 收到 828×1170 视频流；`/api/*` 能转发到采集页。

## 1. 手机

1. 安装 **IP Webcam**（Pavel Khlebnikov）。
2. 打开 App → 底部 **Start server**；用后置摄像头；关闭登录/认证。
3. 记下 App 显示的地址，一般是 `http://<手机IP>:8080`。
4. 保持热点开启、屏幕常亮；手机固定看桌面。

## 2. 电脑确认

```bash
ip route | grep default          # 热点网关，通常就是手机 IP
curl -s -m 3 -o /tmp/shot.jpg http://<手机IP>:8080/shot.jpg
file /tmp/shot.jpg               # 应为 JPEG
```

如果 `shot.jpg` 不是 JPEG 或 404，看 App 的页面/说明，换端口或路径。

## 3. 启动桥

采集页服务器（8767，日志写 `/tmp`）：

```bash
PYTHONPATH=src MUJOCO_GL=egl third_party/.venv_autobio/bin/python \
  scripts/serve_webar_pilot.py --host 127.0.0.1 --port 8767 \
  --route-a-cam-dir /tmp/webar_camera_pilot
```

桥（8770）：

```bash
python3 /tmp/webar_revision/tools/ipcam_bridge.py \
  --phone-url http://<手机IP>:8080/shot.jpg \
  --api-base http://127.0.0.1:8767 --port 8770
```

打开：

**http://127.0.0.1:8770/index.html**

在页面上：
1. `Camera source` 选 **live_webcam**；
2. 点 **Start webcam**；应看到手机后置画面；
3. 勾选 “Physical 50 mL graduated tube + printed A4 sheet verified…”；
4. `Viewing Angle Tag` 选 custom，填 `oblique_35deg`；
5. `Webcam fovy_deg` 先填 60；
6. 点击试管 → 读尺/填 `h_true_mm` → Save。

日志：`/tmp/webar_camera_pilot/camera_oblique_trials.jsonl`。

## 4. 注意

- 桥用 `/snapshot` 每 100 ms 取一次 `shot.jpg`，约 10 fps；对静态标定足够，不是高帧率视频。
- 页面必须用 **8770**（桥接版）；8767 是原始页面，仍会调用笔记本前置摄像头。
- 如果 `/snapshot` 返回 503：手机 App 没启动、IP/端口不对，或热点断了。
- 论文中描述为“手机单目摄像头（IP Webcam 10 Hz 快照流）”，不要写成工业相机/硬件同步采集。
