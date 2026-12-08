#!/bin/bash
# 在 4070 机器上一键部署 aiortc WebRTC 服务
set -e
D=$HOME/webrtc-test
mkdir -p "$D" && cd "$D"

echo "=== 1. 环境"
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if ! command -v uv >/dev/null; then
  echo "  缺 uv，尝试 pip 安装 aiortc"
  python3 -m venv .venv 2>/dev/null || python3 -m venv .venv
  .venv/bin/python -m pip install -q "aiortc==1.14.0" aiohttp
  PY="$D/.venv/bin/python"
else
  uv venv .venv -p 3.12 2>&1 | tail -1
  uv pip install -p .venv/bin/python -q "aiortc==1.14.0" aiohttp
  PY="$D/.venv/bin/python"
fi
"$PY" -c "import aiortc, aiohttp, av; print('aiortc', aiortc.__version__, 'aiohttp', aiohttp.__version__, 'av', av.__version__)"

echo "=== 2. 生成测试视频"
if command -v ffmpeg >/dev/null; then
  ffmpeg -y -f lavfi -i "testsrc2=size=640x480:rate=30" \
    -vf "drawtext=text='4070 %{frame_num}':fontsize=48:fontcolor=white:x=20:y=20" \
    -t 10 -pix_fmt yuv420p "$D/test.mp4" 2>&1 | tail -1
else
  echo "  缺 ffmpeg，无法生成测试视频；请手动放一个 mp4 到 $D/test.mp4"
fi

echo "=== 3. 启动服务（前台，端口 8080）"
cat > "$D/run.sh" <<RUN
#!/bin/bash
cd "$D"
exec "$PY" webcam.py --play-from "$D/test.mp4" --host 0.0.0.0 --port 8080 --video-codec video/VP8 -v
RUN
chmod +x "$D/run.sh"
echo "  部署完成。启动: bash $D/run.sh"
echo "  本机 IP: $(hostname -I | awk '{print $1}')"
echo "  浏览器访问: http://<本机IP>:8080 （点 Start）"
