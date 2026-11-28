#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/yimo/Proj/My/VR-webAR
CAM_DIR="${CAM_DIR:-/tmp/webar_camera_pilot}"
cd /tmp/webar_revision/study
python3 server.py --port 8765 --log-dir /tmp/webar_study_pilot &
STUDY=$!
cd "$ROOT"
PYTHONPATH=src MUJOCO_GL=egl third_party/.venv_autobio/bin/python \
  scripts/serve_webar_pilot.py --host 127.0.0.1 --port 8767 \
  --route-a-cam-dir "$CAM_DIR" &
CAM=$!
trap 'kill $STUDY $CAM 2>/dev/null || true' EXIT INT TERM
echo "study  http://127.0.0.1:8765"
echo "capture http://127.0.0.1:8767/index.html"
wait
