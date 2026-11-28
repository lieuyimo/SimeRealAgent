#!/usr/bin/env bash
# Repo-local launcher for physical WebAR oblique-camera calibration capture.
#
# Usage:
#   # Laptop / USB webcam capture (port 8767):
#   ./paper/revision_20261126/start_camera_capture.sh
#
#   # Phone IP Webcam bridge (starts capture server on 8767 + bridge on 8770):
#   ./paper/revision_20261126/start_camera_capture.sh http://<phone-ip>:8080/shot.jpg
#   ./paper/revision_20261126/start_camera_capture.sh https://<phone-ip>:4444/video/mjpeg --insecure
#
#   # Custom log directory:
#   CAM_DIR=/path/to/output ./paper/revision_20261126/start_camera_capture.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

CAM_DIR="${CAM_DIR:-$REPO_ROOT/experiments/route_a_validation/camera_oblique_real}"
HOST="${HOST:-127.0.0.1}"
CAP_PORT="${CAP_PORT:-8767}"
BRIDGE_PORT="${BRIDGE_PORT:-8770}"
IPCAM_WEB_DIR="${IPCAM_WEB_DIR:-/tmp/webar_ipcam_web}"

PHONE_URL=""
INSECURE_FLAG=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [PHONE_URL] [--insecure] [--cam-dir DIR] [--port PORT] [--bridge-port PORT]

Launches scripts/serve_webar_pilot.py (default port 8767) logging Route A camera trials to:
  CAM_DIR=$CAM_DIR

When PHONE_URL is supplied (e.g. http://<phone-ip>:8080/shot.jpg), also launches
paper/revision_20261126/tools/ipcam_bridge.py on port 8770 proxying /api/* to port 8767.

Options:
  --phone-url URL    Phone IP Webcam MJPEG or JPEG snapshot URL (same as positional arg)
  --insecure         Skip TLS verification for self-signed phone HTTPS streams
  --cam-dir DIR      Override output log directory (env: CAM_DIR)
  --port PORT        Capture server port (default: 8767; env: CAP_PORT)
  --bridge-port PORT IP Webcam bridge port (default: 8770; env: BRIDGE_PORT)
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --insecure)
      INSECURE_FLAG=(--insecure)
      shift
      ;;
    --phone-url)
      PHONE_URL="${2:?missing value for --phone-url}"
      shift 2
      ;;
    --cam-dir)
      CAM_DIR="${2:?missing value for --cam-dir}"
      shift 2
      ;;
    --port)
      CAP_PORT="${2:?missing value for --port}"
      shift 2
      ;;
    --bridge-port)
      BRIDGE_PORT="${2:?missing value for --bridge-port}"
      shift 2
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -z "$PHONE_URL" ]]; then
        PHONE_URL="$1"
        shift
      else
        echo "Unexpected extra argument: $1" >&2
        usage >&2
        exit 2
      fi
      ;;
  esac
done

if [[ -x "$REPO_ROOT/third_party/.venv_autobio/bin/python" ]]; then
  PYTHON_BIN="$REPO_ROOT/third_party/.venv_autobio/bin/python"
else
  PYTHON_BIN="python3"
fi

mkdir -p "$CAM_DIR"

CAP_PID=""
BRIDGE_PID=""
cleanup() {
  if [[ -n "$BRIDGE_PID" ]]; then
    kill "$BRIDGE_PID" 2>/dev/null || true
  fi
  if [[ -n "$CAP_PID" ]]; then
    kill "$CAP_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

cd "$REPO_ROOT"
PYTHONPATH=src MUJOCO_GL=egl "$PYTHON_BIN" \
  "$REPO_ROOT/scripts/serve_webar_pilot.py" \
  --host "$HOST" \
  --port "$CAP_PORT" \
  --route-a-cam-dir "$CAM_DIR" &
CAP_PID=$!

echo "WebAR capture server : http://${HOST}:${CAP_PORT}/index.html"
echo "Route A camera logs  : ${CAM_DIR}/camera_oblique_trials.jsonl"
echo "Failed attempts log  : ${CAM_DIR}/camera_oblique_failed_attempts.jsonl"
echo "Phantom lookup table : ${SCRIPT_DIR}/tools/ring_reference_phantom.json"

if [[ -n "$PHONE_URL" ]]; then
  BRIDGE_WEB_DIR="$IPCAM_WEB_DIR"
  if [[ ! -f "$BRIDGE_WEB_DIR/index.html" ]]; then
    BRIDGE_WEB_DIR="$REPO_ROOT/web/webar_pilot"
    echo "NOTE: $IPCAM_WEB_DIR/index.html not found; falling back to $BRIDGE_WEB_DIR" >&2
  fi
  python3 "$SCRIPT_DIR/tools/ipcam_bridge.py" \
    --phone-url "$PHONE_URL" \
    --api-base "http://${HOST}:${CAP_PORT}" \
    --port "$BRIDGE_PORT" \
    --web-dir "$BRIDGE_WEB_DIR" \
    "${INSECURE_FLAG[@]}" &
  BRIDGE_PID=$!
  echo "Phone IP Webcam URL  : ${PHONE_URL}"
  echo "Bridge capture UI    : http://${HOST}:${BRIDGE_PORT}/index.html"
fi

echo "Press Ctrl-C to stop."
wait
