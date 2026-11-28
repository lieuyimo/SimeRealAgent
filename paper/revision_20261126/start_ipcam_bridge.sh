#!/usr/bin/env bash
set -euo pipefail
PHONE_URL="${1:?usage: $0 <snapshot-or-mjpeg-url> [--insecure]}"
EXTRA=()
if [[ "${2:-}" == "--insecure" ]]; then EXTRA=(--insecure); fi
python3 /tmp/webar_revision/tools/ipcam_bridge.py \
  --phone-url "$PHONE_URL" "${EXTRA[@]}" \
  --api-base http://127.0.0.1:8767 --port 8770
