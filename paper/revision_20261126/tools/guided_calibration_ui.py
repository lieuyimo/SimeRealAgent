#!/usr/bin/env python3
"""Stdlib-only Chinese live-guided physical calibration wizard for Route A.

Guides the operator through the 2-session x 6-camera-station x 2-offset x 5-ring
(120-click; 60-click Session 1) tabletop calibration protocol using real-time
ArUco PnP guidance, visual schematics, a 2.5x aiming loupe, and transparent
proxying to `scripts/serve_webar_pilot.py`.

Zero external Python dependencies and zero external web CDNs.
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from typing import Any
import urllib.error
import urllib.parse
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8772
DEFAULT_SNAPSHOT_URL = "http://127.0.0.1:8770/snapshot"
DEFAULT_API_BASE = "http://127.0.0.1:8767"
DEFAULT_CAM_DIR = REPO_ROOT / "experiments" / "route_a_validation" / "camera_oblique_real"
DEFAULT_ARUCO_JS = REPO_ROOT / "web" / "webar_pilot" / "aruco_pnp.js"
DEFAULT_FOVY_DEG = 45.16

TRIALS_JSONL = "camera_oblique_trials.jsonl"
FAILURES_JSONL = "camera_oblique_failed_attempts.jsonl"
INTRINSICS_JSON = "camera_intrinsics.json"
UPSTREAM_ROUTE_A_PATH = "/api/route-a/camera-oblique"

SNAPSHOT_TIMEOUT_SEC = 4.0
API_PROXY_TIMEOUT_SEC = 15.0
JPEG_MAGIC = b"\xff\xd8"

# Local direct opener that ignores environment HTTP(S)_PROXY for loopback calls.
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server with address reuse and daemon worker threads."""

    allow_reuse_address = True
    daemon_threads = True


def _read_jsonl_safe(path: Path) -> list[dict[str, Any]]:
    """Read valid JSON object lines from a JSONL file without failing on missing files."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def load_wizard_state(cam_dir: Path, api_base: str, snapshot_url: str) -> dict[str, Any]:
    """Build `/api/wizard_state` from camera intrinsics and JSONL measurement logs."""
    cam_dir = Path(cam_dir).resolve()
    intrinsics_path = cam_dir / INTRINSICS_JSON
    fovy_deg = DEFAULT_FOVY_DEG
    fovy_deg_equiv: float | None = None
    calibration_id = "uncalibrated"
    rms_reproj_px: float | None = None
    image_size_px: list[int] | None = None
    intrinsics_loaded = False

    if intrinsics_path.is_file():
        try:
            intr = json.loads(intrinsics_path.read_text(encoding="utf-8"))
            if isinstance(intr, dict):
                intrinsics_loaded = True
                if isinstance(intr.get("fovy_deg_equiv"), (int, float)):
                    fovy_deg_equiv = float(intr["fovy_deg_equiv"])
                    fovy_deg = round(fovy_deg_equiv, 4)
                if intr.get("calibration_id"):
                    calibration_id = str(intr["calibration_id"])
                if isinstance(intr.get("rms_reproj_px"), (int, float)):
                    rms_reproj_px = round(float(intr["rms_reproj_px"]), 4)
                img_sz = intr.get("image_size_px")
                if (
                    isinstance(img_sz, list)
                    and len(img_sz) == 2
                    and all(isinstance(v, int) and v > 0 for v in img_sz)
                ):
                    image_size_px = img_sz
        except (OSError, json.JSONDecodeError, ValueError):
            intrinsics_loaded = False

    trials = _read_jsonl_safe(cam_dir / TRIALS_JSONL)
    failures = _read_jsonl_safe(cam_dir / FAILURES_JSONL)

    completed_key_counts: dict[str, int] = {}
    per_tag_counts: dict[str, int] = {}
    per_tag_rings_set: dict[str, set[int]] = {}

    for row in trials:
        view_tag = str(row.get("view_tag") or "").strip()
        h_true = row.get("h_true_mm")
        if not view_tag:
            continue
        per_tag_counts[view_tag] = per_tag_counts.get(view_tag, 0) + 1
        if isinstance(h_true, (int, float)):
            ring_int = int(round(float(h_true)))
            key = f"{view_tag}|{ring_int}"
            completed_key_counts[key] = completed_key_counts.get(key, 0) + 1
            per_tag_rings_set.setdefault(view_tag, set()).add(ring_int)

    failed_by_reason: dict[str, int] = {}
    for row in failures:
        reason = str(row.get("failure_reason") or "unknown")
        failed_by_reason[reason] = failed_by_reason.get(reason, 0) + 1

    recent_trials: list[dict[str, Any]] = []
    for row in trials[-8:][::-1]:
        recent_trials.append(
            {
                "timestamp": row.get("timestamp"),
                "view_tag": row.get("view_tag"),
                "h_true_mm": row.get("h_true_mm"),
                "h_sys_mm": row.get("h_sys_mm"),
                "cylinder_mm": row.get("cylinder_mm"),
                "planar_mm": row.get("planar_mm"),
                "delta_click_mm": row.get("delta_click_mm"),
                "elev_deg": row.get("elev_deg"),
                "pnp_reproj_err_px": row.get("pnp_reproj_err_px"),
                "marker_id_count": row.get("marker_id_count"),
                "capture_id": row.get("capture_id"),
            }
        )

    return {
        "intrinsics_loaded": intrinsics_loaded,
        "fovy_deg": fovy_deg,
        "fovy_deg_equiv": fovy_deg_equiv if fovy_deg_equiv is not None else fovy_deg,
        "calibration_id": calibration_id,
        "rms_reproj_px": rms_reproj_px,
        "image_size_px": image_size_px,
        "total_saved": len(trials),
        "total_failed": len(failures),
        "failed_by_reason": failed_by_reason,
        "completed_keys": sorted(completed_key_counts.keys()),
        "completed_key_counts": completed_key_counts,
        "per_tag_counts": per_tag_counts,
        "per_tag_rings": {k: sorted(v) for k, v in per_tag_rings_set.items()},
        "recent_trials": recent_trials,
        "cam_dir": str(cam_dir),
        "api_base": api_base,
        "snapshot_url": snapshot_url,
    }


def resolve_upstream_api_path(request_path: str) -> str:
    """Map wizard Route A proxy endpoints to `serve_webar_pilot.py`'s Route A endpoint."""
    parsed = urllib.parse.urlsplit(request_path)
    path = parsed.path
    if path in (
        "/api/route_a/camera_trial",
        "/api/route_a/camera_failure",
        "/api/route_a/camera_oblique",
        "/api/route-a/camera-oblique",
    ):
        target_path = UPSTREAM_ROUTE_A_PATH
    else:
        target_path = path
    return f"{target_path}?{parsed.query}" if parsed.query else target_path


def fetch_upstream_snapshot(snapshot_url: str, timeout: float = SNAPSHOT_TIMEOUT_SEC) -> tuple[int, bytes, str]:
    """Fetch a live JPEG frame from the configured snapshot URL."""
    req = urllib.request.Request(
        snapshot_url,
        headers={
            "User-Agent": "webar-guided-calibration-ui",
            "Cache-Control": "no-cache",
        },
        method="GET",
    )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            data = resp.read()
            ctype = resp.headers.get("Content-Type") or "image/jpeg"
            if len(data) < 2 or data[:2] != JPEG_MAGIC:
                return (
                    HTTPStatus.BAD_GATEWAY,
                    json.dumps({"error": "Upstream snapshot is not a valid JPEG"}).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
            return resp.status, data, ctype
    except urllib.error.HTTPError as exc:
        body = exc.read()
        ctype = exc.headers.get("Content-Type") or "text/plain; charset=utf-8"
        return exc.code, body, ctype
    except Exception as exc:
        err = json.dumps({"error": f"Snapshot upstream unavailable: {exc}"}).encode("utf-8")
        return HTTPStatus.BAD_GATEWAY, err, "application/json; charset=utf-8"


def proxy_upstream_api(
    api_base: str,
    request_path: str,
    method: str,
    body: bytes | None,
    content_type: str | None,
    timeout: float = API_PROXY_TIMEOUT_SEC,
) -> tuple[int, bytes, str]:
    """Transparently proxy a Route A request to `--api-base`."""
    upstream_rel = resolve_upstream_api_path(request_path)
    target_url = api_base.rstrip("/") + upstream_rel
    headers: dict[str, str] = {"User-Agent": "webar-guided-calibration-ui"}
    if content_type:
        headers["Content-Type"] = content_type
    elif method == "POST":
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(target_url, data=body, headers=headers, method=method)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            data = resp.read()
            ctype = resp.headers.get("Content-Type") or "application/json; charset=utf-8"
            return resp.status, data, ctype
    except urllib.error.HTTPError as exc:
        data = exc.read()
        ctype = exc.headers.get("Content-Type") or "application/json; charset=utf-8"
        return exc.code, data, ctype
    except Exception as exc:
        err = json.dumps({"status": "error", "error": f"API upstream unavailable: {exc}"}).encode("utf-8")
        return HTTPStatus.BAD_GATEWAY, err, "application/json; charset=utf-8"


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WebAR 物理桌面标定 · 实时引导采集向导</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #11192c;
    --panel-2: #162238;
    --border: #253452;
    --border-soft: #1d2a44;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --dim: #64748b;
    --green: #22c55e;
    --green-bg: rgba(34, 197, 94, 0.14);
    --green-border: rgba(34, 197, 94, 0.45);
    --amber: #f59e0b;
    --amber-bg: rgba(245, 158, 11, 0.14);
    --amber-border: rgba(245, 158, 11, 0.5);
    --red: #ef4444;
    --red-bg: rgba(239, 68, 68, 0.14);
    --red-border: rgba(239, 68, 68, 0.52);
    --blue: #38bdf8;
    --blue-bg: rgba(56, 189, 248, 0.14);
    --blue-border: rgba(56, 189, 248, 0.5);
    --yellow: #facc15;
    --coral: #fb7185;
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
    line-height: 1.45;
  }

  .topbar {
    position: sticky;
    top: 0;
    z-index: 20;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px 16px;
    padding: 10px 18px;
    background: rgba(11, 17, 32, 0.96);
    border-bottom: 1px solid var(--border);
    backdrop-filter: blur(8px);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand-title {
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.2px;
    color: #f8fafc;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--text);
    white-space: nowrap;
  }
  .pill.ok { background: var(--green-bg); border-color: var(--green-border); color: #86efac; }
  .pill.warn { background: var(--amber-bg); border-color: var(--amber-border); color: #fde68a; }
  .pill.err { background: var(--red-bg); border-color: var(--red-border); color: #fecaca; }
  .pill.info { background: var(--blue-bg); border-color: var(--blue-border); color: #bae6fd; }
  .dot-live {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
    display: inline-block;
    box-shadow: 0 0 8px var(--green);
  }
  .dot-live.offline {
    background: var(--red);
    box-shadow: 0 0 8px var(--red);
  }
  .topbar-right {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  .toggle-label {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
    padding: 4px 8px;
    border-radius: 8px;
    border: 1px solid var(--border-soft);
    background: var(--panel);
  }
  .toggle-label:hover { color: var(--text); border-color: var(--border); }
  .toggle-label input { accent-color: var(--blue); margin: 0; }

  .banner-slot {
    padding: 0 16px;
  }
  .alert-banner {
    margin-top: 10px;
    padding: 12px 16px;
    border-radius: 12px;
    border: 1.5px solid var(--blue-border);
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.16), rgba(30, 41, 59, 0.85));
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    animation: slideDown 0.22s ease-out;
  }
  .alert-banner.hidden { display: none; }
  .alert-banner.offset-shift {
    border-color: var(--red-border);
    background: linear-gradient(90deg, rgba(239, 68, 68, 0.22), rgba(127, 29, 29, 0.32));
  }
  .alert-banner.station-shift {
    border-color: var(--amber-border);
    background: linear-gradient(90deg, rgba(245, 158, 11, 0.20), rgba(120, 53, 15, 0.28));
  }
  .alert-banner.milestone {
    border-color: var(--green-border);
    background: linear-gradient(90deg, rgba(34, 197, 94, 0.24), rgba(20, 83, 45, 0.35));
  }
  .alert-banner-title {
    font-size: 15px;
    font-weight: 700;
    color: #f8fafc;
  }
  .alert-banner-sub {
    font-size: 13px;
    color: #dbeafe;
    margin-top: 2px;
  }
  .banner-actions {
    display: flex;
    gap: 8px;
    flex-shrink: 0;
  }
  @keyframes slideDown {
    from { opacity: 0; transform: translateY(-6px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .workspace {
    display: grid;
    grid-template-columns: 310px minmax(520px, 1fr) 295px;
    gap: 14px;
    padding: 14px 16px 22px;
    align-items: start;
    max-width: 1760px;
    margin: 0 auto;
  }
  @media (max-width: 1260px) {
    .workspace {
      grid-template-columns: 290px minmax(420px, 1fr);
    }
    .col-right {
      grid-column: 1 / -1;
    }
  }
  @media (max-width: 860px) {
    .workspace {
      grid-template-columns: 1fr;
    }
  }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px;
  }
  .card + .card { margin-top: 12px; }
  .card-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }
  .card-title {
    font-size: 13px;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: 0.2px;
  }
  .card-tag {
    font-size: 11px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
  }
  .schematic-svg {
    width: 100%;
    height: auto;
    display: block;
    background: #0d1526;
    border: 1px solid var(--border-soft);
    border-radius: 8px;
  }
  .schematic-caption {
    margin-top: 7px;
    font-size: 12px;
    color: var(--muted);
  }
  .schematic-caption strong { color: #f8fafc; }

  /* Center headline + meters */
  .step-hero {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 14px;
    border-radius: 12px;
    border: 1.5px solid var(--blue-border);
    background: linear-gradient(135deg, rgba(17, 25, 44, 0.98), rgba(22, 34, 56, 0.98));
    margin-bottom: 10px;
  }
  .step-hero.is-off9y {
    border-color: var(--red-border);
    background: linear-gradient(135deg, rgba(35, 16, 28, 0.96), rgba(22, 34, 56, 0.98));
  }
  .step-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-bottom: 4px;
  }
  .step-badge {
    font-size: 11.5px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 6px;
    background: rgba(56, 189, 248, 0.16);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .step-badge.off0 {
    background: rgba(59, 130, 246, 0.18);
    color: #93c5fd;
    border-color: rgba(59, 130, 246, 0.45);
  }
  .step-badge.off9y {
    background: rgba(239, 68, 68, 0.22);
    color: #fca5a5;
    border-color: rgba(239, 68, 68, 0.55);
  }
  .step-headline {
    font-size: 18px;
    font-weight: 800;
    color: #fef08a;
    letter-spacing: 0.2px;
  }
  .step-subline {
    font-size: 12.5px;
    color: #cbd5e1;
    margin-top: 2px;
  }
  .step-nav {
    display: flex;
    align-items: center;
    gap: 6px;
  }

  .meters-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 10px;
  }
  @media (max-width: 680px) {
    .meters-grid { grid-template-columns: 1fr; }
  }
  .meter-card {
    background: var(--panel);
    border: 1.5px solid var(--border);
    border-radius: 11px;
    padding: 9px 11px;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .meter-card.ok {
    border-color: var(--green-border);
    background: linear-gradient(180deg, rgba(34, 197, 94, 0.12), var(--panel));
  }
  .meter-card.warn {
    border-color: var(--amber-border);
    background: linear-gradient(180deg, rgba(245, 158, 11, 0.12), var(--panel));
  }
  .meter-card.err {
    border-color: var(--red-border);
    background: linear-gradient(180deg, rgba(239, 68, 68, 0.14), var(--panel));
  }
  .meter-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 6px;
  }
  .meter-name {
    font-size: 11.5px;
    font-weight: 700;
    color: var(--muted);
  }
  .meter-target {
    font-size: 11px;
    color: var(--dim);
    font-variant-numeric: tabular-nums;
  }
  .meter-val {
    font-size: 18px;
    font-weight: 800;
    color: #f8fafc;
    margin: 3px 0 4px;
    font-variant-numeric: tabular-nums;
  }
  .meter-bar {
    position: relative;
    height: 7px;
    border-radius: 999px;
    background: #0a1020;
    border: 1px solid var(--border-soft);
    margin: 4px 0 6px;
    overflow: visible;
  }
  .meter-zone {
    position: absolute;
    top: 0;
    bottom: 0;
    border-radius: 999px;
    background: rgba(34, 197, 94, 0.35);
    border: 1px solid rgba(34, 197, 94, 0.7);
  }
  .meter-dot {
    position: absolute;
    top: 50%;
    width: 11px;
    height: 11px;
    border-radius: 50%;
    background: #38bdf8;
    border: 2px solid #0b1120;
    transform: translate(-50%, -50%);
    transition: left 0.12s linear;
  }
  .meter-status {
    font-size: 12px;
    font-weight: 700;
  }
  .meter-card.ok .meter-status { color: #86efac; }
  .meter-card.warn .meter-status { color: #fcd34d; }
  .meter-card.err .meter-status { color: #fca5a5; }
  .id-chips {
    display: inline-flex;
    gap: 4px;
    margin-left: 6px;
    vertical-align: middle;
  }
  .id-chip {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 18px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 700;
    font-family: monospace;
    border: 1px solid var(--border);
    background: #0a1020;
    color: var(--dim);
  }
  .id-chip.seen {
    background: rgba(34, 197, 94, 0.22);
    border-color: var(--green);
    color: #86efac;
  }
  .id-chip.miss {
    background: rgba(239, 68, 68, 0.18);
    border-color: rgba(239, 68, 68, 0.55);
    color: #fca5a5;
  }

  /* Video Canvas Area */
  .canvas-shell {
    position: relative;
    background: #060a14;
    border: 1.5px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
    line-height: 0;
  }
  .canvas-shell.has-lock {
    border-color: var(--yellow);
    box-shadow: 0 0 0 1px rgba(250, 204, 21, 0.35);
  }
  #liveCanvas {
    width: 100%;
    height: auto;
    display: block;
    cursor: crosshair;
  }
  .canvas-overlay-badge {
    position: absolute;
    left: 10px;
    bottom: 10px;
    padding: 4px 10px;
    border-radius: 8px;
    background: rgba(11, 17, 32, 0.84);
    border: 1px solid var(--border);
    font-size: 11.5px;
    line-height: 1.3;
    color: #cbd5e1;
    pointer-events: none;
  }

  /* Action Bar */
  .action-card {
    margin-top: 10px;
    background: var(--panel);
    border: 1.5px solid var(--border);
    border-radius: 12px;
    padding: 12px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .action-card.ready {
    border-color: var(--green-border);
    background: linear-gradient(135deg, rgba(20, 83, 45, 0.24), var(--panel));
  }
  .action-card.error {
    border-color: var(--red-border);
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.25), var(--panel));
  }
  .action-left {
    display: flex;
    align-items: center;
    gap: 12px;
    flex: 1 1 280px;
    min-width: 0;
  }
  #confirmThumb {
    width: 84px;
    height: 84px;
    border-radius: 10px;
    border: 1.5px solid var(--border);
    background: #080e1c;
    flex-shrink: 0;
  }
  .action-text {
    min-width: 0;
  }
  .action-msg {
    font-size: 13.5px;
    font-weight: 700;
    color: #f8fafc;
  }
  .action-sub {
    font-size: 12px;
    color: var(--muted);
    margin-top: 3px;
  }
  .action-warn {
    font-size: 12px;
    color: #fcd34d;
    margin-top: 4px;
    font-weight: 600;
  }
  .debug-readout {
    margin-top: 5px;
    padding: 4px 8px;
    border-radius: 6px;
    background: #0a1020;
    border: 1px solid var(--border);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11.5px;
    color: #7dd3fc;
  }
  .debug-readout.hidden { display: none; }
  .action-btns {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .btn {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
    padding: 8px 13px;
    border-radius: 9px;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    transition: transform 0.06s ease, background 0.12s ease, border-color 0.12s ease, opacity 0.12s ease;
    white-space: nowrap;
  }
  .btn:hover:not(:disabled) {
    background: #1e2d4a;
    border-color: #3b5380;
  }
  .btn:active:not(:disabled) { transform: translateY(1px); }
  .btn:disabled {
    opacity: 0.42;
    cursor: not-allowed;
  }
  .btn-primary {
    background: linear-gradient(180deg, #22c55e, #16a34a);
    border-color: #4ade80;
    color: #052e16;
    font-size: 15px;
    padding: 12px 18px;
    box-shadow: 0 4px 16px rgba(34, 197, 94, 0.25);
  }
  .btn-primary:hover:not(:disabled) {
    background: linear-gradient(180deg, #4ade80, #22c55e);
    border-color: #86efac;
  }
  .btn-sm {
    padding: 5px 9px;
    font-size: 12px;
  }

  /* Right Progress Matrix */
  .session-tabs {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
    margin-bottom: 10px;
  }
  .sess-tab {
    padding: 7px 8px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: #0d1526;
    color: var(--muted);
    font-size: 12px;
    font-weight: 700;
    text-align: center;
    cursor: pointer;
  }
  .sess-tab.active {
    background: var(--blue-bg);
    border-color: var(--blue-border);
    color: #e0f2fe;
  }
  .sess-tab .sub {
    display: block;
    font-size: 11px;
    font-weight: 600;
    margin-top: 2px;
    color: #86efac;
  }
  .matrix-list {
    display: flex;
    flex-direction: column;
    gap: 7px;
  }
  .station-box {
    border: 1px solid var(--border-soft);
    background: #0d1526;
    border-radius: 9px;
    padding: 7px 8px;
  }
  .station-box.active-station {
    border-color: var(--blue-border);
    background: rgba(56, 189, 248, 0.07);
  }
  .station-hdr {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 11.5px;
    font-weight: 700;
    color: #e2e8f0;
    margin-bottom: 5px;
  }
  .station-hdr .st-sub {
    font-size: 10.5px;
    color: var(--dim);
    font-weight: 500;
  }
  .cell-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 4px 6px;
    border-radius: 6px;
    cursor: pointer;
    border: 1px solid transparent;
  }
  .cell-row:hover { background: rgba(148, 163, 184, 0.08); }
  .cell-row.active-cell {
    background: rgba(250, 204, 21, 0.10);
    border-color: rgba(250, 204, 21, 0.45);
  }
  .cell-label {
    font-size: 11px;
    font-weight: 700;
    width: 58px;
    flex-shrink: 0;
  }
  .cell-label.off0 { color: #93c5fd; }
  .cell-label.off9y { color: #fda4af; }
  .ring-dots {
    display: flex;
    align-items: center;
    gap: 5px;
  }
  .ring-dot {
    width: 24px;
    height: 20px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: #131f36;
    color: var(--muted);
    font-size: 10px;
    font-weight: 700;
    font-family: ui-monospace, monospace;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    padding: 0;
  }
  .ring-dot:hover { border-color: #60a5fa; color: #f8fafc; }
  .ring-dot.done {
    background: rgba(34, 197, 94, 0.24);
    border-color: var(--green);
    color: #86efac;
  }
  .ring-dot.current {
    background: rgba(250, 204, 21, 0.24);
    border-color: var(--yellow);
    color: #fef08a;
    box-shadow: 0 0 0 2px rgba(250, 204, 21, 0.3);
  }
  .cell-count {
    font-size: 10.5px;
    color: var(--dim);
    width: 24px;
    text-align: right;
    font-variant-numeric: tabular-nums;
  }
  .recent-list {
    display: flex;
    flex-direction: column;
    gap: 5px;
    font-size: 11.5px;
  }
  .recent-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 5px 7px;
    border-radius: 7px;
    background: #0d1526;
    border: 1px solid var(--border-soft);
    font-family: ui-monospace, monospace;
  }
  .recent-tag { color: #bae6fd; font-weight: 700; }
  .recent-meta { color: var(--muted); font-size: 11px; }
  .shortcut-bar {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid var(--border-soft);
    font-size: 11px;
    color: var(--dim);
    display: flex;
    flex-wrap: wrap;
    gap: 6px 10px;
  }
  kbd {
    display: inline-block;
    padding: 1px 5px;
    font-size: 10.5px;
    font-family: ui-monospace, monospace;
    color: #e2e8f0;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 4px;
  }
  .progress-track {
    width: 110px;
    height: 7px;
    background: #1e293b;
    border-radius: 999px;
    overflow: hidden;
  }
  .progress-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #38bdf8, #22c55e);
    transition: width 0.25s ease;
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <span class="brand-title">🔬 WebAR 桌面物理标定 · 实时引导向导</span>
    <span id="calBadge" class="pill info">内参加载中...</span>
    <span id="streamBadge" class="pill warn"><span id="streamDot" class="dot-live offline"></span><span id="streamText">连接手机画面...</span></span>
  </div>
  <div class="topbar-right">
    <div class="pill">
      <span id="progressText">第 1 轮 0/60 · 总计 0/120</span>
      <div class="progress-track"><div id="progressFill" class="progress-fill"></div></div>
    </div>
    <span id="failBadge" class="pill">失败尝试 0</span>
    <label class="toggle-label"><input type="checkbox" id="chkSound" checked> 🔊 提示音</label>
    <label class="toggle-label"><input type="checkbox" id="chkDebug"> 👁️ 显示技术读数（调试用）</label>
  </div>
</header>

<div class="banner-slot">
  <div id="transitionBanner" class="alert-banner hidden">
    <div>
      <div id="bannerTitle" class="alert-banner-title"></div>
      <div id="bannerSub" class="alert-banner-sub"></div>
    </div>
    <div id="bannerActions" class="banner-actions"></div>
  </div>
</div>

<main class="workspace">
  <!-- LEFT: 3 Synchronized SVG Visual Schematics -->
  <section class="col-left">
    <div class="card">
      <div class="card-hdr">
        <span class="card-title">图 1 · 手机摆这里（侧面视角）</span>
        <span id="svg1Tag" class="card-tag">低俯角 · 近距离</span>
      </div>
      <svg id="svgSide" class="schematic-svg" viewBox="0 0 280 156" xmlns="http://www.w3.org/2000/svg"></svg>
      <div id="svg1Caption" class="schematic-caption"></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span class="card-title">图 2 · 圆筒底座放这里（俯视定位纸）</span>
        <span id="svg2Tag" class="card-tag">0 mm 原圆心</span>
      </div>
      <svg id="svgTop" class="schematic-svg" viewBox="0 0 280 168" xmlns="http://www.w3.org/2000/svg"></svg>
      <div id="svg2Caption" class="schematic-caption"></div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span class="card-title">图 3 · 当前要点的黑环（高 120 mm）</span>
        <span id="svg3Tag" class="card-tag">R1 · 70 mm</span>
      </div>
      <svg id="svgRings" class="schematic-svg" viewBox="0 0 280 176" xmlns="http://www.w3.org/2000/svg"></svg>
      <div id="svg3Caption" class="schematic-caption"></div>
    </div>
  </section>

  <!-- CENTER: Step Headline + 3 Live Guidance Meters + Live Canvas + Action Bar -->
  <section class="col-center">
    <div id="stepHero" class="step-hero">
      <div>
        <div class="step-meta">
          <span id="badgeSession" class="step-badge">第 1 轮</span>
          <span id="badgeStation" class="step-badge">机位 1/6 · 低俯角 · 近距离</span>
          <span id="badgeOffset" class="step-badge off0">A · 标称 0 mm</span>
          <span id="badgeViewTag" class="card-tag">s1_low_near_off0</span>
        </div>
        <div id="stepHeadline" class="step-headline">👉 点第 1 条黑环（最下面，70 mm）</div>
        <div id="stepSubline" class="step-subline">拿走小导尺，圆筒直接立在定位纸原圆心（Tube Base D=28mm）</div>
      </div>
      <div class="step-nav">
        <button id="btnPrevStep" class="btn btn-sm" title="上一条 (←)">◀ 上一条</button>
        <button id="btnNextStep" class="btn btn-sm" title="下一条 (→)">下一条 ▶</button>
      </div>
    </div>

    <div class="meters-grid">
      <div id="meterElev" class="meter-card">
        <div class="meter-top">
          <span class="meter-name">📐 实时俯角</span>
          <span id="elevTarget" class="meter-target">目标 18°–28°</span>
        </div>
        <div id="elevVal" class="meter-val">--°</div>
        <div class="meter-bar">
          <div id="elevZone" class="meter-zone"></div>
          <div id="elevDot" class="meter-dot" style="left:50%;display:none;"></div>
        </div>
        <div id="elevStatus" class="meter-status">等待 ArUco 定位</div>
      </div>

      <div id="meterDist" class="meter-card">
        <div class="meter-top">
          <span class="meter-name">📏 实时距离</span>
          <span id="distTarget" class="meter-target">目标 28–44 cm</span>
        </div>
        <div id="distVal" class="meter-val">-- cm</div>
        <div class="meter-bar">
          <div id="distZone" class="meter-zone"></div>
          <div id="distDot" class="meter-dot" style="left:50%;display:none;"></div>
        </div>
        <div id="distStatus" class="meter-status">等待 ArUco 定位</div>
      </div>

      <div id="meterLock" class="meter-card">
        <div class="meter-top">
          <span class="meter-name">🎯 ArUco 锁定</span>
          <span id="lockTarget" class="meter-target">需 ≥3 码 · ≤2.5 px</span>
        </div>
        <div id="lockVal" class="meter-val">0/4 码</div>
        <div style="margin:3px 0 6px;">
          <span style="font-size:11px;color:var(--muted);">ID 状态:</span>
          <span class="id-chips">
            <span id="chipId0" class="id-chip miss">0</span>
            <span id="chipId1" class="id-chip miss">1</span>
            <span id="chipId2" class="id-chip miss">2</span>
            <span id="chipId3" class="id-chip miss">3</span>
          </span>
        </div>
        <div id="lockStatus" class="meter-status">⚠️ 未检测到足够 ArUco 码</div>
      </div>
    </div>

    <div id="canvasShell" class="canvas-shell">
      <canvas id="liveCanvas" width="800" height="600"></canvas>
      <div id="canvasHint" class="canvas-overlay-badge">鼠标移到纸圆筒上自动开启 2.5× 放大镜 · 左键瞄准黑环中心</div>
    </div>

    <div id="actionCard" class="action-card">
      <div class="action-left">
        <canvas id="confirmThumb" width="96" height="96"></canvas>
        <div class="action-text">
          <div id="actionMsg" class="action-msg">👆 请点击画面中当前目标黑环的中心</div>
          <div id="actionSub" class="action-sub">盲测模式：默认隐藏系统高度估算，仅在点击锁定后按空格保存。</div>
          <div id="actionWarn" class="action-warn" style="display:none;"></div>
          <div id="debugReadout" class="debug-readout hidden"></div>
        </div>
      </div>
      <div class="action-btns">
        <button id="btnCancelLock" class="btn" disabled>↺ 取消重瞄 (Esc)</button>
        <button id="btnConfirmSave" class="btn btn-primary" disabled>💾 确认保存并下一条 (Space)</button>
      </div>
    </div>
  </section>

  <!-- RIGHT: 2-Session Progress Matrix + Recent Log -->
  <aside class="col-right">
    <div class="card">
      <div class="card-hdr">
        <span class="card-title">📊 采集进度矩阵（点击任意格跳转）</span>
        <span id="matrixPct" class="card-tag">0%</span>
      </div>
      <div class="session-tabs">
        <button id="tabS1" class="sess-tab active" type="button">
          第 1 轮（主实验）
          <span id="tabS1Cnt" class="sub">0 / 60</span>
        </button>
        <button id="tabS2" class="sess-tab" type="button">
          第 2 轮（复测）
          <span id="tabS2Cnt" class="sub">0 / 60</span>
        </button>
      </div>
      <div id="matrixList" class="matrix-list"></div>
      <div class="shortcut-bar">
        <span><kbd>点击画面</kbd> 锁定瞄准</span>
        <span><kbd>Space</kbd> 确认保存</span>
        <span><kbd>Esc</kbd> 重瞄</span>
        <span><kbd>←</kbd><kbd>→</kbd> 切环</span>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <span class="card-title">🕒 最近保存记录</span>
        <button id="btnRefreshState" class="btn btn-sm" type="button">刷新</button>
      </div>
      <div id="recentList" class="recent-list">
        <div style="color:var(--dim);font-size:12px;">暂无已保存记录</div>
      </div>
    </div>
  </aside>
</main>

<script src="/aruco_pnp.js"></script>
<script>
(function () {
  "use strict";

  const TUBE_RADIUS_MM = 14.0;
  const RINGS = [
    { mm: 70, label: "R1", desc: "第 1 条黑环（最下面，70 mm）", short: "70" },
    { mm: 82, label: "R2", desc: "第 2 条黑环（从下数第 2 条，82 mm）", short: "82" },
    { mm: 95, label: "R3", desc: "第 3 条黑环（中间，95 mm）", short: "95" },
    { mm: 107, label: "R4", desc: "第 4 条黑环（从上数第 2 条，107 mm）", short: "107" },
    { mm: 115, label: "R5", desc: "第 5 条黑环（最上面近顶边，115 mm）", short: "115" },
  ];

  const SESSIONS = [
    { id: "s1", label: "第 1 轮（主实验）", short: "第 1 轮" },
    { id: "s2", label: "第 2 轮（独立复测）", short: "第 2 轮" },
  ];

  const STATIONS = [
    {
      id: "low_near", num: 1, title: "机位 1「低俯角 · 近距离」", short: "低俯角·近",
      elevMin: 18, elevMax: 28, elevText: "约 20–25°", elevNom: 23,
      distMin: 28, distMax: 44, distText: "约 35–40 cm", distNom: 37,
    },
    {
      id: "mid_near", num: 2, title: "机位 2「中俯角 · 近距离」", short: "中俯角·近",
      elevMin: 30, elevMax: 42, elevText: "约 35°", elevNom: 36,
      distMin: 28, distMax: 44, distText: "约 35–40 cm", distNom: 37,
    },
    {
      id: "high_near", num: 3, title: "机位 3「高俯角 · 近距离」", short: "高俯角·近",
      elevMin: 45, elevMax: 62, elevText: "约 50–55°", elevNom: 53,
      distMin: 28, distMax: 44, distText: "约 35–40 cm", distNom: 37,
    },
    {
      id: "low_far", num: 4, title: "机位 4「低俯角 · 远距离」", short: "低俯角·远",
      elevMin: 18, elevMax: 28, elevText: "约 20–25°", elevNom: 23,
      distMin: 45, distMax: 68, distText: "约 50–60 cm", distNom: 55,
    },
    {
      id: "mid_far", num: 5, title: "机位 5「中俯角 · 远距离」", short: "中俯角·远",
      elevMin: 30, elevMax: 42, elevText: "约 35°", elevNom: 36,
      distMin: 45, distMax: 68, distText: "约 50–60 cm", distNom: 55,
    },
    {
      id: "high_far", num: 6, title: "机位 6「高俯角 · 远距离」", short: "高俯角·远",
      elevMin: 45, elevMax: 62, elevText: "约 50–55°", elevNom: 53,
      distMin: 45, distMax: 68, distText: "约 50–60 cm", distNom: 55,
    },
  ];

  const OFFSETS = [
    {
      id: "off0",
      badge: "A · 标称 0 mm",
      short: "0 mm",
      instruction: "拿走小导尺，圆筒直接立在定位纸原圆心（Tube Base D=28mm）。",
    },
    {
      id: "off9y",
      badge: "B · +9 mm 正对照（手机别动！）",
      short: "+9 mm",
      instruction: "手机千万别动！竖放 +9.0 mm 导尺，蓝圆十字对齐原圆心，红虚线圆朝棋盘格 (+Y)，把圆筒挪到红圆上。",
    },
  ];

  // Build ordered 120-step protocol list: Session -> Station -> Offset -> Ring
  const PROTOCOL = [];
  for (const sess of SESSIONS) {
    for (const st of STATIONS) {
      for (const off of OFFSETS) {
        const viewTag = `${sess.id}_${st.id}_${off.id}`;
        for (let ri = 0; ri < RINGS.length; ri++) {
          const ring = RINGS[ri];
          PROTOCOL.push({
            index: PROTOCOL.length,
            session: sess,
            station: st,
            offset: off,
            ringIndex: ri,
            ring,
            viewTag,
            key: `${viewTag}|${ring.mm}`,
          });
        }
      }
    }
  }

  const $ = (id) => document.getElementById(id);
  const liveCanvas = $("liveCanvas");
  const liveCtx = liveCanvas.getContext("2d");
  const rawCanvas = document.createElement("canvas");
  const rawCtx = rawCanvas.getContext("2d", { willReadFrequently: true });
  const thumbCanvas = $("confirmThumb");
  const thumbCtx = thumbCanvas.getContext("2d");

  const state = {
    fovyDeg: 45.16,
    calibrationId: "uncalibrated",
    rmsReprojPx: null,
    intrinsicsLoaded: false,
    completedKeys: new Set(),
    completedKeyCounts: {},
    perTagCounts: {},
    recentTrials: [],
    totalSaved: 0,
    totalFailed: 0,
    stepIdx: 0,
    matrixSession: "s1",
    debugMode: false,
    soundOn: true,

    // Live frame + PnP
    displayedFrame: null,
    lastDetections: [],
    lastPose: null,
    lastDistCm: null,
    lastDetectMs: 0,
    streamOnline: false,
    fpsSamples: [],
    hoverPx: null,

    // Frozen click capture waiting for confirm
    lockedCapture: null,
    saving: false,
    s1BannerShown: false,
    allDoneBannerShown: false,
  };

  function generateUuidV4() {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
      return crypto.randomUUID().toLowerCase();
    }
    const bytes = new Uint8Array(16);
    if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
      crypto.getRandomValues(bytes);
    } else {
      for (let i = 0; i < 16; i++) bytes[i] = Math.floor(Math.random() * 256);
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
  }

  let audioCtx = null;
  function playTone(kind) {
    if (!state.soundOn) return;
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!audioCtx) audioCtx = new AC();
      if (audioCtx.state === "suspended") audioCtx.resume();
      const now = audioCtx.currentTime;
      const playNote = (freq, start, dur, gainVal, type) => {
        const osc = audioCtx.createOscillator();
        const g = audioCtx.createGain();
        osc.type = type || "sine";
        osc.frequency.setValueAtTime(freq, now + start);
        g.gain.setValueAtTime(0.0001, now + start);
        g.gain.exponentialRampToValueAtTime(gainVal, now + start + 0.015);
        g.gain.exponentialRampToValueAtTime(0.0001, now + start + dur);
        osc.connect(g);
        g.connect(audioCtx.destination);
        osc.start(now + start);
        osc.stop(now + start + dur + 0.02);
      };
      if (kind === "save") {
        playNote(587.33, 0.0, 0.11, 0.10, "sine");
        playNote(880.0, 0.09, 0.16, 0.12, "sine");
      } else if (kind === "milestone") {
        playNote(523.25, 0.0, 0.12, 0.10, "triangle");
        playNote(659.25, 0.10, 0.12, 0.10, "triangle");
        playNote(783.99, 0.20, 0.14, 0.11, "triangle");
        playNote(1046.5, 0.30, 0.26, 0.12, "triangle");
      } else if (kind === "fail") {
        playNote(220.0, 0.0, 0.18, 0.11, "sawtooth");
      } else if (kind === "lock") {
        playNote(740.0, 0.0, 0.06, 0.06, "sine");
      }
    } catch (_err) {
      // Ignore browser autoplay restrictions.
    }
  }

  function currentStep() {
    return PROTOCOL[Math.max(0, Math.min(PROTOCOL.length - 1, state.stepIdx))];
  }

  function sessionDoneCount(sessionId) {
    let n = 0;
    for (const s of PROTOCOL) {
      if (s.session.id === sessionId && state.completedKeys.has(s.key)) n++;
    }
    return n;
  }

  function firstPendingStepIndex(fromIdx = 0) {
    for (let i = fromIdx; i < PROTOCOL.length; i++) {
      if (!state.completedKeys.has(PROTOCOL[i].key)) return i;
    }
    for (let i = 0; i < fromIdx; i++) {
      if (!state.completedKeys.has(PROTOCOL[i].key)) return i;
    }
    return PROTOCOL.length - 1;
  }

  function showBanner(kind, title, sub, actions) {
    const el = $("transitionBanner");
    el.className = "alert-banner " + (kind || "");
    $("bannerTitle").textContent = title;
    $("bannerSub").textContent = sub;
    const act = $("bannerActions");
    act.innerHTML = "";
    const list = actions && actions.length ? actions : [{ label: "知道了", fn: hideBanner }];
    for (const item of list) {
      const btn = document.createElement("button");
      btn.className = "btn btn-sm" + (item.primary ? " btn-primary" : "");
      btn.type = "button";
      btn.textContent = item.label;
      btn.addEventListener("click", item.fn);
      act.appendChild(btn);
    }
  }

  function hideBanner() {
    $("transitionBanner").className = "alert-banner hidden";
  }

  function clearLockedCapture(customMsg, isError) {
    state.lockedCapture = null;
    $("canvasShell").classList.remove("has-lock");
    const card = $("actionCard");
    card.classList.remove("ready", "error");
    if (isError) card.classList.add("error");
    $("btnConfirmSave").disabled = true;
    $("btnCancelLock").disabled = true;
    $("actionMsg").textContent = customMsg || "👆 请点击画面中当前目标黑环的中心";
    const step = currentStep();
    $("actionSub").textContent = state.debugMode
      ? `调试模式已开 · 目标 ${step.viewTag} / ${step.ring.mm} mm`
      : `盲测模式：高度估算已隐藏 · 点击锁定后按 Space 确认保存`;
    $("actionWarn").style.display = "none";
    $("actionWarn").textContent = "";
    $("debugReadout").classList.add("hidden");
    $("debugReadout").textContent = "";
    drawEmptyThumb();
  }

  function drawEmptyThumb() {
    thumbCtx.fillStyle = "#080e1c";
    thumbCtx.fillRect(0, 0, thumbCanvas.width, thumbCanvas.height);
    thumbCtx.strokeStyle = "#253452";
    thumbCtx.lineWidth = 1;
    thumbCtx.beginPath();
    thumbCtx.moveTo(48, 18);
    thumbCtx.lineTo(48, 78);
    thumbCtx.moveTo(18, 48);
    thumbCtx.lineTo(78, 48);
    thumbCtx.stroke();
    thumbCtx.fillStyle = "#64748b";
    thumbCtx.font = "11px sans-serif";
    thumbCtx.textAlign = "center";
    thumbCtx.fillText("点击后放大", 48, 89);
  }

  function drawLockedThumb(cx, cy) {
    const tw = thumbCanvas.width;
    const th = thumbCanvas.height;
    const zoom = 2.6;
    const sw = tw / zoom;
    const sh = th / zoom;
    thumbCtx.fillStyle = "#080e1c";
    thumbCtx.fillRect(0, 0, tw, th);
    if (rawCanvas.width > 0 && rawCanvas.height > 0) {
      thumbCtx.imageSmoothingEnabled = true;
      thumbCtx.drawImage(rawCanvas, cx - sw / 2, cy - sh / 2, sw, sh, 0, 0, tw, th);
    }
    const mx = tw / 2;
    const my = th / 2;
    thumbCtx.strokeStyle = "#facc15";
    thumbCtx.lineWidth = 1.4;
    thumbCtx.beginPath();
    thumbCtx.moveTo(mx - 18, my);
    thumbCtx.lineTo(mx - 4, my);
    thumbCtx.moveTo(mx + 4, my);
    thumbCtx.lineTo(mx + 18, my);
    thumbCtx.moveTo(mx, my - 18);
    thumbCtx.lineTo(mx, my - 4);
    thumbCtx.moveTo(mx, my + 4);
    thumbCtx.lineTo(mx, my + 18);
    thumbCtx.stroke();
    thumbCtx.strokeStyle = "#ef4444";
    thumbCtx.lineWidth = 1.2;
    thumbCtx.beginPath();
    thumbCtx.arc(mx, my, 4, 0, Math.PI * 2);
    thumbCtx.stroke();
  }

  function updateDebugReadout() {
    const el = $("debugReadout");
    if (!state.debugMode || !state.lockedCapture) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    const c = state.lockedCapture;
    const step = currentStep();
    const delta = c.cylinder_mm - step.ring.mm;
    const ho = c.holdout_marker ? ` | ID3留出=${c.holdout_marker.rms_px.toFixed(2)}px` : "";
    el.classList.remove("hidden");
    el.textContent =
      `[调试] cyl=${c.cylinder_mm.toFixed(2)}mm | planar=${c.planar_mm.toFixed(2)}mm | ` +
      `Δ=${delta >= 0 ? "+" : ""}${delta.toFixed(2)}mm | PnP=${c.pnp_reproj_err_px.toFixed(2)}px${ho}`;
  }

  function renderHeader() {
    const calEl = $("calBadge");
    if (state.intrinsicsLoaded) {
      const rmsStr = state.rmsReprojPx !== null ? ` · RMS ${state.rmsReprojPx.toFixed(2)}px` : "";
      calEl.className = "pill ok";
      calEl.textContent = `✓ 内参 fovy=${state.fovyDeg.toFixed(2)}°${rmsStr} (${state.calibrationId})`;
    } else {
      calEl.className = "pill warn";
      calEl.textContent = `⚠️ 默认内参 fovy=${state.fovyDeg.toFixed(2)}° (未找到 camera_intrinsics.json)`;
    }
    const s1 = sessionDoneCount("s1");
    const s2 = sessionDoneCount("s2");
    const totalDone = s1 + s2;
    $("progressText").textContent = `第 1 轮 ${s1}/60 · 第 2 轮 ${s2}/60 · 共 ${totalDone}/120`;
    $("progressFill").style.width = `${Math.min(100, (totalDone / 120) * 100).toFixed(1)}%`;
    $("failBadge").textContent = `失败尝试 ${state.totalFailed}`;
    $("matrixPct").textContent = `${Math.round((totalDone / 120) * 100)}%`;
    $("tabS1Cnt").textContent = `${s1} / 60`;
    $("tabS2Cnt").textContent = `${s2} / 60`;
  }

  function renderStepHero() {
    const step = currentStep();
    const hero = $("stepHero");
    const isOff9y = step.offset.id === "off9y";
    hero.classList.toggle("is-off9y", isOff9y);
    $("badgeSession").textContent = step.session.short;
    $("badgeStation").textContent = step.station.title;
    const offBadge = $("badgeOffset");
    offBadge.textContent = step.offset.badge;
    offBadge.className = "step-badge " + (isOff9y ? "off9y" : "off0");
    $("badgeViewTag").textContent = step.viewTag;

    const alreadyDone = state.completedKeys.has(step.key);
    $("stepHeadline").textContent =
      `👉 点${step.ring.desc}` + (alreadyDone ? "（已采过，可补采）" : "");
    $("stepSubline").textContent = step.offset.instruction;
    $("btnPrevStep").disabled = state.stepIdx <= 0;
    $("btnNextStep").disabled = state.stepIdx >= PROTOCOL.length - 1;
  }

  function renderSideSvg() {
    const step = currentStep();
    const st = step.station;
    $("svg1Tag").textContent = `${st.short} (${st.elevText}, ${st.distText})`;
    $("svg1Caption").innerHTML =
      `目标：俯角 <strong>${st.elevMin}°–${st.elevMax}°</strong>（${st.elevText}），距离 <strong>${st.distMin}–${st.distMax} cm</strong>（${st.distText}）。青色虚影点实时跟随你的手机。`;

    // Desk origin (cylinder base) at (58, 134); scale: 1 cm -> 2.75 px
    const ox = 58;
    const oy = 134;
    const cmToPx = 2.75;
    const toXY = (distCm, elevDeg) => {
      const r = Math.min(72, Math.max(18, distCm)) * cmToPx;
      const rad = (Math.min(75, Math.max(5, elevDeg)) * Math.PI) / 180;
      return [ox + r * Math.cos(rad), oy - r * Math.sin(rad)];
    };

    const p1 = toXY(st.distMin, st.elevMin);
    const p2 = toXY(st.distMax, st.elevMin);
    const p3 = toXY(st.distMax, st.elevMax);
    const p4 = toXY(st.distMin, st.elevMax);
    const rMin = st.distMin * cmToPx;
    const rMax = st.distMax * cmToPx;
    const wedgePath =
      `M ${p1[0].toFixed(1)} ${p1[1].toFixed(1)} ` +
      `L ${p2[0].toFixed(1)} ${p2[1].toFixed(1)} ` +
      `A ${rMax.toFixed(1)} ${rMax.toFixed(1)} 0 0 0 ${p3[0].toFixed(1)} ${p3[1].toFixed(1)} ` +
      `L ${p4[0].toFixed(1)} ${p4[1].toFixed(1)} ` +
      `A ${rMin.toFixed(1)} ${rMin.toFixed(1)} 0 0 1 ${p1[0].toFixed(1)} ${p1[1].toFixed(1)} Z`;

    const nom = toXY(st.distNom, st.elevNom);
    const phoneAngleDeg = st.elevNom - 90;

    let liveOverlay = "";
    if (state.lastPose && state.lastDistCm !== null) {
      const elev = state.lastPose.elevDeg;
      const dist = state.lastDistCm;
      const lp = toXY(dist, elev);
      const inElev = elev >= st.elevMin && elev <= st.elevMax;
      const inDist = dist >= st.distMin && dist <= st.distMax;
      const col = inElev && inDist ? "#22c55e" : "#38bdf8";
      liveOverlay =
        `<line x1="${ox}" y1="${oy - 22}" x2="${lp[0].toFixed(1)}" y2="${lp[1].toFixed(1)}" stroke="${col}" stroke-width="1.5" stroke-dasharray="3,3" opacity="0.85"/>` +
        `<circle cx="${lp[0].toFixed(1)}" cy="${lp[1].toFixed(1)}" r="8" fill="${col}" opacity="0.24"/>` +
        `<circle cx="${lp[0].toFixed(1)}" cy="${lp[1].toFixed(1)}" r="4.5" fill="${col}" stroke="#0b1120" stroke-width="1.5"/>` +
        `<text x="${Math.min(232, Math.max(85, lp[0] + 7)).toFixed(1)}" y="${Math.max(14, lp[1] - 6).toFixed(1)}" fill="${col}" font-size="9.5" font-weight="700">当前 ${elev.toFixed(0)}°/${dist.toFixed(0)}cm</text>`;
    }

    $("svgSide").innerHTML =
      `<rect x="0" y="134" width="280" height="22" fill="#17233a"/>` +
      `<line x1="8" y1="134" x2="272" y2="134" stroke="#475569" stroke-width="1.5"/>` +
      `<rect x="26" y="131" width="64" height="4" rx="1" fill="#94a3b8"/>` +
      `<rect x="50" y="88" width="16" height="44" rx="2" fill="#cbd5e1" stroke="#38bdf8" stroke-width="1.2"/>` +
      `<line x1="50" y1="106" x2="66" y2="106" stroke="#0f172a" stroke-width="1.2"/>` +
      `<line x1="50" y1="98" x2="66" y2="98" stroke="#0f172a" stroke-width="1.2"/>` +
      `<text x="58" y="148" text-anchor="middle" fill="#94a3b8" font-size="9.5">纸圆筒+定位纸</text>` +
      `<path d="${wedgePath}" fill="rgba(34,197,94,0.22)" stroke="#22c55e" stroke-width="1.5"/>` +
      `<line x1="${ox}" y1="${oy - 22}" x2="${nom[0].toFixed(1)}" y2="${nom[1].toFixed(1)}" stroke="#4ade80" stroke-width="1.2" stroke-dasharray="4,3" opacity="0.7"/>` +
      `<g transform="translate(${nom[0].toFixed(1)},${nom[1].toFixed(1)}) rotate(${phoneAngleDeg.toFixed(1)})">` +
      `  <rect x="-10" y="-5" width="20" height="10" rx="2.5" fill="#1e293b" stroke="#4ade80" stroke-width="1.6"/>` +
      `  <circle cx="-6" cy="0" r="1.8" fill="#4ade80"/>` +
      `</g>` +
      `<text x="${Math.min(220, nom[0] + 10).toFixed(1)}" y="${Math.min(126, nom[1] + 14).toFixed(1)}" fill="#86efac" font-size="9.5" font-weight="700">目标区</text>` +
      `<text x="268" y="148" text-anchor="end" fill="#64748b" font-size="9">距离 30 → 65 cm</text>` +
      liveOverlay;
  }

  function renderTopSvg() {
    const step = currentStep();
    const isOff9y = step.offset.id === "off9y";
    $("svg2Tag").textContent = isOff9y ? "+9 mm 红虚线圆" : "0 mm 原圆心";
    $("svg2Tag").style.color = isOff9y ? "#fca5a5" : "#93c5fd";
    $("svg2Caption").innerHTML = isOff9y
      ? `<strong style="color:#fca5a5;">手机千万别动！</strong> 竖放 +9 mm 导尺，蓝十字对齐中心，<strong>红圆朝棋盘格 (+Y)</strong>，把圆筒立到红圆上。`
      : `<strong style="color:#93c5fd;">拿走导尺</strong>，把纸圆筒直接立在定位纸中心蓝圆（Tube Base D=28mm）上。`;

    const seenSet = new Set((state.lastDetections || []).map((d) => d.id));
    const hasLive = state.streamOnline && state.displayedFrame !== null;
    const markers = [
      { id: 0, x: 74, y: 54 },
      { id: 1, x: 206, y: 54 },
      { id: 2, x: 206, y: 126 },
      { id: 3, x: 74, y: 126 },
    ];
    let markersSvg = "";
    for (const m of markers) {
      const seen = seenSet.has(m.id);
      const stroke = !hasLive ? "#64748b" : seen ? "#22c55e" : "#ef4444";
      const fill = !hasLive ? "#1e293b" : seen ? "rgba(34,197,94,0.18)" : "rgba(239,68,68,0.16)";
      const dash = !hasLive || seen ? "" : ` stroke-dasharray="3,2"`;
      markersSvg +=
        `<rect x="${m.x - 18}" y="${m.y - 16}" width="36" height="32" rx="3" fill="${fill}" stroke="${stroke}" stroke-width="1.8"${dash}/>` +
        `<rect x="${m.x - 11}" y="${m.y - 9}" width="22" height="18" fill="#0f172a" opacity="0.85"/>` +
        `<text x="${m.x}" y="${m.y + 4}" text-anchor="middle" fill="${stroke}" font-size="10.5" font-weight="800" font-family="monospace">ID${m.id}</text>`;
    }

    const cx = 140;
    const cy = 92;
    let centerSvg = "";
    if (!isOff9y) {
      centerSvg =
        `<circle cx="${cx}" cy="${cy}" r="22" fill="rgba(59,130,246,0.24)" stroke="#60a5fa" stroke-width="2.4"/>` +
        `<line x1="${cx - 12}" y1="${cy}" x2="${cx + 12}" y2="${cy}" stroke="#93c5fd" stroke-width="1.3"/>` +
        `<line x1="${cx}" y1="${cy - 12}" x2="${cx}" y2="${cy + 12}" stroke="#93c5fd" stroke-width="1.3"/>` +
        `<text x="${cx}" y="${cy + 34}" text-anchor="middle" fill="#93c5fd" font-size="10.5" font-weight="800">🔵 放原圆心 0 mm</text>`;
    } else {
      const redY = cy - 22;
      centerSvg =
        `<rect x="${cx - 26}" y="${redY - 22}" width="52" height="68" rx="6" fill="rgba(248,250,252,0.08)" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3,2"/>` +
        `<circle cx="${cx}" cy="${cy}" r="16" fill="none" stroke="#60a5fa" stroke-width="1.5" opacity="0.85"/>` +
        `<line x1="${cx - 9}" y1="${cy}" x2="${cx + 9}" y2="${cy}" stroke="#60a5fa" stroke-width="1.2"/>` +
        `<line x1="${cx}" y1="${cy - 9}" x2="${cx}" y2="${cy + 9}" stroke="#60a5fa" stroke-width="1.2"/>` +
        `<circle cx="${cx}" cy="${redY}" r="18" fill="rgba(239,68,68,0.28)" stroke="#f87171" stroke-width="2.4" stroke-dasharray="4,2"/>` +
        `<line x1="${cx}" y1="${cy - 2}" x2="${cx}" y2="${redY + 4}" stroke="#facc15" stroke-width="2.4"/>` +
        `<polygon points="${cx},${redY - 2} ${cx - 4.5},${redY + 6} ${cx + 4.5},${redY + 6}" fill="#facc15"/>` +
        `<text x="${cx}" y="${cy + 35}" text-anchor="middle" fill="#fca5a5" font-size="10.5" font-weight="800">🔴 移到红圆 +9 mm (+Y)</text>`;
    }

    $("svgTop").innerHTML =
      `<rect x="28" y="8" width="224" height="16" rx="3" fill="#1e293b" stroke="#475569"/>` +
      `<text x="140" y="19.5" text-anchor="middle" fill="#cbd5e1" font-size="9.5" font-weight="700">▲ 棋盘格方向 (+Y · 远离手机)</text>` +
      `<rect x="34" y="30" width="212" height="118" rx="6" fill="#0f1b31" stroke="#334155" stroke-width="1.2"/>` +
      markersSvg +
      centerSvg +
      `<text x="140" y="162" text-anchor="middle" fill="#94a3b8" font-size="9.5">▼ 手机在这一侧 (-Y)</text>`;
  }

  function renderRingsSvg() {
    const step = currentStep();
    $("svg3Tag").textContent = `${step.ring.label} · ${step.ring.mm} mm`;
    $("svg3Caption").innerHTML =
      `当前单元格 <strong>${step.viewTag}</strong>：请用放大镜对准 <strong style="color:#fef08a;">${step.ring.desc}</strong> 的黑线正中央点击。`;

    // Tube bottom y=156 (0 mm), top y=24 (120 mm) => 1.10 px per mm
    const baseY = 156;
    const pxPerMm = 1.1;
    const cylX = 96;
    const cylW = 46;
    let ringMarkup = "";

    for (let i = 0; i < RINGS.length; i++) {
      const r = RINGS[i];
      const y = baseY - r.mm * pxPerMm;
      const key = `${step.viewTag}|${r.mm}`;
      const isCur = i === step.ringIndex;
      const isDone = state.completedKeys.has(key);
      const lineCol = isCur ? "#facc15" : isDone ? "#22c55e" : "#cbd5e1";
      const strokeW = isCur ? 3.2 : 2.0;

      if (isCur) {
        ringMarkup +=
          `<rect x="${cylX - 6}" y="${(y - 6).toFixed(1)}" width="${cylW + 12}" height="12" rx="4" fill="rgba(250,204,21,0.22)"/>` +
          `<polygon points="${cylX + cylW + 10},${y.toFixed(1)} ${cylX + cylW + 20},${(y - 5.5).toFixed(1)} ${cylX + cylW + 20},${(y + 5.5).toFixed(1)}" fill="#facc15"/>` +
          `<text x="${cylX + cylW + 24}" y="${(y + 3.5).toFixed(1)}" fill="#fef08a" font-size="10.5" font-weight="800">👉 点这条 (${r.mm}mm)</text>`;
      } else if (isDone) {
        ringMarkup +=
          `<text x="${cylX + cylW + 12}" y="${(y + 3.5).toFixed(1)}" fill="#86efac" font-size="10" font-weight="700">✓ ${r.label} ${r.mm}mm</text>`;
      } else {
        ringMarkup +=
          `<text x="${cylX + cylW + 12}" y="${(y + 3.5).toFixed(1)}" fill="#94a3b8" font-size="10">${r.label} · ${r.mm}mm</text>`;
      }

      ringMarkup +=
        `<line x1="${cylX}" y1="${y.toFixed(1)}" x2="${cylX + cylW}" y2="${y.toFixed(1)}" stroke="${lineCol}" stroke-width="${strokeW}"/>` +
        `<text x="${cylX - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" fill="${isCur ? "#fef08a" : "#64748b"}" font-size="9.5" font-family="monospace">${r.label}</text>`;
    }

    $("svgRings").innerHTML =
      `<line x1="20" y1="${baseY}" x2="260" y2="${baseY}" stroke="#475569" stroke-width="1.5"/>` +
      `<rect x="${cylX}" y="24" width="${cylW}" height="132" rx="3" fill="#1e293b" stroke="#64748b" stroke-width="1.5"/>` +
      `<ellipse cx="${cylX + cylW / 2}" cy="24" rx="${cylW / 2}" ry="5" fill="#334155" stroke="#94a3b8" stroke-width="1.2"/>` +
      `<text x="${cylX - 8}" y="27" text-anchor="end" fill="#64748b" font-size="9">120mm 顶</text>` +
      `<text x="${cylX - 8}" y="${baseY}" text-anchor="end" fill="#64748b" font-size="9">0mm 底</text>` +
      ringMarkup;
  }

  function renderMeters() {
    const step = currentStep();
    const st = step.station;
    const pose = state.lastPose;
    const dets = state.lastDetections || [];
    const seenIds = new Set(dets.map((d) => d.id));

    for (let id = 0; id < 4; id++) {
      const chip = $("chipId" + id);
      chip.className = "id-chip " + (seenIds.has(id) ? "seen" : "miss");
    }

    // 1. Elevation meter [10..70 deg]
    $("elevTarget").textContent = `目标 ${st.elevMin}°–${st.elevMax}°`;
    const elevScaleMin = 10;
    const elevScaleMax = 70;
    const elevZoneLeft = ((st.elevMin - elevScaleMin) / (elevScaleMax - elevScaleMin)) * 100;
    const elevZoneW = ((st.elevMax - st.elevMin) / (elevScaleMax - elevScaleMin)) * 100;
    $("elevZone").style.left = `${elevZoneLeft}%`;
    $("elevZone").style.width = `${elevZoneW}%`;

    const mElev = $("meterElev");
    if (!pose || dets.length < 3) {
      mElev.className = "meter-card";
      $("elevVal").textContent = "--°";
      $("elevDot").style.display = "none";
      $("elevStatus").textContent = "等待 ≥3 个 ArUco 码";
    } else {
      const e = pose.elevDeg;
      $("elevVal").textContent = `${e.toFixed(1)}°`;
      const pct = Math.max(0, Math.min(100, ((e - elevScaleMin) / (elevScaleMax - elevScaleMin)) * 100));
      $("elevDot").style.left = `${pct}%`;
      $("elevDot").style.display = "block";
      if (e >= st.elevMin && e <= st.elevMax) {
        mElev.className = "meter-card ok";
        $("elevStatus").textContent = "✓ 俯角到位";
      } else if (e < st.elevMin) {
        mElev.className = "meter-card warn";
        $("elevStatus").textContent = "⬆️ 手机抬高一点";
      } else {
        mElev.className = "meter-card warn";
        $("elevStatus").textContent = "⬇️ 手机放低一点";
      }
    }

    // 2. Distance meter [15..80 cm]
    $("distTarget").textContent = `目标 ${st.distMin}–${st.distMax} cm`;
    const distScaleMin = 15;
    const distScaleMax = 80;
    const distZoneLeft = ((st.distMin - distScaleMin) / (distScaleMax - distScaleMin)) * 100;
    const distZoneW = ((st.distMax - st.distMin) / (distScaleMax - distScaleMin)) * 100;
    $("distZone").style.left = `${distZoneLeft}%`;
    $("distZone").style.width = `${distZoneW}%`;

    const mDist = $("meterDist");
    if (!pose || dets.length < 3 || state.lastDistCm === null) {
      mDist.className = "meter-card";
      $("distVal").textContent = "-- cm";
      $("distDot").style.display = "none";
      $("distStatus").textContent = "等待 ≥3 个 ArUco 码";
    } else {
      const d = state.lastDistCm;
      $("distVal").textContent = `${d.toFixed(1)} cm`;
      const pct = Math.max(0, Math.min(100, ((d - distScaleMin) / (distScaleMax - distScaleMin)) * 100));
      $("distDot").style.left = `${pct}%`;
      $("distDot").style.display = "block";
      if (d >= st.distMin && d <= st.distMax) {
        mDist.className = "meter-card ok";
        $("distStatus").textContent = "✓ 距离到位";
      } else if (d < st.distMin) {
        mDist.className = "meter-card warn";
        $("distStatus").textContent = "⬅️ 拿远一点";
      } else {
        mDist.className = "meter-card warn";
        $("distStatus").textContent = "➡️ 拿近一点";
      }
    }

    // 3. ArUco lock meter
    const mLock = $("meterLock");
    const cnt = dets.length;
    if (cnt >= 3 && pose) {
      const err = pose.reprojRmsPx;
      $("lockVal").textContent = `${cnt}/4 码 · ${err.toFixed(2)} px`;
      if (err <= 2.5) {
        mLock.className = "meter-card ok";
        $("lockStatus").textContent = cnt === 4 ? "✓ 4/4 完整锁定" : "✓ 3/4 码可用（4/4 最佳）";
      } else {
        mLock.className = "meter-card warn";
        $("lockStatus").textContent = "⚠️ 重投影误差偏高，请稳住手机";
      }
    } else {
      mLock.className = "meter-card err";
      $("lockVal").textContent = `${cnt}/4 码`;
      $("lockStatus").textContent = "⚠️ 检查纸圆筒是否挡住后面码";
    }
  }

  function renderMatrix() {
    const sessId = state.matrixSession;
    $("tabS1").classList.toggle("active", sessId === "s1");
    $("tabS2").classList.toggle("active", sessId === "s2");
    const cur = currentStep();
    const list = $("matrixList");
    list.innerHTML = "";

    for (const st of STATIONS) {
      const stBox = document.createElement("div");
      const isActiveSt = cur.session.id === sessId && cur.station.id === st.id;
      stBox.className = "station-box" + (isActiveSt ? " active-station" : "");

      const hdr = document.createElement("div");
      hdr.className = "station-hdr";
      hdr.innerHTML = `<span>${st.num}. ${st.short}</span><span class="st-sub">${st.elevText} · ${st.distText}</span>`;
      stBox.appendChild(hdr);

      for (const off of OFFSETS) {
        const viewTag = `${sessId}_${st.id}_${off.id}`;
        const row = document.createElement("div");
        const isActiveCell = isActiveSt && cur.offset.id === off.id;
        row.className = "cell-row" + (isActiveCell ? " active-cell" : "");

        const lbl = document.createElement("span");
        lbl.className = "cell-label " + off.id;
        lbl.textContent = off.short;
        row.appendChild(lbl);

        const dots = document.createElement("div");
        dots.className = "ring-dots";
        let cellDone = 0;

        for (let ri = 0; ri < RINGS.length; ri++) {
          const ring = RINGS[ri];
          const key = `${viewTag}|${ring.mm}`;
          const done = state.completedKeys.has(key);
          if (done) cellDone++;
          const stepObj = PROTOCOL.find((p) => p.key === key);
          const dotBtn = document.createElement("button");
          dotBtn.type = "button";
          dotBtn.className = "ring-dot" + (done ? " done" : "") + (stepObj && stepObj.index === state.stepIdx ? " current" : "");
          dotBtn.textContent = ring.short;
          dotBtn.title = `${viewTag} · ${ring.mm} mm` + (done ? "（已完成）" : "（待采集）");
          dotBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            if (stepObj) jumpToStep(stepObj.index);
          });
          dots.appendChild(dotBtn);
        }
        row.appendChild(dots);

        const cntEl = document.createElement("span");
        cntEl.className = "cell-count";
        cntEl.textContent = `${cellDone}/5`;
        row.appendChild(cntEl);

        row.addEventListener("click", () => {
          const firstInCell = PROTOCOL.find((p) => p.viewTag === viewTag && !state.completedKeys.has(p.key))
            || PROTOCOL.find((p) => p.viewTag === viewTag);
          if (firstInCell) jumpToStep(firstInCell.index);
        });

        stBox.appendChild(row);
      }
      list.appendChild(stBox);
    }
  }

  function renderRecent() {
    const box = $("recentList");
    if (!state.recentTrials.length) {
      box.innerHTML = `<div style="color:var(--dim);font-size:12px;">暂无已保存记录</div>`;
      return;
    }
    box.innerHTML = "";
    for (const r of state.recentTrials.slice(0, 6)) {
      const div = document.createElement("div");
      div.className = "recent-item";
      const hTrue = typeof r.h_true_mm === "number" ? `${Math.round(r.h_true_mm)}mm` : "--";
      const elev = typeof r.elev_deg === "number" ? `${r.elev_deg.toFixed(1)}°` : "--";
      const err = typeof r.pnp_reproj_err_px === "number" ? `${r.pnp_reproj_err_px.toFixed(2)}px` : "--";
      let rightText = `${elev} · ${err}`;
      if (state.debugMode && typeof r.delta_click_mm === "number") {
        const sgn = r.delta_click_mm >= 0 ? "+" : "";
        rightText += ` · Δ${sgn}${r.delta_click_mm.toFixed(1)}`;
      }
      div.innerHTML =
        `<span class="recent-tag">${r.view_tag || "?"} · ${hTrue}</span>` +
        `<span class="recent-meta">${rightText}</span>`;
      box.appendChild(div);
    }
  }

  function renderAllUi() {
    renderHeader();
    renderStepHero();
    renderMeters();
    renderSideSvg();
    renderTopSvg();
    renderRingsSvg();
    renderMatrix();
    renderRecent();
    updateDebugReadout();
  }

  function jumpToStep(idx) {
    state.stepIdx = Math.max(0, Math.min(PROTOCOL.length - 1, idx));
    state.matrixSession = currentStep().session.id;
    clearLockedCapture();
    renderAllUi();
  }

  function drawCanvasOverlays() {
    const w = liveCanvas.width;
    const h = liveCanvas.height;
    if (rawCanvas.width > 0 && rawCanvas.height > 0) {
      liveCtx.drawImage(rawCanvas, 0, 0, w, h);
    } else {
      liveCtx.fillStyle = "#080f1e";
      liveCtx.fillRect(0, 0, w, h);
      liveCtx.fillStyle = "#94a3b8";
      liveCtx.font = "bold 16px sans-serif";
      liveCtx.textAlign = "center";
      liveCtx.fillText("等待手机摄像头画面（/snapshot）...", w / 2, h / 2);
      return;
    }

    // Draw detected ArUco boxes
    for (const det of state.lastDetections) {
      const c = det.corners;
      liveCtx.save();
      liveCtx.strokeStyle = "#22c55e";
      liveCtx.lineWidth = 2.4;
      liveCtx.beginPath();
      liveCtx.moveTo(c[0][0], c[0][1]);
      for (let i = 1; i < 4; i++) liveCtx.lineTo(c[i][0], c[i][1]);
      liveCtx.closePath();
      liveCtx.stroke();

      liveCtx.fillStyle = "#38bdf8";
      liveCtx.beginPath();
      liveCtx.arc(c[0][0], c[0][1], 3.5, 0, Math.PI * 2);
      liveCtx.fill();

      const cxm = (c[0][0] + c[1][0] + c[2][0] + c[3][0]) * 0.25;
      const cym = (c[0][1] + c[1][1] + c[2][1] + c[3][1]) * 0.25;
      liveCtx.fillStyle = "rgba(11, 17, 32, 0.82)";
      liveCtx.fillRect(cxm - 20, cym - 9, 40, 18);
      liveCtx.fillStyle = "#4ade80";
      liveCtx.font = "bold 11px monospace";
      liveCtx.textAlign = "center";
      liveCtx.fillText(`ID ${det.id}`, cxm, cym + 4);
      liveCtx.restore();
    }

    // Draw blind cyan vertical tube spine (0..120 mm, NO height estimate labels!)
    if (state.lastPose && state.lastDetections.length >= 3 && typeof WebARArucoPnP !== "undefined") {
      const p0 = WebARArucoPnP.projectWorldPoint(state.lastPose, [0, 0, 0]);
      const pTop = WebARArucoPnP.projectWorldPoint(state.lastPose, [0, 0, 120]);
      if (p0 && pTop) {
        liveCtx.save();
        liveCtx.strokeStyle = "rgba(56, 189, 248, 0.82)";
        liveCtx.lineWidth = 1.8;
        liveCtx.setLineDash([5, 5]);
        liveCtx.beginPath();
        liveCtx.moveTo(p0[0], p0[1]);
        liveCtx.lineTo(pTop[0], pTop[1]);
        liveCtx.stroke();
        liveCtx.setLineDash([]);
        liveCtx.fillStyle = "#38bdf8";
        liveCtx.beginPath();
        liveCtx.arc(p0[0], p0[1], 4, 0, Math.PI * 2);
        liveCtx.fill();
        liveCtx.beginPath();
        liveCtx.arc(pTop[0], pTop[1], 3, 0, Math.PI * 2);
        liveCtx.fill();
        liveCtx.restore();
      }
    }

    // Draw locked crosshair
    if (state.lockedCapture) {
      const [lx, ly] = state.lockedCapture.click_px;
      liveCtx.save();
      liveCtx.strokeStyle = "#facc15";
      liveCtx.lineWidth = 2.2;
      liveCtx.beginPath();
      liveCtx.arc(lx, ly, 12, 0, Math.PI * 2);
      liveCtx.stroke();
      liveCtx.beginPath();
      liveCtx.moveTo(lx - 20, ly);
      liveCtx.lineTo(lx - 5, ly);
      liveCtx.moveTo(lx + 5, ly);
      liveCtx.lineTo(lx + 20, ly);
      liveCtx.moveTo(lx, ly - 20);
      liveCtx.lineTo(lx, ly - 5);
      liveCtx.moveTo(lx, ly + 5);
      liveCtx.lineTo(lx, ly + 20);
      liveCtx.stroke();
      const tagW = 92;
      const tagH = 20;
      const tagX = lx + 14 + tagW > w - 4 ? Math.max(4, lx - tagW - 14) : lx + 14;
      const tagY = ly - 22 < 4 ? Math.min(h - tagH - 4, ly + 8) : ly - 22;
      liveCtx.fillStyle = "rgba(11, 17, 32, 0.88)";
      liveCtx.fillRect(tagX, tagY, tagW, tagH);
      liveCtx.strokeStyle = "#facc15";
      liveCtx.lineWidth = 1;
      liveCtx.strokeRect(tagX, tagY, tagW, tagH);
      liveCtx.fillStyle = "#fef08a";
      liveCtx.font = "bold 11px sans-serif";
      liveCtx.textAlign = "left";
      liveCtx.fillText("📌 已锁定点击", tagX + 5, tagY + 14);
      liveCtx.restore();
    }

    // Draw 2.5x circular magnifying loupe on hover
    if (state.hoverPx) {
      const [hx, hy] = state.hoverPx;
      const zoom = 2.5;
      const radius = 66;
      const offset = 88;
      let cx = hx + offset;
      let cy = hy - offset;
      if (cx + radius > w - 8) cx = hx - offset;
      if (cy - radius < 8) cy = hy + offset;
      cx = Math.max(radius + 8, Math.min(w - radius - 8, cx));
      cy = Math.max(radius + 8, Math.min(h - radius - 8, cy));

      const sw = (radius * 2) / zoom;
      const sh = (radius * 2) / zoom;

      liveCtx.save();
      // Subtle connector line from cursor to loupe
      liveCtx.strokeStyle = "rgba(250, 204, 21, 0.45)";
      liveCtx.lineWidth = 1;
      liveCtx.beginPath();
      liveCtx.moveTo(hx, hy);
      liveCtx.lineTo(cx, cy);
      liveCtx.stroke();

      // Clip circle & draw zoomed clean pixels from rawCanvas
      liveCtx.beginPath();
      liveCtx.arc(cx, cy, radius, 0, Math.PI * 2);
      liveCtx.closePath();
      liveCtx.fillStyle = "#050811";
      liveCtx.fill();
      liveCtx.clip();

      liveCtx.imageSmoothingEnabled = true;
      liveCtx.drawImage(
        rawCanvas,
        hx - sw / 2,
        hy - sh / 2,
        sw,
        sh,
        cx - radius,
        cy - radius,
        radius * 2,
        radius * 2
      );

      // Precision crosshair inside loupe
      liveCtx.strokeStyle = "rgba(250, 204, 21, 0.92)";
      liveCtx.lineWidth = 1.2;
      liveCtx.beginPath();
      liveCtx.moveTo(cx - radius, cy);
      liveCtx.lineTo(cx - 5, cy);
      liveCtx.moveTo(cx + 5, cy);
      liveCtx.lineTo(cx + radius, cy);
      liveCtx.moveTo(cx, cy - radius);
      liveCtx.lineTo(cx, cy - 5);
      liveCtx.moveTo(cx, cy + 5);
      liveCtx.lineTo(cx, cy + radius);
      liveCtx.stroke();

      liveCtx.strokeStyle = "#ef4444";
      liveCtx.lineWidth = 1.3;
      liveCtx.beginPath();
      liveCtx.arc(cx, cy, 4.5, 0, Math.PI * 2);
      liveCtx.stroke();
      liveCtx.restore();

      // Loupe bezel & 2.5x tag
      liveCtx.save();
      liveCtx.strokeStyle = "#facc15";
      liveCtx.lineWidth = 2.4;
      liveCtx.beginPath();
      liveCtx.arc(cx, cy, radius, 0, Math.PI * 2);
      liveCtx.stroke();
      liveCtx.fillStyle = "rgba(11, 17, 32, 0.85)";
      liveCtx.fillRect(cx - 20, cy + radius - 16, 40, 14);
      liveCtx.fillStyle = "#fef08a";
      liveCtx.font = "bold 10px monospace";
      liveCtx.textAlign = "center";
      liveCtx.fillText("2.5x", cx, cy + radius - 5);
      liveCtx.restore();
    }
  }

  function analyzeCurrentRawFrame() {
    if (typeof WebARArucoPnP === "undefined" || rawCanvas.width === 0 || rawCanvas.height === 0) {
      return;
    }
    const w = rawCanvas.width;
    const h = rawCanvas.height;
    const imgData = rawCtx.getImageData(0, 0, w, h);
    const dets = WebARArucoPnP.detectArucoMarkers(imgData.data, w, h);
    const pose = dets.length >= 1 ? WebARArucoPnP.solvePlanarPnP(dets, w, h, state.fovyDeg) : null;
    state.lastDetections = dets;
    state.lastPose = pose;
    if (pose && pose.camWorldMm) {
      state.lastDistCm = Math.hypot(pose.camWorldMm[0], pose.camWorldMm[1], pose.camWorldMm[2]) / 10.0;
    } else {
      state.lastDistCm = null;
    }
    renderMeters();
    renderSideSvg();
    renderTopSvg();
  }

  async function decodeImageBlob(blob) {
    if (typeof createImageBitmap === "function") {
      return { kind: "bitmap", img: await createImageBitmap(blob) };
    }
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve({ kind: "img", img });
      };
      img.onerror = (err) => {
        URL.revokeObjectURL(url);
        reject(err);
      };
      img.src = url;
    });
  }

  async function snapshotLoop() {
    while (true) {
      const t0 = performance.now();
      try {
        const resp = await fetch(`/snapshot?t=${Date.now()}`, { cache: "no-store" });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const blob = await resp.blob();
        const decoded = await decodeImageBlob(blob);
        const srcW = decoded.img.width;
        const srcH = decoded.img.height;
        if (srcW > 0 && srcH > 0) {
          const targetW = srcW > 960 ? 800 : srcW;
          const targetH = srcW > 960 ? Math.round((800 * srcH) / srcW) : srcH;
          if (liveCanvas.width !== targetW || liveCanvas.height !== targetH) {
            liveCanvas.width = targetW;
            liveCanvas.height = targetH;
          }
          if (rawCanvas.width !== targetW || rawCanvas.height !== targetH) {
            rawCanvas.width = targetW;
            rawCanvas.height = targetH;
          }
          rawCtx.drawImage(decoded.img, 0, 0, targetW, targetH);
          if (decoded.kind === "bitmap" && typeof decoded.img.close === "function") {
            decoded.img.close();
          }
          state.displayedFrame = {
            timestamp: new Date().toISOString(),
            frame_size_px: [targetW, targetH],
            source_size_px: [srcW, srcH],
          };
          state.streamOnline = true;
          const now = performance.now();
          state.fpsSamples.push(now);
          while (state.fpsSamples.length > 0 && now - state.fpsSamples[0] > 2000) {
            state.fpsSamples.shift();
          }
          const fps = state.fpsSamples.length > 1
            ? ((state.fpsSamples.length - 1) * 1000) / (now - state.fpsSamples[0])
            : 1;
          $("streamBadge").className = "pill ok";
          $("streamDot").className = "dot-live";
          $("streamText").textContent = `实时画面 ${targetW}×${targetH} · ${fps.toFixed(1)} fps`;

          if (now - state.lastDetectMs >= 100) {
            state.lastDetectMs = now;
            analyzeCurrentRawFrame();
          }
          drawCanvasOverlays();
        }
        const elapsed = performance.now() - t0;
        const waitMs = Math.max(25, 90 - elapsed);
        await new Promise((r) => setTimeout(r, waitMs));
      } catch (_err) {
        state.streamOnline = false;
        $("streamBadge").className = "pill err";
        $("streamDot").className = "dot-live offline";
        $("streamText").textContent = "等待手机画面 (/snapshot)...";
        drawCanvasOverlays();
        await new Promise((r) => setTimeout(r, 450));
      }
    }
  }

  async function logFailedAttempt(payload, chineseReason) {
    playTone("fail");
    clearLockedCapture(`⚠️ 点击未通过：${chineseReason}`, true);
    $("actionSub").textContent = "正在将该次未命中记录到失败尝试日志（camera_oblique_failed_attempts.jsonl）...";
    try {
      const resp = await fetch("/api/route_a/camera_failure", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        $("actionSub").textContent = `失败日志记录返回异常：${data.error || resp.status}`;
      } else {
        $("actionSub").textContent = `已自动记录一次失败尝试（${payload.failure_reason}），请调整机位或重新对准黑环点击。`;
        await refreshWizardState(false);
      }
    } catch (err) {
      $("actionSub").textContent = `失败日志上传出错：${err}`;
    }
  }

  async function handleCanvasClick(evt) {
    if (state.saving) return;
    if (!state.displayedFrame || rawCanvas.width === 0 || rawCanvas.height === 0) {
      clearLockedCapture("⏳ 请先等待手机实时画面加载完成再点击", true);
      return;
    }
    if (typeof WebARArucoPnP === "undefined") {
      clearLockedCapture("❌ 未加载 WebARArucoPnP 脚本 (/aruco_pnp.js)", true);
      return;
    }

    const rect = liveCanvas.getBoundingClientRect();
    const cx = Math.max(0, Math.min(liveCanvas.width, (evt.clientX - rect.left) * (liveCanvas.width / rect.width)));
    const cy = Math.max(0, Math.min(liveCanvas.height, (evt.clientY - rect.top) * (liveCanvas.height / rect.height)));

    const w = rawCanvas.width;
    const h = rawCanvas.height;
    const imgData = rawCtx.getImageData(0, 0, w, h);
    const markersRaw = WebARArucoPnP.detectArucoMarkers(imgData.data, w, h);
    const cleanMarkers = markersRaw.map((m) => ({ id: m.id, corners: m.corners }));
    const pose = markersRaw.length >= 3 ? WebARArucoPnP.solvePlanarPnP(markersRaw, w, h, state.fovyDeg) : null;

    state.lastDetections = markersRaw;
    state.lastPose = pose || (markersRaw.length >= 1 ? WebARArucoPnP.solvePlanarPnP(markersRaw, w, h, state.fovyDeg) : null);
    state.lastDistCm = state.lastPose && state.lastPose.camWorldMm
      ? Math.hypot(state.lastPose.camWorldMm[0], state.lastPose.camWorldMm[1], state.lastPose.camWorldMm[2]) / 10.0
      : null;
    renderMeters();
    renderSideSvg();
    renderTopSvg();

    const step = currentStep();
    const baseCapture = {
      is_live_webcam: true,
      timestamp: state.displayedFrame.timestamp,
      view_tag: step.viewTag,
      projection_mode: "cylinder_aware",
      notes: `guided_phantom_cal_id=${state.calibrationId}`,
      capture_id: generateUuidV4(),
      frame_size_px: state.displayedFrame.frame_size_px.slice(),
      source_size_px: state.displayedFrame.source_size_px.slice(),
      click_px: [Number(cx.toFixed(3)), Number(cy.toFixed(3))],
      fovy_deg: Number(state.fovyDeg),
      marker_id_count: cleanMarkers.length,
      markers: cleanMarkers,
    };

    // Case 1: 0 markers detected
    if (cleanMarkers.length === 0) {
      await logFailedAttempt(
        {
          ...baseCapture,
          failure_reason: "no_markers",
          pose: null,
          pnp_reproj_err_px: null,
          elev_deg: null,
          holdout_marker: null,
        },
        "未检测到任何 ArUco 码（0/4），请检查画面亮度和定位纸是否在视野内"
      );
      return;
    }

    // Case 2: <3 markers or PnP pose unavailable
    if (cleanMarkers.length < 3 || !pose) {
      await logFailedAttempt(
        {
          ...baseCapture,
          failure_reason: "pose_unavailable",
          pose: null,
          pnp_reproj_err_px: null,
          elev_deg: null,
          holdout_marker: null,
        },
        `仅检测到 ${cleanMarkers.length}/4 个 ArUco 码（需要至少 3 个码才能稳定解算），请检查圆筒是否遮挡后方二维码`
      );
      return;
    }

    const projection = WebARArucoPnP.projectClickToTubeHeight(pose, cx, cy, TUBE_RADIUS_MM);
    const holdout = WebARArucoPnP.holdoutMarkerResidual(markersRaw, w, h, state.fovyDeg);
    const posePayload = {
      R: pose.R,
      t_mm: pose.t,
      K: pose.K,
      camera_world_mm: pose.camWorldMm,
    };

    const hit = Boolean(
      projection &&
      projection.hitCylinder &&
      Number.isFinite(projection.cylinderMm) &&
      Number.isFinite(projection.planarAxisMm)
    );

    // Case 3: Click ray did not hit tube cylinder
    if (!hit) {
      await logFailedAttempt(
        {
          ...baseCapture,
          failure_reason: "no_tube_intersection",
          pose: posePayload,
          pnp_reproj_err_px: pose.reprojRmsPx,
          elev_deg: pose.elevDeg,
          holdout_marker: holdout,
        },
        "点击射线未命中圆筒表面（请对准纸圆筒中间的黑环再点，不要点到空白背景或边缘外）"
      );
      return;
    }

    // Case 4: Valid capture locked!
    const distCm = Math.hypot(pose.camWorldMm[0], pose.camWorldMm[1], pose.camWorldMm[2]) / 10.0;
    state.lockedCapture = {
      ...baseCapture,
      h_true_mm: Number(step.ring.mm),
      cylinder_mm: projection.cylinderMm,
      planar_mm: projection.planarAxisMm,
      h_sys_mm: projection.cylinderMm,
      pnp_reproj_err_px: pose.reprojRmsPx,
      elev_deg: pose.elevDeg,
      pose: posePayload,
      holdout_marker: holdout,
      _distCm: distCm,
    };

    playTone("lock");
    drawLockedThumb(cx, cy);
    $("canvasShell").classList.add("has-lock");
    const card = $("actionCard");
    card.classList.remove("error");
    card.classList.add("ready");
    $("btnConfirmSave").disabled = false;
    $("btnCancelLock").disabled = false;

    $("actionMsg").textContent =
      `✅ 已锁定「${step.ring.label} · ${step.ring.mm} mm」采集帧（${cleanMarkers.length}/4 码 · PnP ${pose.reprojRmsPx.toFixed(2)} px）`;
    $("actionSub").textContent =
      "请看左侧 2.6× 放大确认十字正好压在黑环中心 -> 按空格 Space 保存，或点击画面别处重新瞄准。";

    // Gentle non-blocking note if elevation or distance is slightly outside target range
    const notes = [];
    if (pose.elevDeg < step.station.elevMin || pose.elevDeg > step.station.elevMax) {
      notes.push(`俯角 ${pose.elevDeg.toFixed(1)}°（名义目标 ${step.station.elevMin}–${step.station.elevMax}°）`);
    }
    if (distCm < step.station.distMin || distCm > step.station.distMax) {
      notes.push(`距离 ${distCm.toFixed(1)} cm（名义目标 ${step.station.distMin}–${step.station.distMax} cm）`);
    }
    if (pose.reprojRmsPx > 2.5) {
      notes.push(`PnP 重投影 ${pose.reprojRmsPx.toFixed(2)} px 偏高`);
    }
    if (notes.length > 0) {
      $("actionWarn").style.display = "block";
      $("actionWarn").textContent = `ℹ️ 提示（不阻断保存）：当前${notes.join("，")}，仍属于有效物理测量，可直接保存。`;
    } else {
      $("actionWarn").style.display = "none";
      $("actionWarn").textContent = "";
    }
    updateDebugReadout();
    drawCanvasOverlays();
  }

  async function confirmAndSave() {
    if (state.saving || !state.lockedCapture) return;
    const prevStep = currentStep();
    const payload = { ...state.lockedCapture };
    delete payload._distCm;

    state.saving = true;
    $("btnConfirmSave").disabled = true;
    $("btnCancelLock").disabled = true;
    $("actionMsg").textContent = "⏳ 正在保存到标定日志...";

    try {
      const resp = await fetch("/api/route_a/camera_trial", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        playTone("fail");
        $("actionCard").classList.remove("ready");
        $("actionCard").classList.add("error");
        $("actionMsg").textContent = `❌ 保存失败：${data.error || "HTTP " + resp.status}`;
        $("btnConfirmSave").disabled = false;
        $("btnCancelLock").disabled = false;
        return;
      }

      // Refresh authoritative state from server
      await refreshWizardState(false);

      // Compute next step & transition guidance
      const s1Done = sessionDoneCount("s1");
      const s2Done = sessionDoneCount("s2");
      const totalDone = s1Done + s2Done;

      // Advance to next uncompleted step starting after current
      const nextIdx = firstPendingStepIndex((prevStep.index + 1) % PROTOCOL.length);
      state.stepIdx = nextIdx;
      const nextStep = currentStep();
      state.matrixSession = nextStep.session.id;

      clearLockedCapture();
      renderAllUi();

      if (totalDone >= 120 && !state.allDoneBannerShown) {
        state.allDoneBannerShown = true;
        playTone("milestone");
        showBanner(
          "milestone",
          "🎉 太棒了！全部 2 轮共 120 次物理标定采集已 100% 完成！",
          "所有数据已安全写入 camera_oblique_trials.jsonl，可以结束采集并运行分析脚本。"
        );
      } else if (prevStep.session.id === "s1" && s1Done >= 60 && !state.s1BannerShown) {
        state.s1BannerShown = true;
        playTone("milestone");
        showBanner(
          "milestone",
          "🎉 第 1 轮主实验（60/60 次）已全部完成！",
          "你现在已经满足主实验的 60 次完整样本，可以暂停休息，或者继续采集第 2 轮独立复测（共 120 次）。",
          [
            {
              label: "继续第 2 轮复测 ▶",
              primary: true,
              fn: () => {
                hideBanner();
                jumpToStep(firstPendingStepIndex(60));
              },
            },
            { label: "先暂停（留在此页）", fn: hideBanner },
          ]
        );
      } else if (
        prevStep.session.id === nextStep.session.id &&
        prevStep.station.id === nextStep.station.id &&
        prevStep.offset.id === "off0" &&
        nextStep.offset.id === "off9y"
      ) {
        playTone("milestone");
        showBanner(
          "offset-shift",
          `🔴 ${prevStep.station.title} 的 0 mm 已采完！手机千万别动！`,
          "保持手机原位不动 -> 竖放 +9.0 mm 导尺（蓝圆十字对齐中心，红虚线圆朝棋盘格 +Y），把圆筒挪到红圆上，继续点 5 条黑环。"
        );
      } else if (prevStep.station.id !== nextStep.station.id || prevStep.session.id !== nextStep.session.id) {
        playTone("milestone");
        showBanner(
          "station-shift",
          `📱 请移动手机到下一机位：${nextStep.session.short} · ${nextStep.station.title}`,
          `目标俯角 ${nextStep.station.elevMin}°–${nextStep.station.elevMax}°（${nextStep.station.elevText}），距离 ${nextStep.station.distMin}–${nextStep.station.distMax} cm（${nextStep.station.distText}）；同时拿走导尺把圆筒放回原圆心 0 mm！`
        );
      } else {
        playTone("save");
      }
    } catch (err) {
      playTone("fail");
      $("actionCard").classList.remove("ready");
      $("actionCard").classList.add("error");
      $("actionMsg").textContent = `❌ 网络请求异常：${err}`;
      $("btnConfirmSave").disabled = false;
      $("btnCancelLock").disabled = false;
    } finally {
      state.saving = false;
    }
  }

  async function refreshWizardState(autoJump) {
    try {
      const resp = await fetch("/api/wizard_state", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.intrinsicsLoaded = Boolean(data.intrinsics_loaded);
      if (typeof data.fovy_deg === "number" && Number.isFinite(data.fovy_deg)) {
        state.fovyDeg = data.fovy_deg;
      }
      state.calibrationId = data.calibration_id || "uncalibrated";
      state.rmsReprojPx = typeof data.rms_reproj_px === "number" ? data.rms_reproj_px : null;
      state.totalSaved = Number(data.total_saved || 0);
      state.totalFailed = Number(data.total_failed || 0);
      state.completedKeys = new Set(Array.isArray(data.completed_keys) ? data.completed_keys : []);
      state.completedKeyCounts = data.completed_key_counts || {};
      state.perTagCounts = data.per_tag_counts || {};
      state.recentTrials = Array.isArray(data.recent_trials) ? data.recent_trials : [];

      if (autoJump) {
        state.stepIdx = firstPendingStepIndex(0);
        state.matrixSession = currentStep().session.id;
        const s1Done = sessionDoneCount("s1");
        const s2Done = sessionDoneCount("s2");
        if (s1Done >= 60) state.s1BannerShown = true;
        if (s1Done + s2Done >= 120) state.allDoneBannerShown = true;
      }
      renderAllUi();
    } catch (err) {
      console.warn("Failed to load /api/wizard_state:", err);
    }
  }

  // Event bindings
  liveCanvas.addEventListener("mousemove", (evt) => {
    const rect = liveCanvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const hx = (evt.clientX - rect.left) * (liveCanvas.width / rect.width);
    const hy = (evt.clientY - rect.top) * (liveCanvas.height / rect.height);
    state.hoverPx = [hx, hy];
    drawCanvasOverlays();
  });
  liveCanvas.addEventListener("mouseleave", () => {
    state.hoverPx = null;
    drawCanvasOverlays();
  });
  liveCanvas.addEventListener("click", handleCanvasClick);

  $("btnConfirmSave").addEventListener("click", confirmAndSave);
  $("btnCancelLock").addEventListener("click", () => {
    clearLockedCapture();
    drawCanvasOverlays();
  });
  $("btnPrevStep").addEventListener("click", () => jumpToStep(state.stepIdx - 1));
  $("btnNextStep").addEventListener("click", () => jumpToStep(state.stepIdx + 1));
  $("tabS1").addEventListener("click", () => {
    state.matrixSession = "s1";
    renderMatrix();
  });
  $("tabS2").addEventListener("click", () => {
    state.matrixSession = "s2";
    renderMatrix();
  });
  $("btnRefreshState").addEventListener("click", () => refreshWizardState(false));
  $("chkSound").addEventListener("change", (e) => {
    state.soundOn = Boolean(e.target.checked);
  });
  $("chkDebug").addEventListener("change", (e) => {
    state.debugMode = Boolean(e.target.checked);
    updateDebugReadout();
    renderRecent();
    if (!state.lockedCapture) {
      clearLockedCapture();
    }
  });

  window.addEventListener("keydown", (evt) => {
    const tag = (evt.target && evt.target.tagName) ? evt.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (evt.code === "Space") {
      evt.preventDefault();
      if (state.lockedCapture && !state.saving) {
        confirmAndSave();
      }
    } else if (evt.key === "Escape") {
      if (state.lockedCapture && !state.saving) {
        clearLockedCapture();
        drawCanvasOverlays();
      }
    } else if (evt.key === "ArrowLeft") {
      evt.preventDefault();
      jumpToStep(state.stepIdx - 1);
    } else if (evt.key === "ArrowRight") {
      evt.preventDefault();
      jumpToStep(state.stepIdx + 1);
    }
  });

  // Initialize
  drawEmptyThumb();
  renderAllUi();
  refreshWizardState(true).then(() => {
    snapshotLoop();
  });
})();
</script>
</body>
</html>
"""


def make_handler(
    *,
    snapshot_url: str,
    api_base: str,
    cam_dir: Path,
    aruco_js_path: Path,
) -> type[BaseHTTPRequestHandler]:
    """Bind configuration into a thread-safe HTTP request handler."""
    cam_dir = Path(cam_dir).resolve()
    aruco_js_path = Path(aruco_js_path).resolve()
    api_base = api_base.rstrip("/")
    html_bytes = HTML_PAGE.encode("utf-8")

    class GuidedCalibrationHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[guided-cal] {self.address_string()} - {fmt % args}\n")

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _handle_proxy(self, method: str) -> None:
            body: bytes | None = None
            if method == "POST":
                try:
                    content_len = int(self.headers.get("Content-Length", "0") or 0)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "error": "Invalid Content-Length"})
                    return
                if content_len < 0 or content_len > 2_000_000:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "error": "Invalid Content-Length"})
                    return
                body = self.rfile.read(content_len) if content_len > 0 else b""
            status, resp_body, ctype = proxy_upstream_api(
                api_base=api_base,
                request_path=self.path,
                method=method,
                body=body,
                content_type=self.headers.get("Content-Type"),
            )
            self._send_bytes(status, resp_body, ctype)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._send_bytes(HTTPStatus.OK, html_bytes, "text/html; charset=utf-8")
                return

            if path == "/aruco_pnp.js":
                if not aruco_js_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"aruco_pnp.js not found: {aruco_js_path}"})
                    return
                try:
                    js_bytes = aruco_js_path.read_bytes()
                except OSError as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                    return
                self._send_bytes(HTTPStatus.OK, js_bytes, "application/javascript; charset=utf-8")
                return

            if path == "/snapshot":
                status, data, ctype = fetch_upstream_snapshot(snapshot_url)
                self._send_bytes(status, data, ctype)
                return

            if path == "/api/wizard_state":
                state_obj = load_wizard_state(cam_dir=cam_dir, api_base=api_base, snapshot_url=snapshot_url)
                self._send_json(HTTPStatus.OK, state_obj)
                return

            if path.startswith("/api/route_a/") or path.startswith("/api/route-a/"):
                self._handle_proxy("GET")
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if path.startswith("/api/route_a/") or path.startswith("/api/route-a/"):
                self._handle_proxy("POST")
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    return GuidedCalibrationHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stdlib-only Chinese live-guided physical calibration wizard for Route A."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Listen port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--snapshot-url",
        default=DEFAULT_SNAPSHOT_URL,
        help=f"Live JPEG snapshot URL (default: {DEFAULT_SNAPSHOT_URL})",
    )
    parser.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
        help=f"Upstream serve_webar_pilot.py base URL (default: {DEFAULT_API_BASE})",
    )
    parser.add_argument(
        "--cam-dir",
        type=Path,
        default=DEFAULT_CAM_DIR,
        help=f"Route A camera calibration dir (default: {DEFAULT_CAM_DIR})",
    )
    parser.add_argument(
        "--aruco-js",
        type=Path,
        default=DEFAULT_ARUCO_JS,
        help=f"Path to aruco_pnp.js served read-only (default: {DEFAULT_ARUCO_JS})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    handler_cls = make_handler(
        snapshot_url=args.snapshot_url,
        api_base=args.api_base,
        cam_dir=args.cam_dir,
        aruco_js_path=args.aruco_js,
    )
    server = ReusableThreadingHTTPServer((args.host, args.port), handler_cls)
    url = f"http://{args.host}:{args.port}/"
    print(f"Guided Calibration Wizard listening on {url}", flush=True)
    print(f"  Snapshot URL : {args.snapshot_url}", flush=True)
    print(f"  API Base     : {args.api_base}", flush=True)
    print(f"  Camera Dir   : {args.cam_dir.resolve()}", flush=True)
    print(f"  ArUco JS     : {args.aruco_js.resolve()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Guided Calibration Wizard.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
