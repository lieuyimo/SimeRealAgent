#!/usr/bin/env python3
"""Interactive local web UI for capturing 8x6 chessboard calibration photos.

Connects to the running IP Webcam bridge (`/snapshot`) and saves validated JPEG
frames as `cb_01.jpg`, `cb_02.jpg`, ... without overwriting earlier shots after
deletions. Uses Python standard library only (zero external dependencies or CDN).

Usage:
  python3 paper/revision_20261126/tools/chessboard_capture_ui.py \
      --host 127.0.0.1 --port 8771 \
      --snapshot-url http://127.0.0.1:8770/snapshot \
      --out-dir experiments/route_a_validation/camera_oblique_real/calib_imgs
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8771
DEFAULT_SNAPSHOT_URL = "http://127.0.0.1:8770/snapshot"
DEFAULT_OUT_DIR = Path("experiments/route_a_validation/camera_oblique_real/calib_imgs")
SNAPSHOT_TIMEOUT_SEC = 3.0
JPEG_MAGIC = b"\xff\xd8"

VALID_PHOTO_RE = re.compile(r"^cb_[A-Za-z0-9_-]+\.jpg$")
INDEXED_PHOTO_RE = re.compile(r"^cb_(\d+)\.jpg$")


class SnapshotFetchError(RuntimeError):
    """Raised when fetching or validating an upstream JPEG snapshot fails."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def is_valid_photo_name(name: str) -> bool:
    """Return True iff `name` is a safe `cb_*.jpg` basename without path segments."""
    if not name or "/" in name or "\\" in name or "\x00" in name:
        return False
    return bool(VALID_PHOTO_RE.fullmatch(name))


def extract_photo_name(raw_segment: str) -> str | None:
    """Decode a single URL path segment and return a validated `cb_*.jpg` name."""
    if not raw_segment:
        return None
    lowered = raw_segment.lower()
    if "/" in raw_segment or "\\" in raw_segment or "%2f" in lowered or "%5c" in lowered:
        return None
    decoded = urllib.parse.unquote(raw_segment)
    if not is_valid_photo_name(decoded):
        return None
    return decoded


def validate_jpeg_bytes(data: bytes) -> bool:
    """Return True if bytes start with the JPEG SOI magic header (`\\xff\\xd8`)."""
    return isinstance(data, (bytes, bytearray)) and len(data) >= 2 and data[:2] == JPEG_MAGIC


def fetch_snapshot(snapshot_url: str, timeout: float = SNAPSHOT_TIMEOUT_SEC) -> bytes:
    """Fetch the latest JPEG snapshot from the upstream bridge (bypassing proxies)."""
    req = urllib.request.Request(
        snapshot_url,
        headers={
            "User-Agent": "webar-chessboard-capture-ui",
            "Cache-Control": "no-cache",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            data = resp.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()[:160]
        except Exception:
            detail = ""
        msg = f"upstream HTTP {exc.code}" + (f": {detail}" if detail else "")
        raise SnapshotFetchError(msg, status_code=exc.code if 400 <= exc.code < 600 else 502) from exc
    except urllib.error.URLError as exc:
        raise SnapshotFetchError(f"upstream unavailable: {exc.reason}", status_code=502) from exc
    except TimeoutError as exc:
        raise SnapshotFetchError("upstream snapshot timed out", status_code=504) from exc
    except OSError as exc:
        raise SnapshotFetchError(f"upstream read error: {exc}", status_code=502) from exc

    if not validate_jpeg_bytes(data):
        raise SnapshotFetchError("upstream response is not a valid JPEG (missing \\xff\\xd8)", status_code=502)
    return data


class CaptureStore:
    """Thread-safe manager for chessboard photo storage and upstream snapshots."""

    def __init__(
        self,
        out_dir: Path | str,
        snapshot_url: str,
        fetcher: Callable[[str, float], bytes] = fetch_snapshot,
        timeout: float = SNAPSHOT_TIMEOUT_SEC,
    ) -> None:
        self.out_dir = Path(out_dir).resolve()
        self.snapshot_url = snapshot_url
        self.fetcher = fetcher
        self.timeout = timeout
        self._lock = threading.Lock()
        self.ensure_dir()

    def ensure_dir(self) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self.out_dir

    def _safe_target(self, name: str) -> Path:
        if not is_valid_photo_name(name):
            raise ValueError(f"invalid photo filename: {name!r}")
        raw_path = self.out_dir / name
        if raw_path.is_symlink():
            raise ValueError(f"refusing symlink photo path: {name!r}")
        resolved = raw_path.resolve()
        if resolved.parent != self.out_dir:
            raise ValueError(f"path escapes out_dir: {name!r}")
        return resolved

    def _iter_photo_paths_unlocked(self) -> list[Path]:
        if not self.out_dir.exists():
            return []
        entries: list[Path] = []
        for entry in self.out_dir.iterdir():
            if not is_valid_photo_name(entry.name):
                continue
            if entry.is_symlink() or not entry.is_file():
                continue
            entries.append(entry)
        entries.sort(key=lambda p: p.name)
        return entries

    def _next_index_unlocked(self) -> int:
        max_idx = 0
        for path in self._iter_photo_paths_unlocked():
            match = INDEXED_PHOTO_RE.fullmatch(path.name)
            if match:
                idx = int(match.group(1))
                if idx > max_idx:
                    max_idx = idx
        return max_idx + 1

    def get_snapshot(self) -> bytes:
        data = self.fetcher(self.snapshot_url, self.timeout)
        if not validate_jpeg_bytes(data):
            raise SnapshotFetchError("upstream response is not a valid JPEG (missing \\xff\\xd8)", status_code=502)
        return data

    def list_photos(self) -> dict[str, Any]:
        with self._lock:
            paths = self._iter_photo_paths_unlocked()
            files = [
                {
                    "name": p.name,
                    "size": p.stat().st_size,
                    "url": f"/img/{p.name}",
                }
                for p in paths
            ]
            return {
                "out_dir": str(self.out_dir),
                "count": len(files),
                "files": files,
            }

    def capture(self) -> dict[str, Any]:
        data = self.get_snapshot()
        with self._lock:
            self.ensure_dir()
            next_idx = self._next_index_unlocked()
            name = f"cb_{next_idx:02d}.jpg"
            target = self._safe_target(name)
            tmp_path = self.out_dir / f".tmp_{name}_{threading.get_ident()}.part"
            try:
                tmp_path.write_bytes(data)
                os.replace(tmp_path, target)
            except Exception:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise
            count = len(self._iter_photo_paths_unlocked())
            return {
                "ok": True,
                "name": name,
                "size": len(data),
                "count": count,
                "url": f"/img/{name}",
            }

    def delete_photo(self, name: str) -> dict[str, Any]:
        with self._lock:
            target = self._safe_target(name)
            if not target.exists() or not target.is_file():
                count = len(self._iter_photo_paths_unlocked())
                raise FileNotFoundError(f"{name} not found (count={count})")
            target.unlink()
            count = len(self._iter_photo_paths_unlocked())
            return {
                "ok": True,
                "name": name,
                "count": count,
            }

    def clear_photos(self) -> dict[str, Any]:
        with self._lock:
            deleted = 0
            for path in self._iter_photo_paths_unlocked():
                path.unlink()
                deleted += 1
            return {
                "ok": True,
                "deleted": deleted,
                "count": 0,
            }

    def read_photo(self, name: str) -> bytes:
        target = self._safe_target(name)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(name)
        return target.read_bytes()


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>棋盘格标定采集台 · 8×6 Chessboard Capture</title>
<style>
  :root {
    --bg: #090e1a;
    --panel: #111827;
    --panel-alt: #182234;
    --border: #293548;
    --text: #f8fafc;
    --muted: #94a3b8;
    --primary: #2563eb;
    --primary-hover: #3b82f6;
    --accent: #f59e0b;
    --accent-hover: #fbbf24;
    --success: #10b981;
    --danger: #ef4444;
    --danger-hover: #f87171;
    --radius: 14px;
  }

  * {
    box-sizing: border-box;
  }

  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
      "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
    min-height: 100vh;
  }

  body {
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 14px 18px 18px;
  }

  /* Top Header */
  .topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 10px 16px;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }

  .brand h1 {
    margin: 0;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: 0.3px;
  }

  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 14px;
    font-weight: 600;
    color: var(--muted);
  }

  .status-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 8px rgba(245, 158, 11, 0.75);
    flex-shrink: 0;
  }

  .status-pill.ok .status-dot {
    background: var(--success);
    box-shadow: 0 0 10px rgba(16, 185, 129, 0.9);
  }

  .status-pill.ok {
    color: #d1fae5;
    border-color: rgba(16, 185, 129, 0.45);
  }

  .status-pill.err .status-dot {
    background: var(--danger);
    box-shadow: 0 0 10px rgba(239, 68, 68, 0.9);
  }

  .status-pill.err {
    color: #fecaca;
    border-color: rgba(239, 68, 68, 0.5);
  }

  .topbar-tools {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }

  .tool-btn {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 7px 12px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }

  .tool-btn:hover {
    background: #24324a;
  }

  .tool-btn.active {
    background: rgba(56, 189, 248, 0.18);
    border-color: #38bdf8;
    color: #bae6fd;
  }

  .tool-toggle {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 6px 12px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    user-select: none;
    transition: background 0.15s, border-color 0.15s;
  }

  .tool-toggle:hover {
    background: #24324a;
  }

  .tool-toggle.active {
    background: rgba(34, 211, 238, 0.18);
    border-color: #22d3ee;
    color: #cffafe;
  }

  .tool-toggle input[type="checkbox"] {
    accent-color: #22d3ee;
    width: 15px;
    height: 15px;
    margin: 0;
    cursor: pointer;
  }

  /* Tip Banner */
  .tip-bar {
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.14), rgba(37, 99, 235, 0.08));
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 12px;
    padding: 8px 14px;
    font-size: 14px;
    line-height: 1.45;
    color: #e0f2fe;
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .tip-bar strong {
    color: #fde68a;
  }

  /* Pose Guidance Banner + Synchronized Visual Guide Card */
  .pose-banner {
    display: flex;
    flex-wrap: wrap;
    align-items: stretch;
    justify-content: space-between;
    gap: 14px;
    background: linear-gradient(135deg, #1e293b 0%, #131c2e 100%);
    border: 2px solid #f59e0b;
    border-radius: var(--radius);
    padding: 12px 16px;
    box-shadow: 0 6px 24px rgba(0, 0, 0, 0.35);
  }

  .pose-banner.complete {
    border-color: var(--success);
    background: linear-gradient(135deg, rgba(6, 78, 59, 0.55) 0%, #112420 100%);
  }

  .pose-banner.manual-preview {
    border-color: #22d3ee;
  }

  .pose-left {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
    flex: 1 1 360px;
    min-width: 0;
  }

  .pose-header-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }

  .pose-badge {
    background: var(--accent);
    color: #111827;
    font-weight: 800;
    font-size: 15px;
    padding: 5px 12px;
    border-radius: 9px;
    white-space: nowrap;
    flex-shrink: 0;
  }

  .pose-banner.complete .pose-badge {
    background: var(--success);
    color: #052e16;
  }

  .pose-banner.manual-preview .pose-badge {
    background: #22d3ee;
    color: #082f49;
  }

  .manual-chip {
    display: none;
    align-items: center;
    gap: 6px;
    background: rgba(34, 211, 238, 0.16);
    border: 1px solid rgba(34, 211, 238, 0.55);
    color: #a5f3fc;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 12px;
    font-weight: 700;
  }

  .manual-chip.show {
    display: inline-flex;
  }

  .manual-reset-btn {
    background: rgba(34, 211, 238, 0.25);
    color: #ecfeff;
    border: 1px solid rgba(34, 211, 238, 0.65);
    border-radius: 999px;
    padding: 2px 8px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
  }

  .manual-reset-btn:hover {
    background: #06b6d4;
    color: #042f2e;
  }

  .pose-step-group {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    margin-left: auto;
  }

  .mini-step-btn {
    background: rgba(15, 23, 42, 0.72);
    color: #e2e8f0;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 4px 9px;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }

  .mini-step-btn:hover {
    background: #24324a;
    border-color: #38bdf8;
  }

  .mini-step-btn.highlight {
    background: rgba(56, 189, 248, 0.16);
    border-color: rgba(56, 189, 248, 0.55);
    color: #bae6fd;
  }

  .pose-text {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }

  .pose-title {
    font-size: 23px;
    font-weight: 800;
    line-height: 1.25;
    color: #ffffff;
  }

  .pose-desc {
    font-size: 15px;
    line-height: 1.45;
    color: #e2e8f0;
  }

  .pose-progress-row {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }

  .pose-count-big {
    font-size: 17px;
    font-weight: 800;
    color: #fde68a;
    white-space: nowrap;
  }

  .pose-banner.complete .pose-count-big {
    color: #6ee7b7;
  }

  .progress-track {
    flex: 1 1 180px;
    max-width: 260px;
    height: 10px;
    background: #0f172a;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
  }

  .progress-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #f59e0b, #38bdf8);
    transition: width 0.25s ease;
  }

  .pose-banner.complete .progress-fill {
    background: linear-gradient(90deg, #10b981, #34d399);
  }

  /* Synchronized Visual Guide SVGs */
  .pose-visuals {
    display: flex;
    align-items: stretch;
    gap: 10px;
    flex-shrink: 0;
  }

  .guide-viz-card {
    background: #0b1220;
    border: 1px solid #334155;
    border-radius: 11px;
    padding: 6px 8px 7px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 5px;
    width: 184px;
  }

  .guide-viz-label {
    font-size: 12px;
    font-weight: 700;
    color: #bae6fd;
    letter-spacing: 0.2px;
    text-align: center;
    line-height: 1.2;
  }

  .guide-viz-svg {
    display: block;
    width: 164px;
    height: auto;
    border-radius: 7px;
    background: #020617;
    border: 1px solid rgba(148, 163, 184, 0.22);
  }

  .guide-elev-tag {
    font-size: 11px;
    font-weight: 700;
    color: #a7f3d0;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 999px;
    padding: 2px 8px;
    white-space: nowrap;
  }

  /* Workspace */
  .workspace {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 360px;
    gap: 16px;
    flex: 1 1 auto;
    min-height: 0;
  }

  /* Left Live Preview Column */
  .stage-col {
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-width: 0;
  }

  .preview-shell {
    position: relative;
    background: #020617;
    border: 2px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    flex: 1 1 auto;
    min-height: 410px;
    height: calc(100vh - 375px);
    max-height: 760px;
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
  }

  .preview-img {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    opacity: 0;
    z-index: 1;
    pointer-events: none;
  }

  .preview-img.visible {
    opacity: 1;
    z-index: 2;
  }

  .preview-placeholder {
    position: relative;
    z-index: 3;
    text-align: center;
    color: var(--muted);
    padding: 24px;
    font-size: 18px;
  }

  .preview-placeholder.hidden {
    display: none;
  }

  /* 3x3 Alignment Grid */
  .grid-overlay {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    z-index: 4;
    pointer-events: none;
    display: none;
  }

  .grid-overlay.show {
    display: block;
  }

  /* Flash Overlay */
  .flash-overlay {
    position: absolute;
    inset: 0;
    background: #ffffff;
    opacity: 0;
    z-index: 6;
    pointer-events: none;
    transition: opacity 0.22s ease-out;
  }

  .flash-overlay.flash {
    opacity: 0.65;
    transition: none;
  }

  /* Big Countdown Overlay */
  .countdown-overlay {
    position: absolute;
    inset: 0;
    z-index: 7;
    display: none;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    background: rgba(2, 6, 23, 0.45);
    pointer-events: none;
  }

  .countdown-overlay.active {
    display: flex;
  }

  .countdown-number {
    font-size: 180px;
    font-weight: 900;
    line-height: 1;
    color: #fbbf24;
    text-shadow: 0 0 40px rgba(245, 158, 11, 0.85), 0 8px 24px rgba(0, 0, 0, 0.9);
    animation: popScale 0.4s ease-out;
  }

  .countdown-hint {
    margin-top: 10px;
    font-size: 24px;
    font-weight: 700;
    color: #fef3c7;
    text-shadow: 0 2px 10px rgba(0, 0, 0, 0.9);
  }

  @keyframes popScale {
    0% { transform: scale(1.35); opacity: 0.4; }
    100% { transform: scale(1); opacity: 1; }
  }

  /* Preview HUD */
  .preview-hud {
    position: absolute;
    left: 12px;
    bottom: 12px;
    z-index: 5;
    display: flex;
    align-items: center;
    gap: 8px;
    pointer-events: none;
  }

  .hud-chip {
    background: rgba(2, 6, 23, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 13px;
    font-weight: 600;
    color: #e2e8f0;
    font-variant-numeric: tabular-nums;
  }

  /* Toast */
  .toast {
    position: absolute;
    top: 14px;
    left: 50%;
    transform: translateX(-50%) translateY(-10px);
    z-index: 8;
    background: rgba(16, 185, 129, 0.94);
    color: #052e16;
    font-weight: 800;
    font-size: 17px;
    padding: 10px 20px;
    border-radius: 999px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s, transform 0.2s;
  }

  .toast.error {
    background: rgba(239, 68, 68, 0.95);
    color: #ffffff;
  }

  .toast.show {
    opacity: 1;
    transform: translateX(-50%) translateY(0);
  }

  /* Primary Action Buttons */
  .action-bar {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }

  .big-btn {
    border: none;
    border-radius: var(--radius);
    padding: 18px 20px;
    font-size: 22px;
    font-weight: 800;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    transition: transform 0.08s ease, background 0.15s ease, box-shadow 0.15s ease;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
  }

  .big-btn:active {
    transform: scale(0.985);
  }

  .big-btn:disabled {
    opacity: 0.6;
    cursor: not-allowed;
  }

  .btn-capture {
    background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%);
    color: #ffffff;
  }

  .btn-capture:hover:not(:disabled) {
    background: linear-gradient(135deg, #3b82f6 0%, #38bdf8 100%);
  }

  .btn-timer {
    background: linear-gradient(135deg, #d97706 0%, #f59e0b 100%);
    color: #111827;
  }

  .btn-timer:hover:not(:disabled) {
    background: linear-gradient(135deg, #f59e0b 0%, #fbbf24 100%);
  }

  .btn-timer.counting {
    background: linear-gradient(135deg, #dc2626 0%, #ef4444 100%);
    color: #ffffff;
  }

  /* Right Gallery Sidebar */
  .gallery-col {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    display: flex;
    flex-direction: column;
    min-height: 440px;
    max-height: calc(100vh - 255px);
    overflow: hidden;
  }

  .gallery-header {
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .gallery-header-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }

  .gallery-count {
    font-size: 19px;
    font-weight: 800;
  }

  .gallery-count.done {
    color: #34d399;
  }

  .clear-btn {
    background: rgba(239, 68, 68, 0.14);
    color: #fca5a5;
    border: 1px solid rgba(239, 68, 68, 0.45);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    transition: background 0.15s;
  }

  .clear-btn:hover:not(:disabled) {
    background: rgba(239, 68, 68, 0.3);
    color: #ffffff;
  }

  .clear-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }

  .out-dir-label {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11px;
    color: var(--muted);
    word-break: break-all;
    line-height: 1.35;
  }

  .thumb-list {
    padding: 12px;
    overflow-y: auto;
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    align-content: start;
    flex: 1 1 auto;
  }

  .thumb-empty {
    grid-column: 1 / -1;
    text-align: center;
    color: var(--muted);
    padding: 44px 16px;
    font-size: 14px;
    line-height: 1.6;
  }

  .thumb-card {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: border-color 0.15s, transform 0.12s;
  }

  .thumb-card:hover {
    border-color: #38bdf8;
  }

  .thumb-card.newest {
    border-color: #10b981;
    box-shadow: 0 0 0 1px rgba(16, 185, 129, 0.6);
  }

  .thumb-img-wrap {
    position: relative;
    aspect-ratio: 4 / 3;
    background: #020617;
    cursor: zoom-in;
    overflow: hidden;
  }

  .thumb-img-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }

  .thumb-meta {
    padding: 7px 8px 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .thumb-name-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    font-size: 12px;
  }

  .thumb-name {
    font-weight: 700;
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  .thumb-size {
    color: var(--muted);
    font-size: 11px;
  }

  .del-btn {
    width: 100%;
    background: rgba(239, 68, 68, 0.14);
    color: #fca5a5;
    border: 1px solid rgba(239, 68, 68, 0.35);
    border-radius: 7px;
    padding: 5px 6px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
    transition: background 0.15s, color 0.15s;
  }

  .del-btn:hover {
    background: var(--danger);
    color: #ffffff;
  }

  /* Zoom Modal */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 50;
    background: rgba(2, 6, 23, 0.88);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }

  .modal-backdrop.open {
    display: flex;
  }

  .modal-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    max-width: 94vw;
    max-height: 92vh;
    width: 960px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
  }

  .modal-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 16px;
    border-bottom: 1px solid var(--border);
    gap: 12px;
  }

  .modal-title {
    font-size: 16px;
    font-weight: 700;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  .modal-info {
    color: var(--muted);
    font-size: 13px;
    margin-left: 10px;
    font-family: sans-serif;
  }

  .modal-body {
    background: #020617;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 10px;
    flex: 1 1 auto;
    min-height: 300px;
    overflow: hidden;
  }

  .modal-body img {
    max-width: 100%;
    max-height: 70vh;
    object-fit: contain;
    display: block;
  }

  .modal-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 16px;
    border-top: 1px solid var(--border);
    gap: 10px;
    flex-wrap: wrap;
  }

  .modal-nav {
    display: flex;
    gap: 8px;
  }

  /* Live Translucent Ghost Guide Overlay */
  .ghost-overlay {
    position: absolute;
    left: 0;
    top: 0;
    width: 100%;
    height: 100%;
    z-index: 4;
    pointer-events: none;
    display: none;
    overflow: visible;
  }

  .ghost-overlay.show {
    display: block;
  }

  /* All 15 Poses 5x3 Modal */
  .pose-modal-box {
    width: 1080px;
    max-width: 96vw;
    max-height: 92vh;
  }

  .pose-modal-body {
    background: #070d19;
    padding: 14px 16px 16px;
    overflow-y: auto;
    flex: 1 1 auto;
  }

  .pose-grid-5x3 {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
  }

  .pose-grid-card {
    background: var(--panel-alt);
    border: 1.5px solid var(--border);
    border-radius: 11px;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    cursor: pointer;
    text-align: left;
    color: var(--text);
    transition: border-color 0.15s, transform 0.12s, background 0.15s, box-shadow 0.15s;
  }

  .pose-grid-card:hover {
    border-color: #38bdf8;
    background: #1d2b42;
    transform: translateY(-1px);
  }

  .pose-grid-card.captured {
    border-color: rgba(16, 185, 129, 0.55);
    background: rgba(16, 185, 129, 0.08);
  }

  .pose-grid-card.current {
    border-color: #22d3ee;
    box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.35);
    background: rgba(34, 211, 238, 0.12);
  }

  .pose-card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-size: 12px;
    font-weight: 700;
  }

  .pose-card-num {
    color: #cbd5e1;
    font-variant-numeric: tabular-nums;
  }

  .pose-card-status {
    font-size: 11px;
    font-weight: 800;
    padding: 2px 6px;
    border-radius: 999px;
    white-space: nowrap;
  }

  .pose-card-status.done {
    background: rgba(16, 185, 129, 0.22);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.5);
  }

  .pose-card-status.active {
    background: rgba(34, 211, 238, 0.24);
    color: #cffafe;
    border: 1px solid rgba(34, 211, 238, 0.65);
  }

  .pose-card-status.todo {
    background: rgba(148, 163, 184, 0.12);
    color: #94a3b8;
  }

  .pose-card-svg {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 6px;
    background: #020617;
    border: 1px solid rgba(148, 163, 184, 0.2);
  }

  .pose-card-title {
    font-size: 13px;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.25;
  }

  .pose-card-sub {
    font-size: 11px;
    color: #94a3b8;
    line-height: 1.25;
  }

  @media (max-width: 1040px) {
    .workspace {
      grid-template-columns: 1fr;
    }

    .pose-visuals {
      width: 100%;
      justify-content: flex-start;
    }

    .guide-viz-card {
      flex: 1 1 160px;
      max-width: 210px;
    }

    .preview-shell {
      height: 52vh;
      min-height: 330px;
    }

    .gallery-col {
      max-height: none;
      min-height: 240px;
    }

    .thumb-list {
      grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
    }

    .action-bar {
      grid-template-columns: 1fr;
    }

    .pose-grid-5x3 {
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }
  }

  @media (max-width: 640px) {
    .pose-grid-5x3 {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <h1>🎯 棋盘格标定采集台</h1>
      <div id="connPill" class="status-pill">
        <span class="status-dot"></span>
        <span id="connText">正在连接手机画面…</span>
      </div>
    </div>
    <div class="topbar-tools">
      <label id="ghostToggleLabel" class="tool-toggle active" title="切换实时画面半透明姿势引导框 (快捷键 O)">
        <input id="ghostToggleCheck" type="checkbox" checked>
        <span>🎯 实时引导框 (O)</span>
      </label>
      <button id="allPosesBtn" class="tool-btn" type="button" title="查看全部 15 个标定姿势图解">
        🗺 查看全部 15 姿势图解
      </button>
      <button id="gridToggleBtn" class="tool-btn" type="button" title="切换 3×3 辅助网格 (快捷键 G)">
        ▦ 3×3 网格 (G): 关
      </button>
      <button id="soundToggleBtn" class="tool-btn active" type="button" title="切换快门提示音">
        🔊 提示音: 开
      </button>
    </div>
  </header>

  <div class="tip-bar">
    <span>💡</span>
    <div>
      <strong>拍摄提示：</strong>拿开纸圆筒、让 <strong>8×6 黑白棋盘格</strong>完整清晰露出（避免强反光与手抖模糊），跟着画面里的<strong>青色虚线框</strong>大致对准即可，拍完 <strong>15 张</strong>回复“好了”。
    </div>
  </div>

  <section id="poseBanner" class="pose-banner" aria-live="polite">
    <div class="pose-left">
      <div class="pose-header-row">
        <div id="poseBadge" class="pose-badge">建议姿势 1 / 15</div>
        <span id="manualChip" class="manual-chip">
          <span>正在手动预览</span>
          <button id="manualResetBtn" class="manual-reset-btn" type="button">回到当前进度</button>
        </span>
        <div class="pose-step-group">
          <button id="prevPoseBtn" class="mini-step-btn" type="button" title="预览上一个姿势">◀ 上一姿势</button>
          <button id="nextPoseBtn" class="mini-step-btn" type="button" title="预览下一个姿势">下一姿势 ▶</button>
          <button id="bannerAllPosesBtn" class="mini-step-btn highlight" type="button">全部 15 图解</button>
        </div>
      </div>

      <div class="pose-text">
        <div id="poseTitle" class="pose-title">第1张：正上方居中</div>
        <div id="poseDesc" class="pose-desc">手机平举在纸正上方，棋盘格方正地放画面中间</div>
      </div>

      <div class="pose-progress-row">
        <div id="bannerCount" class="pose-count-big">已拍 0 / 15 张</div>
        <div class="progress-track">
          <div id="progressFill" class="progress-fill"></div>
        </div>
      </div>
    </div>

    <div class="pose-visuals" aria-label="当前姿势图解">
      <div class="guide-viz-card">
        <div class="guide-viz-label">画面里棋盘格长这样</div>
        <svg id="guideBoardSvg" class="guide-viz-svg" viewBox="0 0 160 120" role="img" aria-label="画面中棋盘格透视示意图"></svg>
      </div>
      <div class="guide-viz-card">
        <div class="guide-viz-label">手机放这里（俯视桌面）</div>
        <svg id="guideDeskSvg" class="guide-viz-svg" viewBox="0 0 160 110" role="img" aria-label="桌面俯视手机位置示意图"></svg>
        <span id="guideElevTag" class="guide-elev-tag">正上方 90° · 正中</span>
      </div>
    </div>
  </section>

  <main class="workspace">
    <section class="stage-col">
      <div class="preview-shell" id="previewShell">
        <img id="previewA" class="preview-img" alt="手机实时预览 A">
        <img id="previewB" class="preview-img" alt="手机实时预览 B">

        <div id="previewPlaceholder" class="preview-placeholder">
          正在获取手机实时画面（/snapshot）…<br>
          <small>请确认 IP Webcam 桥接服务已启动</small>
        </div>

        <svg id="ghostOverlay" class="ghost-overlay show" viewBox="0 0 400 300" aria-hidden="true"></svg>

        <svg id="gridOverlay" class="grid-overlay" viewBox="0 0 300 300" preserveAspectRatio="none" aria-hidden="true">
          <line x1="100" y1="0" x2="100" y2="300" stroke="rgba(56,189,248,0.6)" stroke-width="1" vector-effect="non-scaling-stroke" />
          <line x1="200" y1="0" x2="200" y2="300" stroke="rgba(56,189,248,0.6)" stroke-width="1" vector-effect="non-scaling-stroke" />
          <line x1="0" y1="100" x2="300" y2="100" stroke="rgba(56,189,248,0.6)" stroke-width="1" vector-effect="non-scaling-stroke" />
          <line x1="0" y1="200" x2="300" y2="200" stroke="rgba(56,189,248,0.6)" stroke-width="1" vector-effect="non-scaling-stroke" />
          <rect x="24" y="24" width="252" height="252" fill="none" stroke="rgba(251,191,36,0.35)" stroke-dasharray="6 6" stroke-width="1" vector-effect="non-scaling-stroke" />
          <line x1="142" y1="150" x2="158" y2="150" stroke="rgba(251,191,36,0.85)" stroke-width="1.5" vector-effect="non-scaling-stroke" />
          <line x1="150" y1="142" x2="150" y2="158" stroke="rgba(251,191,36,0.85)" stroke-width="1.5" vector-effect="non-scaling-stroke" />
        </svg>

        <div id="flashOverlay" class="flash-overlay"></div>

        <div id="countdownOverlay" class="countdown-overlay">
          <div id="countdownNumber" class="countdown-number">2</div>
          <div class="countdown-hint">请双手稳住手机，保持棋盘完整清晰…</div>
        </div>

        <div class="preview-hud">
          <span id="resChip" class="hud-chip">分辨率：-- × --</span>
        </div>

        <div id="toast" class="toast">已保存</div>
      </div>

      <div class="action-bar">
        <button id="captureBtn" class="big-btn btn-capture" type="button">
          📸 立即抓拍 (空格 Space)
        </button>
        <button id="timerBtn" class="big-btn btn-timer" type="button">
          ⏱ 2秒倒计时拍 (按键 T)
        </button>
      </div>
    </section>

    <aside class="gallery-col">
      <div class="gallery-header">
        <div class="gallery-header-row">
          <div id="galleryCount" class="gallery-count">已拍 0 / 15 张</div>
          <button id="clearBtn" class="clear-btn" type="button" disabled>🗑 清空重拍</button>
        </div>
        <div id="outDirLabel" class="out-dir-label">保存目录：加载中…</div>
      </div>
      <div id="thumbList" class="thumb-list">
        <div class="thumb-empty">尚未抓拍照片<br>按 <strong>空格 Space</strong> 立即抓拍，或按 <strong>T</strong> 使用 2 秒倒计时</div>
      </div>
    </aside>
  </main>

  <div id="zoomModal" class="modal-backdrop" role="dialog" aria-modal="true" aria-label="照片放大预览">
    <div class="modal-box">
      <div class="modal-head">
        <div>
          <span id="modalTitle" class="modal-title">cb_01.jpg</span>
          <span id="modalInfo" class="modal-info"></span>
        </div>
        <button id="modalCloseBtn" class="tool-btn" type="button">✕ 关闭 (Esc)</button>
      </div>
      <div class="modal-body">
        <img id="modalImg" alt="放大预览">
      </div>
      <div class="modal-foot">
        <div class="modal-nav">
          <button id="modalPrevBtn" class="tool-btn" type="button">← 上一张</button>
          <button id="modalNextBtn" class="tool-btn" type="button">下一张 →</button>
        </div>
        <button id="modalDeleteBtn" class="clear-btn" type="button">🗑 删除重拍</button>
      </div>
    </div>
  </div>

  <div id="poseGridModal" class="modal-backdrop" role="dialog" aria-modal="true" aria-label="全部 15 个标定姿势图解">
    <div class="modal-box pose-modal-box">
      <div class="modal-head">
        <div>
          <span class="modal-title" style="font-family: inherit;">🗺 全部 15 个标定姿势图解</span>
          <span class="modal-info">点击任意一张可切换到该姿势的实时引导框（适合单独补拍某个角度）</span>
        </div>
        <div style="display: flex; align-items: center; gap: 8px;">
          <button id="poseModalAutoBtn" class="tool-btn" type="button" style="display: none;">↩ 回到当前进度</button>
          <button id="poseModalCloseBtn" class="tool-btn" type="button">✕ 关闭 (Esc)</button>
        </div>
      </div>
      <div class="pose-modal-body">
        <div id="poseGridContainer" class="pose-grid-5x3"></div>
      </div>
    </div>
  </div>

<script>
(() => {
  const TARGET_COUNT = 15;
  const BOARD_COLS = 8;
  const BOARD_ROWS = 6;

  // All 15 calibration poses with exact normalized [TL, TR, BR, BL] perspective quads in [0..1]x[0..1]
  // and top-down desk schematic coordinates (160x110 SVG, chessboard centered at (80, 55)).
  const POSES = [
    {
      title: "第1张：正上方居中",
      shortTitle: "正上方居中",
      action: "手机平举在纸正上方，棋盘格方正地放画面中间",
      quad: [[0.24, 0.24], [0.76, 0.24], [0.76, 0.76], [0.24, 0.76]],
      phonePos: { px: 80, py: 55, angleDeg: 0, distLabel: "正上方 90° · 正中", isTopDown: true },
    },
    {
      title: "第2张：正上方偏左",
      shortTitle: "正上方偏左",
      action: "手机保持平举水平微移，让棋盘格靠近画面左边（完整不裁边）",
      quad: [[0.08, 0.26], [0.56, 0.26], [0.56, 0.74], [0.08, 0.74]],
      phonePos: { px: 93, py: 55, angleDeg: 0, distLabel: "正上方 90° · 棋盘偏左", isTopDown: true },
    },
    {
      title: "第3张：正上方偏右",
      shortTitle: "正上方偏右",
      action: "手机保持平举水平微移，让棋盘格靠近画面右边（完整不裁边）",
      quad: [[0.44, 0.26], [0.92, 0.26], [0.92, 0.74], [0.44, 0.74]],
      phonePos: { px: 67, py: 55, angleDeg: 0, distLabel: "正上方 90° · 棋盘偏右", isTopDown: true },
    },
    {
      title: "第4张：桌前低角度斜拍(近)",
      shortTitle: "桌前低角(近)",
      action: "手机拿到纸的下边前方靠近桌面，低角度往前斜拍，下宽上窄",
      quad: [[0.25, 0.34], [0.75, 0.34], [0.90, 0.80], [0.10, 0.80]],
      phonePos: { px: 80, py: 86, angleDeg: -90, distLabel: "斜俯 ~30° · 桌前近", isTopDown: false },
    },
    {
      title: "第5张：桌前中角度斜拍(稍远)",
      shortTitle: "桌前中角(稍远)",
      action: "仍在纸的下边前方，往回退远一点并稍抬高，棋盘呈清晰梯形",
      quad: [[0.30, 0.33], [0.70, 0.33], [0.78, 0.73], [0.22, 0.73]],
      phonePos: { px: 80, py: 98, angleDeg: -90, distLabel: "斜俯 ~45° · 桌前稍远", isTopDown: false },
    },
    {
      title: "第6张：桌后方斜拍(近)",
      shortTitle: "桌后方(近)",
      action: "手机伸到纸的上方后侧靠近桌面，朝自己方向斜拍，上宽下窄",
      quad: [[0.10, 0.20], [0.90, 0.20], [0.75, 0.66], [0.25, 0.66]],
      phonePos: { px: 80, py: 24, angleDeg: 90, distLabel: "斜俯 ~30° · 桌后近", isTopDown: false },
    },
    {
      title: "第7张：桌后方斜拍(稍远)",
      shortTitle: "桌后方(稍远)",
      action: "仍在纸的后侧稍微拉远一点斜拍，整块 8×6 棋盘格完整露在画面里",
      quad: [[0.22, 0.27], [0.78, 0.27], [0.70, 0.67], [0.30, 0.67]],
      phonePos: { px: 80, py: 12, angleDeg: 90, distLabel: "斜俯 ~45° · 桌后稍远", isTopDown: false },
    },
    {
      title: "第8张：左侧往右斜拍(近)",
      shortTitle: "左侧往右(近)",
      action: "手机移到纸的左侧靠近桌面，往右斜看棋盘，画面左边高、右边矮",
      quad: [[0.18, 0.12], [0.74, 0.28], [0.74, 0.72], [0.18, 0.88]],
      phonePos: { px: 34, py: 55, angleDeg: 0, distLabel: "斜俯 ~30° · 左侧近", isTopDown: false },
    },
    {
      title: "第9张：左侧往右斜拍(稍远)",
      shortTitle: "左侧往右(稍远)",
      action: "仍在纸的左侧稍微拉远一点往右斜拍，确保全部黑白格无裁切",
      quad: [[0.25, 0.22], [0.72, 0.31], [0.72, 0.69], [0.25, 0.78]],
      phonePos: { px: 18, py: 55, angleDeg: 0, distLabel: "斜俯 ~45° · 左侧稍远", isTopDown: false },
    },
    {
      title: "第10张：右侧往左斜拍(近)",
      shortTitle: "右侧往左(近)",
      action: "手机移到纸的右侧靠近桌面，往左斜看棋盘，画面右边高、左边矮",
      quad: [[0.26, 0.28], [0.82, 0.12], [0.82, 0.88], [0.26, 0.72]],
      phonePos: { px: 126, py: 55, angleDeg: 180, distLabel: "斜俯 ~30° · 右侧近", isTopDown: false },
    },
    {
      title: "第11张：右侧往左斜拍(稍远)",
      shortTitle: "右侧往左(稍远)",
      action: "仍在纸的右侧稍微拉远一点往左斜拍，避开灯光反光拍清晰",
      quad: [[0.28, 0.31], [0.75, 0.22], [0.75, 0.78], [0.28, 0.69]],
      phonePos: { px: 142, py: 55, angleDeg: 180, distLabel: "斜俯 ~45° · 右侧稍远", isTopDown: false },
    },
    {
      title: "第12张：左前角斜拍",
      shortTitle: "左前角斜拍",
      action: "手机拿到纸的左前角往右后斜拍，左下角最近最大、右上角最远最小",
      quad: [[0.22, 0.30], [0.74, 0.24], [0.84, 0.54], [0.12, 0.82]],
      phonePos: { px: 28, py: 90, angleDeg: -34, distLabel: "斜俯 30°–40° · 左前角", isTopDown: false },
    },
    {
      title: "第13张：右前角斜拍",
      shortTitle: "右前角斜拍",
      action: "手机拿到纸的右前角往左后斜拍，右下角最近最大、左上角最远最小",
      quad: [[0.26, 0.24], [0.78, 0.30], [0.88, 0.82], [0.16, 0.54]],
      phonePos: { px: 132, py: 90, angleDeg: -146, distLabel: "斜俯 30°–40° · 右前角", isTopDown: false },
    },
    {
      title: "第14张：左后角斜拍",
      shortTitle: "左后角斜拍",
      action: "手机伸到纸的左后角往右前斜拍，左上角最近最大、右下角最远最小",
      quad: [[0.12, 0.18], [0.84, 0.46], [0.74, 0.76], [0.22, 0.70]],
      phonePos: { px: 28, py: 20, angleDeg: 34, distLabel: "斜俯 30°–40° · 左后角", isTopDown: false },
    },
    {
      title: "第15张：右后角斜拍",
      shortTitle: "右后角斜拍",
      action: "手机伸到纸的右后角往左前斜拍，右上角最近最大、左下角最远最小",
      quad: [[0.16, 0.46], [0.88, 0.18], [0.78, 0.70], [0.26, 0.76]],
      phonePos: { px: 132, py: 20, angleDeg: 146, distLabel: "斜俯 30°–40° · 右后角", isTopDown: false },
    },
  ];

  const previewShell = document.getElementById("previewShell");
  const previewA = document.getElementById("previewA");
  const previewB = document.getElementById("previewB");
  const previewPlaceholder = document.getElementById("previewPlaceholder");
  const ghostOverlay = document.getElementById("ghostOverlay");
  const gridOverlay = document.getElementById("gridOverlay");
  const flashOverlay = document.getElementById("flashOverlay");
  const countdownOverlay = document.getElementById("countdownOverlay");
  const countdownNumber = document.getElementById("countdownNumber");
  const connPill = document.getElementById("connPill");
  const connText = document.getElementById("connText");
  const resChip = document.getElementById("resChip");
  const toastEl = document.getElementById("toast");

  const poseBanner = document.getElementById("poseBanner");
  const poseBadge = document.getElementById("poseBadge");
  const poseTitle = document.getElementById("poseTitle");
  const poseDesc = document.getElementById("poseDesc");
  const bannerCount = document.getElementById("bannerCount");
  const progressFill = document.getElementById("progressFill");
  const manualChip = document.getElementById("manualChip");
  const manualResetBtn = document.getElementById("manualResetBtn");
  const prevPoseBtn = document.getElementById("prevPoseBtn");
  const nextPoseBtn = document.getElementById("nextPoseBtn");
  const bannerAllPosesBtn = document.getElementById("bannerAllPosesBtn");
  const guideBoardSvg = document.getElementById("guideBoardSvg");
  const guideDeskSvg = document.getElementById("guideDeskSvg");
  const guideElevTag = document.getElementById("guideElevTag");

  const captureBtn = document.getElementById("captureBtn");
  const timerBtn = document.getElementById("timerBtn");
  const ghostToggleLabel = document.getElementById("ghostToggleLabel");
  const ghostToggleCheck = document.getElementById("ghostToggleCheck");
  const allPosesBtn = document.getElementById("allPosesBtn");
  const gridToggleBtn = document.getElementById("gridToggleBtn");
  const soundToggleBtn = document.getElementById("soundToggleBtn");

  const galleryCount = document.getElementById("galleryCount");
  const outDirLabel = document.getElementById("outDirLabel");
  const clearBtn = document.getElementById("clearBtn");
  const thumbList = document.getElementById("thumbList");

  const zoomModal = document.getElementById("zoomModal");
  const modalTitle = document.getElementById("modalTitle");
  const modalInfo = document.getElementById("modalInfo");
  const modalImg = document.getElementById("modalImg");
  const modalCloseBtn = document.getElementById("modalCloseBtn");
  const modalPrevBtn = document.getElementById("modalPrevBtn");
  const modalNextBtn = document.getElementById("modalNextBtn");
  const modalDeleteBtn = document.getElementById("modalDeleteBtn");

  const poseGridModal = document.getElementById("poseGridModal");
  const poseGridContainer = document.getElementById("poseGridContainer");
  const poseModalCloseBtn = document.getElementById("poseModalCloseBtn");
  const poseModalAutoBtn = document.getElementById("poseModalAutoBtn");

  let photos = [];
  let activeSlot = 0;
  let hasFirstFrame = false;
  let lastFrameW = 0;
  let lastFrameH = 0;
  let pollTimer = null;
  let isCapturing = false;
  let ghostEnabled = true;
  let gridEnabled = false;
  let soundEnabled = true;
  let audioCtx = null;
  let toastTimer = null;
  let countdownTimers = [];
  let isCountingDown = false;
  let modalIndex = -1;
  let manualPoseIndex = null;
  let lastAddedName = null;
  const thumbVersions = new Map();

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return "--";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function fmt(n) {
    return Number(n).toFixed(2);
  }

  function showToast(msg, isError = false) {
    toastEl.textContent = msg;
    toastEl.classList.toggle("error", Boolean(isError));
    toastEl.classList.add("show");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toastEl.classList.remove("show");
    }, isError ? 2600 : 1800);
  }

  function ensureAudioCtx() {
    if (!soundEnabled) return null;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return null;
      if (!audioCtx) audioCtx = new Ctx();
      if (audioCtx.state === "suspended") audioCtx.resume();
      return audioCtx;
    } catch (_) {
      return null;
    }
  }

  function playTone(freq, durationSec, gainVal = 0.16, type = "sine", delaySec = 0) {
    const ctx = ensureAudioCtx();
    if (!ctx) return;
    try {
      const now = ctx.currentTime + delaySec;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, now);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.exponentialRampToValueAtTime(gainVal, now + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + durationSec);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + durationSec + 0.02);
    } catch (_) {
      // Ignore audio errors on headless/restricted browsers
    }
  }

  function playShutterSound() {
    playTone(1180, 0.06, 0.18, "triangle", 0);
    playTone(1560, 0.09, 0.15, "sine", 0.055);
  }

  function playCountdownTick(step) {
    playTone(step === 1 ? 920 : 680, 0.09, 0.16, "sine", 0);
  }

  function playErrorSound() {
    playTone(260, 0.16, 0.14, "sawtooth", 0);
  }

  function triggerFlash() {
    flashOverlay.classList.add("flash");
    requestAnimationFrame(() => {
      setTimeout(() => flashOverlay.classList.remove("flash"), 45);
    });
  }

  // Exact projective homography mapping unit square [0,1]x[0,1] -> convex quad [TL, TR, BR, BL]
  // scaled into SVG viewport (width x height).
  function buildQuadProjector(quad, width, height) {
    const x0 = quad[0][0] * width, y0 = quad[0][1] * height;
    const x1 = quad[1][0] * width, y1 = quad[1][1] * height;
    const x2 = quad[2][0] * width, y2 = quad[2][1] * height;
    const x3 = quad[3][0] * width, y3 = quad[3][1] * height;

    const dx1 = x1 - x2;
    const dx2 = x3 - x2;
    const sx = x0 - x1 + x2 - x3;
    const dy1 = y1 - y2;
    const dy2 = y3 - y2;
    const sy = y0 - y1 + y2 - y3;
    const det = dx1 * dy2 - dx2 * dy1;

    let g = 0;
    let h = 0;
    if (Math.abs(det) > 1e-9) {
      g = (sx * dy2 - sy * dx2) / det;
      h = (dx1 * sy - dy1 * sx) / det;
    }

    const a = x1 - x0 + g * x1;
    const b = x3 - x0 + h * x3;
    const c = x0;
    const d = y1 - y0 + g * y1;
    const e = y3 - y0 + h * y3;
    const f = y0;

    return (u, v) => {
      const denom = g * u + h * v + 1;
      const safeDenom = Math.abs(denom) > 1e-6 ? denom : 1e-6;
      return [(a * u + b * v + c) / safeDenom, (d * u + e * v + f) / safeDenom];
    };
  }

  function polyPoints(pts) {
    return pts.map((p) => `${fmt(p[0])},${fmt(p[1])}`).join(" ");
  }

  function buildBoardPreviewSvgMarkup(pose, width = 160, height = 120, compact = false) {
    const proj = buildQuadProjector(pose.quad, width, height);
    const parts = [];

    // Dark camera viewfinder backdrop + subtle thirds reference grid
    parts.push(`<rect x="0" y="0" width="${width}" height="${height}" fill="#020617"/>`);
    parts.push(
      `<g stroke="rgba(148,163,184,0.14)" stroke-width="0.7" stroke-dasharray="3 3">` +
      `<line x1="${fmt(width / 3)}" y1="0" x2="${fmt(width / 3)}" y2="${height}"/>` +
      `<line x1="${fmt((2 * width) / 3)}" y1="0" x2="${fmt((2 * width) / 3)}" y2="${height}"/>` +
      `<line x1="0" y1="${fmt(height / 3)}" x2="${width}" y2="${fmt(height / 3)}"/>` +
      `<line x1="0" y1="${fmt((2 * height) / 3)}" x2="${width}" y2="${fmt((2 * height) / 3)}"/>` +
      `</g>`
    );

    // Subtle projected white A4 paper border around the 8x6 chessboard so outer black cells pop clearly
    const paperPadU = 0.08;
    const paperPadV = 0.09;
    const paperQuad = [
      proj(-paperPadU, -paperPadV),
      proj(1 + paperPadU, -paperPadV),
      proj(1 + paperPadU, 1 + paperPadV),
      proj(-paperPadU, 1 + paperPadV),
    ];
    parts.push(
      `<polygon points="${polyPoints(paperQuad)}" fill="#e2e8f0" stroke="rgba(148,163,184,0.55)" stroke-width="0.8"/>`
    );

    // Exact perspective-warped 8x6 checkerboard cells as SVG polygons
    const cellPolys = [];
    for (let r = 0; r < BOARD_ROWS; r++) {
      const v0 = r / BOARD_ROWS;
      const v1 = (r + 1) / BOARD_ROWS;
      for (let c = 0; c < BOARD_COLS; c++) {
        const u0 = c / BOARD_COLS;
        const u1 = (c + 1) / BOARD_COLS;
        const p00 = proj(u0, v0);
        const p10 = proj(u1, v0);
        const p11 = proj(u1, v1);
        const p01 = proj(u0, v1);
        const isBlack = (r + c) % 2 === 0;
        const fill = isBlack ? "#0f172a" : "#ffffff";
        cellPolys.push(
          `<polygon points="${polyPoints([p00, p10, p11, p01])}" fill="${fill}" stroke="${fill}" stroke-width="0.25"/>`
        );
      }
    }
    parts.push(`<g>${cellPolys.join("")}</g>`);

    // Glowing cyan outer quad border + corner dots
    const outerPts = [proj(0, 0), proj(1, 0), proj(1, 1), proj(0, 1)];
    const outerStr = polyPoints(outerPts);
    parts.push(
      `<polygon points="${outerStr}" fill="none" stroke="rgba(34,211,238,0.35)" stroke-width="${compact ? 3.2 : 4.2}" stroke-linejoin="round"/>`
    );
    parts.push(
      `<polygon points="${outerStr}" fill="none" stroke="#22d3ee" stroke-width="${compact ? 1.5 : 1.8}" stroke-linejoin="round"/>`
    );
    const dotR = compact ? 2.0 : 2.5;
    for (const pt of outerPts) {
      parts.push(`<circle cx="${fmt(pt[0])}" cy="${fmt(pt[1])}" r="${dotR}" fill="#67e8f9" stroke="#083344" stroke-width="0.8"/>`);
    }

    // Subtle viewfinder corner ticks
    parts.push(
      `<path d="M5,14 L5,5 L14,5 M${width - 14},5 L${width - 5},5 L${width - 5},14 ` +
      `M5,${height - 14} L5,${height - 5} L14,${height - 5} M${width - 14},${height - 5} L${width - 5},${height - 5} L${width - 5},${height - 14}" ` +
      `fill="none" stroke="rgba(148,163,184,0.45)" stroke-width="1.1"/>`
    );

    return parts.join("");
  }

  function buildDeskSchematicSvgMarkup(pose) {
    const W = 160;
    const H = 110;
    const cx = 80;
    const cy = 55;
    const p = pose.phonePos;
    const parts = [];

    // Desk tabletop background
    parts.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="#091120"/>`);
    parts.push(`<rect x="5" y="5" width="${W - 10}" height="${H - 10}" rx="7" fill="#162236" stroke="#334155" stroke-width="1.2"/>`);

    // Subtle desk directional labels so orientation is unmistakable
    parts.push(`<text x="80" y="13.5" text-anchor="middle" font-size="7.5" font-weight="700" fill="#64748b">桌后方</text>`);
    parts.push(`<text x="80" y="102.5" text-anchor="middle" font-size="7.5" font-weight="700" fill="#94a3b8">桌前（你站这里）</text>`);
    parts.push(`<text x="11" y="57.5" text-anchor="middle" font-size="7.5" font-weight="700" fill="#64748b">左</text>`);
    parts.push(`<text x="149" y="57.5" text-anchor="middle" font-size="7.5" font-weight="700" fill="#64748b">右</text>`);

    // White A4 sheet centered on desk (60x42)
    parts.push(`<rect x="50" y="34" width="60" height="42" rx="2" fill="#f1f5f9" stroke="#94a3b8" stroke-width="0.9"/>`);

    // Mini 8x6 chessboard centered inside the A4 sheet (40x30)
    const bx = 60, by = 40, bw = 40, bh = 30;
    const cw = bw / BOARD_COLS;
    const ch = bh / BOARD_ROWS;
    const miniCells = [];
    for (let r = 0; r < BOARD_ROWS; r++) {
      for (let c = 0; c < BOARD_COLS; c++) {
        if ((r + c) % 2 === 0) {
          miniCells.push(`<rect x="${fmt(bx + c * cw)}" y="${fmt(by + r * ch)}" width="${fmt(cw)}" height="${fmt(ch)}" fill="#0f172a"/>`);
        }
      }
    }
    parts.push(`<rect x="${bx}" y="${by}" width="${bw}" height="${bh}" fill="#ffffff" stroke="#334155" stroke-width="0.6"/>`);
    parts.push(`<g>${miniCells.join("")}</g>`);

    if (p.isTopDown) {
      // Top-down camera FOV footprint projected onto desk
      const fovW = 72;
      const fovH = 52;
      const fx = Math.max(8, Math.min(W - 8 - fovW, p.px - fovW / 2));
      const fy = Math.max(15, Math.min(H - 15 - fovH, p.py - fovH / 2));
      parts.push(
        `<rect x="${fmt(fx)}" y="${fmt(fy)}" width="${fovW}" height="${fovH}" rx="4" ` +
        `fill="rgba(16,185,129,0.16)" stroke="#34d399" stroke-width="1.2" stroke-dasharray="4 3"/>`
      );
      // Downward sight ring + hovering horizontal phone silhouette
      parts.push(`<circle cx="${fmt(p.px)}" cy="${fmt(p.py)}" r="15" fill="rgba(16,185,129,0.12)" stroke="rgba(52,211,153,0.65)" stroke-width="1" stroke-dasharray="2.5 2"/>`);
      parts.push(
        `<g transform="translate(${fmt(p.px)}, ${fmt(p.py)})">` +
        `<rect x="-11" y="-6.5" width="22" height="13" rx="3" fill="rgba(2,6,23,0.55)" transform="translate(1.5,2)"/>` +
        `<rect x="-11" y="-6.5" width="22" height="13" rx="3" fill="#2563eb" stroke="#e0f2fe" stroke-width="1.2"/>` +
        `<rect x="-8" y="-4" width="16" height="8" rx="1.4" fill="#0f172a"/>` +
        `<circle cx="0" cy="0" r="2.6" fill="#f43f5e" stroke="#fecdd3" stroke-width="0.8"/>` +
        `<circle cx="0" cy="0" r="1" fill="#ffffff"/>` +
        `</g>`
      );
      // Crisp 90 deg tag inside desk schematic
      parts.push(
        `<rect x="108" y="8" width="45" height="13" rx="6.5" fill="rgba(16,185,129,0.22)" stroke="#34d399" stroke-width="0.8"/>` +
        `<text x="130.5" y="17" text-anchor="middle" font-size="7.5" font-weight="800" fill="#a7f3d0">正上方 90°</text>`
      );
    } else {
      // Oblique/diagonal translucent green FOV cone pointing from phone to chessboard center
      const dx = cx - p.px;
      const dy = cy - p.py;
      const dist = Math.hypot(dx, dy) || 1;
      const ux = dx / dist;
      const uy = dy / dist;
      const perpX = -uy;
      const perpY = ux;

      const coneLen = Math.min(dist + 18, 66);
      const halfSpread = 22;
      const tipX = p.px + ux * 6;
      const tipY = p.py + uy * 6;
      const baseCx = p.px + ux * coneLen;
      const baseCy = p.py + uy * coneLen;
      const leftX = baseCx + perpX * halfSpread;
      const leftY = baseCy + perpY * halfSpread;
      const rightX = baseCx - perpX * halfSpread;
      const rightY = baseCy - perpY * halfSpread;

      parts.push(
        `<polygon points="${fmt(tipX)},${fmt(tipY)} ${fmt(leftX)},${fmt(leftY)} ${fmt(rightX)},${fmt(rightY)}" ` +
        `fill="rgba(16,185,129,0.24)" stroke="#34d399" stroke-width="1" stroke-dasharray="3 2"/>`
      );

      // Bold green arrow from phone lens toward chessboard center
      const arrowStartX = p.px + ux * 9;
      const arrowStartY = p.py + uy * 9;
      const arrowEndX = cx - ux * 8;
      const arrowEndY = cy - uy * 8;
      const headLen = 6;
      const headW = 4;
      const hx1 = arrowEndX - ux * headLen + perpX * headW;
      const hy1 = arrowEndY - uy * headLen + perpY * headW;
      const hx2 = arrowEndX - ux * headLen - perpX * headW;
      const hy2 = arrowEndY - uy * headLen - perpY * headW;
      parts.push(
        `<line x1="${fmt(arrowStartX)}" y1="${fmt(arrowStartY)}" x2="${fmt(arrowEndX - ux * 3)}" y2="${fmt(arrowEndY - uy * 3)}" ` +
        `stroke="#34d399" stroke-width="2" stroke-linecap="round"/>`
      );
      parts.push(
        `<polygon points="${fmt(arrowEndX)},${fmt(arrowEndY)} ${fmt(hx1)},${fmt(hy1)} ${fmt(hx2)},${fmt(hy2)}" fill="#34d399"/>`
      );

      // Clear red/blue Phone icon oriented facing the chessboard
      const aimDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
      parts.push(
        `<g transform="translate(${fmt(p.px)}, ${fmt(p.py)}) rotate(${fmt(aimDeg + 90)})">` +
        `<rect x="-10" y="-5" width="20" height="10" rx="2.6" fill="#2563eb" stroke="#e0f2fe" stroke-width="1.2"/>` +
        `<rect x="-7.5" y="-2.5" width="15" height="5" rx="1" fill="#0f172a"/>` +
        `<rect x="-3.5" y="-6.6" width="7" height="2.4" rx="1" fill="#f43f5e" stroke="#fecdd3" stroke-width="0.6"/>` +
        `</g>`
      );
    }

    return parts.join("");
  }

  function getDisplayedPoseIndex() {
    if (manualPoseIndex !== null && manualPoseIndex >= 0 && manualPoseIndex < POSES.length) {
      return manualPoseIndex;
    }
    return Math.min(photos.length, POSES.length - 1);
  }

  function getDisplayedVideoBox() {
    const shellW = previewShell.clientWidth || 640;
    const shellH = previewShell.clientHeight || 480;
    const aspect = lastFrameW > 0 && lastFrameH > 0 ? lastFrameW / lastFrameH : 4 / 3;
    let dispW = shellW;
    let dispH = shellW / aspect;
    if (dispH > shellH) {
      dispH = shellH;
      dispW = shellH * aspect;
    }
    const left = (shellW - dispW) / 2;
    const top = (shellH - dispH) / 2;
    return { left, top, width: Math.max(120, dispW), height: Math.max(90, dispH) };
  }

  function syncGhostOverlayRect() {
    const box = getDisplayedVideoBox();
    ghostOverlay.style.left = `${fmt(box.left)}px`;
    ghostOverlay.style.top = `${fmt(box.top)}px`;
    ghostOverlay.style.width = `${fmt(box.width)}px`;
    ghostOverlay.style.height = `${fmt(box.height)}px`;
    renderGhostOverlay();
  }

  function renderGhostOverlay() {
    ghostOverlay.classList.toggle("show", ghostEnabled);
    if (!ghostEnabled) return;

    const poseIdx = getDisplayedPoseIndex();
    const pose = POSES[poseIdx];
    const box = getDisplayedVideoBox();
    const W = box.width;
    const H = box.height;
    ghostOverlay.setAttribute("viewBox", `0 0 ${fmt(W)} ${fmt(H)}`);

    const proj = buildQuadProjector(pose.quad, W, H);
    const corners = [proj(0, 0), proj(1, 0), proj(1, 1), proj(0, 1)];
    const quadStr = polyPoints(corners);

    const parts = [];
    // Soft translucent cyan fill + subtle projective inner guides (non-blocking)
    parts.push(`<polygon points="${quadStr}" fill="rgba(34,211,238,0.06)"/>`);

    const innerLines = [];
    for (const c of [2, 4, 6]) {
      const u = c / BOARD_COLS;
      const pTop = proj(u, 0);
      const pBot = proj(u, 1);
      innerLines.push(`<line x1="${fmt(pTop[0])}" y1="${fmt(pTop[1])}" x2="${fmt(pBot[0])}" y2="${fmt(pBot[1])}"/>`);
    }
    for (const r of [2, 4]) {
      const v = r / BOARD_ROWS;
      const pLeft = proj(0, v);
      const pRight = proj(1, v);
      innerLines.push(`<line x1="${fmt(pLeft[0])}" y1="${fmt(pLeft[1])}" x2="${fmt(pRight[0])}" y2="${fmt(pRight[1])}"/>`);
    }
    parts.push(`<g stroke="rgba(34,211,238,0.22)" stroke-width="1" stroke-dasharray="4 5">${innerLines.join("")}</g>`);

    // Glowing translucent cyan dashed outer outline
    parts.push(
      `<polygon points="${quadStr}" fill="none" stroke="rgba(34,211,238,0.28)" stroke-width="7" stroke-linejoin="round"/>`
    );
    parts.push(
      `<polygon points="${quadStr}" fill="none" stroke="#22d3ee" stroke-width="2.4" stroke-dasharray="11 7" stroke-linejoin="round"/>`
    );

    // Subtle crisp L-shaped corner ticks along adjacent quad edges at all 4 vertices
    const tickLen = Math.max(12, Math.min(24, Math.min(W, H) * 0.045));
    const cornerPaths = [];
    for (let i = 0; i < 4; i++) {
      const curr = corners[i];
      const prev = corners[(i + 3) % 4];
      const next = corners[(i + 1) % 4];
      const v1x = prev[0] - curr[0], v1y = prev[1] - curr[1];
      const l1 = Math.hypot(v1x, v1y) || 1;
      const v2x = next[0] - curr[0], v2y = next[1] - curr[1];
      const l2 = Math.hypot(v2x, v2y) || 1;
      const aX = curr[0] + (v1x / l1) * tickLen;
      const aY = curr[1] + (v1y / l1) * tickLen;
      const bX = curr[0] + (v2x / l2) * tickLen;
      const bY = curr[1] + (v2y / l2) * tickLen;
      cornerPaths.push(`M${fmt(aX)},${fmt(aY)} L${fmt(curr[0])},${fmt(curr[1])} L${fmt(bX)},${fmt(bY)}`);
    }
    parts.push(
      `<path d="${cornerPaths.join(" ")}" fill="none" stroke="#a5f3fc" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>`
    );

    // Compact high-contrast pill label near the top edge (or bottom if near top of frame)
    const minY = Math.min(corners[0][1], corners[1][1], corners[2][1], corners[3][1]);
    const maxY = Math.max(corners[0][1], corners[1][1], corners[2][1], corners[3][1]);
    const topMidX = (corners[0][0] + corners[1][0]) / 2;
    const labelText = `第${poseIdx + 1}姿势 · 目标大概位置（不用严丝合缝）`;
    const pillW = Math.min(W - 16, 266);
    const pillH = 24;
    const pillX = Math.max(8, Math.min(W - pillW - 8, topMidX - pillW / 2));
    const pillY = minY > pillH + 14 ? minY - pillH - 8 : Math.min(H - pillH - 8, maxY + 8);

    parts.push(
      `<rect x="${fmt(pillX)}" y="${fmt(pillY)}" width="${fmt(pillW)}" height="${pillH}" rx="12" ` +
      `fill="rgba(2,6,23,0.78)" stroke="rgba(34,211,238,0.65)" stroke-width="1"/>`
    );
    parts.push(
      `<text x="${fmt(pillX + pillW / 2)}" y="${fmt(pillY + 15.8)}" text-anchor="middle" ` +
      `font-size="12" font-weight="700" fill="#a5f3fc">${labelText}</text>`
    );

    ghostOverlay.innerHTML = parts.join("");
  }

  function renderVisualGuideCard(poseIdx) {
    const pose = POSES[poseIdx];
    guideBoardSvg.innerHTML = buildBoardPreviewSvgMarkup(pose, 160, 120, false);
    guideDeskSvg.innerHTML = buildDeskSchematicSvgMarkup(pose);
    guideElevTag.textContent = pose.phonePos.distLabel;
  }

  function setConnectionState(state, detailText) {
    connPill.classList.remove("ok", "err");
    if (state === "ok") {
      connPill.classList.add("ok");
      connText.textContent = `已连接 · ${detailText}`;
      resChip.textContent = `分辨率：${detailText}`;
    } else if (state === "err") {
      connPill.classList.add("err");
      connText.textContent = detailText;
    } else {
      connText.textContent = detailText;
    }
  }

  function scheduleNextPoll(delayMs) {
    if (pollTimer) clearTimeout(pollTimer);
    pollTimer = setTimeout(loadNextFrame, delayMs);
  }

  function loadNextFrame() {
    const nextSlot = activeSlot === 0 ? 1 : 0;
    const nextImg = nextSlot === 0 ? previewA : previewB;
    const currImg = activeSlot === 0 ? previewA : previewB;

    nextImg.onload = () => {
      const w = nextImg.naturalWidth;
      const h = nextImg.naturalHeight;
      if (w > 0 && h > 0) {
        nextImg.classList.add("visible");
        currImg.classList.remove("visible");
        activeSlot = nextSlot;
        hasFirstFrame = true;
        previewPlaceholder.classList.add("hidden");
        setConnectionState("ok", `${w} × ${h}`);
        if (w !== lastFrameW || h !== lastFrameH) {
          lastFrameW = w;
          lastFrameH = h;
          syncGhostOverlayRect();
        }
      }
      scheduleNextPoll(100);
    };

    nextImg.onerror = () => {
      setConnectionState("err", hasFirstFrame ? "画面中断，重连中…" : "未连接 · 等待手机画面");
      scheduleNextPoll(600);
    };

    nextImg.src = `/snapshot?t=${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
  }

  function updatePoseBanner(count) {
    const clampedPct = Math.min(100, Math.round((count / TARGET_COUNT) * 100));
    progressFill.style.width = `${clampedPct}%`;
    bannerCount.textContent = `已拍 ${count} / ${TARGET_COUNT} 张`;
    galleryCount.textContent = `已拍 ${count} / ${TARGET_COUNT} 张`;
    galleryCount.classList.toggle("done", count >= TARGET_COUNT);

    const displayedIdx = getDisplayedPoseIndex();
    const pose = POSES[displayedIdx];
    const isManual = manualPoseIndex !== null;

    manualChip.classList.toggle("show", isManual);
    poseBanner.classList.toggle("manual-preview", isManual);

    if (isManual) {
      poseBanner.classList.remove("complete");
      poseBadge.textContent = `预览姿势 ${displayedIdx + 1} / ${TARGET_COUNT}`;
      poseTitle.textContent = pose.title;
      poseDesc.textContent = pose.action;
    } else if (count >= TARGET_COUNT) {
      poseBanner.classList.add("complete");
      poseBadge.textContent = `✓ 已达标 (${count} 张)`;
      poseTitle.textContent = "已满 15 张，可继续补拍或直接告知助手跑标定";
      poseDesc.textContent = "可点击右侧缩略图放大检查棋盘角点清晰度，或点“全部 15 图解”选择任意角度单独补拍。";
    } else {
      poseBanner.classList.remove("complete");
      poseBadge.textContent = `建议姿势 ${displayedIdx + 1} / ${TARGET_COUNT}`;
      poseTitle.textContent = pose.title;
      poseDesc.textContent = pose.action;
    }

    renderVisualGuideCard(displayedIdx);
    syncGhostOverlayRect();
    if (poseGridModal.classList.contains("open")) {
      renderPoseGridModal();
    }
  }

  function selectManualPose(idx, showNotice = false) {
    const clamped = ((idx % POSES.length) + POSES.length) % POSES.length;
    manualPoseIndex = clamped;
    updatePoseBanner(photos.length);
    if (showNotice) {
      showToast(`已切换引导框：${POSES[clamped].title}`);
    }
  }

  function resetManualPose(showNotice = false) {
    manualPoseIndex = null;
    updatePoseBanner(photos.length);
    if (showNotice) {
      showToast("已恢复自动跟随当前拍摄进度");
    }
  }

  function renderPoseGridModal() {
    const count = photos.length;
    const activeIdx = getDisplayedPoseIndex();
    poseModalAutoBtn.style.display = manualPoseIndex !== null ? "inline-block" : "none";

    const frag = document.createDocumentFragment();
    POSES.forEach((pose, idx) => {
      const isCaptured = idx < count;
      const isCurrent = idx === activeIdx;

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pose-grid-card" + (isCaptured ? " captured" : "") + (isCurrent ? " current" : "");
      btn.addEventListener("click", () => {
        selectManualPose(idx, true);
        closePoseGridModal();
      });

      let statusHtml = `<span class="pose-card-status todo">待拍</span>`;
      if (isCurrent && manualPoseIndex !== null) {
        statusHtml = `<span class="pose-card-status active">预览中</span>`;
      } else if (isCurrent && !isCaptured) {
        statusHtml = `<span class="pose-card-status active">当前姿势</span>`;
      } else if (isCaptured) {
        statusHtml = `<span class="pose-card-status done">✓ 已拍</span>`;
      }

      btn.innerHTML =
        `<div class="pose-card-head">` +
          `<span class="pose-card-num">#${idx + 1}</span>` +
          statusHtml +
        `</div>` +
        `<svg class="pose-card-svg" viewBox="0 0 160 120" aria-hidden="true">${buildBoardPreviewSvgMarkup(pose, 160, 120, true)}</svg>` +
        `<div class="pose-card-title">${pose.shortTitle}</div>` +
        `<div class="pose-card-sub">${pose.phonePos.distLabel}</div>`;

      frag.appendChild(btn);
    });

    poseGridContainer.innerHTML = "";
    poseGridContainer.appendChild(frag);
  }

  function openPoseGridModal() {
    renderPoseGridModal();
    poseGridModal.classList.add("open");
  }

  function closePoseGridModal() {
    poseGridModal.classList.remove("open");
  }

  function renderGallery() {
    const count = photos.length;
    updatePoseBanner(count);
    clearBtn.disabled = count === 0;

    if (count === 0) {
      thumbList.innerHTML = `<div class="thumb-empty">尚未抓拍照片<br>按 <strong>空格 Space</strong> 立即抓拍，或按 <strong>T</strong> 使用 2 秒倒计时</div>`;
      return;
    }

    const frag = document.createDocumentFragment();
    photos.forEach((item, idx) => {
      const card = document.createElement("div");
      card.className = "thumb-card" + (item.name === lastAddedName ? " newest" : "");

      const imgWrap = document.createElement("div");
      imgWrap.className = "thumb-img-wrap";
      imgWrap.title = "点击放大查看";
      imgWrap.addEventListener("click", () => openModal(idx));

      const img = document.createElement("img");
      const ver = thumbVersions.get(item.name) || item.size;
      img.src = `${item.url}?v=${ver}`;
      img.alt = item.name;
      img.loading = "lazy";
      imgWrap.appendChild(img);

      const meta = document.createElement("div");
      meta.className = "thumb-meta";

      const nameRow = document.createElement("div");
      nameRow.className = "thumb-name-row";

      const nameEl = document.createElement("span");
      nameEl.className = "thumb-name";
      nameEl.textContent = item.name;

      const sizeEl = document.createElement("span");
      sizeEl.className = "thumb-size";
      sizeEl.textContent = formatBytes(item.size);

      nameRow.appendChild(nameEl);
      nameRow.appendChild(sizeEl);

      const delBtn = document.createElement("button");
      delBtn.className = "del-btn";
      delBtn.type = "button";
      delBtn.textContent = "删除重拍";
      delBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        deletePhoto(item.name);
      });

      meta.appendChild(nameRow);
      meta.appendChild(delBtn);

      card.appendChild(imgWrap);
      card.appendChild(meta);
      frag.appendChild(card);
    });

    thumbList.innerHTML = "";
    thumbList.appendChild(frag);

    if (lastAddedName) {
      thumbList.scrollTop = thumbList.scrollHeight;
    }
  }

  async function refreshList(highlightName = null) {
    try {
      const resp = await fetch("/api/list", { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      photos = Array.isArray(data.files) ? data.files : [];
      outDirLabel.textContent = `保存目录：${data.out_dir || ""}`;
      lastAddedName = highlightName;
      renderGallery();
      syncModalAfterUpdate();
    } catch (err) {
      showToast(`读取照片列表失败：${err.message}`, true);
    }
  }

  async function captureNow() {
    if (isCapturing) return;
    cancelCountdown();
    isCapturing = true;
    captureBtn.disabled = true;
    try {
      const resp = await fetch("/api/capture", { method: "POST" });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || `抓拍失败 (HTTP ${resp.status})`);
      }
      triggerFlash();
      playShutterSound();
      thumbVersions.set(data.name, Date.now());
      manualPoseIndex = null;
      showToast(`✅ 已保存 ${data.name}（第 ${data.count} 张）`);
      await refreshList(data.name);
    } catch (err) {
      playErrorSound();
      showToast(`❌ ${err.message}`, true);
    } finally {
      isCapturing = false;
      captureBtn.disabled = false;
    }
  }

  function cancelCountdown() {
    if (!isCountingDown) return;
    countdownTimers.forEach((id) => clearTimeout(id));
    countdownTimers = [];
    isCountingDown = false;
    countdownOverlay.classList.remove("active");
    timerBtn.classList.remove("counting");
    timerBtn.textContent = "⏱ 2秒倒计时拍 (按键 T)";
  }

  function toggleCountdownCapture() {
    if (isCapturing) return;
    if (isCountingDown) {
      cancelCountdown();
      showToast("已取消倒计时");
      return;
    }
    ensureAudioCtx();
    isCountingDown = true;
    timerBtn.classList.add("counting");
    timerBtn.textContent = "✖ 取消倒计时 (Esc)";
    countdownOverlay.classList.add("active");

    const showStep = (num) => {
      countdownNumber.textContent = String(num);
      countdownNumber.style.animation = "none";
      void countdownNumber.offsetWidth;
      countdownNumber.style.animation = "";
      playCountdownTick(num);
    };

    showStep(2);
    countdownTimers.push(setTimeout(() => {
      if (!isCountingDown) return;
      showStep(1);
    }, 1000));
    countdownTimers.push(setTimeout(() => {
      if (!isCountingDown) return;
      cancelCountdown();
      captureNow();
    }, 2000));
  }

  async function deletePhoto(name) {
    try {
      const resp = await fetch(`/api/photo/${encodeURIComponent(name)}`, { method: "DELETE" });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || `删除失败 (HTTP ${resp.status})`);
      }
      showToast(`已删除 ${name}（剩余 ${data.count} 张）`);
      await refreshList(null);
    } catch (err) {
      showToast(`❌ 删除失败：${err.message}`, true);
    }
  }

  async function clearAllPhotos() {
    if (photos.length === 0) return;
    const ok = window.confirm(`确定清空全部 ${photos.length} 张已拍棋盘格照片并重拍吗？此操作无法撤销。`);
    if (!ok) return;
    try {
      const resp = await fetch("/api/clear", { method: "POST" });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || `清空失败 (HTTP ${resp.status})`);
      }
      manualPoseIndex = null;
      closeModal();
      showToast("已清空全部照片，可以从第 1 张重新拍摄");
      await refreshList(null);
    } catch (err) {
      showToast(`❌ 清空失败：${err.message}`, true);
    }
  }

  function setGhostEnabled(enabled) {
    ghostEnabled = Boolean(enabled);
    ghostToggleCheck.checked = ghostEnabled;
    ghostToggleLabel.classList.toggle("active", ghostEnabled);
    syncGhostOverlayRect();
  }

  function toggleGhost() {
    setGhostEnabled(!ghostEnabled);
  }

  function toggleGrid() {
    gridEnabled = !gridEnabled;
    gridOverlay.classList.toggle("show", gridEnabled);
    gridToggleBtn.classList.toggle("active", gridEnabled);
    gridToggleBtn.textContent = `▦ 3×3 网格 (G): ${gridEnabled ? "开" : "关"}`;
  }

  function toggleSound() {
    soundEnabled = !soundEnabled;
    soundToggleBtn.classList.toggle("active", soundEnabled);
    soundToggleBtn.textContent = soundEnabled ? "🔊 提示音: 开" : "🔇 提示音: 关";
    if (soundEnabled) playTone(880, 0.06, 0.12);
  }

  function openModal(idx) {
    if (idx < 0 || idx >= photos.length) return;
    modalIndex = idx;
    const item = photos[modalIndex];
    modalTitle.textContent = item.name;
    modalInfo.textContent = `${formatBytes(item.size)} · 加载分辨率中…`;
    modalImg.onload = () => {
      modalInfo.textContent = `${formatBytes(item.size)} · ${modalImg.naturalWidth} × ${modalImg.naturalHeight} · (${modalIndex + 1}/${photos.length})`;
    };
    const ver = thumbVersions.get(item.name) || item.size;
    modalImg.src = `${item.url}?v=${ver}`;
    modalPrevBtn.disabled = modalIndex <= 0;
    modalNextBtn.disabled = modalIndex >= photos.length - 1;
    zoomModal.classList.add("open");
  }

  function closeModal() {
    modalIndex = -1;
    zoomModal.classList.remove("open");
    modalImg.src = "";
  }

  function syncModalAfterUpdate() {
    if (!zoomModal.classList.contains("open")) return;
    if (photos.length === 0) {
      closeModal();
      return;
    }
    const nextIdx = Math.min(modalIndex, photos.length - 1);
    openModal(nextIdx);
  }

  captureBtn.addEventListener("click", () => {
    captureBtn.blur();
    captureNow();
  });

  timerBtn.addEventListener("click", () => {
    timerBtn.blur();
    toggleCountdownCapture();
  });

  ghostToggleCheck.addEventListener("change", () => {
    ghostToggleCheck.blur();
    setGhostEnabled(ghostToggleCheck.checked);
  });

  allPosesBtn.addEventListener("click", () => {
    allPosesBtn.blur();
    openPoseGridModal();
  });

  bannerAllPosesBtn.addEventListener("click", () => {
    bannerAllPosesBtn.blur();
    openPoseGridModal();
  });

  prevPoseBtn.addEventListener("click", () => {
    prevPoseBtn.blur();
    selectManualPose(getDisplayedPoseIndex() - 1, false);
  });

  nextPoseBtn.addEventListener("click", () => {
    nextPoseBtn.blur();
    selectManualPose(getDisplayedPoseIndex() + 1, false);
  });

  manualResetBtn.addEventListener("click", () => {
    manualResetBtn.blur();
    resetManualPose(true);
  });

  gridToggleBtn.addEventListener("click", () => {
    gridToggleBtn.blur();
    toggleGrid();
  });

  soundToggleBtn.addEventListener("click", () => {
    soundToggleBtn.blur();
    toggleSound();
  });

  clearBtn.addEventListener("click", () => {
    clearBtn.blur();
    clearAllPhotos();
  });

  modalCloseBtn.addEventListener("click", closeModal);
  zoomModal.addEventListener("click", (ev) => {
    if (ev.target === zoomModal) closeModal();
  });
  modalPrevBtn.addEventListener("click", () => openModal(modalIndex - 1));
  modalNextBtn.addEventListener("click", () => openModal(modalIndex + 1));
  modalDeleteBtn.addEventListener("click", () => {
    if (modalIndex >= 0 && modalIndex < photos.length) {
      deletePhoto(photos[modalIndex].name);
    }
  });

  poseModalCloseBtn.addEventListener("click", closePoseGridModal);
  poseModalAutoBtn.addEventListener("click", () => {
    resetManualPose(true);
    closePoseGridModal();
  });
  poseGridModal.addEventListener("click", (ev) => {
    if (ev.target === poseGridModal) closePoseGridModal();
  });

  window.addEventListener("resize", syncGhostOverlayRect);
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => syncGhostOverlayRect());
    ro.observe(previewShell);
  }

  window.addEventListener("keydown", (ev) => {
    if (ev.repeat || ev.ctrlKey || ev.metaKey || ev.altKey) return;

    if (poseGridModal.classList.contains("open")) {
      if (ev.code === "Escape") {
        ev.preventDefault();
        closePoseGridModal();
      }
      return;
    }

    if (zoomModal.classList.contains("open")) {
      if (ev.code === "Escape") {
        ev.preventDefault();
        closeModal();
      } else if (ev.code === "ArrowLeft" && modalIndex > 0) {
        ev.preventDefault();
        openModal(modalIndex - 1);
      } else if (ev.code === "ArrowRight" && modalIndex < photos.length - 1) {
        ev.preventDefault();
        openModal(modalIndex + 1);
      }
      return;
    }

    if (ev.code === "Space") {
      ev.preventDefault();
      captureNow();
    } else if (ev.code === "KeyT") {
      ev.preventDefault();
      toggleCountdownCapture();
    } else if (ev.code === "KeyO") {
      ev.preventDefault();
      toggleGhost();
    } else if (ev.code === "KeyG") {
      ev.preventDefault();
      toggleGrid();
    } else if (ev.code === "Escape" && isCountingDown) {
      ev.preventDefault();
      cancelCountdown();
      showToast("已取消倒计时");
    }
  });

  updatePoseBanner(0);
  refreshList();
  loadNextFrame();
})();
</script>
</body>
</html>
"""


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(store: CaptureStore, html_bytes: bytes) -> type[BaseHTTPRequestHandler]:
    """Create a request handler bound to `store` and pre-encoded `html_bytes`."""

    class ChessboardCaptureHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Suppress noisy 200 OK /snapshot polls while logging API and error traffic.
            if args and isinstance(args[0], str) and args[0].startswith("GET /snapshot"):
                if len(args) >= 2 and str(args[1]) == "200":
                    return
            sys.stderr.write(f"{self.address_string()} - {fmt % args}\n")

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, body, "application/json; charset=utf-8")

        def _discard_request_body(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                length = 0
            if length > 0:
                self.rfile.read(min(length, 1024 * 1024))

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path

            if path in ("/", "/index.html"):
                self._send_bytes(200, html_bytes, "text/html; charset=utf-8")
                return

            if path == "/snapshot":
                try:
                    frame = store.get_snapshot()
                except SnapshotFetchError as exc:
                    self._send_bytes(exc.status_code, str(exc).encode("utf-8"), "text/plain; charset=utf-8")
                    return
                self._send_bytes(200, frame, "image/jpeg")
                return

            if path == "/api/list":
                self._send_json(200, store.list_photos())
                return

            if path.startswith("/img/"):
                name = extract_photo_name(path[len("/img/"):])
                if not name:
                    self._send_bytes(400, b"invalid photo name", "text/plain; charset=utf-8")
                    return
                try:
                    data = store.read_photo(name)
                except ValueError:
                    self._send_bytes(400, b"invalid photo name", "text/plain; charset=utf-8")
                    return
                except FileNotFoundError:
                    self._send_bytes(404, b"photo not found", "text/plain; charset=utf-8")
                    return
                self._send_bytes(200, data, "image/jpeg")
                return

            self._send_bytes(404, b"not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            self._discard_request_body()
            path = urllib.parse.urlsplit(self.path).path

            if path == "/api/capture":
                try:
                    result = store.capture()
                except SnapshotFetchError as exc:
                    self._send_json(exc.status_code, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": f"disk write failed: {exc}"})
                    return
                self._send_json(200, result)
                return

            if path == "/api/clear":
                try:
                    result = store.clear_photos()
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": f"clear failed: {exc}"})
                    return
                self._send_json(200, result)
                return

            self._send_json(404, {"ok": False, "error": "not found"})

        def do_DELETE(self) -> None:
            self._discard_request_body()
            path = urllib.parse.urlsplit(self.path).path

            if path.startswith("/api/photo/"):
                name = extract_photo_name(path[len("/api/photo/"):])
                if not name:
                    self._send_json(400, {"ok": False, "error": "invalid photo name"})
                    return
                try:
                    result = store.delete_photo(name)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except FileNotFoundError:
                    count = store.list_photos()["count"]
                    self._send_json(404, {"ok": False, "error": f"{name} not found", "count": count})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": f"delete failed: {exc}"})
                    return
                self._send_json(200, result)
                return

            self._send_json(404, {"ok": False, "error": "not found"})

    return ChessboardCaptureHandler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local web UI for interactive 8x6 chessboard calibration photo capture."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--snapshot-url",
        default=DEFAULT_SNAPSHOT_URL,
        help=f"Upstream IP Webcam JPEG snapshot URL (default: {DEFAULT_SNAPSHOT_URL})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory to save cb_XX.jpg calibration photos (default: {DEFAULT_OUT_DIR})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    store = CaptureStore(out_dir=args.out_dir, snapshot_url=args.snapshot_url)
    handler_cls = make_handler(store, HTML_PAGE.encode("utf-8"))
    httpd = ReusableThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"Chessboard capture UI listening on http://{args.host}:{args.port}", flush=True)
    print(f"  snapshot upstream : {args.snapshot_url}", flush=True)
    print(f"  output directory  : {store.out_dir}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down chessboard capture UI.", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
