"""Local bridge: phone IP Webcam -> cached JPEG stream for the capture page.

One persistent upstream connection (MJPEG or periodic JPEG); /snapshot returns
the latest cached frame instantly. /api/* is proxied to the capture server.

Usage:
  python3 tools/ipcam_bridge.py \
    --phone-url https://192.168.0.6:4444/video/mjpeg --insecure \
    --api-base http://127.0.0.1:8767 --port 8770
"""
from __future__ import annotations

import argparse
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_WEB = Path("/tmp/webar_ipcam_web")
DEFAULT_API = "http://127.0.0.1:8767"


class PhoneReader:
    def __init__(self, url: str, insecure: bool):
        self.url = url
        self.insecure = insecure
        self.latest: bytes | None = None
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def get(self) -> bytes | None:
        with self.lock:
            return self.latest

    def _set(self, frame: bytes) -> None:
        with self.lock:
            self.latest = frame

    def _run(self) -> None:
        ctx = ssl._create_unverified_context() if self.insecure else None
        while True:
            try:
                req = urllib.request.Request(self.url, headers={"User-Agent": "webar-ipcam-bridge"})
                with urllib.request.urlopen(req, timeout=8.0, context=ctx) as resp:
                    ctype = resp.headers.get_content_type() or ""
                    if "multipart" in ctype:
                        buf = bytearray()
                        while True:
                            chunk = resp.read(8192)
                            if not chunk:
                                break
                            buf.extend(chunk)
                            while True:
                                start = buf.find(b"\xff\xd8")
                                if start < 0:
                                    if len(buf) > 4_000_000:
                                        buf.clear()
                                    break
                                end = buf.find(b"\xff\xd9", start + 2)
                                if end < 0:
                                    if start > 0:
                                        del buf[:start]
                                    if len(buf) > 4_000_000:
                                        buf.clear()
                                    break
                                frame = bytes(buf[start:end + 2])
                                del buf[:end + 2]
                                if len(frame) > 1024:
                                    self._set(frame)
                    else:
                        data = resp.read()
                        if data[:2] == b"\xff\xd8":
                            self._set(data)
                        time.sleep(0.1)
            except Exception:
                time.sleep(1.0)


class Handler(SimpleHTTPRequestHandler):
    api_base = DEFAULT_API
    reader: PhoneReader | None = None

    def __init__(self, *args, directory: str | None = None, **kwargs):
        super().__init__(*args, directory=directory, **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _snapshot(self) -> None:
        frame = self.reader.get() if self.reader else None
        if frame:
            self._send(200, frame, "image/jpeg")
        else:
            self._send(503, b"no phone frame yet", "text/plain; charset=utf-8")

    def _proxy(self, method: str) -> None:
        target = self.api_base + self.path
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length else None
        headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
        req = urllib.request.Request(target, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                data = resp.read()
                ctype = resp.headers.get_content_type() or "application/json"
                self._send(resp.status, data, ctype)
        except urllib.error.HTTPError as exc:
            data = exc.read()
            self._send(exc.code, data, exc.headers.get_content_type() or "application/json")
        except Exception as exc:
            msg = f"capture API unavailable: {type(exc).__name__}: {exc}".encode()
            self._send(502, msg, "text/plain; charset=utf-8")

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/snapshot":
            self._snapshot()
        elif path.startswith("/api/"):
            self._proxy("GET")
        else:
            super().do_GET()

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path.startswith("/api/"):
            self._proxy("POST")
        else:
            self._send(404, b"not found", "text/plain")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phone-url", required=True)
    ap.add_argument("--api-base", default=DEFAULT_API)
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--web-dir", type=Path, default=DEFAULT_WEB)
    ap.add_argument("--insecure", action="store_true")
    args = ap.parse_args()
    Handler.api_base = args.api_base.rstrip("/")
    reader = PhoneReader(args.phone_url, args.insecure)
    reader.start()
    Handler.reader = reader
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), lambda *a, **k: Handler(*a, directory=str(args.web_dir), **k))
    print(f"bridge on http://127.0.0.1:{args.port}  phone={args.phone_url}  api={Handler.api_base}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
