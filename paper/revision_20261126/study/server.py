"""Standalone HTTP server for the 2 x 3 operator study.

Serves study/web/ static shell, opaque visual stimuli via
/api/stimulus/<token>.png (blocking direct /stimuli/* access to prevent
scenario/variant leakage), and the JSON API implemented by StudySession.
Pure standard library (no MuJoCo, no external dependencies). Binds to 127.0.0.1
by default; pass --host 0.0.0.0 for LAN sessions or use an SSH tunnel for
remote participants.
"""
from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hri_study import ACTIONS, StudySession, resolve_stimulus_token

ROUTES = {
    "/api/status": "status",
    "/api/start": "start",
    "/api/choose": "choose",
    "/api/rate": "rate",
    "/api/timeout": "timeout",
    "/api/post": "post",
}
STIMULUS_ROUTE_RE = re.compile(r"^/api/stimulus/([0-9a-f]{12})\.png$")


def _normalize_request_path(raw_path: str) -> str:
    """Decode percent-encoding and normalize dot-segments into a clean POSIX path."""
    path_no_q = raw_path.split("?", 1)[0].split("#", 1)[0]
    decoded = urllib.parse.unquote(path_no_q).replace("\\", "/")
    norm = posixpath.normpath(decoded)
    return norm if norm.startswith("/") else f"/{norm}"


def _is_blocked_stimuli_path(raw_path: str) -> bool:
    """Return True if raw_path targets /stimuli/* under any URL-encoding or dot-segment form."""
    path_no_q = raw_path.split("?", 1)[0].split("#", 1)[0]
    candidates = [path_no_q]
    cur = path_no_q
    for _ in range(3):
        nxt = urllib.parse.unquote(cur)
        if nxt == cur:
            break
        candidates.append(nxt)
        cur = nxt
    for cand in candidates:
        norm = posixpath.normpath(cand.replace("\\", "/"))
        lower_norm = norm.lower()
        if lower_norm == "/stimuli" or lower_norm.startswith("/stimuli/"):
            return True
        segments = [seg.lower() for seg in norm.split("/") if seg]
        if "stimuli" in segments:
            return True
    return False


class Handler(SimpleHTTPRequestHandler):
    session: StudySession
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".png": "image/png",
        ".svg": "image/svg+xml",
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".json": "application/json; charset=utf-8",
    }

    def __init__(self, *args, directory: str | None = None, **kwargs):
        super().__init__(*args, directory=directory, **kwargs)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve_opaque_stimulus(self, path: str, *, send_body: bool) -> None:
        match = STIMULUS_ROUTE_RE.fullmatch(path)
        if match is None:
            self.send_error(404, "Not found")
            return
        filename = resolve_stimulus_token(match.group(1))
        if filename is None:
            self.send_error(404, "Not found")
            return
        img_path = Path(self.directory) / "stimuli" / filename
        if not img_path.is_file():
            self.send_error(404, "Stimulus not found")
            return
        data = img_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, max-age=3600")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if send_body:
            self.wfile.write(data)

    def _handle_get_or_head(self, *, send_body: bool) -> bool:
        if _is_blocked_stimuli_path(self.path):
            self.send_error(404, "Not found")
            return True
        path = _normalize_request_path(self.path)
        if path == "/stimuli" or path.startswith("/stimuli/"):
            self.send_error(404, "Not found")
            return True
        if path.startswith("/api/stimulus/"):
            self._serve_opaque_stimulus(path, send_body=send_body)
            return True
        return False

    def do_GET(self) -> None:
        if self._handle_get_or_head(send_body=True):
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if self._handle_get_or_head(send_body=False):
            return
        super().do_HEAD()

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ROUTES:
            self._json(404, {"error": "unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 65536:
                raise ValueError("Invalid body size.")
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("JSON object required.")
            route_action = ROUTES[path]
            if (
                route_action == "choose"
                and "final_choice" not in req
                and "choice" not in req
                and req.get("action") in ACTIONS
            ):
                req = {**req, "final_choice": req["action"]}
            req = {**req, "action": route_action}
            payload = self.session.advance(req)
            self._json(200, payload)
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive
            self._json(500, {"error": f"internal error: {type(exc).__name__}"})


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Serve the bilingual 14-round HRI operator study web app and JSON API."
    )
    ap.add_argument("--port", type=int, default=8765, help="TCP port to listen on (default: 8765).")
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1; pass --host 0.0.0.0 for LAN access).",
    )
    ap.add_argument("--log-dir", type=Path, default=Path("/tmp/webar_study_v9_logs"))
    ap.add_argument("--web-dir", type=Path, default=Path(__file__).resolve().parent / "web")
    ap.add_argument("--time-limit", type=float, default=90.0)
    args = ap.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.web_dir.mkdir(parents=True, exist_ok=True)
    Handler.session = StudySession(args.log_dir)
    Handler.session.time_limit = args.time_limit
    httpd = ThreadingHTTPServer(
        (args.host, args.port),
        lambda *a, **k: Handler(*a, directory=str(args.web_dir), **k),
    )
    print(
        f"study server on http://{args.host}:{args.port}  web={args.web_dir}  logs={args.log_dir}",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
