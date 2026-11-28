"""Standalone HTTP server for the 2 x 3 operator study.

Serves study/web/ (including /stimuli/*.png visual stimuli) and the JSON API
implemented by StudySession. Pure standard library (no MuJoCo, no external
dependencies). Binds to 127.0.0.1 by default; pass --host 0.0.0.0 for LAN
sessions or use an SSH tunnel for remote participants.
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hri_study import ACTIONS, StudySession

ROUTES = {
    "/api/status": "status",
    "/api/start": "start",
    "/api/choose": "choose",
    "/api/rate": "rate",
    "/api/timeout": "timeout",
    "/api/post": "post",
}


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
    ap.add_argument("--log-dir", type=Path, default=Path("/tmp/webar_study_logs"))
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
