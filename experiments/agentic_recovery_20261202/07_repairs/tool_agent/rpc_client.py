#!/usr/bin/env python3
"""One-shot JSON RPC client for the stepwise episode server (remote side)."""
from __future__ import annotations

import argparse
import socket
import sys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()
    payload = sys.stdin.read().strip()
    if not payload:
        print('{"error":"empty command"}')
        return
    sock = socket.create_connection(("127.0.0.1", args.port), timeout=args.timeout)
    try:
        sock.settimeout(args.timeout)
        sock.sendall(payload.encode("utf-8") + b"\n")
        chunks = b""
        while not chunks.endswith(b"\n"):
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks += chunk
        sys.stdout.write(chunks.decode("utf-8", errors="replace"))
    finally:
        sock.close()


if __name__ == "__main__":
    main()
