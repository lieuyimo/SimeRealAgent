#!/usr/bin/env python3
"""Local SSH client for the stepwise episode server and server lifecycle helpers.

All SSH commands in one local process share a ControlMaster connection.  The
server launch is detached with ``ssh -f`` and the ready file is awaited over a
single remote shell loop, avoiding rapid new SSH sessions.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Any

HOST = "webar4070"
REMOTE_DIR = "/tmp/webar_repair/tool_agent_body"
REMOTE_PYTHON = "/home/yimo/Proj/VR-webAR/third_party/.venv_autobio/bin/python"
REMOTE_CLIENT = f"{REMOTE_DIR}/rpc_client.py"
REMOTE_SERVER = f"{REMOTE_DIR}/episode_server.py"
REMOTE_REPO = "/home/yimo/Proj/VR-webAR"
REMOTE_PYTHONPATH = ":".join([
    REMOTE_DIR,
    "/tmp/webar_repair",
    "/tmp/webar_live12/scripts",
    f"{REMOTE_REPO}/src",
    f"{REMOTE_REPO}/scripts",
    f"{REMOTE_REPO}/paper/revision_20261126/tools",
])
CONTROL_PATH = f"{REMOTE_DIR}/ssh_control_{os.getpid()}"


def _ssh_base(host: str) -> list[str]:
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ControlMaster=auto",
        "-o", f"ControlPath={CONTROL_PATH}",
        "-o", "ControlPersist=120",
        host,
    ]


def _cleanup_control(host: str) -> None:
    subprocess.run(
        ["ssh", "-S", CONTROL_PATH, "-O", "exit", host],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=20,
    )


class RemoteEpisode:
    def __init__(self, port: int, host: str = HOST, timeout: float = 600.0) -> None:
        self.port = int(port)
        self.host = host
        self.timeout = float(timeout)

    def call(
        self,
        cmd: str,
        timeout: float | None = None,
        retry: bool = True,
        **args: Any,
    ) -> dict[str, Any]:
        payload = {"cmd": cmd, **args}
        last_error: str = ""
        for attempt in range(3 if retry else 1):
            proc = subprocess.run(
                _ssh_base(self.host) + [
                    REMOTE_PYTHON, REMOTE_CLIENT, "--port", str(self.port),
                ],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=timeout if timeout is not None else self.timeout,
            )
            if proc.returncode == 0:
                lines = [line for line in proc.stdout.splitlines() if line.strip()]
                if lines:
                    try:
                        return json.loads(lines[-1])
                    except json.JSONDecodeError as exc:
                        last_error = f"non-JSON response: {lines[-1][:300]!r}"
                else:
                    last_error = "empty response"
            else:
                last_error = (
                    f"rc={proc.returncode}: {proc.stderr.strip()[-400:]}"
                )
            if attempt < (2 if retry else 0):
                time.sleep(2.0)
        raise RuntimeError(f"remote call {cmd!r} failed: {last_error}")

    def wait_ready(self, ready_path: str, timeout: float = 300.0) -> None:
        remote_loop = (
            f"i=0; while [ $i -lt 150 ]; do "
            f"if [ -f {ready_path} ]; then exit 0; fi; "
            f"sleep 2; i=$((i+1)); done; exit 1"
        )
        proc = subprocess.run(
            _ssh_base(self.host) + [remote_loop],
            capture_output=True, text=True, timeout=timeout + 20,
        )
        if proc.returncode != 0:
            raise TimeoutError(f"ready file not found: {ready_path}")

    def read_remote_json(self, path: str) -> dict[str, Any]:
        proc = subprocess.run(
            _ssh_base(self.host) + [f"cat {path}"],
            capture_output=True, text=True, timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"failed to read {path}: {proc.stderr.strip()}")
        return json.loads(proc.stdout)


def start_server(
    seed: int,
    stratum: str,
    port: int,
    out_path: str,
    ready_path: str,
    log_path: str,
    host: str = HOST,
    timeout: float = 300.0,
) -> int:
    subprocess.run(
        _ssh_base(host) + [f"rm -f {ready_path} {out_path}"],
        capture_output=True, text=True, timeout=30,
    )
    command = (
        f"cd {REMOTE_DIR} && "
        f"setsid env MUJOCO_GL=egl "
        f"WEBAR_REPO_ROOT={REMOTE_REPO} "
        f"PYTHONPATH={REMOTE_PYTHONPATH} "
        f"{REMOTE_PYTHON} {REMOTE_SERVER} "
        f"--seed {int(seed)} --stratum {stratum} --port {int(port)} "
        f"--out {out_path} --ready {ready_path} "
        f"> {log_path} 2>&1 < /dev/null"
    )
    proc = subprocess.run(
        _ssh_base(host)[:1] + ["-f"] + _ssh_base(host)[1:] + [command],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"server start failed with return code {proc.returncode}")
    remote_wait = (
        f"i=0; while [ $i -lt 150 ]; do "
        f"if [ -f {ready_path} ]; then cat {ready_path}; exit 0; fi; "
        f"sleep 2; i=$((i+1)); done; exit 1"
    )
    read = subprocess.run(
        _ssh_base(host) + [remote_wait],
        capture_output=True, text=True, timeout=timeout + 20,
    )
    if read.returncode != 0 or not read.stdout.strip():
        raise TimeoutError(f"server ready file not found: {ready_path}")
    try:
        ready = json.loads(read.stdout)
        pid = int(ready.get("pid", 0))
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise RuntimeError(f"invalid ready file: {read.stdout[:300]!r}") from exc
    if pid <= 0:
        raise RuntimeError("server ready file has no valid pid")
    return pid


def kill_remote_pid(pid: int, host: str = HOST) -> None:
    if pid > 0:
        subprocess.run(
            _ssh_base(host) + [f"kill {int(pid)} 2>/dev/null || true"],
            capture_output=True, text=True, timeout=30,
        )
    _cleanup_control(host)
