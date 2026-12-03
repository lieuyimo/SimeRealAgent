#!/usr/bin/env python3
"""One-candidate verification of the run_rollout source='webar4070' backend.

Writes all local artifacts under /tmp/webar_full_tools/runtime/remote_smoke/.
Does not modify the repository.
"""

from __future__ import annotations

import json
from pathlib import Path
import platform
import sys
import time

sys.path.insert(0, "/tmp/webar_full_tools/runtime")

import runtime_tools as rt  # noqa: E402

OUT_DIR = Path("/tmp/webar_full_tools/runtime/remote_smoke")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    toolbox = rt.RuntimeToolbox(runtime_dir=OUT_DIR)
    started = time.perf_counter()
    error: str | None = None
    result = None
    try:
        result = toolbox.run_rollout(
            rt._GOOD_CANDIDATE,
            seed=0,
            variant="nominal",
            source="webar4070",
            timeout_s=900.0,
        )
    except Exception as exc:  # noqa: BLE001 - write a failure summary anyway
        error = f"{type(exc).__name__}: {exc}"
    elapsed_s = time.perf_counter() - started

    trace = rt._read_json(OUT_DIR / "run_rollout_trace.json") or {}
    worker = trace.get("worker_result") or {}
    worker_host = worker.get("host")
    backend_pass = bool(
        result is not None
        and result.ok
        and result.live
        and result.source == "live_mujoco"
        and result.target == "webar4070"
        and worker_host
        and worker_host != platform.node()
    )
    summary = {
        "backend": "webar4070",
        "backend_pass": backend_pass,
        "task_success": bool(result.success) if result is not None else None,
        "error": error,
        "elapsed_s": round(elapsed_s, 3),
        "local_host": platform.node(),
        "remote_host_requested": toolbox.remote_host,
        "remote_repo": toolbox.remote_repo,
        "worker_host": worker_host,
        "worker_repo": worker.get("repo"),
        "worker_versions": worker.get("versions"),
        "remote_dir": trace.get("remote_dir"),
        "command": trace.get("command"),
        "trace_path": str(OUT_DIR / "run_rollout_trace.json"),
        "result": result.model_dump(mode="json") if result is not None else None,
        "trace": {
            "source": trace.get("source"),
            "resolved_source": trace.get("resolved_source"),
            "wall_ms": trace.get("wall_ms"),
            "worker_wall_ms": worker.get("wall_ms"),
            "returncode_observed_by_ssh": trace.get("returncode"),
            "remote_log_tail": trace.get("remote_log_tail", "")[-2000:],
        },
    }
    (OUT_DIR / "remote_smoke_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "backend_pass": summary["backend_pass"],
                "task_success": summary["task_success"],
                "elapsed_s": summary["elapsed_s"],
                "worker_host": summary["worker_host"],
                "remote_dir": summary["remote_dir"],
                "error": summary["error"],
                "error_summary": (
                    result.model_dump(mode="json").get("runtime_error")
                    if result is not None
                    else error
                ),
            },
            indent=2,
        )
    )
    return 0 if backend_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
