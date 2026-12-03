#!/usr/bin/env python3
"""Single-candidate live AutoBio MuJoCo rollout worker.

This file is intentionally NOT imported by runtime_tools.py. It is executed as a
subprocess with the repository's AutoBio Python interpreter so that MuJoCo/NumPy
dependencies do not have to be installed in the agent runtime environment.

Contract:
    python rollout_worker.py --request REQUEST.json --out RESULT.json

The request JSON contains: repo, params (7D dict), seed, variant,
collect_telemetry, and optional autobio_dir. The result JSON is written to --out
(never mixed with library stdout) and contains a typed-by-convention payload.

Reset semantics (from src/webar_bbo/autobio_evaluator.py):
  * The evaluator compiles the AutoBio scene once in __init__.
  * AutoBioMuJoCoEvaluator.evaluate() calls self._expert.reset(seed=self.env_seed)
    immediately before each execute_7d() call, so a rollout is a fresh replay of
    the same seeded scene. This worker performs exactly one evaluate() call.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

DEFAULT_REPO = "/home/yimo/Proj/My/VR-webAR"


def _write_payload(out_path: Path, payload: dict) -> None:
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    tmp.replace(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    # Resolve output before AutoBioMuJoCoEvaluator.__init__ chdir()s into the
    # AutoBio asset directory.
    out_path = args.out.resolve()
    request = json.loads(args.request.resolve().read_text())

    repo = Path(
        request.get("repo")
        or os.environ.get("WEBAR_REPO")
        or DEFAULT_REPO
    ).resolve()
    src_dir = repo / "src"
    if not src_dir.is_dir():
        _write_payload(
            out_path,
            {"ok": False, "error": f"repository src directory not found: {src_dir}"},
        )
        return 2

    sys.path.insert(0, str(src_dir))
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    payload: dict = {
        "ok": False,
        "source": "live_mujoco",
        "simulated": False,
        "host": platform.node(),
        "python_version": platform.python_version(),
        "repo": str(repo),
        "request": request,
    }
    started = time.perf_counter()
    evaluator = None

    try:
        import mujoco  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        from webar_bbo.autobio_evaluator import (  # noqa: E402
            AUTOBIO_7D_TASK_CONTEXT,
            AUTOBIO_HARD_7D_TASK_CONTEXT,
            AutoBioMuJoCoEvaluator,
        )
        from webar_bbo.protocol import SkillParams  # noqa: E402

        payload["versions"] = {
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        }
        variant = str(request.get("variant", "nominal"))
        if variant not in ("nominal", "cluttered_wet"):
            raise ValueError(f"unsupported variant: {variant!r}")
        seed = int(request.get("seed", 0))
        params_dict = {str(k): float(v) for k, v in dict(request["params"]).items()}
        params = SkillParams.from_dict(params_dict)
        autobio_dir = Path(
            request.get("autobio_dir") or (repo / "third_party" / "AutoBio" / "autobio")
        ).resolve()
        ctx = AUTOBIO_HARD_7D_TASK_CONTEXT if variant == "cluttered_wet" else AUTOBIO_7D_TASK_CONTEXT

        evaluator = AutoBioMuJoCoEvaluator(
            autobio_dir,
            env_seed=seed,
            variant=variant,
            collect_telemetry=bool(request.get("collect_telemetry", False)),
        )
        result = evaluator.evaluate(ctx, params)
        payload.update(
            {
                "ok": True,
                "seed": seed,
                "variant": variant,
                "params": params.to_dict(),
                "result": result.to_dict(),
                "telemetry": evaluator.last_telemetry,
                "autobio_dir": str(autobio_dir),
                "cwd_after_init": os.getcwd(),
            }
        )
    except Exception as exc:  # noqa: BLE001 - worker must always emit a result file
        payload.update(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        if evaluator is not None:
            try:
                evaluator.close()
            except Exception:  # noqa: BLE001 - never mask the primary result
                payload.setdefault("close_warning", traceback.format_exc())
        payload["wall_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        _write_payload(out_path, payload)

    return 0 if payload.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
