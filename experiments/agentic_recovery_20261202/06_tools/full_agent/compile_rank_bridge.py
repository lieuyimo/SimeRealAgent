#!/usr/bin/env python3
"""JSON-file bridge that runs compile/rank tools under the AutoBio venv.

The PydanticAI agent venv (Python 3.15, no NumPy) cannot import the NumPy-backed
WebAR modules used by ``compile_rank_tools.py``.  This bridge is executed as a
subprocess with ``third_party/.venv_autobio/bin/python`` and communicates only
through request/result JSON files.

Usage:
    <autobio-python> compile_rank_bridge.py --request REQ.json --out RESULT.json

Request modes:
    {"mode": "compile", "utterance": ..., "click_grasp_height_m": 0.110,
     "seed": 811, "timeout_sec": 120}
    {"mode": "rank", "scene_seed": 300, "top_k": 3, "regime": "true_drift",
     "n_samples": 512, "scene_source": "auto",
     "extra_hints": [...], "trust_override": {...}}
    {"mode": "propose", "scene_seed": 300, "top_k": 3, ...,
     "compiled_bundle": {...}}   # cached compile bundle, no second Qwen call
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

COMPILE_RANK_DIR = Path("/tmp/webar_full_tools/compile_rank")
DEFAULT_REPO_ROOT = Path("/home/yimo/Proj/My/VR-webAR")

if str(COMPILE_RANK_DIR) not in sys.path:
    sys.path.insert(0, str(COMPILE_RANK_DIR))

import compile_rank_tools as crt  # noqa: E402


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _hint_objects(raw_hints: Any) -> list[Any]:
    hints = list(raw_hints or [])
    if not hints:
        return []
    crt._ensure_repo_paths(DEFAULT_REPO_ROOT)
    from webar_bbo.protocol import WebARSpatialHint  # noqa: PLC0415

    return [WebARSpatialHint.from_dict(dict(hint)) for hint in hints]


def _run(request: dict[str, Any]) -> dict[str, Any]:
    mode = str(request.get("mode") or "").strip()
    repo_root = Path(request.get("repo_root") or DEFAULT_REPO_ROOT)
    if mode == "compile":
        return crt.compile_instruction(
            str(request["utterance"]),
            float(request.get("click_grasp_height_m", 0.110)),
            repo_root=repo_root,
            seed=int(request.get("seed", 811)),
            timeout_sec=float(request.get("timeout_sec", 120.0)),
        )
    if mode == "rank":
        return crt.rank_candidates(
            int(request.get("scene_seed", 300)),
            int(request.get("top_k", 3)),
            repo_root=repo_root,
            regime=str(request.get("regime", "true_drift")),
            n_samples=int(request.get("n_samples", 512)),
            sample_seed=request.get("sample_seed"),
            scene_source=str(request.get("scene_source", "auto")),
            extra_hints=_hint_objects(request.get("extra_hints")) or None,
            trust_override=request.get("trust_override"),
        )
    if mode == "propose":
        compiled_bundle = request.get("compiled_bundle")
        utterance = request.get("utterance")
        if compiled_bundle is None and not utterance:
            raise ValueError("propose requires compiled_bundle or utterance")
        return crt.propose_candidates(
            int(request.get("scene_seed", 300)),
            int(request.get("top_k", 3)),
            utterance=str(utterance) if utterance else None,
            click_grasp_height_m=float(request.get("click_grasp_height_m", 0.110)),
            compiled_bundle=compiled_bundle,
            repo_root=repo_root,
            seed=int(request.get("seed", 811)),
            timeout_sec=float(request.get("timeout_sec", 120.0)),
            regime=str(request.get("regime", "true_drift")),
            n_samples=int(request.get("n_samples", 512)),
            sample_seed=request.get("sample_seed"),
            scene_source=str(request.get("scene_source", "auto")),
        )
    raise ValueError(f"unsupported bridge mode: {mode!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    request_path = args.request.resolve()
    out_path = args.out.resolve()
    started = time.perf_counter()
    request: dict[str, Any] = {}
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        result = _run(request)
        payload = {
            "ok": True,
            "mode": request.get("mode"),
            "tool": result.get("tool"),
            "result": result,
            "wall_ms": round(1000.0 * (time.perf_counter() - started), 2),
        }
        code = 0
    except Exception as exc:  # noqa: BLE001 - bridge must always emit a result file
        payload = {
            "ok": False,
            "mode": request.get("mode"),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "wall_ms": round(1000.0 * (time.perf_counter() - started), 2),
        }
        code = 1
    _write_json(out_path, payload)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
