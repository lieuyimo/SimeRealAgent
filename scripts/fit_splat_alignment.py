"""Fit reconstruction coordinates to the WebAR bench and score held-out anchors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _xyz(value: Any, name: str) -> list[float]:
    if (not isinstance(value, list) or len(value) != 3
            or any(type(component) not in (int, float) or not math.isfinite(component) for component in value)):
        raise ValueError(f"{name} must contain three finite numbers")
    return value


def fit_alignment(data: dict[str, Any], max_holdout_mm: float | None = None) -> dict[str, Any]:
    """Estimate a proper rotation, uniform scale and translation from fitting anchors."""
    if max_holdout_mm is not None and (not math.isfinite(max_holdout_mm) or max_holdout_mm <= 0):
        raise ValueError("max_holdout_mm must be positive and finite")
    if not isinstance(data, dict) or not isinstance(data.get("anchors"), list):
        raise ValueError("Input must contain an anchors list")
    ids: set[str] = set()
    groups: dict[str, list[tuple[str, list[float], list[float]]]] = {"fit": [], "holdout": []}
    for anchor in data["anchors"]:
        if not isinstance(anchor, dict):
            raise ValueError("Each anchor must be an object")
        name = anchor.get("id")
        if not isinstance(name, str) or not name.strip() or name in ids:
            raise ValueError("Each anchor needs a unique id")
        ids.add(name)
        use = anchor.get("use")
        if not isinstance(use, str) or use not in groups:
            raise ValueError(f"{name}: use must be fit or holdout")
        groups[use].append((name, _xyz(anchor.get("splat_xyz"), f"{name}.splat_xyz"),
                            _xyz(anchor.get("bench_mm"), f"{name}.bench_mm")))
    if len(groups["fit"]) < 3 or not groups["holdout"]:
        raise ValueError("Provide at least three fitting anchors and one held-out anchor")

    _, fits, bench_fit = zip(*groups["fit"])
    source, target = np.asarray(fits, dtype=float), np.asarray(bench_fit, dtype=float)
    source_centroid, target_centroid = source.mean(axis=0), target.mean(axis=0)
    x, y = source - source_centroid, target - target_centroid
    source_rank = int(np.linalg.matrix_rank(x))
    target_rank = int(np.linalg.matrix_rank(y))
    if min(source_rank, target_rank) < 2:
        raise ValueError("Fitting anchors must be non-collinear in both coordinate systems")

    # Minimize squared distances while excluding improper rotations.
    u, singular_values, vt = np.linalg.svd(y.T @ x)
    signs = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        signs[-1] = -1
    rotation = (u * signs) @ vt
    scale = float(singular_values @ signs / np.sum(x * x))
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("Could not fit a positive uniform scale")
    shift_mm = target_centroid - scale * rotation @ source_centroid
    matrix_m = np.eye(4)
    matrix_m[:3, :3] = scale * rotation / 1000
    matrix_m[:3, 3] = shift_mm / 1000

    scores = {}
    for use, anchors in groups.items():
        names, src, dst = zip(*anchors)
        predicted = scale * (np.asarray(src) @ rotation.T) + shift_mm
        errors = np.linalg.norm(predicted - np.asarray(dst), axis=1)
        scores[use] = {
            "count": len(anchors),
            "rmse_mm": float(np.sqrt(np.mean(errors ** 2))),
            "max_error_mm": float(errors.max()),
            "per_anchor": [
                {"id": name, "predicted_mm": prediction.tolist(), "error_mm": float(error)}
                for name, prediction, error in zip(names, predicted, errors)
            ],
        }
    off_plane_distances = None
    if target_rank == 2:
        normal = np.linalg.svd(y, full_matrices=True)[2][-1]
        held_out = np.asarray([dst for _, _, dst in groups["holdout"]])
        off_plane_distances = np.abs((held_out - target_centroid) @ normal).tolist()
    passed = None if max_holdout_mm is None else scores["holdout"]["max_error_mm"] <= max_holdout_mm
    return {
        "bench_from_splat_m": matrix_m.tolist(),
        "matrix_convention": "Row-major matrix acting on a homogeneous column vector",
        "scale_mm_per_splat_unit": scale,
        "fit_rank": {"splat": source_rank, "bench": target_rank},
        "holdout_distances_to_fit_plane_mm": off_plane_distances,
        "scores_mm": scores,
        "max_holdout_tolerance_mm": max_holdout_mm,
        "passes_holdout_tolerance": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchors", type=Path, help="JSON file with fit and holdout anchors")
    parser.add_argument("--max-holdout-mm", type=float, help="Fail if any held-out error exceeds this tolerance")
    args = parser.parse_args()
    try:
        report = fit_alignment(json.loads(args.anchors.read_text(encoding="utf-8")), args.max_holdout_mm)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if report["passes_holdout_tolerance"] is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
