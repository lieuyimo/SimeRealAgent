"""Audit the official position criterion from recorded float32 scalars."""

import argparse
import json
import math
from pathlib import Path
import struct


DIRECTORY = Path(__file__).resolve().parent
PREVIOUS = DIRECTORY.parent / "dexbiolab_xhand_tube_insert_v100_20261204" / "results.json"


def float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def score_official(xy_distance_m, tube_world_z_m):
    """Match the strict comparisons on the task's float32 tensor inputs."""
    values = (xy_distance_m, tube_world_z_m)
    if any(value is None or not math.isfinite(value) for value in values):
        return None
    xy_distance, tube_z = map(float32, values)
    return xy_distance < float32(0.015) and float32(0.005) < tube_z < float32(0.007)


def audit(baseline_path):
    cases = json.loads((DIRECTORY / "official_cases.json").read_text())
    for case in cases:
        actual = score_official(case["xy_distance_m"], case["tube_world_z_m"])
        case["actual"] = actual
        if actual is not case["expected"]:
            raise AssertionError(f'{case["id"]}: expected {case["expected"]}, got {actual}')

    baseline = json.loads(baseline_path.read_text())["baseline"]
    episodes = [episode for record in baseline["records"] for episode in record["episodes"]]
    matches = sum(
        score_official(episode["terminal_xy_m"], episode["terminal_z_m"]) is episode["success"]
        for episode in episodes
    )
    if matches != len(episodes):
        raise AssertionError(f"Official terminal scores matched {matches}/{len(episodes)}")
    return {
        "step_1_cpu": {
            "official_comparison_case_count": len(cases),
            "official_comparison_assertions_passed": len(cases),
            "official_comparison_cases": cases,
            "baseline_archived_official_matches": matches,
            "baseline_archived_attempts": len(episodes),
            "baseline_archived_official_successes": sum(episode["success"] for episode in episodes),
            "baseline_archived_post_release_observations": sum(
                episode["post_release"] is not None for episode in episodes
            ),
            "post_release_window_s": 1.0,
            "post_release_scoring_spec": None,
            "post_release_assertions_passed": None,
        },
        "step_2_gpu_profile": None,
        "step_3_gpu_replay": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=PREVIOUS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.baseline)
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Official checks:", result["step_1_cpu"]["official_comparison_assertions_passed"])
    print("Archived official matches:", result["step_1_cpu"]["baseline_archived_official_matches"])


if __name__ == "__main__":
    main()
