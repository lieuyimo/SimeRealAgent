"""Run vanilla AutoBio cross-rack centrifuge tube transfer baseline and export real trajectory + raw metrics.

Note: Run with the isolated AutoBio venv Python, e.g.:
    third_party/.venv_autobio/bin/python scripts/reproduce_autobio_baseline.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"


def _tilt_deg_from_quat(quat_wxyz) -> float:
    """Compute angle in degrees between body local +Z axis and world +Z axis."""
    w, x, y, z = [float(v) for v in quat_wxyz]
    # Rotate local [0, 0, 1] by quaternion (w, x, y, z):
    # R_22 = 1 - 2*(x^2 + y^2)
    zz = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(zz))


def run_autobio_baseline(seed: int, log_dir: Path, log_name: str) -> dict:
    if not AUTOBIO_DIR.is_dir():
        raise FileNotFoundError(f"Missing AutoBio repo at {AUTOBIO_DIR}")

    old_cwd = Path.cwd()
    sys.path.insert(0, str(AUTOBIO_DIR))
    os.chdir(AUTOBIO_DIR)
    try:
        import numpy as np  # type: ignore[import-not-found]
        import transfer_centrifuge_tube as tct  # type: ignore[import-not-found]

        spec = tct.Insert.load()
        expert = tct.Insert.Expert(spec)
        task_info = expert.reset(seed=seed)
        expert.set_serializer(log_root=log_dir, log_name=log_name)

        start_body_pos = expert.object.get_body_pose(expert.data).pos.copy()
        start_cap_pos = expert.object.get_cap_pose(expert.data).pos.copy()
        planned_eef_pose = expert.object.get_end_effector_pose(expert.data)
        planned_grasp_height_mm = float((planned_eef_pose.pos[2] - start_body_pos[2]) * 1000.0)

        t0 = time.perf_counter()
        exec_error: str | None = None
        try:
            expert.execute()
        except Exception as exc:  # pragma: no cover - runtime safety
            exec_error = f"{type(exc).__name__}: {exc}"
            if expert.serializer is not None:
                try:
                    expert.finish()
                except Exception:
                    pass
        elapsed_wall_sec = round(time.perf_counter() - t0, 3)

        passed = bool(expert.check()) if exec_error is None else False
        raw_score = 1.0 if passed else 0.0
        final_body_pose = expert.object.get_body_pose(expert.data)
        final_pos = final_body_pose.pos.copy()
        target_xy = expert.tube_end_pos[:2]
        horiz_err_mm = float(
            np.linalg.norm(final_pos[:2] - target_xy) * 1000.0
        )
        final_tilt_deg = float(_tilt_deg_from_quat(final_body_pose.quat))

        # Load serialized trajectory to inspect lift peak Z (check whether grasp/lift happened)
        saved_dir = log_dir / log_name
        max_body_z = float(final_pos[2])
        num_recorded_steps = 0
        try:
            from serialize import load_log  # type: ignore[import-not-found]

            _m, states, _info = load_log(saved_dir)
            num_recorded_steps = int(len(states))
            body_qpos_start = int(expert.object.body_jnt_adr)
            # qpos slice inside state vector
            qpos_start = int(expert.model.nq)  # not used directly; use split below if needed
            del qpos_start
            # Read split index from info.json
            info_json = json.loads((saved_dir / "info.json").read_text(encoding="utf-8"))
            qpos_split = info_json["split"]["qpos"]
            z_idx = int(qpos_split["start"]) + body_qpos_start + 2
            max_body_z = float(np.max(states[:, z_idx]))
        except Exception:
            pass

        lift_rise_mm = float((max_body_z - start_body_pos[2]) * 1000.0)
        failed_stage = "none"
        approach_ok = exec_error is None
        tube_slipped = False
        stable_insert = passed
        if not passed:
            if exec_error is not None:
                failed_stage = "grasp"
                approach_ok = False
            elif lift_rise_mm < 25.0:
                failed_stage = "grasp"
                tube_slipped = True
            elif horiz_err_mm > 35.0:
                failed_stage = "transport"
                tube_slipped = final_tilt_deg > 25.0
            else:
                failed_stage = "insert"

        report = {
            "seed": seed,
            "task_prompt": task_info.get("prefix", ""),
            "target_slot_pos_m": [round(float(x), 6) for x in expert.tube_end_pos.tolist()],
            "start_body_pos_m": [round(float(x), 6) for x in start_body_pos.tolist()],
            "start_cap_pos_m": [round(float(x), 6) for x in start_cap_pos.tolist()],
            "planned_grasp_height_mm": round(planned_grasp_height_mm, 3),
            "passed": passed,
            "raw_score": raw_score,
            "failed_stage": failed_stage,
            "approach_ok": approach_ok,
            "tube_slipped": tube_slipped,
            "stable_insert": stable_insert,
            "final_horiz_err_mm": round(horiz_err_mm, 3),
            "final_body_z_m": round(float(final_pos[2]), 6),
            "final_tilt_deg": round(final_tilt_deg, 3),
            "max_lift_rise_mm": round(lift_rise_mm, 3),
            "sim_time_sec": round(float(expert.data.time), 4),
            "num_recorded_steps": num_recorded_steps,
            "elapsed_wall_sec": elapsed_wall_sec,
            "trajectory_dir": str(saved_dir.relative_to(REPO_ROOT)),
            "exec_error": exec_error,
        }
        (saved_dir / "baseline_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report
    finally:
        os.chdir(old_cwd)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Execute vanilla AutoBio Insert.Expert baseline and save real trajectory."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "pilot_1130" / "trajectories",
    )
    parser.add_argument("--log-name", default=None)
    args = parser.parse_args()

    log_name = args.log_name or f"autobio_base_seed{args.seed}"
    args.log_dir.mkdir(parents=True, exist_ok=True)
    report = run_autobio_baseline(args.seed, args.log_dir, log_name)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
