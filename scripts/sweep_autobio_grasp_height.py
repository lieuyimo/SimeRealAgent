"""Run controlled 1D grasp_height sensitivity sweep on AutoBio (fixed tube, slot, and other params).

Does NOT modify third_party/AutoBio/autobio/transfer_centrifuge_tube.py; instead subclasses
Insert.Expert and overrides only the target grasp height along the 50 mL tube barrel.

Run inside third_party/.venv_autobio:
    third_party/.venv_autobio/bin/python scripts/sweep_autobio_grasp_height.py --seed 0 --adaptive
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"

DEFAULT_COARSE_HEIGHTS_MM: tuple[float, ...] = (
    45.0,
    55.0,
    65.0,
    75.0,
    85.0,
    95.0,
    105.0,
    115.0,
    125.0,
    135.0,
)


def _tilt_deg_from_quat(quat_wxyz) -> float:
    """Angle in degrees between tube body local +Z axis and world +Z axis."""
    _w, x, y, _z = [float(v) for v in quat_wxyz]
    zz = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(zz))


def _trial_folder_name(height_mm: float) -> str:
    return f"sweep_h{int(round(height_mm * 10.0)):04d}"


def run_sweep(
    seed: int,
    heights_mm: list[float],
    log_dir: Path,
    adaptive: bool,
    resume: bool,
) -> list[dict]:
    if not AUTOBIO_DIR.is_dir():
        raise FileNotFoundError(f"Missing AutoBio repo at {AUTOBIO_DIR}")

    old_cwd = Path.cwd()
    sys.path.insert(0, str(AUTOBIO_DIR))
    os.chdir(AUTOBIO_DIR)
    try:
        import numpy as np  # type: ignore[import-not-found]
        from kinematics import Pose  # type: ignore[import-not-found]
        import transfer_centrifuge_tube as tct  # type: ignore[import-not-found]

        class ParametricGraspHeightExpert(tct.Insert.Expert):
            """Vanilla Insert.Expert variant parameterized solely by grasp_height_mm above tube bottom."""

            def __init__(self, spec):
                super().__init__(spec)
                self.grasp_height_mm: float = 114.65
                self.stage_metrics: dict = {}

            def execute(self):  # type: ignore[override]
                self.arm.ik.initial_qpos = self.data.qpos[self.arm.jnt_span]
                start_body_pos = self.object.get_body_pose(self.data).pos.copy()
                start_cap_pos = self.object.get_cap_pose(self.data).pos.copy()
                vanilla_pose = self.object.get_end_effector_pose(self.data)

                target_grasp_z = float(start_body_pos[2]) + self.grasp_height_mm / 1000.0
                eef_pose = Pose(
                    pos=np.array(
                        [start_cap_pos[0], start_cap_pos[1], target_grasp_z],
                        dtype=np.float64,
                    ),
                    quat=vanilla_pose.quat.copy(),
                )
                # Always clear cap top (start_cap_pos[2]) during horizontal move before vertical descent
                pre_z = max(target_grasp_z + 0.04, float(start_cap_pos[2]) + 0.04)
                eef_pre_pose = Pose(
                    pos=np.array(
                        [start_cap_pos[0], start_cap_pos[1], pre_z],
                        dtype=np.float64,
                    ),
                    quat=vanilla_pose.quat.copy(),
                )

                metrics: dict = {
                    "target_grasp_z_m": round(target_grasp_z, 6),
                    "pre_z_m": round(pre_z, 6),
                }

                # 1. Open gripper & approach tube
                self.gripper_control(0)
                cur_pose = self.arm.get_site_pose(self.data)
                path = self.interpolate(cur_pose, eef_pre_pose, 5)
                path2 = self.interpolate(eef_pre_pose, eef_pose, 10)
                self.path_follow(path)
                self.path_follow(path2)

                arm_after_app = self.arm.get_site_pose(self.data)
                body_after_app = self.object.get_body_pose(self.data)
                approach_z_err_mm = abs(float(arm_after_app.pos[2]) - target_grasp_z) * 1000.0
                approach_tube_disp_mm = float(np.linalg.norm(body_after_app.pos - start_body_pos) * 1000.0)
                approach_tube_tilt_deg = _tilt_deg_from_quat(body_after_app.quat)
                metrics.update({
                    "approach_z_err_mm": round(approach_z_err_mm, 3),
                    "approach_tube_disp_mm": round(approach_tube_disp_mm, 3),
                    "approach_tube_tilt_deg": round(approach_tube_tilt_deg, 3),
                })

                # 2. Close fingers & lift (+0.10 m, same delta as vanilla expert)
                self.gripper_control(240)
                cur_pose = self.arm.get_site_pose(self.data)
                height = float(cur_pose.pos[2])
                terminal_pose = Pose(pos=cur_pose.pos + (0.0, 0.0, 0.1), quat=cur_pose.quat)
                path_lift = self.interpolate(cur_pose, terminal_pose, 20)
                self.path_follow(path_lift)

                body_after_lift = self.object.get_body_pose(self.data)
                lift_rise_mm = (float(body_after_lift.pos[2]) - float(start_body_pos[2])) * 1000.0
                post_lift_tilt_deg = _tilt_deg_from_quat(body_after_lift.quat)
                metrics.update({
                    "lift_rise_mm": round(lift_rise_mm, 3),
                    "post_lift_tilt_deg": round(post_lift_tilt_deg, 3),
                })

                # 3. Transport horizontally above target slot
                cur_pose = self.arm.get_site_pose(self.data)
                pre_end_pos = self.tube_end_pos.copy()
                pre_end_pos[2] = cur_pose.pos[2]
                pre_end_pose = Pose(pos=pre_end_pos, quat=cur_pose.quat)
                path_trans = self.interpolate(cur_pose, pre_end_pose, 20)
                self.path_follow(path_trans)

                body_after_trans = self.object.get_body_pose(self.data)
                post_transport_horiz_err_mm = float(
                    np.linalg.norm(body_after_trans.pos[:2] - self.tube_end_pos[:2]) * 1000.0
                )
                post_transport_z_drop_mm = (
                    float(body_after_lift.pos[2]) - float(body_after_trans.pos[2])
                ) * 1000.0
                metrics.update({
                    "post_transport_horiz_err_mm": round(post_transport_horiz_err_mm, 3),
                    "post_transport_z_drop_mm": round(post_transport_z_drop_mm, 3),
                })

                # 4. Lower, release (+0.001 m offset same as vanilla expert), and retract
                cur_pose = self.arm.get_site_pose(self.data)
                end_pos = cur_pose.pos.copy()
                end_pos[2] = height + 0.001
                end_pose = Pose(pos=end_pos, quat=cur_pose.quat)
                path_ins = self.interpolate(pre_end_pose, end_pose, 20)
                self.path_follow(path_ins)
                self.gripper_control(0)
                post_release_pos = self.object.get_body_pose(self.data).pos.copy()

                cur_pose = self.arm.get_site_pose(self.data)
                retract_pose = Pose(pos=cur_pose.pos + (0.0, 0.0, 0.1), quat=cur_pose.quat)
                path_ret = self.interpolate(cur_pose, retract_pose, 20)
                self.path_follow(path_ret)

                final_body = self.object.get_body_pose(self.data)
                retract_shift_mm = float(np.linalg.norm(final_body.pos - post_release_pos) * 1000.0)
                metrics["retract_shift_mm"] = round(retract_shift_mm, 3)

                self.stage_metrics = metrics
                self.finish()

        spec = tct.Insert.load()
        expert = ParametricGraspHeightExpert(spec)

        results_by_height: dict[float, dict] = {}

        def evaluate_height(h_mm: float) -> dict:
            h_key = round(float(h_mm), 1)
            if h_key in results_by_height:
                return results_by_height[h_key]

            folder_name = _trial_folder_name(h_key)
            saved_dir = log_dir / folder_name
            report_file = saved_dir / "trial_report.json"
            if resume and report_file.is_file():
                cached = json.loads(report_file.read_text(encoding="utf-8"))
                results_by_height[h_key] = cached
                return cached

            if saved_dir.exists():
                shutil.rmtree(saved_dir)

            task_info = expert.reset(seed=seed)
            expert.grasp_height_mm = h_key
            expert.stage_metrics = {}
            expert.set_serializer(log_root=log_dir, log_name=folder_name)

            t0 = time.perf_counter()
            exec_error: str | None = None
            try:
                expert.execute()
            except Exception as exc:
                exec_error = f"{type(exc).__name__}: {exc}"
                if expert.serializer is not None:
                    try:
                        expert.finish()
                    except Exception:
                        pass
            elapsed_wall_sec = round(time.perf_counter() - t0, 3)

            m = expert.stage_metrics
            approach_z_err = float(m.get("approach_z_err_mm", 999.0))
            approach_disp = float(m.get("approach_tube_disp_mm", 999.0))
            approach_tilt = float(m.get("approach_tube_tilt_deg", 999.0))
            lift_rise = float(m.get("lift_rise_mm", 0.0))
            post_trans_horiz = float(m.get("post_transport_horiz_err_mm", 999.0))
            post_trans_drop = float(m.get("post_transport_z_drop_mm", 999.0))
            retract_shift = float(m.get("retract_shift_mm", 0.0))

            final_pose = expert.object.get_body_pose(expert.data)
            final_horiz_err = float(
                np.linalg.norm(final_pose.pos[:2] - expert.tube_end_pos[:2]) * 1000.0
            )
            final_z = float(final_pose.pos[2])
            final_tilt = float(_tilt_deg_from_quat(final_pose.quat))
            passed = bool(expert.check()) if exec_error is None else False
            raw_score = 1.0 if passed else 0.0

            approach_ok = (
                exec_error is None
                and approach_z_err < 8.0
                and approach_disp < 10.0
                and approach_tilt < 10.0
            )
            stable_insert = passed and final_tilt < 5.0

            if passed and stable_insert:
                failed_stage = "none"
                tube_slipped = False
            elif exec_error is not None or not approach_ok:
                failed_stage = "approach"
                tube_slipped = bool(lift_rise < 20.0 and approach_disp >= 10.0)
            elif lift_rise < 20.0:
                failed_stage = "grasp"
                tube_slipped = True
            elif lift_rise < 70.0:
                failed_stage = "lift"
                tube_slipped = True
            elif post_trans_horiz >= 25.0 or post_trans_drop >= 25.0:
                failed_stage = "transport"
                tube_slipped = True
            else:
                failed_stage = "insert"
                tube_slipped = bool(retract_shift > 10.0 or final_tilt > 10.0)

            rep = {
                "trial_id": folder_name,
                "seed": seed,
                "target_slot": "rack2_r0_c4",
                "task_prompt": task_info.get("prefix", ""),
                "grasp_height_mm": h_key,
                "passed": passed,
                "raw_score": raw_score,
                "failed_stage": failed_stage,
                "approach_ok": approach_ok,
                "tube_slipped": tube_slipped,
                "stable_insert": stable_insert,
                "approach_z_err_mm": round(approach_z_err, 3),
                "approach_tube_disp_mm": round(approach_disp, 3),
                "approach_tube_tilt_deg": round(approach_tilt, 3),
                "lift_rise_mm": round(lift_rise, 3),
                "post_transport_horiz_err_mm": round(post_trans_horiz, 3),
                "post_transport_z_drop_mm": round(post_trans_drop, 3),
                "retract_shift_mm": round(retract_shift, 3),
                "final_horiz_err_mm": round(final_horiz_err, 3),
                "final_body_z_m": round(final_z, 6),
                "final_tilt_deg": round(final_tilt, 3),
                "elapsed_wall_sec": elapsed_wall_sec,
                "trajectory_path": str(saved_dir.relative_to(REPO_ROOT)),
                "exec_error": exec_error,
            }
            report_file.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            results_by_height[h_key] = rep
            print(
                f"[{folder_name}] h={h_key:5.1f}mm -> stage={failed_stage:9s} "
                f"app_ok={str(approach_ok):5s} slip={str(tube_slipped):5s} ins_ok={str(stable_insert):5s} "
                f"lift={lift_rise:6.1f}mm err={final_horiz_err:6.2f}mm wall={elapsed_wall_sec:5.1f}s",
                flush=True,
            )
            return rep

        # Pass 1: Coarse scan
        for h in heights_mm:
            evaluate_height(h)

        # Pass 2: Adaptive boundary refinement around lowest (fail, pass) and highest (pass, fail) transitions
        if adaptive:
            for pass_round in range(2):
                ordered = [results_by_height[k] for k in sorted(results_by_height)]
                candidates_to_add: list[float] = []
                # Lowest fail -> pass transition
                for a, b in zip(ordered[:-1], ordered[1:]):
                    if not a["passed"] and b["passed"]:
                        mid = round((a["grasp_height_mm"] + b["grasp_height_mm"]) / 2.0, 1)
                        if mid not in results_by_height:
                            candidates_to_add.append(mid)
                        break
                # Highest pass -> fail transition
                for a, b in reversed(list(zip(ordered[:-1], ordered[1:]))):
                    if a["passed"] and not b["passed"]:
                        mid = round((a["grasp_height_mm"] + b["grasp_height_mm"]) / 2.0, 1)
                        if mid not in results_by_height:
                            candidates_to_add.append(mid)
                        break
                if not candidates_to_add:
                    break
                for mid in candidates_to_add:
                    evaluate_height(mid)

        ordered_final = [results_by_height[k] for k in sorted(results_by_height)]
        return ordered_final
    finally:
        os.chdir(old_cwd)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run controlled 1D grasp_height sensitivity sweep in AutoBio."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--heights-mm",
        type=float,
        nargs="+",
        default=list(DEFAULT_COARSE_HEIGHTS_MM),
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "pilot_1130" / "trajectories",
    )
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.log_dir.mkdir(parents=True, exist_ok=True)
    records = run_sweep(
        seed=args.seed,
        heights_mm=args.heights_mm,
        log_dir=args.log_dir,
        adaptive=args.adaptive,
        resume=args.resume,
    )

    succ = [r["grasp_height_mm"] for r in records if r["passed"]]
    summary_path = args.log_dir.parent / "sweep_1d_summary.json"
    summary = {
        "seed": args.seed,
        "trial_count": len(records),
        "success_count": len(succ),
        "failure_count": len(records) - len(succ),
        "feasible_min_mm": min(succ) if succ else None,
        "feasible_max_mm": max(succ) if succ else None,
        "delta_h_sens_mm": round(max(succ) - min(succ), 2) if len(succ) >= 2 else None,
        "records": records,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved 1D sweep summary to {summary_path}")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
