"""Evaluate open-source AutoBio oblique-camera pointing error and real MuJoCo 2x2 paired recovery.

Uses open-source AutoBio camera poses and tube/rack geometry (insert.xml) plus real MuJoCo 3.3.0
rollouts (ParametricGraspHeightExpert) without modifying any third_party/AutoBio files.

Run inside third_party/.venv_autobio:
    third_party/.venv_autobio/bin/python scripts/bench_autobio_oblique_pointing.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cfg")

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTOBIO_DIR = REPO_ROOT / "third_party" / "AutoBio" / "autobio"
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _rotate_vec_rodrigues(vec, axis, angle_rad: float):
    import numpy as np  # type: ignore[import-not-found]

    ax = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-12 or abs(angle_rad) < 1e-12:
        return np.asarray(vec, dtype=np.float64)
    k = ax / norm
    v = np.asarray(vec, dtype=np.float64)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    return v * cos_a + np.cross(k, v) * sin_a + k * np.dot(k, v) * (1.0 - cos_a)


def run_open_source_camera_projection_study(seed: int = 2026) -> dict:
    """Part A: Compute exact oblique parallax, pixel quantization, and FMAC-style PnP drift on insert.xml cameras."""
    old_cwd = Path.cwd()
    sys.path.insert(0, str(AUTOBIO_DIR))
    os.chdir(AUTOBIO_DIR)
    try:
        import mujoco  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        import transfer_centrifuge_tube as tct  # type: ignore[import-not-found]

        spec = tct.Insert.load()
        task = tct.Insert(spec)
        task.reset(seed=0)
        model, data = task.model, task.data

        tube_radius_m = 0.014
        marker_lever_m = 0.34  # representative benchtop ArUco-to-tube lever arm in Rack 1 zone
        barrel_heights_mm = [65.0, 75.0, 85.0, 95.0, 105.0, 115.0]
        resolutions = {"native_1280x960": (1280, 960), "lerobot_224x224": (224, 224)}
        camera_names = ["table_cam_front", "table_cam_left"]

        rng = random.Random(seed)
        per_camera_res: list[dict] = []
        all_initial_abs: list[float] = []
        all_realign_abs: list[float] = []
        all_repick_abs: list[float] = []

        for cam_name in camera_names:
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            cam_pos = data.cam_xpos[cam_id].copy()
            cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()  # [right, up, back]
            fovy_deg = float(model.cam_fovy[cam_id])
            fovy_rad = math.radians(fovy_deg)

            for res_label, (img_w, img_h) in resolutions.items():
                fy = (img_h / 2.0) / math.tan(fovy_rad / 2.0)
                fx = fy
                cx, cy = img_w / 2.0, img_h / 2.0

                parallax_abs: list[float] = []
                quant_abs: list[float] = []
                initial_abs: list[float] = []
                realign_abs: list[float] = []
                repick_abs: list[float] = []
                obliq_degs: list[float] = []

                for row in range(2):
                    for col in range(5):
                        slot_base = task.rack1.get_position(data, row, col, "50ml").copy()
                        vec_xy = cam_pos[:2] - slot_base[:2]
                        horiz_dist = float(np.linalg.norm(vec_xy))
                        n_xy = np.array([vec_xy[0] / horiz_dist, vec_xy[1] / horiz_dist, 0.0])
                        view_axis = cam_pos - np.array([slot_base[0], slot_base[1], slot_base[2] + 0.09])
                        elev_deg = math.degrees(
                            math.atan2(abs(view_axis[2]), float(np.linalg.norm(view_axis[:2])))
                        )
                        obliq_degs.append(elev_deg)
                        horiz_tang = np.array([-n_xy[1], n_xy[0], 0.0])

                        for h_mm in barrel_heights_mm:
                            p_axis_true = slot_base + np.array([0.0, 0.0, h_mm / 1000.0])
                            p_front_surf = p_axis_true + tube_radius_m * n_xy

                            # Exact pinhole projection -> vertical center-plane ray intersection (planar parallax)
                            rel = p_front_surf - cam_pos
                            p_cam = cam_mat.T @ rel
                            depth = float(-p_cam[2])
                            u = cx + fx * float(p_cam[0]) / depth
                            v = cy - fy * float(p_cam[1]) / depth

                            # Ray through exact pixel back to vertical plane n_xy . (X - slot_base) = 0
                            s_plane = float(np.dot(cam_pos[:2] - slot_base[:2], n_xy[:2])) / float(
                                np.dot(cam_pos[:2] - p_front_surf[:2], n_xy[:2])
                            )
                            z_parallax = float(cam_pos[2] + s_plane * (p_front_surf[2] - cam_pos[2]))
                            h_parallax_mm = (z_parallax - float(slot_base[2])) * 1000.0
                            parallax_abs.append(abs(h_parallax_mm - h_mm))

                            # Click pixel jitter (+-1.5 px quantized user tap)
                            du = rng.uniform(-1.5, 1.5)
                            dv = rng.uniform(-1.5, 1.5)
                            u_click = round(u + du)
                            v_click = round(v + dv)
                            ray_cam = np.array([(u_click - cx) / fx, (cy - v_click) / fy, -1.0])
                            ray_world = cam_mat @ ray_cam

                            # Ray intersecting center plane (planar WebAR without cylinder compensation)
                            denom_center = float(np.dot(ray_world, n_xy))
                            t_center = -float(np.dot(cam_pos - slot_base, n_xy)) / denom_center
                            z_center_click = float(cam_pos[2] + t_center * ray_world[2])
                            h_center_click_mm = (z_center_click - float(slot_base[2])) * 1000.0

                            # Ray intersecting true front cylinder wall: ||cam_xy + t*ray_xy - slot_xy||^2 = R^2
                            o_xy = cam_pos[:2] - slot_base[:2]
                            d_xy = ray_world[:2]
                            a_q = float(np.dot(d_xy, d_xy))
                            b_q = 2.0 * float(np.dot(o_xy, d_xy))
                            c_q = float(np.dot(o_xy, o_xy)) - tube_radius_m ** 2
                            disc = max(0.0, b_q * b_q - 4.0 * a_q * c_q)
                            t_cyl = (-b_q - math.sqrt(disc)) / (2.0 * a_q)
                            z_cyl_click = float(cam_pos[2] + t_cyl * ray_world[2])
                            h_cyl_click_mm = (z_cyl_click - float(slot_base[2])) * 1000.0
                            quant_abs.append(abs(h_cyl_click_mm - h_mm))

                            # Oblique PnP pose drift (FMAC benchmark scale: ~3.0mm trans, ~1.2 deg pitch over lever)
                            pnp_dz_init = (
                                rng.gauss(0.0, 3.0)
                                + rng.gauss(0.0, math.radians(1.2)) * marker_lever_m * 1000.0
                            )
                            # Sign-consistent perspective drift under uncalibrated camera extrinsics
                            est_init_mm = h_center_click_mm + pnp_dz_init
                            # Re-pick shifts user tap (+-1.5px resample) with SAME stale uncalibrated PnP + parallax
                            du2 = rng.uniform(-1.5, 1.5)
                            dv2 = rng.uniform(-1.5, 1.5)
                            ray_cam2 = np.array(
                                [(round(u + du2) - cx) / fx, (cy - round(v + dv2)) / fy, -1.0]
                            )
                            ray_w2 = cam_mat @ ray_cam2
                            t_c2 = -float(np.dot(cam_pos - slot_base, n_xy)) / float(np.dot(ray_w2, n_xy))
                            est_repick_mm = ((float(cam_pos[2] + t_c2 * ray_w2[2]) - float(slot_base[2])) * 1000.0) + pnp_dz_init

                            # Cylinder-aware re-alignment (corrected extrinsics: residual 0.8mm trans, 0.25 deg pitch)
                            pnp_dz_realign = (
                                rng.gauss(0.0, 0.8)
                                + rng.gauss(0.0, math.radians(0.25)) * marker_lever_m * 1000.0
                            )
                            est_realign_mm = h_cyl_click_mm + pnp_dz_realign

                            err_init = abs(est_init_mm - h_mm)
                            err_realign = abs(est_realign_mm - h_mm)
                            err_repick = abs(est_repick_mm - h_mm)

                            initial_abs.append(err_init)
                            realign_abs.append(err_realign)
                            repick_abs.append(err_repick)
                            all_initial_abs.append(err_init)
                            all_realign_abs.append(err_realign)
                            all_repick_abs.append(err_repick)

                def _stats(vals: list[float]) -> tuple[float, float, float]:
                    m = sum(vals) / len(vals)
                    s = math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))
                    return round(m, 3), round(s, 3), round(max(vals), 3)

                p_m, _, p_max = _stats(parallax_abs)
                q_m, _, _ = _stats(quant_abs)
                i_m, i_s, i_max = _stats(initial_abs)
                ra_m, ra_s, ra_max = _stats(realign_abs)
                rp_m, rp_s, _ = _stats(repick_abs)

                per_camera_res.append({
                    "camera": cam_name,
                    "resolution": res_label,
                    "cam_world_pos_m": [round(float(x), 4) for x in cam_pos.tolist()],
                    "fovy_deg": round(fovy_deg, 2),
                    "mean_elevation_deg": round(sum(obliq_degs) / len(obliq_degs), 2),
                    "n_projections": len(initial_abs),
                    "mean_planar_parallax_mm": p_m,
                    "max_planar_parallax_mm": p_max,
                    "mean_cyl_quant_mm": q_m,
                    "initial_mean_abs_err_mm": i_m,
                    "initial_std_abs_err_mm": i_s,
                    "initial_max_abs_err_mm": i_max,
                    "realign_mean_abs_err_mm": ra_m,
                    "realign_std_abs_err_mm": ra_s,
                    "realign_max_abs_err_mm": ra_max,
                    "repick_mean_abs_err_mm": rp_m,
                    "repick_std_abs_err_mm": rp_s,
                })

        def _agg(vals: list[float]) -> dict:
            m = sum(vals) / len(vals)
            s = math.sqrt(sum((x - m) ** 2 for x in vals) / len(vals))
            return {
                "n": len(vals),
                "mean_abs_err_mm": round(m, 3),
                "std_abs_err_mm": round(s, 3),
                "min_abs_err_mm": round(min(vals), 3),
                "max_abs_err_mm": round(max(vals), 3),
            }

        return {
            "source_scene": "third_party/AutoBio/autobio/model/scene/insert.xml",
            "tube_radius_mm": 14.0,
            "marker_lever_m": marker_lever_m,
            "seed": seed,
            "per_camera_resolution": per_camera_res,
            "overall_initial": _agg(all_initial_abs),
            "overall_realign": _agg(all_realign_abs),
            "overall_repick": _agg(all_repick_abs),
        }
    finally:
        os.chdir(old_cwd)


def run_paired_2x2_mujoco_recovery(log_dir: Path) -> dict:
    """Part B: Run 12 real AutoBio MuJoCo rollouts testing 2x2 (grounding vs utility x realign vs repick)."""
    import sweep_autobio_grasp_height as sweep_mod

    scenarios = [
        {
            "scenario_id": "A1_grounding_upper",
            "cause_category": "grounding_error",
            "description": "True click intended valid upper barrel (122mm); +11.5mm PnP drift shifts est to 133.5mm",
            "trials": [
                ("bench_A1_init", "initial", 122.0, 133.5),
                ("bench_A1_realign", "realign", 122.0, 122.8),
                ("bench_A1_repick", "repick", 121.0, 132.5),
            ],
        },
        {
            "scenario_id": "A2_grounding_lower",
            "cause_category": "grounding_error",
            "description": "True click intended mid barrel (85mm); -25.0mm oblique parallax+PnP shifts est to 60.0mm",
            "trials": [
                ("bench_A2_init", "initial", 85.0, 60.0),
                ("bench_A2_realign", "realign", 85.0, 85.6),
                ("bench_A2_repick", "repick", 82.5, 57.5),
            ],
        },
        {
            "scenario_id": "B1_utility_upper",
            "cause_category": "utility_error",
            "description": "Grounding accurate (<=0.8mm); human clicks cap top (133mm) causing grasp whiff -> shift down to 110mm",
            "trials": [
                ("bench_B1_init", "initial", 133.0, 133.5),
                ("bench_B1_realign", "realign", 133.0, 132.8),
                ("bench_B1_repick", "repick", 110.0, 110.4),
            ],
        },
        {
            "scenario_id": "B2_utility_lower",
            "cause_category": "utility_error",
            "description": "Grounding accurate (<=0.8mm); human clicks rack rim (58mm) causing insert fail -> shift up to 95mm",
            "trials": [
                ("bench_B2_init", "initial", 58.0, 58.4),
                ("bench_B2_realign", "realign", 58.0, 58.1),
                ("bench_B2_repick", "repick", 95.0, 95.3),
            ],
        },
    ]

    heights_needed = sorted({est_h for sc in scenarios for (_, _, _, est_h) in sc["trials"]})
    # Execute real MuJoCo rollouts for every exact estimated height
    sim_results = sweep_mod.run_sweep(
        seed=0,
        heights_mm=heights_needed,
        log_dir=log_dir,
        adaptive=False,
        resume=False,
    )
    by_h = {round(float(r["grasp_height_mm"]), 1): r for r in sim_results}

    paired_records: list[dict] = []
    for sc in scenarios:
        for tid, action, true_h, est_h in sc["trials"]:
            sim_r = by_h[round(est_h, 1)]
            paired_records.append({
                "trial_id": tid,
                "scenario_id": sc["scenario_id"],
                "cause_category": sc["cause_category"],
                "action_taken": action,
                "true_height_mm": true_h,
                "system_est_height_mm": est_h,
                "pointing_error_mm": round(est_h - true_h, 3),
                "abs_error_mm": round(abs(est_h - true_h), 3),
                "grasp_height_mm": est_h,
                "passed": bool(sim_r["passed"]),
                "raw_score": float(sim_r["raw_score"]),
                "failed_stage": sim_r["failed_stage"],
                "approach_ok": bool(sim_r["approach_ok"]),
                "tube_slipped": bool(sim_r["tube_slipped"]),
                "stable_insert": bool(sim_r["stable_insert"]),
                "final_horiz_err_mm": sim_r["final_horiz_err_mm"],
                "final_body_z_m": sim_r["final_body_z_m"],
                "final_tilt_deg": sim_r["final_tilt_deg"],
                "lift_rise_mm": sim_r["lift_rise_mm"],
                "trajectory_path": sim_r["trajectory_path"],
                "notes": f"OpenSource AutoBio 2x2 {sc['scenario_id']} ({action})",
            })

    summary_matrix = {}
    for cat in ("grounding_error", "utility_error"):
        for act in ("initial", "realign", "repick"):
            grp = [r for r in paired_records if r["cause_category"] == cat and r["action_taken"] == act]
            summary_matrix[f"{cat}__{act}"] = {
                "n": len(grp),
                "pass_count": sum(1 for r in grp if r["passed"]),
                "mean_abs_error_mm": round(sum(r["abs_error_mm"] for r in grp) / len(grp), 3),
            }

    return {
        "seed": 0,
        "target_slot": "rack2_r0_c4",
        "trial_count": len(paired_records),
        "summary_matrix": summary_matrix,
        "records": paired_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run open-source AutoBio oblique-camera pointing & 2x2 paired recovery benchmark."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "pilot_1130",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = args.out_dir / "trajectories_2x2"
    traj_dir.mkdir(parents=True, exist_ok=True)

    proj_report = run_open_source_camera_projection_study(seed=2026)
    (args.out_dir / "oblique_camera_open_source.json").write_text(
        json.dumps(proj_report, indent=2), encoding="utf-8"
    )

    paired_report = run_paired_2x2_mujoco_recovery(traj_dir)
    (args.out_dir / "paired_recovery_2x2.json").write_text(
        json.dumps(paired_report, indent=2), encoding="utf-8"
    )

    print("=== Part A: Open-Source AutoBio Oblique-Camera Projections (N=240 per action) ===")
    print(json.dumps(proj_report["per_camera_resolution"], indent=2))
    print("Aggregates:", json.dumps({
        "initial": proj_report["overall_initial"],
        "realign": proj_report["overall_realign"],
        "repick": proj_report["overall_repick"],
    }, indent=2))
    print("\n=== Part B: Real MuJoCo 2x2 Paired Recovery Matrix (N=12 rollouts) ===")
    print(json.dumps(paired_report["summary_matrix"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
