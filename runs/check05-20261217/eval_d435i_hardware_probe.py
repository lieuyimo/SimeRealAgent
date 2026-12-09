#!/usr/bin/env python3
"""Measure physical Intel RealSense D435i depth noise, dropout, RANSAC & frontend speed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from webar_agent.realsense_frontend import (  # noqa: E402
    RealSenseCapture,
    backproject_cv_depth_grid,
    build_default_10slot_template,
    filter_flying_pixels_z,
    fit_table_plane_ransac,
    register_rack_cv_rgbd,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="RealSense D435i 150-frame hardware noise & timing probe")
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "runs" / "check05-20261217" / "v2_vr_sprint" / "d435i_hardware_probe.json"),
    )
    args = parser.parse_args()

    ok, dev_msg = RealSenseCapture.probe_device()
    if not ok:
        raise RuntimeError(f"RealSense unavailable: {dev_msg}")

    cap = RealSenseCapture(width=640, height=480, fps=30)
    if not cap.start():
        raise RuntimeError("Failed to start RealSenseCapture pipeline")

    template = build_default_10slot_template(site_z_world=0.006, spacing_m=0.006)
    eye4 = np.eye(4, dtype=float)
    frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    try:
        for _ in range(int(args.warmup)):
            cap.read(timeout_ms=2000)
        for _ in range(int(args.frames)):
            fr = cap.read(timeout_ms=2000)
            if fr is not None:
                frames.append(fr)
    finally:
        cap.stop()

    if len(frames) < 10:
        raise RuntimeError(f"Captured only {len(frames)} frames")

    raw_valid_full: list[float] = []
    filt_valid_full: list[float] = []
    raw_valid_roi: list[float] = []
    roi_depths = np.full((len(frames), 120, 160), np.nan, dtype=np.float32)

    ransac_valid: list[bool] = []
    inlier_ratios: list[float] = []
    spatial_sigmas_mm: list[float] = []
    spatial_p95_mm: list[float] = []

    per_frame_ms: list[float] = []
    cached_ms: list[float] = []
    fp_count = 0
    cached_plane: dict[str, Any] | None = None

    for idx, (rgb_u8, depth_m, k_cv) in enumerate(frames):
        raw_ok = np.isfinite(depth_m) & (depth_m >= 0.15) & (depth_m <= 2.50)
        filt_ok = filter_flying_pixels_z(depth_m)
        raw_valid_full.append(float(raw_ok.mean()))
        filt_valid_full.append(float(filt_ok.mean()))

        roi_z = depth_m[180:300, 240:400]
        roi_ok = np.isfinite(roi_z) & (roi_z >= 0.15) & (roi_z <= 2.50)
        raw_valid_roi.append(float(roi_ok.mean()))
        roi_depths[idx] = np.where(roi_ok, roi_z, np.nan)

        pts_scene, _ = backproject_cv_depth_grid(depth_m, k_cv, eye4, mask=None, stride=12)
        plane = fit_table_plane_ransac(pts_scene)
        ransac_valid.append(bool(plane["valid"]))
        inlier_ratios.append(float(plane["inlier_ratio"]))
        if len(pts_scene) >= 30:
            n = np.asarray(plane["normal"], dtype=float)
            d = float(plane["d"])
            dists_m = np.abs(pts_scene @ n + d)
            band = dists_m[dists_m <= 0.010]
            if len(band) >= 20:
                signed_mm = (pts_scene @ n + d)[dists_m <= 0.010] * 1000.0
                spatial_sigmas_mm.append(float(np.std(signed_mm)))
                spatial_p95_mm.append(float(np.percentile(np.abs(signed_mm), 95)))

        t0 = time.perf_counter()
        reg_pf = register_rack_cv_rgbd(rgb_u8, depth_m, k_cv, eye4, template, cached_plane=None, stride=3)
        per_frame_ms.append((time.perf_counter() - t0) * 1000.0)

        if cached_plane is None and reg_pf.get("plane_cache") is not None and reg_pf.get("table_ransac_valid"):
            if float(reg_pf.get("table_inlier_ratio", 0.0)) >= 0.25:
                cached_plane = reg_pf["plane_cache"]

        t1 = time.perf_counter()
        reg_c = register_rack_cv_rgbd(rgb_u8, depth_m, k_cv, eye4, template, cached_plane=cached_plane, stride=3)
        cached_ms.append((time.perf_counter() - t1) * 1000.0)

        if bool(reg_c.get("valid", False) and float(reg_c.get("res_mm", 999.0)) <= 12.0 and int(reg_c.get("n_obs", 0)) >= 60):
            fp_count += 1

    # Temporal jitter per static pixel in center ROI where >= 80% frames valid
    frac_ok = np.mean(np.isfinite(roi_depths), axis=0)
    keep_px = frac_ok >= 0.80
    if np.any(keep_px):
        valid_stack = roi_depths[:, keep_px]
        px_stds_mm = np.nanstd(valid_stack, axis=0) * 1000.0
        temp_med_mm = round(float(np.median(px_stds_mm)), 3)
        temp_p95_mm = round(float(np.percentile(px_stds_mm, 95)), 3)
    else:
        temp_med_mm = None
        temp_p95_mm = None

    med_depth_m = round(float(np.nanmedian(roi_depths)), 4) if np.any(np.isfinite(roi_depths)) else None
    pf_mean = float(np.mean(per_frame_ms))
    c_mean = float(np.mean(cached_ms))

    payload = {
        "device_info": dev_msg,
        "intrinsics_cv": [round(float(x), 3) for x in frames[0][2]],
        "n_frames": len(frames),
        "median_center_depth_m": med_depth_m,
        "depth_valid_ratio_full": round(float(np.mean(raw_valid_full)), 4),
        "depth_dropout_ratio_full": round(float(1.0 - np.mean(raw_valid_full)), 4),
        "flying_pixel_filtered_valid_ratio_full": round(float(np.mean(filt_valid_full)), 4),
        "depth_valid_ratio_center_roi": round(float(np.mean(raw_valid_roi)), 4),
        "depth_dropout_ratio_center_roi": round(float(1.0 - np.mean(raw_valid_roi)), 4),
        "temporal_jitter_sigma_mm_median": temp_med_mm,
        "temporal_jitter_sigma_mm_p95": temp_p95_mm,
        "ransac_valid_rate": round(float(np.mean(ransac_valid)), 4),
        "inlier_ratio_mean": round(float(np.mean(inlier_ratios)), 4),
        "inlier_ratio_std": round(float(np.std(inlier_ratios)), 4),
        "spatial_plane_sigma_mm_mean": round(float(np.mean(spatial_sigmas_mm)), 3) if spatial_sigmas_mm else None,
        "spatial_plane_sigma_mm_std": round(float(np.std(spatial_sigmas_mm)), 3) if spatial_sigmas_mm else None,
        "spatial_plane_p95_mm_mean": round(float(np.mean(spatial_p95_mm)), 3) if spatial_p95_mm else None,
        "spatial_plane_p95_mm_max": round(float(np.max(spatial_p95_mm)), 3) if spatial_p95_mm else None,
        "empty_scene_fp_count": int(fp_count),
        "per_frame_ransac_mean_ms": round(pf_mean, 2),
        "cached_plane_mean_ms": round(c_mean, 2),
        "speedup": round(pf_mean / max(1e-6, c_mean), 2),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
