#!/usr/bin/env python3
"""Camera intrinsic calibration using the printed 8x6 (7x5 inner corners, 20 mm) chessboard.

Supports:
  1. OpenCV backend (`cv2.findChessboardCornersSB` / `findChessboardCorners` +
     `cornerSubPix` + `calibrateCamera`) when `cv2` is installed.
  2. Dependency-minimal NumPy + SciPy Zhang (2000) planar calibration + 5-parameter
     Brown-Conrady nonlinear bundle adjustment (`[k1, k2, p1, p2, k3]`) that runs
     natively in `third_party/.venv_autobio/bin/python` without `cv2` on synthetic
     self-test views or pre-extracted corner JSON (`--corners-json`).

Reference chessboard in `web/webar_pilot/calibration_sheet_a4.svg` (`#chessboard-8x6`):
  - 8 columns x 6 rows of 20.0 mm squares (160.0 x 120.0 mm outer grid)
  - 7 columns x 5 rows of inner corners (35 corners total)

Usage:
  # Self-test synthetic calibration recovery (<0.1 px RMS)
  third_party/.venv_autobio/bin/python paper/revision_20261126/tools/calibrate_camera_chessboard.py --self-test

  # Real photos of calibration_sheet_a4.svg (requires opencv-python-headless)
  third_party/.venv_autobio/bin/python paper/revision_20261126/tools/calibrate_camera_chessboard.py \
      --images-dir /path/to/chessboard_photos \
      --out experiments/route_a_validation/camera_oblique_real/camera_intrinsics.json

  # Pre-extracted corners JSON (no cv2 required)
  third_party/.venv_autobio/bin/python paper/revision_20261126/tools/calibrate_camera_chessboard.py \
      --corners-json /path/to/detected_corners.json \
      --out experiments/route_a_validation/camera_oblique_real/camera_intrinsics.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

try:
    import cv2  # type: ignore[import-not-found]
except ImportError:
    cv2 = None


DEFAULT_INNER_COLS = 7  # web/webar_pilot/calibration_sheet_a4.svg #chessboard-8x6 -> 8 squares -> 7 inner cols
DEFAULT_INNER_ROWS = 5  # web/webar_pilot/calibration_sheet_a4.svg #chessboard-8x6 -> 6 squares -> 5 inner rows
DEFAULT_SQUARE_MM = 20.0
REFERENCE_SHEET = "web/webar_pilot/calibration_sheet_a4.svg"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CV2_INSTALL_HINT = "third_party/.venv_autobio/bin/pip install opencv-python-headless"


def make_object_points(cols: int, rows: int, square_mm: float) -> np.ndarray:
    """Return (rows*cols, 3) planar board points (X, Y, 0) in mm, row-major order."""
    if cols < 2 or rows < 2:
        raise ValueError(f"Inner corner grid must be at least 2x2, got {cols}x{rows}")
    if not math.isfinite(square_mm) or square_mm <= 0.0:
        raise ValueError(f"square_mm must be finite and > 0, got {square_mm}")
    xs, ys = np.meshgrid(
        np.arange(cols, dtype=np.float64) * square_mm,
        np.arange(rows, dtype=np.float64) * square_mm,
    )
    obj = np.zeros((cols * rows, 3), dtype=np.float64)
    obj[:, 0] = xs.ravel()
    obj[:, 1] = ys.ravel()
    return obj


def project_points_brown_conrady(
    obj_pts: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    """Project 3D object points (N, 3) to 2D pixels (N, 2) using OpenCV's Brown-Conrady model."""
    rot = Rotation.from_rotvec(np.asarray(rvec, dtype=np.float64)).as_matrix()
    cam = (obj_pts @ rot.T) + np.asarray(tvec, dtype=np.float64).reshape(1, 3)
    z = cam[:, 2]
    if np.any(z <= 1e-6):
        z = np.where(z <= 1e-6, 1e-6, z)
    x = cam[:, 0] / z
    y = cam[:, 1] / z

    k1, k2, p1, p2, k3 = (float(dist_coeffs[i]) for i in range(5))
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6

    xy = x * y
    xd = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy

    u = fx * xd + cx
    v = fy * yd + cy
    return np.column_stack([u, v])


def _normalize_2d_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley isotropic normalization for numerical stability in DLT homography."""
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    mean_dist = float(np.mean(np.hypot(shifted[:, 0], shifted[:, 1])))
    scale = math.sqrt(2.0) / max(mean_dist, 1e-12)
    t_mat = np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    norm_pts = shifted * scale
    return norm_pts, t_mat


def estimate_homography_dlt(obj_xy: np.ndarray, img_uv: np.ndarray) -> np.ndarray:
    """Estimate planar homography H mapping (X, Y, 1) -> (u, v, 1) via normalized DLT."""
    src_n, t_src = _normalize_2d_points(obj_xy)
    dst_n, t_dst = _normalize_2d_points(img_uv)

    n = src_n.shape[0]
    a_mat = np.zeros((2 * n, 9), dtype=np.float64)
    x = src_n[:, 0]
    y = src_n[:, 1]
    u = dst_n[:, 0]
    v = dst_n[:, 1]

    a_mat[0::2, 0] = x
    a_mat[0::2, 1] = y
    a_mat[0::2, 2] = 1.0
    a_mat[0::2, 6] = -u * x
    a_mat[0::2, 7] = -u * y
    a_mat[0::2, 8] = -u

    a_mat[1::2, 3] = x
    a_mat[1::2, 4] = y
    a_mat[1::2, 5] = 1.0
    a_mat[1::2, 6] = -v * x
    a_mat[1::2, 7] = -v * y
    a_mat[1::2, 8] = -v

    _, _, vh = np.linalg.svd(a_mat)
    h_norm = vh[-1].reshape(3, 3)
    h_mat = np.linalg.inv(t_dst) @ h_norm @ t_src
    if abs(h_mat[2, 2]) > 1e-12:
        h_mat = h_mat / h_mat[2, 2]
    return h_mat


def _zhang_initial_intrinsics(homographies: list[np.ndarray], image_size_px: tuple[int, int]) -> np.ndarray:
    """Solve Zhang's (2000) closed-form IAC constraints with zero skew (B_01 = 0)."""
    width, height = image_size_px

    def _v_zero_skew(h: np.ndarray, p: int, q: int) -> np.ndarray:
        # Ordering for b = [B00, B11, B02, B12, B22] (since B01 = 0 for zero-skew pinhole)
        return np.array(
            [
                h[0, p] * h[0, q],
                h[1, p] * h[1, q],
                h[2, p] * h[0, q] + h[0, p] * h[2, q],
                h[2, p] * h[1, q] + h[1, p] * h[2, q],
                h[2, p] * h[2, q],
            ],
            dtype=np.float64,
        )

    rows = []
    for h_mat in homographies:
        rows.append(_v_zero_skew(h_mat, 0, 1))
        rows.append(_v_zero_skew(h_mat, 0, 0) - _v_zero_skew(h_mat, 1, 1))
    v_mat = np.vstack(rows)

    _, _, vh = np.linalg.svd(v_mat)
    b = vh[-1]
    if b[0] < 0.0:
        b = -b

    b00, b11, b02, b12, b22 = (float(val) for val in b)
    fallback_f = float(max(width, height))
    fallback_k = np.array(
        [[fallback_f, 0.0, width * 0.5], [0.0, fallback_f, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    if b00 <= 1e-15 or b11 <= 1e-15:
        return fallback_k

    cx = -b02 / b00
    cy = -b12 / b11
    lam = b22 - (b02 * b02) / b00 - (b12 * b12) / b11
    if lam <= 1e-15:
        return fallback_k

    fx = math.sqrt(lam / b00)
    fy = math.sqrt(lam / b11)
    if not (
        0.1 * fallback_f <= fx <= 10.0 * fallback_f
        and 0.1 * fallback_f <= fy <= 10.0 * fallback_f
        and -0.5 * width <= cx <= 1.5 * width
        and -0.5 * height <= cy <= 1.5 * height
    ):
        return fallback_k

    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def _extrinsics_from_homography(k_mat: np.ndarray, h_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover initial Rodrigues rvec and translation tvec from K and planar homography H."""
    k_inv = np.linalg.inv(k_mat)
    m = k_inv @ h_mat
    n1 = float(np.linalg.norm(m[:, 0]))
    n2 = float(np.linalg.norm(m[:, 1]))
    scale = 2.0 / max(n1 + n2, 1e-12)
    r1 = m[:, 0] * scale
    r2 = m[:, 1] * scale
    tvec = m[:, 2] * scale
    if tvec[2] < 0.0:
        r1 = -r1
        r2 = -r2
        tvec = -tvec
    r3 = np.cross(r1, r2)
    q = np.column_stack([r1, r2, r3])
    u_mat, _, vt_mat = np.linalg.svd(q)
    rot = u_mat @ vt_mat
    if np.linalg.det(rot) < 0.0:
        u_mat[:, -1] *= -1.0
        rot = u_mat @ vt_mat
    rvec = Rotation.from_matrix(rot).as_rotvec()
    return rvec, tvec


def calibrate_zhang_scipy(
    obj_pts: np.ndarray,
    img_pts_list: list[np.ndarray],
    image_size_px: tuple[int, int],
    *,
    fix_k3: bool = False,
) -> dict[str, Any]:
    """Calibrate intrinsics, 5-param Brown-Conrady distortion, and per-view poses via Zhang + LM."""
    n_views = len(img_pts_list)
    if n_views < 3:
        raise ValueError(f"At least 3 distinct chessboard views are required for calibration, got {n_views}")

    obj_xy = obj_pts[:, :2]
    homographies = [estimate_homography_dlt(obj_xy, uv) for uv in img_pts_list]
    k_init = _zhang_initial_intrinsics(homographies, image_size_px)

    rvecs_init: list[np.ndarray] = []
    tvecs_init: list[np.ndarray] = []
    for h_mat in homographies:
        rv, tv = _extrinsics_from_homography(k_init, h_mat)
        rvecs_init.append(rv)
        tvecs_init.append(tv)

    # Parameter vector: [fx, fy, cx, cy, k1, k2, p1, p2, k3, (rvec_i, tvec_i)...]
    x0 = np.concatenate(
        [
            np.array(
                [k_init[0, 0], k_init[1, 1], k_init[0, 2], k_init[1, 2], 0.0, 0.0, 0.0, 0.0, 0.0],
                dtype=np.float64,
            )
        ]
        + [np.concatenate([rv, tv]) for rv, tv in zip(rvecs_init, tvecs_init)]
    )

    def _residuals(params: np.ndarray) -> np.ndarray:
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        dist = params[4:9]
        res_chunks = []
        offset = 9
        for uv_obs in img_pts_list:
            rv = params[offset : offset + 3]
            tv = params[offset + 3 : offset + 6]
            offset += 6
            uv_hat = project_points_brown_conrady(obj_pts, rv, tv, fx, fy, cx, cy, dist)
            res_chunks.append((uv_hat - uv_obs).ravel())
        return np.concatenate(res_chunks)

    # Stage 1: optimize pinhole + poses with distortion frozen at 0 for rock-solid convergence.
    x0_pinhole = np.concatenate([x0[:4], x0[9:]])

    def _residuals_pinhole(params_p: np.ndarray) -> np.ndarray:
        full = np.empty_like(x0)
        full[:4] = params_p[:4]
        full[4:9] = 0.0
        full[9:] = params_p[4:]
        return _residuals(full)

    res_stage1 = least_squares(
        _residuals_pinhole,
        x0_pinhole,
        method="lm",
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
        max_nfev=4000,
    )
    x1 = np.empty_like(x0)
    x1[:4] = res_stage1.x[:4]
    x1[4:9] = 0.0
    x1[9:] = res_stage1.x[4:]

    # Stage 2: joint refinement of intrinsics, Brown-Conrady distortion, and all poses.
    if fix_k3:
        x1_free = np.concatenate([x1[:8], x1[9:]])

        def _residuals_fix_k3(params_fk3: np.ndarray) -> np.ndarray:
            full = np.empty_like(x0)
            full[:8] = params_fk3[:8]
            full[8] = 0.0
            full[9:] = params_fk3[8:]
            return _residuals(full)

        res_stage2 = least_squares(
            _residuals_fix_k3,
            x1_free,
            method="lm",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=8000,
        )
        opt = np.empty_like(x0)
        opt[:8] = res_stage2.x[:8]
        opt[8] = 0.0
        opt[9:] = res_stage2.x[8:]
    else:
        res_stage2 = least_squares(
            _residuals,
            x1,
            method="lm",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=8000,
        )
        opt = res_stage2.x
    fx, fy, cx, cy = (float(opt[i]) for i in range(4))
    dist_coeffs = [float(opt[4 + i]) for i in range(5)]

    per_view_rms: list[float] = []
    sq_err_sum = 0.0
    abs_err_sum = 0.0
    total_pts = 0
    offset = 9
    for uv_obs in img_pts_list:
        rv = opt[offset : offset + 3]
        tv = opt[offset + 3 : offset + 6]
        offset += 6
        uv_hat = project_points_brown_conrady(obj_pts, rv, tv, fx, fy, cx, cy, np.array(dist_coeffs))
        diff = uv_hat - uv_obs
        sq_dists = np.sum(diff * diff, axis=1)
        per_view_rms.append(float(np.sqrt(np.mean(sq_dists))))
        sq_err_sum += float(np.sum(sq_dists))
        abs_err_sum += float(np.sum(np.sqrt(sq_dists)))
        total_pts += int(uv_obs.shape[0])

    # Matches OpenCV calibrateCamera RMS definition: sqrt(mean(du^2 + dv^2))
    rms_reproj_px = float(math.sqrt(sq_err_sum / max(total_pts, 1)))
    mean_reproj_px = float(abs_err_sum / max(total_pts, 1))
    return {
        "backend": "zhang_scipy",
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "dist_coeffs": dist_coeffs,
        "rms_reproj_px": rms_reproj_px,
        "mean_reproj_px": mean_reproj_px,
        "per_view_rms_px": per_view_rms,
        "optimizer_nfev": int(res_stage1.nfev + res_stage2.nfev),
        "optimizer_success": bool(res_stage2.success),
    }


def calibrate_opencv(
    obj_pts: np.ndarray,
    img_pts_list: list[np.ndarray],
    image_size_px: tuple[int, int],
    *,
    fix_k3: bool = False,
) -> dict[str, Any]:
    """Calibrate intrinsics and 5-param distortion using OpenCV `cv2.calibrateCamera`."""
    if cv2 is None:
        raise RuntimeError(f"cv2 is not installed. Install with: {CV2_INSTALL_HINT}")
    if len(img_pts_list) < 3:
        raise ValueError(f"At least 3 distinct chessboard views are required, got {len(img_pts_list)}")

    obj_list = [obj_pts.astype(np.float32) for _ in img_pts_list]
    img_list = [uv.astype(np.float32).reshape(-1, 1, 2) for uv in img_pts_list]
    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rms, k_mat, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_list,
        img_list,
        image_size_px,
        None,
        None,
        flags=flags,
    )
    dist_flat = np.asarray(dist, dtype=np.float64).ravel()
    dist_5 = [float(dist_flat[i]) if i < len(dist_flat) else 0.0 for i in range(5)]

    per_view_rms: list[float] = []
    abs_err_sum = 0.0
    total_pts = 0
    for uv_obs, rv, tv in zip(img_pts_list, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj_pts.astype(np.float64), rv, tv, k_mat, dist)
        diff = proj.reshape(-1, 2) - uv_obs
        sq_dists = np.sum(diff * diff, axis=1)
        per_view_rms.append(float(np.sqrt(np.mean(sq_dists))))
        abs_err_sum += float(np.sum(np.sqrt(sq_dists)))
        total_pts += int(uv_obs.shape[0])

    return {
        "backend": "opencv",
        "fx": float(k_mat[0, 0]),
        "fy": float(k_mat[1, 1]),
        "cx": float(k_mat[0, 2]),
        "cy": float(k_mat[1, 2]),
        "dist_coeffs": dist_5,
        "rms_reproj_px": float(rms),
        "mean_reproj_px": float(abs_err_sum / max(total_pts, 1)),
        "per_view_rms_px": per_view_rms,
    }


def detect_chessboard_corners_cv2(
    images_dir: Path,
    cols: int,
    rows: int,
) -> tuple[list[np.ndarray], tuple[int, int], list[str], list[str]]:
    """Detect and subpixel-refine inner chessboard corners across all images in `images_dir`."""
    if cv2 is None:
        raise RuntimeError(
            "Automatic chessboard corner detection on raw photos requires OpenCV (cv2), "
            "which is not installed in this Python environment.\n"
            f"Install OpenCV with:\n  {CV2_INSTALL_HINT}\n"
            "Alternatively, pass pre-extracted corners via --corners-json <path> to run "
            "the built-in NumPy/SciPy Zhang planar calibration solver without cv2."
        )

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No JPG/PNG/BMP/TIFF images found in {images_dir}")

    pattern_size = (cols, rows)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )

    img_pts_list: list[np.ndarray] = []
    used_images: list[str] = []
    rejected_images: list[str] = []
    expected_size: tuple[int, int] | None = None

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            rejected_images.append(f"{img_path.name} (unreadable)")
            continue
        h, w = img.shape[:2]
        if expected_size is None:
            expected_size = (int(w), int(h))
        elif (int(w), int(h)) != expected_size:
            raise ValueError(
                f"Inconsistent image resolution in {images_dir}: {img_path.name} is {w}x{h}, "
                f"expected {expected_size[0]}x{expected_size[1]} (all calibration photos must share "
                "the exact capture resolution)."
            )

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found = False
        corners = None
        if hasattr(cv2, "findChessboardCornersSB"):
            sb_flags = getattr(cv2, "CALIB_CB_EXHAUSTIVE", 0) | getattr(cv2, "CALIB_CB_ACCURACY", 0)
            found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=sb_flags)
        if not found:
            found, corners = cv2.findChessboardCorners(gray, pattern_size, flags=flags)
            if found and corners is not None:
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        if found and corners is not None and len(corners) == cols * rows:
            img_pts_list.append(corners.reshape(-1, 2).astype(np.float64))
            used_images.append(img_path.name)
        else:
            rejected_images.append(img_path.name)

    if expected_size is None:
        raise ValueError(f"Could not decode any images in {images_dir}")
    if len(img_pts_list) < 3:
        raise ValueError(
            f"Detected chessboard ({cols}x{rows} inner corners) in only {len(img_pts_list)}/"
            f"{len(image_paths)} images; at least 3 valid views (recommended 12-20) are required."
        )
    return img_pts_list, expected_size, used_images, rejected_images


def load_corners_json(
    corners_path: Path,
    cols: int,
    rows: int,
) -> tuple[list[np.ndarray], tuple[int, int], list[str]]:
    """Load pre-extracted inner corners from JSON (`image_size_px`, `views`: [{name, corners}])."""
    data = json.loads(corners_path.read_text(encoding="utf-8"))
    size = data.get("image_size_px")
    if not isinstance(size, list) or len(size) != 2:
        raise ValueError("corners-json must include image_size_px: [width, height]")
    image_size_px = (int(size[0]), int(size[1]))

    views = data.get("views")
    if not isinstance(views, list) or len(views) < 3:
        raise ValueError("corners-json must include at least 3 entries in 'views'")

    expected_n = cols * rows
    img_pts_list: list[np.ndarray] = []
    names: list[str] = []
    for idx, view in enumerate(views):
        pts = np.asarray(view["corners"], dtype=np.float64)
        if pts.shape != (expected_n, 2):
            raise ValueError(
                f"View {idx} corners shape {pts.shape} does not match expected ({expected_n}, 2)"
            )
        img_pts_list.append(pts)
        names.append(str(view.get("name", f"view_{idx:02d}")))
    return img_pts_list, image_size_px, names


def build_calibration_record(
    result: dict[str, Any],
    *,
    image_size_px: tuple[int, int],
    cols: int,
    rows: int,
    square_mm: float,
    used_images: list[str],
    rejected_images: list[str],
    is_self_test: bool = False,
) -> dict[str, Any]:
    """Build canonical camera_intrinsics.json payload with deterministic calibration_id & sha256."""
    width, height = int(image_size_px[0]), int(image_size_px[1])
    fx = round(float(result["fx"]), 6)
    fy = round(float(result["fy"]), 6)
    cx = round(float(result["cx"]), 6)
    cy = round(float(result["cy"]), 6)
    dist_coeffs = [round(float(c), 8) for c in result["dist_coeffs"]]
    rms_reproj_px = round(float(result["rms_reproj_px"]), 6)
    mean_reproj_px = round(float(result["mean_reproj_px"]), 6)
    per_view_rms_px = [round(float(v), 6) for v in result["per_view_rms_px"]]

    chessboard_meta = {
        "inner_cols": int(cols),
        "inner_rows": int(rows),
        "square_cols": int(cols + 1),
        "square_rows": int(rows + 1),
        "square_mm": float(square_mm),
        "reference_sheet": REFERENCE_SHEET,
    }

    hash_payload = {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "dist_coeffs": dist_coeffs,
        "image_size_px": [width, height],
        "rms_reproj_px": rms_reproj_px,
        "chessboard": chessboard_meta,
        "num_images_used": len(used_images),
        "backend": str(result["backend"]),
        "is_self_test": bool(is_self_test),
    }
    canonical_bytes = json.dumps(hash_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    prefix = "selftest" if is_self_test else "camcal"
    calibration_id = f"{prefix}_{width}x{height}_{digest[:12]}"

    fovx_deg = round(math.degrees(2.0 * math.atan(width / (2.0 * fx))), 4)
    fovy_deg = round(math.degrees(2.0 * math.atan(height / (2.0 * fy))), 4)

    return {
        "schema_version": "1.0",
        "calibration_id": calibration_id,
        "sha256": digest,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_self_test": bool(is_self_test),
        "backend": str(result["backend"]),
        "cv2_available": cv2 is not None,
        "image_size_px": [width, height],
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "K": [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        "distortion_model": "brown_conrady_5param_opencv",
        "dist_coeffs": dist_coeffs,
        "distortion_named": {
            "k1": dist_coeffs[0],
            "k2": dist_coeffs[1],
            "p1": dist_coeffs[2],
            "p2": dist_coeffs[3],
            "k3": dist_coeffs[4],
        },
        "fovx_deg_equiv": fovx_deg,
        "fovy_deg_equiv": fovy_deg,
        "rms_reproj_px": rms_reproj_px,
        "mean_reproj_px": mean_reproj_px,
        "per_view_rms_px": per_view_rms_px,
        "chessboard": chessboard_meta,
        "num_images_total": len(used_images) + len(rejected_images),
        "num_images_used": len(used_images),
        "used_images": used_images,
        "rejected_images": rejected_images,
    }


def _generate_synthetic_views(
    obj_pts: np.ndarray,
    image_size_px: tuple[int, int],
    *,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    dist_coeffs: np.ndarray,
    noise_sigma_px: float = 0.03,
    seed: int = 20261128,
) -> tuple[list[np.ndarray], list[str]]:
    """Generate 14 diverse oblique & tilted chessboard views fully inside the image frame."""
    width, height = image_size_px
    rng = np.random.default_rng(seed)
    board_center = np.mean(obj_pts, axis=0)

    # (rx_deg, ry_deg, rz_deg, shift_x_mm, shift_y_mm, depth_z_mm)
    # Poses cover center, edges, and all four corners with oblique tilts so k1..k3 are well-conditioned.
    pose_specs = [
        (0.0, 0.0, 0.0, 0.0, 0.0, 310.0),
        (20.0, -16.0, 6.0, -95.0, -42.0, 320.0),
        (-20.0, 16.0, -6.0, 95.0, 42.0, 320.0),
        (16.0, 22.0, 10.0, -95.0, 42.0, 330.0),
        (-22.0, -18.0, -10.0, 95.0, -42.0, 330.0),
        (28.0, 8.0, -5.0, 0.0, -46.0, 335.0),
        (-26.0, 20.0, 14.0, -85.0, 38.0, 340.0),
        (22.0, -24.0, -14.0, 88.0, -38.0, 335.0),
        (-28.0, -12.0, 18.0, -78.0, -38.0, 345.0),
        (12.0, -20.0, 22.0, 82.0, 40.0, 340.0),
        (-14.0, -24.0, -20.0, -102.0, 6.0, 330.0),
        (24.0, 20.0, -14.0, 102.0, -6.0, 330.0),
        (-16.0, 10.0, 10.0, 0.0, 44.0, 305.0),
        (14.0, -12.0, -12.0, 0.0, -38.0, 295.0),
    ]

    views: list[np.ndarray] = []
    names: list[str] = []
    for idx, (rx, ry, rz, sx, sy, tz) in enumerate(pose_specs):
        rot = Rotation.from_euler("xyz", [rx, ry, rz], degrees=True)
        rvec = rot.as_rotvec()
        # Place board center at (sx, sy, tz) in camera coordinates
        tvec = np.array([sx, sy, tz], dtype=np.float64) - rot.as_matrix() @ board_center
        uv = project_points_brown_conrady(obj_pts, rvec, tvec, fx, fy, cx, cy, dist_coeffs)
        if noise_sigma_px > 0.0:
            uv = uv + rng.normal(0.0, noise_sigma_px, size=uv.shape)
        if np.any(uv[:, 0] < 10.0) or np.any(uv[:, 0] > width - 10.0) or np.any(uv[:, 1] < 10.0) or np.any(uv[:, 1] > height - 10.0):
            raise RuntimeError(f"Synthetic pose {idx} projected outside {width}x{height} image bounds")
        views.append(uv)
        names.append(f"synthetic_view_{idx:02d}")
    return views, names


def run_self_test(
    cols: int,
    rows: int,
    square_mm: float,
    backend: str,
    out_path: Path | None,
) -> dict[str, Any]:
    """Run synthetic multi-view calibration recovery test and validate output JSON schema."""
    image_size_px = (1280, 720)
    gt_fx, gt_fy = 1040.0, 1044.0
    gt_cx, gt_cy = 646.5, 354.0
    gt_dist = np.array([-0.14, 0.085, 0.0012, -0.0009, -0.02], dtype=np.float64)

    obj_pts = make_object_points(cols, rows, square_mm)
    views, names = _generate_synthetic_views(
        obj_pts,
        image_size_px,
        fx=gt_fx,
        fy=gt_fy,
        cx=gt_cx,
        cy=gt_cy,
        dist_coeffs=gt_dist,
        noise_sigma_px=0.03,
    )

    if backend == "cv2" or (backend == "auto" and cv2 is not None):
        result = calibrate_opencv(obj_pts, views, image_size_px)
    else:
        result = calibrate_zhang_scipy(obj_pts, views, image_size_px)

    record = build_calibration_record(
        result,
        image_size_px=image_size_px,
        cols=cols,
        rows=rows,
        square_mm=square_mm,
        used_images=names,
        rejected_images=[],
        is_self_test=True,
    )

    # Validate JSON serialization & required keys
    required_keys = {
        "fx",
        "fy",
        "cx",
        "cy",
        "dist_coeffs",
        "image_size_px",
        "rms_reproj_px",
        "calibration_id",
        "sha256",
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        reloaded = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        with tempfile.TemporaryDirectory(prefix="webar_calib_selftest_") as tmpdir:
            tmp_json = Path(tmpdir) / "camera_intrinsics_selftest.json"
            tmp_json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            reloaded = json.loads(tmp_json.read_text(encoding="utf-8"))

    missing = required_keys - set(reloaded.keys())
    if missing:
        raise AssertionError(f"Missing required JSON keys: {sorted(missing)}")
    if len(reloaded["dist_coeffs"]) != 5 or len(reloaded["image_size_px"]) != 2:
        raise AssertionError("Invalid dist_coeffs or image_size_px shape in output JSON")
    if len(reloaded["sha256"]) != 64:
        raise AssertionError(f"Expected 64-char sha256, got {len(reloaded['sha256'])}")

    # Verify sub-0.1 px RMS and tight intrinsic parameter recovery
    err_fx = abs(reloaded["fx"] - gt_fx)
    err_fy = abs(reloaded["fy"] - gt_fy)
    err_cx = abs(reloaded["cx"] - gt_cx)
    err_cy = abs(reloaded["cy"] - gt_cy)
    err_dist = np.abs(np.array(reloaded["dist_coeffs"], dtype=np.float64) - gt_dist)

    if reloaded["rms_reproj_px"] >= 0.1:
        raise AssertionError(f"Self-test RMS {reloaded['rms_reproj_px']:.6f} px >= 0.1 px")
    if max(err_fx, err_fy, err_cx, err_cy) >= 2.0:
        raise AssertionError(
            f"Intrinsic recovery error too large: dfx={err_fx:.3f}, dfy={err_fy:.3f}, "
            f"dcx={err_cx:.3f}, dcy={err_cy:.3f}"
        )
    if float(np.max(err_dist)) >= 0.05:
        raise AssertionError(f"Distortion recovery error too large: {err_dist.tolist()}")

    summary = {
        "self_test": "PASS",
        "backend": reloaded["backend"],
        "cv2_available": reloaded["cv2_available"],
        "chessboard_squares": [cols + 1, rows + 1],
        "chessboard_inner_corners": [cols, rows],
        "square_mm": square_mm,
        "views": len(views),
        "rms_reproj_px": reloaded["rms_reproj_px"],
        "mean_reproj_px": reloaded["mean_reproj_px"],
        "intrinsic_abs_err_px": {
            "fx": round(err_fx, 4),
            "fy": round(err_fy, 4),
            "cx": round(err_cx, 4),
            "cy": round(err_cy, 4),
        },
        "dist_max_abs_err": round(float(np.max(err_dist)), 6),
        "calibration_id": reloaded["calibration_id"],
        "sha256": reloaded["sha256"],
        "written_to": str(out_path) if out_path is not None else "<validated-in-tempdir>",
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate camera intrinsics and 5-parameter Brown-Conrady distortion from the "
            "printed 8x6 (7x5 inner corners, 20.0 mm) chessboard on calibration_sheet_a4.svg."
        )
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        help="Directory of JPG/PNG photos of the printed chessboard (same resolution).",
    )
    parser.add_argument(
        "--corners-json",
        type=Path,
        help="Optional JSON of pre-extracted inner corners (runs Zhang+SciPy solver without cv2).",
    )
    parser.add_argument(
        "--square-mm",
        type=float,
        default=DEFAULT_SQUARE_MM,
        help=f"Chessboard square side length in mm (default: {DEFAULT_SQUARE_MM}).",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=DEFAULT_INNER_COLS,
        help=f"Chessboard inner corner columns (default: {DEFAULT_INNER_COLS} for 8x6 squares).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=DEFAULT_INNER_ROWS,
        help=f"Chessboard inner corner rows (default: {DEFAULT_INNER_ROWS} for 8x6 squares).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cv2", "zhang"),
        default="auto",
        help="Calibration solver backend (default: auto; uses cv2 if available, else zhang).",
    )
    parser.add_argument(
        "--fix-k3",
        action="store_true",
        help="Fix the 6th-order radial distortion term k3=0 (recommended if board stays near center).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path for camera_intrinsics.json (default: camera_intrinsics.json unless --self-test).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic multi-view calibration recovery test (<0.1 px RMS) and exit.",
    )
    args = parser.parse_args()

    if args.self_test:
        summary = run_self_test(
            cols=args.cols,
            rows=args.rows,
            square_mm=args.square_mm,
            backend=args.backend,
            out_path=args.out,
        )
        print(json.dumps(summary, indent=2))
        return

    if args.images_dir is None and args.corners_json is None:
        parser.error("Provide --images-dir <dir>, --corners-json <path>, or --self-test.")
    if args.images_dir is not None and args.corners_json is not None:
        parser.error("Specify only one of --images-dir or --corners-json.")

    obj_pts = make_object_points(args.cols, args.rows, args.square_mm)
    rejected_images: list[str] = []

    try:
        if args.images_dir is not None:
            img_pts_list, image_size_px, used_images, rejected_images = detect_chessboard_corners_cv2(
                args.images_dir, args.cols, args.rows
            )
        else:
            img_pts_list, image_size_px, used_images = load_corners_json(
                args.corners_json, args.cols, args.rows
            )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    if args.backend == "cv2" or (args.backend == "auto" and cv2 is not None):
        result = calibrate_opencv(obj_pts, img_pts_list, image_size_px, fix_k3=args.fix_k3)
    else:
        result = calibrate_zhang_scipy(obj_pts, img_pts_list, image_size_px, fix_k3=args.fix_k3)

    record = build_calibration_record(
        result,
        image_size_px=image_size_px,
        cols=args.cols,
        rows=args.rows,
        square_mm=args.square_mm,
        used_images=used_images,
        rejected_images=rejected_images,
        is_self_test=False,
    )

    out_path = args.out if args.out is not None else Path("camera_intrinsics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    print(f"Wrote calibrated intrinsics to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
