"""Real-time OpenCV Z-depth + tabletop RANSAC + PCA-SE(2) frontend for Intel RealSense.

Unlike MuJoCo Euclidean ray-range / OpenGL (-Z forward, -Y down) cameras,
physical Intel RealSense cameras emit orthogonal pinhole Z-depth in OpenCV
coordinates (+Z forward, +Y down). This module provides:
- Vectorized flying-pixel removal & Z-depth backprojection (no Python pixel loops)
- Tabletop RANSAC plane fitting transforming into a gravity/table-aligned frame
- Distance-invariant CAD footprint visibility ratio
- 2-orientation PCA-initialized SE(2) ICP targeting <50 ms/frame for live WebAR
- Plug-and-play pyrealsense2 wrapper when hardware is attached
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover
    _cv2 = None

from .rgbd_detector import (
    StaticRackCADTemplate,
    _run_se2_icp_cached,
    _se2_to_matrix,
    _split_oversized_cluster,
    _wrap_angle_diff,
)


def build_default_10slot_template(
    rows: int = 5,
    cols: int = 2,
    gap_m: float = 0.036,
    rack_height_m: float = 0.048,
    site_z_world: float = 0.006,
    spacing_m: float = 0.006,
) -> StaticRackCADTemplate:
    """Construct standalone 10-slot CAD surface template without requiring mj_model."""
    holes = np.array(
        [[c * gap_m, r * gap_m, 0.0] for r in range(rows) for c in range(cols)],
        dtype=float,
    )
    # Match centered CAD footprint around 5x2 36 mm hole pitch (~198 x 92 x 48 mm)
    x_min, x_max = -0.026, (cols - 1) * gap_m + 0.026
    y_min, y_max = -0.027, (rows - 1) * gap_m + 0.027
    z_min, z_max = 0.0, rack_height_m

    xs = np.arange(x_min, x_max + 1e-6, spacing_m)
    ys = np.arange(y_min, y_max + 1e-6, spacing_m)
    zs = np.arange(z_min, z_max + 1e-6, spacing_m)

    pts: list[np.ndarray] = []
    norms: list[np.ndarray] = []

    # Top face + side walls
    top_xx, top_yy = np.meshgrid(xs, ys, indexing="ij")
    top_pts = np.stack([top_xx.ravel(), top_yy.ravel(), np.full(top_xx.size, z_max)], axis=1)
    pts.append(top_pts)
    norms.append(np.tile([0.0, 0.0, 1.0], (len(top_pts), 1)))

    for x_wall, nx in ((x_min, -1.0), (x_max, 1.0)):
        wy, wz = np.meshgrid(ys, zs, indexing="ij")
        w_pts = np.stack([np.full(wy.size, x_wall), wy.ravel(), wz.ravel()], axis=1)
        pts.append(w_pts)
        norms.append(np.tile([nx, 0.0, 0.0], (len(w_pts), 1)))

    for y_wall, ny in ((y_min, -1.0), (y_max, 1.0)):
        wx, wz = np.meshgrid(xs, zs, indexing="ij")
        w_pts = np.stack([wx.ravel(), np.full(wx.size, y_wall), wz.ravel()], axis=1)
        pts.append(w_pts)
        norms.append(np.tile([0.0, ny, 0.0], (len(w_pts), 1)))

    return StaticRackCADTemplate(
        pts_local=np.vstack(pts).astype(float),
        normals_local=np.vstack(norms).astype(float),
        holes_local=holes,
        site_z_world=float(site_z_world),
        rows=rows,
        cols=cols,
        gap=gap_m,
    )


def filter_flying_pixels_z(
    depth_m: np.ndarray,
    grad_thresh_m: float = 0.045,
    min_depth_m: float = 0.15,
    max_depth_m: float = 2.50,
) -> np.ndarray:
    """Mask invalid depth ranges and binocular IR flying pixels along steep depth edges."""
    z = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(z) & (z >= float(min_depth_m)) & (z <= float(max_depth_m))
    if z.shape[0] < 3 or z.shape[1] < 3:
        return valid

    padded = np.where(valid, z, np.nan)
    gx = np.abs(padded[:, 2:] - padded[:, :-2])
    gy = np.abs(padded[2:, :] - padded[:-2, :])

    interior_bad = np.zeros_like(valid)
    bad_x = np.isnan(gx[1:-1, :]) | (gx[1:-1, :] > grad_thresh_m)
    bad_y = np.isnan(gy[:, 1:-1]) | (gy[:, 1:-1] > grad_thresh_m)
    interior_bad[1:-1, 1:-1] = bad_x | bad_y
    return valid & (~interior_bad)


def project_world_to_cv_uv(
    pts_w: np.ndarray,
    K_cv: np.ndarray,
    T_world_cam_cv: np.ndarray,
) -> np.ndarray:
    """Project 3D world points into OpenCV pixels (+Z forward, +Y down)."""
    fx, fy, cx, cy = [float(x) for x in np.asarray(K_cv, dtype=float).reshape(4)]
    T_cw = np.linalg.inv(np.asarray(T_world_cam_cv, dtype=float).reshape(4, 4))
    pts = np.asarray(pts_w, dtype=float).reshape(-1, 3)
    pts_c = pts @ T_cw[:3, :3].T + T_cw[:3, 3]
    z = np.maximum(pts_c[:, 2], 1e-5)
    u = cx + fx * (pts_c[:, 0] / z)
    v = cy + fy * (pts_c[:, 1] / z)
    return np.stack([u, v], axis=1)


def backproject_cv_depth_grid(
    depth_m: np.ndarray,
    K_cv: np.ndarray,
    T_world_cam_cv: np.ndarray,
    mask: np.ndarray | None = None,
    stride: int = 2,
    grad_thresh_m: float = 0.045,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized OpenCV pinhole Z-depth backprojection returning (pts_w, uv)."""
    z_img = np.asarray(depth_m, dtype=np.float32)
    h, w = z_img.shape[:2]
    fx, fy, cx, cy = [float(x) for x in np.asarray(K_cv, dtype=float).reshape(4)]
    T_wc = np.asarray(T_world_cam_cv, dtype=float).reshape(4, 4)

    valid = filter_flying_pixels_z(z_img, grad_thresh_m=grad_thresh_m)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)

    st = max(1, int(stride))
    sub_v = np.arange(0, h, st, dtype=np.int32)
    sub_u = np.arange(0, w, st, dtype=np.int32)
    uu, vv = np.meshgrid(sub_u, sub_v)
    sub_valid = valid[vv, uu]
    if not np.any(sub_valid):
        return np.zeros((0, 3), dtype=float), np.zeros((0, 2), dtype=np.int32)

    u_pts = uu[sub_valid].astype(np.float64)
    v_pts = vv[sub_valid].astype(np.float64)
    z_pts = z_img[vv[sub_valid], uu[sub_valid]].astype(np.float64)

    # OpenCV orthogonal Z-depth backprojection (+Z optical axis, +Y down)
    xc = z_pts * (u_pts - cx) / fx
    yc = z_pts * (v_pts - cy) / fy
    pts_c = np.stack([xc, yc, z_pts], axis=1)
    pts_w = pts_c @ T_wc[:3, :3].T + T_wc[:3, 3]
    uv = np.stack([u_pts, v_pts], axis=1).astype(np.int32)
    return pts_w, uv


def fit_table_plane_ransac(
    pts_w: np.ndarray,
    n_iters: int = 40,
    dist_thresh_m: float = 0.005,
    seed: int = 42,
    require_upright: bool = True,
) -> dict[str, Any]:
    """Fit dominant horizontal tabletop plane and return rigid transform to z_table=0."""
    pts = np.asarray(pts_w, dtype=float).reshape(-1, 3)
    if len(pts) < 30:
        return {
            "valid": False,
            "normal": np.array([0.0, 0.0, 1.0]),
            "d": 0.0,
            "T_table_world": np.eye(4, dtype=float),
            "inlier_ratio": 0.0,
        }

    # Subsample for speed
    if len(pts) > 2500:
        step = max(1, len(pts) // 2500)
        pts_sub = pts[::step]
    else:
        pts_sub = pts

    def _run_ransac(enforce_upright: bool) -> tuple[int, np.ndarray, float]:
        rng = np.random.default_rng(seed)
        n_pts = len(pts_sub)
        b_cnt = -1
        b_n = np.array([0.0, 0.0, 1.0], dtype=float)
        b_d = 0.0
        for _ in range(n_iters):
            idx = rng.choice(n_pts, size=3, replace=False)
            p0, p1, p2 = pts_sub[idx[0]], pts_sub[idx[1]], pts_sub[idx[2]]
            n = np.cross(p1 - p0, p2 - p0)
            norm_n = float(np.linalg.norm(n))
            if norm_n < 1e-6:
                continue
            n /= norm_n
            if enforce_upright:
                if n[2] < 0.0:
                    n = -n
                # Tabletop must stay roughly upright (within ~25 deg of world +Z)
                if n[2] < 0.90:
                    continue
            elif float(np.dot(n, pts_sub.mean(axis=0))) > 0.0:
                n = -n
            d = -float(np.dot(n, p0))
            dists = np.abs(pts_sub @ n + d)
            count = int(np.sum(dists <= dist_thresh_m))
            if count > b_cnt:
                b_cnt = count
                b_n = n
                b_d = d
        return b_cnt, b_n, b_d

    n_pts = len(pts_sub)
    best_count, best_normal, best_d = _run_ransac(enforce_upright=require_upright)
    if best_count < max(20, int(0.10 * n_pts)) and require_upright:
        # Fallback for unaligned raw RealSense camera frames
        best_count, best_normal, best_d = _run_ransac(enforce_upright=False)

    if best_count < max(20, int(0.10 * n_pts)):
        return {
            "valid": False,
            "normal": np.array([0.0, 0.0, 1.0]),
            "d": 0.0,
            "T_table_world": np.eye(4, dtype=float),
            "inlier_ratio": 0.0,
        }

    # Least-squares plane refinement over inliers
    inliers = pts_sub[np.abs(pts_sub @ best_normal + best_d) <= dist_thresh_m]
    mean_p = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - mean_p, full_matrices=False)
    n_ref = vt[-1]
    if float(np.dot(n_ref, best_normal)) < 0.0:
        n_ref = -n_ref
    d_ref = -float(np.dot(n_ref, mean_p))

    # Build rotation aligning n_ref -> [0, 0, 1] while preserving orthogonal X heading
    z_axis = n_ref / max(1e-12, float(np.linalg.norm(n_ref)))
    x_cand = np.array([1.0, 0.0, 0.0], dtype=float)
    if abs(float(np.dot(x_cand, z_axis))) > 0.90:
        x_cand = np.array([0.0, 1.0, 0.0], dtype=float)
    x_cand = x_cand - float(np.dot(x_cand, z_axis)) * z_axis
    x_axis = x_cand / max(1e-12, float(np.linalg.norm(x_cand)))
    y_axis = np.cross(z_axis, x_axis)
    R_tw = np.vstack([x_axis, y_axis, z_axis])  # maps world vec -> table vec

    # Shift plane height onto z_table = 0 using mean_p as height anchor
    T_tw = np.eye(4, dtype=float)
    T_tw[:3, :3] = R_tw
    T_tw[2, 3] = -float((R_tw @ mean_p)[2])

    return {
        "valid": True,
        "normal": n_ref,
        "d": d_ref,
        "T_table_world": T_tw,
        "inlier_ratio": float(len(inliers) / max(1, len(pts_sub))),
    }


def segment_rack_hsv_mask(rgb: np.ndarray) -> np.ndarray:
    """Illumination-tolerant HSV royal-blue rack mask (OpenCV SIMD with NumPy fallback)."""
    raw = np.asarray(rgb)
    if _cv2 is not None and raw.dtype == np.uint8 and raw.ndim == 3 and raw.shape[2] == 3:
        hsv = _cv2.cvtColor(raw, _cv2.COLOR_RGB2HSV)
        in_hsv = _cv2.inRange(hsv, np.array([97, 76, 46], dtype=np.uint8), np.array([125, 255, 255], dtype=np.uint8)) > 0
        b_gt_r = _cv2.subtract(raw[:, :, 2], raw[:, :, 0]) > 20
        return in_hsv & b_gt_r

    arr = np.asarray(raw, dtype=np.float32) / 255.0
    c_max = arr.max(axis=2)
    c_min = arr.min(axis=2)
    delta = c_max - c_min
    sat = np.where(c_max > 1e-6, delta / np.maximum(c_max, 1e-6), 0.0)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Compute Hue in degrees [0, 360) for blue lobe (delta > 0, c_max == b)
    hue = np.zeros_like(c_max)
    b_dom = (delta > 1e-4) & (c_max == b)
    hue[b_dom] = 60.0 * (((r[b_dom] - g[b_dom]) / delta[b_dom]) + 4.0)
    g_dom = (delta > 1e-4) & (c_max == g)
    hue[g_dom] = 60.0 * (((b[g_dom] - r[g_dom]) / delta[g_dom]) + 2.0)
    hue = np.mod(hue, 360.0)

    # Royal-blue rack hue ~ 195-248 deg, moderate saturation & value (excludes cyan cover & shadows)
    mask = (hue >= 195.0) & (hue <= 250.0) & (sat >= 0.30) & (c_max >= 0.18) & (b > r + 0.08)
    return mask


def compute_template_footprint_visibility(
    obs_pts_w: np.ndarray,
    best_T: np.ndarray,
    cad_template: StaticRackCADTemplate,
    grid_rows: int = 5,
    grid_cols: int = 2,
) -> float:
    """Distance- & resolution-invariant visibility ratio from occupied CAD footprint cells."""
    obs = np.asarray(obs_pts_w, dtype=float).reshape(-1, 3)
    if len(obs) < 10:
        return 0.0
    T_inv = np.linalg.inv(np.asarray(best_T, dtype=float).reshape(4, 4))
    obs_local = obs @ T_inv[:3, :3].T + T_inv[:3, 3]
    holes = cad_template.holes_local
    x_lo = float(holes[:, 0].min()) - 0.020
    x_hi = float(holes[:, 0].max()) + 0.020
    y_lo = float(holes[:, 1].min()) - 0.020
    y_hi = float(holes[:, 1].max()) + 0.020

    in_box = (
        (obs_local[:, 0] >= x_lo)
        & (obs_local[:, 0] <= x_hi)
        & (obs_local[:, 1] >= y_lo)
        & (obs_local[:, 1] <= y_hi)
    )
    if not np.any(in_box):
        return 0.0
    pts_b = obs_local[in_box]
    col_idx = np.clip(
        ((pts_b[:, 0] - x_lo) / max(1e-6, x_hi - x_lo) * grid_cols).astype(int),
        0,
        grid_cols - 1,
    )
    row_idx = np.clip(
        ((pts_b[:, 1] - y_lo) / max(1e-6, y_hi - y_lo) * grid_rows).astype(int),
        0,
        grid_rows - 1,
    )
    covered = len(set(zip(row_idx.tolist(), col_idx.tolist())))
    return round(float(covered / float(grid_rows * grid_cols)), 4)


def fast_register_points_se2(
    obs_pts_w: np.ndarray,
    cad_template: StaticRackCADTemplate,
    site_z_world: float | None = None,
    prior_yaw_rad: float | None = None,
    yaw_search_half_window_deg: float | None = None,
) -> dict[str, Any]:
    """Fast 2D-PCA-initialized SE(2) CAD registration (<15 ms on CPU with SciPy)."""
    obs = np.asarray(obs_pts_w, dtype=float).reshape(-1, 3)
    if len(obs) < 12:
        return {
            "valid": False,
            "best_yaw_rad": None,
            "best_T": np.eye(4, dtype=float),
            "est_holes_w": np.zeros((cad_template.rows * cad_template.cols, 3), dtype=float),
            "res_mm": float("inf"),
            "n_obs": int(len(obs)),
            "visible_ratio": 0.0,
            "n_sol_mod180": 0,
        }

    z_world = float(cad_template.site_z_world if site_z_world is None else site_z_world)
    tmpl_pts = cad_template.pts_local
    tmpl_tree = cad_template.get_tree()
    max_icp = 450
    if len(obs) > max_icp:
        step = max(1, len(obs) // max_icp)
        obs_icp = obs[::step]
    else:
        obs_icp = obs
    ct = tmpl_pts.mean(axis=0)
    obs_mid = 0.5 * (obs_icp.min(axis=0) + obs_icp.max(axis=0))
    obs_mean = obs_icp.mean(axis=0)

    # Extract 2D PCA major axis angle of template & observed rack
    dt = tmpl_pts[:, :2] - tmpl_pts[:, :2].mean(axis=0)
    _, _, vt_t = np.linalg.svd(dt, full_matrices=False)
    tmpl_axis_rad = float(math.atan2(vt_t[0, 1], vt_t[0, 0]))

    do = obs_icp[:, :2] - obs_mean[:2]
    _, _, vt_o = np.linalg.svd(do, full_matrices=False)
    obs_axis_rad = float(math.atan2(vt_o[0, 1], vt_o[0, 0]))

    base_yaw = obs_axis_rad - tmpl_axis_rad
    cand_yaws: list[float] = []
    for k in (0.0, math.pi):
        for off_deg in (-6.0, 0.0, 6.0):
            y_cand = base_yaw + k + math.radians(off_deg)
            if prior_yaw_rad is not None and yaw_search_half_window_deg is not None:
                if _wrap_angle_diff(y_cand, float(prior_yaw_rad)) > math.radians(float(yaw_search_half_window_deg) + 12.0):
                    continue
            cand_yaws.append(y_cand)
    if prior_yaw_rad is not None:
        cand_yaws.append(float(prior_yaw_rad))
    if not cand_yaws:
        cand_yaws = [base_yaw, base_yaw + math.pi]

    refined: list[tuple[float, float, float, float]] = []
    for yaw0 in cand_yaws:
        c, s = math.cos(yaw0), math.sin(yaw0)
        tx0 = float(obs_mid[0] - (c * ct[0] - s * ct[1]))
        ty0 = float(obs_mid[1] - (s * ct[0] + c * ct[1]))
        y1, tx1, ty1, sc1 = _run_se2_icp_cached(obs_icp, tmpl_pts, tmpl_tree, yaw0, tx0, ty0, z_world, 6, 0.06)
        refined.append((sc1, y1, tx1, ty1))

    # Refine only top candidate headings + mean/minor-axis escapes if partial side-wall shifted midpoint
    refined.sort(key=lambda item: item[0])
    top_coarse = refined[: min(4, len(refined))]
    if top_coarse[0][0] > 0.0025 or len(obs_icp) < 320:
        best_y = top_coarse[0][1]
        c_b, s_b = math.cos(best_y), math.sin(best_y)
        minor_vec = np.array([-s_b, c_b], dtype=float)
        for anc in (obs_mean[:2], obs_mid[:2] + 0.015 * minor_vec, obs_mid[:2] - 0.015 * minor_vec):
            tx_a = float(anc[0] - (c_b * ct[0] - s_b * ct[1]))
            ty_a = float(anc[1] - (s_b * ct[0] + c_b * ct[1]))
            top_coarse.append((top_coarse[0][0], best_y, tx_a, ty_a))

    fine_refined: list[tuple[float, float, float, float]] = []
    for _, y1, tx1, ty1 in top_coarse:
        y2, tx2, ty2, sc2 = _run_se2_icp_cached(obs_icp, tmpl_pts, tmpl_tree, y1, tx1, ty1, z_world, 25, 0.025)
        fine_refined.append((sc2, y2, tx2, ty2))
    refined = fine_refined

    refined.sort(key=lambda item: item[0])
    best_sc = refined[0][0]
    near = [r for r in refined if r[0] <= best_sc * 1.15 + 0.0005]
    distinct_mod180: list[float] = []
    for _, y_sol, _, _ in near:
        if all(_wrap_angle_diff(y_sol, d_y) > math.radians(10.0) and abs(_wrap_angle_diff(y_sol, d_y) - math.pi) > math.radians(10.0) for d_y in distinct_mod180):
            distinct_mod180.append(y_sol)
    if prior_yaw_rad is not None and len(near) > 1:
        near.sort(key=lambda r: _wrap_angle_diff(r[1], float(prior_yaw_rad)))
    chosen_sc, chosen_yaw, chosen_tx, chosen_ty = near[0]

    best_t = _se2_to_matrix(chosen_yaw, chosen_tx, chosen_ty, z_world)
    est_holes = cad_template.holes_local @ best_t[:3, :3].T + best_t[:3, 3]
    vis_ratio = compute_template_footprint_visibility(obs, best_t, cad_template)

    return {
        "valid": bool(chosen_sc < 1.0),
        "best_yaw_rad": float(chosen_yaw),
        "best_T": best_t,
        "est_holes_w": est_holes,
        "res_mm": round(float(chosen_sc * 1000.0), 3),
        "n_obs": int(len(obs)),
        "visible_ratio": vis_ratio,
        "n_sol_mod180": max(1, len(distinct_mod180)),
    }


def _cluster_xy_points_uv(
    pts_table: np.ndarray,
    uv_kept: list[tuple[int, int]],
    eps_m: float = 0.024,
    min_pts: int = 12,
) -> list[tuple[np.ndarray, list[tuple[int, int]]]]:
    """Group 2D XY foreground points within eps_m using O(N) spatial hashing (or cKDTree)."""
    n = len(pts_table)
    if n < min_pts:
        return []
    xy = pts_table[:, :2]
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(xy)
        adj = tree.query_ball_tree(tree, r=float(eps_m))
        visited = [False] * n
        clusters: list[tuple[np.ndarray, list[tuple[int, int]]]] = []
        for i in range(n):
            if visited[i]:
                continue
            comp: list[int] = []
            queue = [i]
            visited[i] = True
            while queue:
                cur = queue.pop()
                comp.append(cur)
                for nb in adj[cur]:
                    if not visited[nb]:
                        visited[nb] = True
                        queue.append(nb)
            if len(comp) >= min_pts:
                comp.sort()
                clusters.append((pts_table[comp], [uv_kept[k] for k in comp]))
        return clusters
    except Exception:
        # O(N) 2D spatial grid clustering fallback without SciPy
        cell_coords = np.floor(xy / float(eps_m)).astype(np.int64)
        buckets: dict[tuple[int, int], list[int]] = {}
        for idx_pt, (gx, gy) in enumerate(cell_coords.tolist()):
            buckets.setdefault((gx, gy), []).append(idx_pt)
        visited_cells: set[tuple[int, int]] = set()
        clusters = []
        for cell in list(buckets.keys()):
            if cell in visited_cells:
                continue
            comp_pts: list[int] = []
            stack = [cell]
            visited_cells.add(cell)
            while stack:
                cx, cy = stack.pop()
                comp_pts.extend(buckets[(cx, cy)])
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nb_cell = (cx + dx, cy + dy)
                        if nb_cell in buckets and nb_cell not in visited_cells:
                            visited_cells.add(nb_cell)
                            stack.append(nb_cell)
            if len(comp_pts) >= min_pts:
                comp_pts.sort()
                clusters.append((pts_table[comp_pts], [uv_kept[k] for k in comp_pts]))
        return clusters


def register_rack_cv_rgbd(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    K_cv: np.ndarray,
    T_world_cam_cv: np.ndarray,
    cad_template: StaticRackCADTemplate,
    prior_centroid_xy: np.ndarray | None = None,
    prior_yaw_rad: float | None = None,
    use_table_ransac: bool = True,
    cached_plane: dict[str, Any] | None = None,
    stride: int = 2,
) -> dict[str, Any]:
    """End-to-end pure RGB-D RealSense pipeline (<35 ms/frame):
    flying-pixel filter -> HSV segmentation -> OpenCV Z-depth backprojection ->
    optional/cached tabletop RANSAC -> PCA cluster splitting -> fast SE(2) ICP.
    """
    t0 = time.perf_counter()
    blue_mask = segment_rack_hsv_mask(rgb)

    if cached_plane is not None:
        plane = cached_plane
    elif use_table_ransac:
        pts_scene, _ = backproject_cv_depth_grid(depth_m, K_cv, T_world_cam_cv, mask=None, stride=max(6, stride * 3))
        plane = fit_table_plane_ransac(pts_scene)
    else:
        plane = {"valid": False, "T_table_world": np.eye(4, dtype=float), "inlier_ratio": 0.0}

    T_tw = plane["T_table_world"]
    T_wt = np.linalg.inv(T_tw)

    if int(np.count_nonzero(blue_mask)) < 12:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "valid": False,
            "obs_pts_w": np.zeros((0, 3), dtype=float),
            "est_holes_w": np.zeros((cad_template.rows * cad_template.cols, 3), dtype=float),
            "best_T": np.eye(4, dtype=float),
            "visible_ratio": 0.0,
            "res_mm": float("inf"),
            "elapsed_ms": round(elapsed_ms, 2),
            "table_ransac_valid": bool(plane["valid"]),
            "table_inlier_ratio": round(float(plane["inlier_ratio"]), 4),
            "plane_cache": plane,
        }

    pts_blue_w, uv_blue = backproject_cv_depth_grid(depth_m, K_cv, T_world_cam_cv, mask=blue_mask, stride=stride)
    if len(pts_blue_w) < 12:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "valid": False,
            "obs_pts_w": np.zeros((0, 3), dtype=float),
            "est_holes_w": np.zeros((cad_template.rows * cad_template.cols, 3), dtype=float),
            "best_T": np.eye(4, dtype=float),
            "visible_ratio": 0.0,
            "res_mm": float("inf"),
            "elapsed_ms": round(elapsed_ms, 2),
            "table_ransac_valid": bool(plane["valid"]),
            "table_inlier_ratio": round(float(plane["inlier_ratio"]), 4),
            "plane_cache": plane,
        }

    # Filter height above estimated tabletop (removes tilted floor/extrinsic offsets)
    pts_table = pts_blue_w @ T_tw[:3, :3].T + T_tw[:3, 3]
    z_keep = (pts_table[:, 2] >= 0.002) & (pts_table[:, 2] <= 0.090)
    pts_table = pts_table[z_keep]
    uv_kept = [tuple(int(v) for v in uv_blue[i]) for i, ok in enumerate(z_keep) if ok]

    if len(pts_table) < 12:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "valid": False,
            "obs_pts_w": np.zeros((0, 3), dtype=float),
            "est_holes_w": np.zeros((cad_template.rows * cad_template.cols, 3), dtype=float),
            "best_T": np.eye(4, dtype=float),
            "visible_ratio": 0.0,
            "res_mm": float("inf"),
            "elapsed_ms": round(elapsed_ms, 2),
            "table_ransac_valid": bool(plane["valid"]),
            "table_inlier_ratio": round(float(plane["inlier_ratio"]), 4),
            "plane_cache": plane,
        }

    # Connected-component XY clustering rejects blue clutter, then splits adjacent racks
    raw_comps = _cluster_xy_points_uv(pts_table, uv_kept, eps_m=0.024, min_pts=12)
    clusters: list[tuple[np.ndarray, list[tuple[int, int]]]] = []
    for c_pts, c_uv in raw_comps:
        clusters.extend(_split_oversized_cluster(c_pts, c_uv, max_rack_span_m=0.235))
    if not clusters:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "valid": False,
            "obs_pts_w": np.zeros((0, 3), dtype=float),
            "est_holes_w": np.zeros((cad_template.rows * cad_template.cols, 3), dtype=float),
            "best_T": np.eye(4, dtype=float),
            "visible_ratio": 0.0,
            "res_mm": float("inf"),
            "elapsed_ms": round(elapsed_ms, 2),
            "table_ransac_valid": bool(plane["valid"]),
            "table_inlier_ratio": round(float(plane["inlier_ratio"]), 4),
            "plane_cache": plane,
        }

    if prior_centroid_xy is not None:
        px, py = [float(v) for v in np.asarray(prior_centroid_xy, dtype=float).reshape(2)]
        p_t = (T_tw @ np.array([px, py, float(cad_template.site_z_world), 1.0], dtype=float))[:2]
        chosen_pts, _ = min(clusters, key=lambda c: float(np.linalg.norm(c[0][:, :2].mean(axis=0) - p_t)))
    else:
        chosen_pts, _ = max(clusters, key=lambda c: len(c[0]))

    prior_yaw_table = (
        float(prior_yaw_rad) + math.atan2(T_tw[1, 0], T_tw[0, 0])
        if prior_yaw_rad is not None
        else None
    )
    reg_table = fast_register_points_se2(
        chosen_pts,
        cad_template,
        site_z_world=float(cad_template.site_z_world),
        prior_yaw_rad=prior_yaw_table,
        yaw_search_half_window_deg=35.0 if prior_yaw_table is not None else None,
    )

    T_world = T_wt @ reg_table["best_T"]
    holes_w = cad_template.holes_local @ T_world[:3, :3].T + T_world[:3, 3]
    obs_w = chosen_pts @ T_wt[:3, :3].T + T_wt[:3, 3]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "valid": bool(reg_table["valid"]),
        "obs_pts_w": obs_w,
        "est_holes_w": holes_w,
        "best_T": T_world,
        "best_yaw_rad": float(math.atan2(T_world[1, 0], T_world[0, 0])),
        "visible_ratio": float(reg_table["visible_ratio"]),
        "res_mm": float(reg_table["res_mm"]),
        "n_obs": int(len(obs_w)),
        "elapsed_ms": round(elapsed_ms, 2),
        "table_ransac_valid": bool(plane["valid"]),
        "table_inlier_ratio": round(float(plane["inlier_ratio"]), 4),
        "plane_cache": plane,
    }


class RealSenseCapture:
    """Plug-and-play Intel RealSense RGB-D reader (gracefully unavailable when unplugged)."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._pipeline = None
        self._align = None
        self._depth_scale = 0.001
        self._K_cv: np.ndarray | None = None

    @staticmethod
    def probe_device() -> tuple[bool, str]:
        try:
            import pyrealsense2 as rs  # type: ignore[import-not-found]
        except ImportError as exc:
            return False, f"pyrealsense2 not installed: {exc}"
        try:
            ctx = rs.context()
            devs = ctx.query_devices()
            if len(devs) == 0:
                return False, "No Intel RealSense USB device connected"
            name = devs[0].get_info(rs.camera_info.name)
            serial = devs[0].get_info(rs.camera_info.serial_number)
            return True, f"{name} (S/N {serial})"
        except Exception as exc:  # pragma: no cover
            return False, f"RealSense probe error: {exc}"

    def start(self) -> bool:
        ok, _ = self.probe_device()
        if not ok:
            return False
        import pyrealsense2 as rs  # type: ignore[import-not-found]

        if self._pipeline is not None:
            self.stop()
        try:
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
            cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            profile = pipe.start(cfg)
            self._depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
            self._align = rs.align(rs.stream.color)
            intr = (
                profile.get_stream(rs.stream.color)
                .as_video_stream_profile()
                .get_intrinsics()
            )
            self._K_cv = np.array([intr.fx, intr.fy, intr.ppx, intr.ppy], dtype=float)
            self._pipeline = pipe
            return True
        except Exception:  # pragma: no cover
            self.stop()
            return False

    def read(self, timeout_ms: int = 1000) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if self._pipeline is None or self._align is None or self._K_cv is None:
            return None
        frames = self._pipeline.wait_for_frames(timeout_ms)
        aligned = self._align.process(frames)
        c_frame = aligned.get_color_frame()
        d_frame = aligned.get_depth_frame()
        if not c_frame or not d_frame:
            return None
        rgb = np.asanyarray(c_frame.get_data()).astype(np.uint8)
        depth_m = np.asanyarray(d_frame.get_data()).astype(np.float32) * self._depth_scale
        return rgb, depth_m, self._K_cv.copy()

    def stop(self) -> None:
        pipe = self._pipeline
        self._pipeline = None
        self._align = None
        self._K_cv = None
        if pipe is not None:
            try:
                pipe.stop()
            except Exception:
                pass


def _is_realsense_v4l2_name(name: str) -> bool:
    return "realsense" in str(name).lower()


class AuxCameraCapture:
    """Plug-and-play USB UVC auxiliary webcam reader skipping RealSense V4L2 nodes."""

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._cap = None
        self._first_frame: np.ndarray | None = None
        self.device_index: int = -1
        self.device_name: str = "No auxiliary USB webcam connected"

    @staticmethod
    def _list_candidate_nodes(v4l_root: Path = Path("/sys/class/video4linux")) -> list[tuple[int, str]]:
        if not v4l_root.is_dir():
            return []
        candidates: list[tuple[int, str]] = []
        for entry in v4l_root.glob("video*"):
            suffix = entry.name.removeprefix("video")
            if not suffix.isdigit():
                continue
            idx = int(suffix)
            try:
                raw_name = (entry / "name").read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                raw_name = f"video{idx}"
            if _is_realsense_v4l2_name(raw_name):
                continue
            index_file = entry / "index"
            if index_file.is_file():
                try:
                    if index_file.read_text(encoding="utf-8", errors="ignore").strip() != "0":
                        continue
                except Exception:
                    pass
            candidates.append((idx, raw_name))
        candidates.sort(key=lambda item: item[0])
        return candidates

    @staticmethod
    def discover_device(width: int = 640, height: int = 480, fps: int = 30) -> tuple[bool, int, str]:
        _ = (width, height, fps)
        if _cv2 is None:
            return False, -1, "OpenCV not available"
        candidates = AuxCameraCapture._list_candidate_nodes()
        if not candidates:
            return False, -1, "No auxiliary USB webcam connected"
        idx, raw_name = candidates[0]
        short_name = raw_name.split(":")[0].strip() or f"USB Cam {idx}"
        return True, idx, f"{short_name} (/dev/video{idx})"

    def start(self) -> bool:
        if self._cap is not None:
            self.stop()
        if _cv2 is None:
            self.device_index = -1
            self.device_name = "OpenCV not available"
            return False
        candidates = self._list_candidate_nodes()
        if not candidates:
            self.device_index = -1
            self.device_name = "No auxiliary USB webcam connected"
            return False

        backend = getattr(_cv2, "CAP_V4L2", _cv2.CAP_ANY)
        for idx, raw_name in candidates:
            cap = _cv2.VideoCapture(idx, backend)
            keep_open = False
            try:
                if not cap.isOpened():
                    continue
                cap.set(_cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(_cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(_cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(_cv2.CAP_PROP_FPS, self.fps)
                ok_read, frame = cap.read()
                if not ok_read or frame is None or getattr(frame, "ndim", 0) != 3:
                    cap.set(_cv2.CAP_PROP_FOURCC, _cv2.VideoWriter_fourcc(*"MJPG"))
                    ok_read, frame = cap.read()
                if ok_read and frame is not None and frame.ndim == 3:
                    short_name = raw_name.split(":")[0].strip() or f"USB Cam {idx}"
                    self._cap = cap
                    self._first_frame = frame.astype(np.uint8, copy=False)
                    self.device_index = idx
                    self.device_name = f"{short_name} (/dev/video{idx})"
                    keep_open = True
                    return True
            except Exception:  # pragma: no cover
                pass
            finally:
                if not keep_open:
                    try:
                        cap.release()
                    except Exception:
                        pass
        self.device_index = -1
        self.device_name = "No auxiliary USB webcam connected"
        return False

    def read(self) -> np.ndarray | None:
        if self._first_frame is not None:
            first = self._first_frame
            self._first_frame = None
            return first
        if self._cap is None:
            return None
        try:
            ok_read, frame = self._cap.read()
            if ok_read and frame is not None and frame.ndim == 3:
                return frame.astype(np.uint8, copy=False)
        except Exception:
            return None
        return None

    def stop(self) -> None:
        cap = self._cap
        self._cap = None
        self._first_frame = None
        self.device_index = -1
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
