"""Leak-free pure RGB-D target rack segmentation and SE(2) CAD-template ICP.

Strictly forbids reading hidden simulation ground truth (never reads geom IDs
from ray casts, live site_xpos/xmat, mocap_pos, or tube qpos). Online calls may
only access calibrated camera extrinsics/intrinsics, rendered RGB, scalar depth,
and static CAD local geometry from mj_model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

try:
    from scipy.spatial import cKDTree as _ScipyKDTree
except ImportError:  # pragma: no cover
    _ScipyKDTree = None


class _NumpyKDTree:
    """Zero-dependency NumPy nearest-neighbor fallback when scipy is absent."""

    def __init__(self, pts: np.ndarray) -> None:
        self._pts = np.asarray(pts, dtype=float)

    def query(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q_arr = np.asarray(q, dtype=float)
        if q_arr.ndim == 1:
            d2 = np.sum((self._pts - q_arr[None, :]) ** 2, axis=1)
            idx = int(np.argmin(d2))
            return np.sqrt(d2[idx]), np.int64(idx)
        d_out = np.empty((len(q_arr),), dtype=float)
        i_out = np.empty((len(q_arr),), dtype=np.int64)
        for i0 in range(0, len(q_arr), 256):
            blk = q_arr[i0 : i0 + 256]
            d2 = np.sum((blk[:, None, :] - self._pts[None, :, :]) ** 2, axis=2)
            ii = np.argmin(d2, axis=1)
            d_out[i0 : i0 + len(blk)] = np.sqrt(d2[np.arange(len(blk)), ii])
            i_out[i0 : i0 + len(blk)] = ii
        return d_out, i_out

    def query_ball_point(self, q: np.ndarray, r: float) -> list[list[int]]:
        q_arr = np.asarray(q, dtype=float)
        r2 = float(r) * float(r)
        out: list[list[int]] = []
        for i0 in range(0, len(q_arr), 256):
            blk = q_arr[i0 : i0 + 256]
            d2 = np.sum((blk[:, None, :] - self._pts[None, :, :]) ** 2, axis=2)
            for row in d2:
                out.append(np.nonzero(row <= r2)[0].tolist())
        return out


def _make_kdtree(pts: np.ndarray) -> Any:
    return _ScipyKDTree(pts) if _ScipyKDTree is not None else _NumpyKDTree(pts)

try:
    import cv2 as _cv2
except ImportError:  # pragma: no cover
    _cv2 = None


def _quat_wxyz_to_matrix(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert MuJoCo [w, x, y, z] quaternion to a 3x3 rotation matrix."""
    q = np.asarray(q_wxyz, dtype=float).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=float)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _wrap_angle_diff(a_rad: float, b_rad: float) -> float:
    return float(abs((a_rad - b_rad + np.pi) % (2.0 * np.pi) - np.pi))


@dataclass
class StaticRackCADTemplate:
    """Static CAD surface template expressed in the rack target-site local frame."""

    pts_local: np.ndarray
    normals_local: np.ndarray
    holes_local: np.ndarray
    site_z_world: float = 0.006
    rows: int = 5
    cols: int = 2
    gap: float = 0.036
    _tree: Any = field(default=None, init=False, repr=False, compare=False)

    def get_tree(self) -> Any:
        """Return lazily cached static local KD-tree."""
        if self._tree is None:
            self._tree = _make_kdtree(self.pts_local)
        return self._tree

    @classmethod
    def from_mj_model(
        cls,
        mj_model: Any,
        rack_body_id: int,
        rack_site_id: int,
        spacing: float = 0.006,
        gap: float = 0.036,
        rows: int = 5,
        cols: int = 2,
        site_z_world: float = 0.006,
    ) -> "StaticRackCADTemplate":
        """Build deterministic surface point + normal template from static mj_model only."""
        t_sb = np.asarray(mj_model.site_pos[rack_site_id], dtype=float).reshape(3)
        r_sb = _quat_wxyz_to_matrix(np.asarray(mj_model.site_quat[rack_site_id], dtype=float))

        pts: list[np.ndarray] = []
        norms: list[np.ndarray] = []

        for g in range(int(mj_model.ngeom)):
            if int(mj_model.geom_bodyid[g]) != int(rack_body_id):
                continue
            if not (int(mj_model.geom_contype[g]) or int(mj_model.geom_conaffinity[g])):
                continue
            # MuJoCo mjGEOM_BOX == 6
            if int(mj_model.geom_type[g]) != 6:
                continue

            t_gb = np.asarray(mj_model.geom_pos[g], dtype=float).reshape(3)
            r_gb = _quat_wxyz_to_matrix(np.asarray(mj_model.geom_quat[g], dtype=float))
            sz = np.asarray(mj_model.geom_size[g], dtype=float).reshape(3)

            for axis in range(3):
                a1, a2 = (i for i in range(3) if i != axis)
                n1 = max(2, int(round(2.0 * sz[a1] / spacing)) + 1)
                n2 = max(2, int(round(2.0 * sz[a2] / spacing)) + 1)
                u1 = np.linspace(-sz[a1], sz[a1], n1)
                u2 = np.linspace(-sz[a2], sz[a2], n2)
                g1, g2 = np.meshgrid(u1, u2, indexing="ij")
                g1_flat = g1.ravel()
                g2_flat = g2.ravel()
                m_pts = len(g1_flat)

                for sgn in (-1.0, 1.0):
                    p_geom = np.zeros((m_pts, 3), dtype=float)
                    p_geom[:, axis] = sgn * sz[axis]
                    p_geom[:, a1] = g1_flat
                    p_geom[:, a2] = g2_flat

                    n_geom = np.zeros((m_pts, 3), dtype=float)
                    n_geom[:, axis] = sgn

                    p_body = p_geom @ r_gb.T + t_gb
                    n_body = n_geom @ r_gb.T

                    p_site = (p_body - t_sb) @ r_sb
                    n_site = n_body @ r_sb
                    pts.append(p_site)
                    norms.append(n_site)

        if not pts:
            raise ValueError(f"No collision box geoms found on rack body {rack_body_id}")

        pts_arr = np.vstack(pts)
        norms_arr = np.vstack(norms)
        norm_len = np.linalg.norm(norms_arr, axis=1, keepdims=True)
        norms_arr = norms_arr / np.maximum(norm_len, 1e-12)

        holes_local = np.array(
            [[float(c) * gap, float(r) * gap, 0.0] for r in range(rows) for c in range(cols)],
            dtype=float,
        )
        return cls(
            pts_local=pts_arr,
            normals_local=norms_arr,
            holes_local=holes_local,
            site_z_world=float(site_z_world),
            rows=int(rows),
            cols=int(cols),
            gap=float(gap),
        )


def segment_rack_blue_mask(rgb: np.ndarray, v_min: int = 70) -> np.ndarray:
    """Segment the royal-blue centrifuge racks while rejecting cyan robot covers."""
    arr = np.asarray(rgb, dtype=np.int16)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB array, got {arr.shape}")
    r_ch = arr[:, :, 0]
    g_ch = arr[:, :, 1]
    b_ch = arr[:, :, 2]

    mask = (
        (b_ch >= int(v_min))
        & ((b_ch - r_ch) > 28)
        & ((b_ch - g_ch) > 12)
        & (r_ch < 115)
        & (g_ch < 155)
    )
    mask_u8 = mask.astype(np.uint8) * 255

    if _cv2 is not None:
        k3 = np.ones((3, 3), dtype=np.uint8)
        mask_u8 = _cv2.morphologyEx(mask_u8, _cv2.MORPH_OPEN, k3)
    return mask_u8 > 0


def _connected_components(
    mask: np.ndarray, min_area: int = 40
) -> tuple[np.ndarray, list[tuple[int, int, int, int, int]]]:
    """Return (labels_map, [(comp_id, x0, y0, x1, y1), ...]) for foreground components."""
    mask_u8 = mask.astype(np.uint8)
    h, w = mask_u8.shape
    if _cv2 is not None:
        num_labels, labels, stats, _ = _cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
        comps = []
        for cid in range(1, num_labels):
            area = int(stats[cid, _cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x0 = int(stats[cid, _cv2.CC_STAT_LEFT])
            y0 = int(stats[cid, _cv2.CC_STAT_TOP])
            cw = int(stats[cid, _cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, _cv2.CC_STAT_HEIGHT])
            comps.append((cid, x0, y0, x0 + cw, y0 + ch))
        return labels, comps

    visited = np.zeros_like(mask_u8, dtype=bool)
    labels = np.zeros_like(mask_u8, dtype=np.int32)
    comps: list[tuple[int, int, int, int, int]] = []
    cid = 0
    ys, xs = np.nonzero(mask_u8)
    for y_start, x_start in zip(ys.tolist(), xs.tolist()):
        if visited[y_start, x_start]:
            continue
        cid += 1
        stack = [(y_start, x_start)]
        visited[y_start, x_start] = True
        pixels = []
        while stack:
            cy, cx = stack.pop()
            labels[cy, cx] = cid
            pixels.append((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask_u8[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        if len(pixels) >= min_area:
            py = [p[0] for p in pixels]
            px = [p[1] for p in pixels]
            comps.append((cid, min(px), min(py), max(px) + 1, max(py) + 1))
    return labels, comps


def _split_oversized_cluster(
    pts: np.ndarray, uvs: list[tuple[int, int]], max_rack_span_m: float = 0.235
) -> list[tuple[np.ndarray, list[tuple[int, int]]]]:
    """Split a merged 2-rack cluster without ground-truth using single-rack length."""
    xy = pts[:, :2]
    centered = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    s_proj = centered @ vt[0]
    if s_proj[int(np.argmin(pts[:, 0]))] > 0.0:
        s_proj = -s_proj
    s_min = float(s_proj.min())
    s_max = float(s_proj.max())
    if (s_max - s_min) <= max_rack_span_m:
        return [(pts, uvs)]

    order = np.argsort(s_proj)
    ss = s_proj[order]
    lo = s_min + 0.185
    hi = min(s_min + 0.230, s_max - 0.045)
    best_gap = -1.0
    split_s = s_min + 0.208
    for i in range(len(ss) - 1):
        mid = 0.5 * (ss[i] + ss[i + 1])
        if lo <= mid <= hi:
            gap = float(ss[i + 1] - ss[i])
            if gap > best_gap:
                best_gap = gap
                split_s = float(mid)

    if best_gap < 0.004:
        split_s = s_min + 0.208

    left_mask = s_proj <= split_s
    right_mask = ~left_mask
    out: list[tuple[np.ndarray, list[tuple[int, int]]]] = []
    if int(left_mask.sum()) >= 12:
        l_pts = pts[left_mask]
        l_uv = [uv for uv, keep in zip(uvs, left_mask) if keep]
        out.extend(_split_oversized_cluster(l_pts, l_uv, max_rack_span_m))
    if int(right_mask.sum()) >= 12:
        r_pts = pts[right_mask]
        r_uv = [uv for uv, keep in zip(uvs, right_mask) if keep]
        out.extend(_split_oversized_cluster(r_pts, r_uv, max_rack_span_m))
    return out if out else [(pts, uvs)]


def extract_target_rack_cloud(
    rgb: np.ndarray,
    depth_fn: Callable[[int, int], float | None],
    K: np.ndarray,
    cp: np.ndarray,
    Rc: np.ndarray,
    prior_centroid_xy: np.ndarray | tuple[float, float] | None = None,
    z_band: tuple[float, float] = (0.002, 0.085),
    xy_bounds: tuple[tuple[float, float], tuple[float, float]] = ((-0.48, 0.32), (-0.98, -0.42)),
    stride: int = 2,
    depth_noise_std_m: float = 0.0,
    rng: np.random.Generator | None = None,
    expected_full_pts: float = 1250.0,
) -> dict[str, Any]:
    """Extract target rack 3D point cloud solely from RGB blue mask + scalar depth."""
    k_arr = np.asarray(K, dtype=float).reshape(4)
    fx, fy, cx, cy = k_arr
    cam_p = np.asarray(cp, dtype=float).reshape(3)
    cam_r = np.asarray(Rc, dtype=float).reshape(3, 3)

    blue_mask = segment_rack_blue_mask(rgb)
    _labels, comps = _connected_components(blue_mask, min_area=40)
    h, w = blue_mask.shape

    x_min, x_max = xy_bounds[0]
    y_min, y_max = xy_bounds[1]
    z_min, z_max = z_band

    all_pts: list[np.ndarray] = []
    all_uv: list[tuple[int, int]] = []
    seen_px: set[tuple[int, int]] = set()
    r_gen = rng if rng is not None else np.random.default_rng(0)
    for _cid, x0, y0, x1, y1 in comps:
        for v in range(max(0, y0), min(h, y1), max(1, int(stride))):
            for u in range(max(0, x0), min(w, x1), max(1, int(stride))):
                if not blue_mask[v, u] or (u, v) in seen_px:
                    continue
                seen_px.add((u, v))
                dist = depth_fn(u, v)
                if dist is None or dist <= 0.0 or dist > 10.0:
                    continue
                if depth_noise_std_m > 0.0:
                    dist = float(dist + r_gen.normal(0.0, depth_noise_std_m))
                    if dist <= 0.0:
                        continue
                dv = cam_r @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0], dtype=float)
                dv /= np.linalg.norm(dv)
                p_w = cam_p + dist * dv
                if not (z_min <= p_w[2] <= z_max and x_min <= p_w[0] <= x_max and y_min <= p_w[1] <= y_max):
                    continue
                all_pts.append(p_w)
                all_uv.append((u, v))

    if len(all_pts) < 12:
        return {
            "obs_pts": np.zeros((0, 3), dtype=float),
            "centroid_xy": None,
            "visible_ratio": 0.0,
            "roi_bbox": None,
            "n_clusters": 0,
        }

    # Separate adjacent racks using 24 mm XY radius + physical single-rack span cap (0.235 m).
    pts_arr = np.asarray(all_pts, dtype=float)
    tree_xy = _make_kdtree(pts_arr[:, :2])
    neighbors = tree_xy.query_ball_point(pts_arr[:, :2], r=0.024)
    visited_pt = np.zeros((len(pts_arr),), dtype=bool)
    raw_clusters: list[tuple[np.ndarray, list[tuple[int, int]]]] = []
    for i in range(len(pts_arr)):
        if visited_pt[i]:
            continue
        queue = [i]
        visited_pt[i] = True
        group_idx = []
        while queue:
            cur = queue.pop()
            group_idx.append(cur)
            for nb in neighbors[cur]:
                if not visited_pt[nb]:
                    visited_pt[nb] = True
                    queue.append(nb)
        if len(group_idx) >= 12:
            c_pts = pts_arr[group_idx]
            c_uv = [all_uv[idx] for idx in group_idx]
            raw_clusters.extend(_split_oversized_cluster(c_pts, c_uv))

    big_clusters = [c for c in raw_clusters if len(c[0]) >= 60]
    chosen_pool = big_clusters if big_clusters else raw_clusters
    merged_pts = [c[0] for c in chosen_pool]
    merged_uv = [c[1] for c in chosen_pool]

    if not merged_pts:
        return {
            "obs_pts": np.zeros((0, 3), dtype=float),
            "centroid_xy": None,
            "visible_ratio": 0.0,
            "roi_bbox": None,
            "n_clusters": 0,
        }

    merged_centroids = [pts[:, :2].mean(axis=0) for pts in merged_pts]
    chosen_idx = 0
    if prior_centroid_xy is not None:
        prior_xy = np.asarray(prior_centroid_xy, dtype=float).reshape(2)
        dists_to_prior = [float(np.linalg.norm(c - prior_xy)) for c in merged_centroids]
        best_i = int(np.argmin(dists_to_prior))
        if dists_to_prior[best_i] <= 0.16:
            chosen_idx = best_i
        else:
            left_cands = [i for i, c in enumerate(merged_centroids) if c[0] < -0.02]
            chosen_idx = (
                max(left_cands, key=lambda i: len(merged_pts[i]))
                if left_cands
                else best_i
            )
    else:
        left_cands = [i for i, c in enumerate(merged_centroids) if c[0] < -0.02]
        chosen_idx = (
            max(left_cands, key=lambda i: len(merged_pts[i]))
            if left_cands
            else int(np.argmax([len(p) for p in merged_pts]))
        )

    obs_pts = merged_pts[chosen_idx]
    uvs = merged_uv[chosen_idx]
    if prior_centroid_xy is not None and (float(obs_pts[:, 0].max() - obs_pts[:, 0].min()) > 0.235):
        px, py = float(prior_centroid_xy[0]), float(prior_centroid_xy[1])
        keep = (np.abs(obs_pts[:, 0] - px) <= 0.135) & (np.abs(obs_pts[:, 1] - py) <= 0.11)
        if int(keep.sum()) >= 12:
            obs_pts = obs_pts[keep]
            uvs = [uv for uv, fl in zip(uvs, keep) if fl]

    us = [u for u, _ in uvs]
    vs = [v for _, v in uvs]
    scale = (2.0 / max(1, stride)) ** 2
    visible_ratio = float(min(1.0, (len(obs_pts) / scale) / max(1.0, expected_full_pts)))

    return {
        "obs_pts": obs_pts,
        "centroid_xy": obs_pts[:, :2].mean(axis=0),
        "visible_ratio": round(visible_ratio, 4),
        "roi_bbox": [int(min(us)), int(min(vs)), int(max(us)), int(max(vs))],
        "n_clusters": len(merged_pts),
    }


def _se2_kabsch_step(a_pts: np.ndarray, b_pts: np.ndarray) -> tuple[float, float, float]:
    """Solve exact 2D SE(2) alignment mapping a_pts[:, :2] -> b_pts[:, :2]."""
    a2 = a_pts[:, :2]
    b2 = b_pts[:, :2]
    ca = a2.mean(axis=0)
    cb = b2.mean(axis=0)
    da = a2 - ca
    db = b2 - cb
    s_xx = float(np.sum(da[:, 0] * db[:, 0] + da[:, 1] * db[:, 1]))
    s_xy = float(np.sum(da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0]))
    yaw = float(np.arctan2(s_xy, s_xx)) if (abs(s_xx) + abs(s_xy)) > 1e-12 else 0.0
    c, s = np.cos(yaw), np.sin(yaw)
    tx = float(cb[0] - (c * ca[0] - s * ca[1]))
    ty = float(cb[1] - (s * ca[0] + c * ca[1]))
    return yaw, tx, ty


def _se2_to_matrix(yaw: float, tx: float, ty: float, site_z_world: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    t_mat = np.eye(4, dtype=float)
    t_mat[0, 0] = c
    t_mat[0, 1] = -s
    t_mat[1, 0] = s
    t_mat[1, 1] = c
    t_mat[0, 3] = tx
    t_mat[1, 3] = ty
    t_mat[2, 3] = site_z_world
    return t_mat


def _run_se2_icp_cached(
    obs_pts_w: np.ndarray,
    tmpl_pts: np.ndarray,
    tmpl_tree: Any,
    yaw0: float,
    tx0: float,
    ty0: float,
    site_z_world: float,
    iters: int,
    gate_m: float,
) -> tuple[float, float, float, float]:
    """Run local-frame SE(2) ICP using a single cached CAD KD-tree."""
    yaw, tx, ty = float(yaw0), float(tx0), float(ty0)
    for _ in range(iters):
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        trans = np.array([tx, ty, site_z_world], dtype=float)
        obs_local = (obs_pts_w - trans) @ rot
        dd, ii = tmpl_tree.query(obs_local)
        mask = dd < gate_m
        if int(mask.sum()) < 10:
            return yaw, tx, ty, 1e3
        nyaw, ntx, nty = _se2_kabsch_step(tmpl_pts[ii[mask]], obs_pts_w[mask])
        dyaw = _wrap_angle_diff(nyaw, yaw)
        dxy = max(abs(ntx - tx), abs(nty - ty))
        yaw, tx, ty = nyaw, ntx, nty
        if dxy < 2e-5 and dyaw < 2e-5:
            break

    # Anti-1-hole-shift full-cloud score: mean + P90 residual over ALL observed points!
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    trans = np.array([tx, ty, site_z_world], dtype=float)
    dd_full, _ = tmpl_tree.query((obs_pts_w - trans) @ rot)
    full_score = 0.5 * float(dd_full.mean()) + 0.5 * float(np.percentile(dd_full, 90))
    return yaw, tx, ty, full_score


def register_rack_se2(
    obs_pts_w: np.ndarray,
    cad_template: StaticRackCADTemplate,
    cam_pos_w: np.ndarray,
    site_z_world: float | None = None,
    prior_yaw_rad: float | None = None,
    yaw_search_half_window_deg: float | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Perform SE(2) yaw scan + anti-shift scoring with C2 symmetry resolution."""
    del cam_pos_w  # Kept in API for call-site compatibility.
    obs = np.asarray(obs_pts_w, dtype=float).reshape(-1, 3)
    if len(obs) < 12:
        return {
            "valid": False,
            "best_yaw_rad": None,
            "best_T": np.eye(4, dtype=float),
            "est_holes_w": np.zeros((cad_template.rows * cad_template.cols, 3), dtype=float),
            "pose_candidates": [],
            "res_mm": float("inf"),
            "n_obs": int(len(obs)),
            "n_sol": 0,
            "n_sol_mod180": 0,
            "margin": None,
        }

    z_world = float(cad_template.site_z_world if site_z_world is None else site_z_world)
    tmpl_pts = cad_template.pts_local
    tmpl_tree = cad_template.get_tree()
    ct = tmpl_pts.mean(axis=0)
    # Use bbox midpoint instead of sample mean so camera perspective density does not shift initial xy.
    obs_mid = 0.5 * (obs.min(axis=0) + obs.max(axis=0))

    if prior_yaw_rad is not None and yaw_search_half_window_deg is not None:
        base_deg = float(np.rad2deg(prior_yaw_rad))
        hw = float(yaw_search_half_window_deg)
        yaw_grid = base_deg + np.arange(-hw, hw + 0.1, 10.0)
        n_refine = 4
        refine_iters = 40
    else:
        yaw_grid = np.arange(0.0, 360.0, 10.0)
        n_refine = 8
        refine_iters = 45

    cands: list[tuple[float, float, float, float]] = []
    for yaw_deg in yaw_grid:
        yaw = float(np.deg2rad(yaw_deg))
        c, s = np.cos(yaw), np.sin(yaw)
        tx0 = float(obs_mid[0] - (c * ct[0] - s * ct[1]))
        ty0 = float(obs_mid[1] - (s * ct[0] + c * ct[1]))
        yaw, tx, ty, _ = _run_se2_icp_cached(obs, tmpl_pts, tmpl_tree, yaw, tx0, ty0, z_world, 6, 0.08)
        yaw, tx, ty, _ = _run_se2_icp_cached(obs, tmpl_pts, tmpl_tree, yaw, tx, ty, z_world, 6, 0.04)
        yaw, tx, ty, sc = _run_se2_icp_cached(obs, tmpl_pts, tmpl_tree, yaw, tx, ty, z_world, 12, 0.02)
        cands.append((sc, yaw, tx, ty))
    cands.sort(key=lambda x: x[0])

    refined: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for _, yaw, tx, ty in cands[:n_refine]:
        yaw2, tx2, ty2, sc2 = _run_se2_icp_cached(
            obs, tmpl_pts, tmpl_tree, yaw, tx, ty, z_world, refine_iters, 0.015
        )
        t2 = _se2_to_matrix(yaw2, tx2, ty2, z_world)
        holes2 = cad_template.holes_local @ t2[:3, :3].T + t2[:3, 3]
        refined.append((sc2, yaw2, t2, holes2))
    refined.sort(key=lambda x: x[0])

    uniq: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for sc, yaw, t_mat, h_pts in refined:
        if sc >= 100.0:
            continue
        if all(float(np.max(np.linalg.norm(h_pts - h_exist, axis=1))) > 0.010 for _, _, _, h_exist in uniq):
            uniq.append((sc, yaw, t_mat, h_pts))

    if not uniq:
        sc0, y0, t0, h0 = refined[0]
        uniq = [(sc0, y0, t0, h0)]

    # Count distinct solutions modulo exact 180-deg C2 rack symmetry (reversed 5x2 holes).
    uniq_mod180: list[np.ndarray] = []
    for _, _, _, h_pts in uniq:
        is_new = True
        for h_exist in uniq_mod180:
            diff_direct = float(np.max(np.linalg.norm(h_pts - h_exist, axis=1)))
            diff_rev = float(np.max(np.linalg.norm(h_pts[::-1] - h_exist, axis=1)))
            if min(diff_direct, diff_rev) <= 0.010:
                is_new = False
                break
        if is_new:
            uniq_mod180.append(h_pts)

    best_score = uniq[0][0]
    near_best = [u for u in uniq if u[0] <= best_score * 1.15 + 0.0005]
    if prior_yaw_rad is not None and len(near_best) > 1:
        near_best_sorted = sorted(near_best, key=lambda u: _wrap_angle_diff(u[1], float(prior_yaw_rad)))
        chosen = near_best_sorted[0]
        rest = [u for u in uniq if u is not chosen]
        ordered = [chosen] + rest
    else:
        ordered = uniq

    best_sc, best_yaw, best_t, best_holes = ordered[0]
    # Margin beyond exact C2 symmetry twins
    non_c2_scores = [
        sc
        for sc, _, _, h_pts in uniq
        if min(
            float(np.max(np.linalg.norm(h_pts - best_holes, axis=1))),
            float(np.max(np.linalg.norm(h_pts[::-1] - best_holes, axis=1))),
        )
        > 0.010
    ]
    margin = (
        round(float(min(non_c2_scores) / max(best_sc, 1e-6)), 3)
        if non_c2_scores
        else None
    )

    top_uniq = ordered[: max(1, int(top_k))]
    res_mm_vals = np.array([r * 1000.0 for r, _, _, _ in top_uniq], dtype=float)
    weights = np.exp(-(res_mm_vals - np.min(res_mm_vals)) / 1.5)
    weights /= np.sum(weights)

    pose_candidates = []
    for idx, ((cand_sc, cand_yaw, cand_t, cand_holes), w_prob) in enumerate(zip(top_uniq, weights)):
        pose_candidates.append(
            {
                "rank": idx,
                "res_mm": round(float(cand_sc * 1000.0), 3),
                "yaw_deg": round(float(np.rad2deg(cand_yaw) % 360.0), 2),
                "prob": round(float(w_prob), 4),
                "site_xy": [round(float(cand_t[0, 3]), 6), round(float(cand_t[1, 3]), 6)],
                "holes_w": np.round(cand_holes, 6).tolist(),
            }
        )

    return {
        "valid": True,
        "best_yaw_rad": float(best_yaw),
        "best_T": best_t,
        "est_holes_w": best_holes,
        "pose_candidates": pose_candidates,
        "res_mm": round(float(best_sc * 1000.0), 3),
        "n_obs": int(len(obs)),
        "n_sol": int(len(uniq)),
        "n_sol_mod180": int(len(uniq_mod180)),
        "margin": margin,
    }
