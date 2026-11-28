#!/usr/bin/env python3
"""Reproducible physical tabletop calibration analysis and figure generator.

Analyzes the real oblique-camera calibration dataset collected for Section 5
of the Springer Virtual Reality manuscript, producing:
  1. Structured JSON statistical report (`calibration_analysis_report.json`)
  2. Publication-ready Markdown summary (`CALIBRATION_SUMMARY.md`)
  3. Publication-grade 3-panel vector PDF (`fig_physical_calibration.pdf`)
     and 220-DPI QA PNG (`fig_physical_calibration_qa.png`).

Run with:
  MPLCONFIGDIR=/tmp/mplconfig third_party/.venv_autobio/bin/python \
      paper/revision_20261126/tools/analyze_camera_calibration.py
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
import numpy as np
from scipy import stats

try:
    import cv2

    CV2_AVAILABLE = True
except Exception:  # pragma: no cover - optional only if cv2 absent
    cv2 = None  # type: ignore[assignment]
    CV2_AVAILABLE = False


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = REPO_ROOT / "experiments" / "route_a_validation" / "camera_oblique_real"
DEFAULT_TRIALS_PATH = DEFAULT_DATA_DIR / "camera_oblique_trials.jsonl"
DEFAULT_FAILED_PATH = DEFAULT_DATA_DIR / "camera_oblique_failed_attempts.jsonl"
DEFAULT_INTRINSICS_PATH = DEFAULT_DATA_DIR / "camera_intrinsics.json"
DEFAULT_SMOKE_PATH = DEFAULT_DATA_DIR / "camera_oblique_smoke5.jsonl"
DEFAULT_CALIB_IMGS_DIR = DEFAULT_DATA_DIR / "calib_imgs"
DEFAULT_OUT_JSON = DEFAULT_DATA_DIR / "calibration_analysis_report.json"
DEFAULT_OUT_MD = DEFAULT_DATA_DIR / "CALIBRATION_SUMMARY.md"
DEFAULT_OUT_PDF = REPO_ROOT / "paper" / "revision_20261126" / "figures" / "fig_physical_calibration.pdf"
DEFAULT_OUT_PNG = DEFAULT_DATA_DIR / "fig_physical_calibration_qa.png"

CLIFF_MM = 2.5
LOW_PNP_PX = 2.0
TUBE_RADIUS_MM = 14.0
DEFAULT_SEED = 20261128
DEFAULT_N_BOOT = 10000

# World ArUco centers (mm) on calibration_sheet_a4.svg relative to Tube Base (0, 0, 0).
BOARD_MARKER_CENTERS: dict[int, tuple[float, float]] = {
    0: (-33.0, 28.0),
    1: (33.0, 28.0),
    2: (33.0, -28.0),
    3: (-33.0, -28.0),
}
MARKER_HALF_MM = 12.0

TARGET_RINGS_MM = (70.0, 82.0, 95.0, 107.0, 115.0)
EXPECTED_SESSIONS = ("s1", "s2")
EXPECTED_ELEV_TAGS = ("low", "mid", "high")
EXPECTED_DIST_TAGS = ("near", "far")
EXPECTED_OFF_TAGS = ("off0", "off9y")


def sha256_file(path: Path) -> str | None:
    """Return hex SHA-256 of a file, or None if missing."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON records from disk."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if raw:
            rows.append(json.loads(raw))
    return rows


def parse_view_tag(view_tag: str) -> dict[str, Any]:
    """Parse canonical `<session>_<elev>_<dist>_<offset>` tag into factors."""
    parts = view_tag.strip().split("_")
    if len(parts) != 4:
        raise ValueError(f"Unexpected view_tag format: {view_tag!r}")
    sess, elev_band, dist_band, off_tag = parts
    return {
        "session": sess,
        "session_num": 1 if sess == "s1" else 2,
        "elev_tag": elev_band,
        "dist_tag": dist_band,
        "dist_nominal_cm": 40.0 if dist_band == "near" else 60.0,
        "offset_tag": off_tag,
        "offset_mm": 0.0 if off_tag == "off0" else 9.0,
    }


def enrich_row(row: dict[str, Any], raw_index: int) -> dict[str, Any]:
    """Attach parsed design factors, continuous geometry, and paired errors."""
    meta = parse_view_tag(row["view_tag"])
    cam_w = row["pose"]["camera_world_mm"]
    dist_cm = math.sqrt(float(cam_w[0]) ** 2 + float(cam_w[1]) ** 2 + float(cam_w[2]) ** 2) / 10.0
    h_true = float(row["h_true_mm"])
    planar_mm = float(row["planar_mm"])
    cylinder_mm = float(row["cylinder_mm"])
    elev_deg = float(row["elev_deg"])
    pnp_rms = float(row["pnp_reproj_err_px"])
    holdout_info = row.get("holdout_marker") or {}
    holdout_rms = float(holdout_info["rms_px"]) if "rms_px" in holdout_info else float("nan")

    if elev_deg < 29.0:
        elev_band = "low"
    elif elev_deg <= 43.0:
        elev_band = "mid"
    else:
        elev_band = "high"

    e_planar = planar_mm - h_true
    e_cylinder = cylinder_mm - h_true
    return {
        **row,
        "_raw_index": raw_index,
        "_session": meta["session"],
        "_session_num": meta["session_num"],
        "_session_2": 1.0 if meta["session_num"] == 2 else 0.0,
        "_elev_tag": meta["elev_tag"],
        "_elev_band": elev_band,
        "_dist_tag": meta["dist_tag"],
        "_dist_nominal_cm": meta["dist_nominal_cm"],
        "_dist_cm": dist_cm,
        "_offset_tag": meta["offset_tag"],
        "_offset_mm": meta["offset_mm"],
        "_offset_9mm": 1.0 if meta["offset_mm"] > 0.0 else 0.0,
        "_h_true_mm": h_true,
        "_elev_deg": elev_deg,
        "_pnp_rms_px": pnp_rms,
        "_holdout_rms_px": holdout_rms,
        "_e_planar_mm": e_planar,
        "_e_cylinder_mm": e_cylinder,
        "_abs_e_planar_mm": abs(e_planar),
        "_abs_e_cylinder_mm": abs(e_cylinder),
        "_d_c_mm": abs(e_planar) - abs(e_cylinder),
    }


def construct_balanced_dataset(
    raw_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Retain the last (corrected) measurement per `(view_tag, h_true_mm)` cell.

    Returns `(balanced_rows, superseded_log, superseded_counts_by_tag)`.
    """
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        key = (str(row["view_tag"]), int(round(float(row["h_true_mm"]))))
        grouped[key].append(row)

    balanced: list[dict[str, Any]] = []
    superseded_log: list[dict[str, Any]] = []
    superseded_by_tag: Counter[str] = Counter()

    for key in sorted(grouped.keys()):
        items = grouped[key]
        timestamps = [str(item["timestamp"]) for item in items]
        if timestamps != sorted(timestamps):
            items = sorted(items, key=lambda r: (str(r["timestamp"]), int(r["_raw_index"])))
        retained = items[-1]
        balanced.append(retained)
        for old in items[:-1]:
            superseded_by_tag[str(old["view_tag"])] += 1
            superseded_log.append(
                {
                    "raw_index": int(old["_raw_index"]),
                    "timestamp": old["timestamp"],
                    "capture_id": old["capture_id"],
                    "view_tag": old["view_tag"],
                    "h_true_mm": float(old["_h_true_mm"]),
                    "planar_mm": float(old["planar_mm"]),
                    "cylinder_mm": float(old["cylinder_mm"]),
                    "e_planar_mm": round(float(old["_e_planar_mm"]), 4),
                    "e_cylinder_mm": round(float(old["_e_cylinder_mm"]), 4),
                    "pnp_reproj_err_px": float(old["_pnp_rms_px"]),
                    "holdout_rms_px": round(float(old["_holdout_rms_px"]), 4),
                    "superseded_by_capture_id": retained["capture_id"],
                    "superseded_by_timestamp": retained["timestamp"],
                    "retained_planar_mm": float(retained["planar_mm"]),
                    "retained_cylinder_mm": float(retained["cylinder_mm"]),
                }
            )

    # Sort balanced rows by original chronological capture order for clarity.
    balanced.sort(key=lambda r: int(r["_raw_index"]))
    superseded_log.sort(key=lambda r: int(r["raw_index"]))

    # Assert exact pre-specified 2 x 3 x 2 x 2 x 5 = 120 balanced design.
    expected_tags = {
        f"{s}_{e}_{d}_{o}"
        for s in EXPECTED_SESSIONS
        for e in EXPECTED_ELEV_TAGS
        for d in EXPECTED_DIST_TAGS
        for o in EXPECTED_OFF_TAGS
    }
    observed_tags = {str(r["view_tag"]) for r in balanced}
    if len(balanced) != 120 or observed_tags != expected_tags:
        raise RuntimeError(
            f"Balanced design check failed: n={len(balanced)}, "
            f"missing_tags={sorted(expected_tags - observed_tags)}, "
            f"extra_tags={sorted(observed_tags - expected_tags)}"
        )

    return balanced, superseded_log, dict(sorted(superseded_by_tag.items()))


def bootstrap_mean_ci95(
    values: np.ndarray,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> list[float]:
    """95% percentile bootstrap CI of the sample mean with fixed seed."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def summarize_estimator(
    errors: np.ndarray,
    pnp_rms: np.ndarray,
    holdout_rms: np.ndarray,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Compute full Section 5 estimator error and tail summary."""
    err = np.asarray(errors, dtype=np.float64)
    abs_err = np.abs(err)
    n = int(err.size)
    low_pnp_mask = np.isfinite(pnp_rms) & (pnp_rms <= LOW_PNP_PX)
    low_hold_mask = np.isfinite(holdout_rms) & (holdout_rms <= LOW_PNP_PX)
    low_pnp_n = int(np.sum(low_pnp_mask))
    low_hold_n = int(np.sum(low_hold_mask))
    low_pnp_gt = int(np.sum(low_pnp_mask & (abs_err > CLIFF_MM)))
    low_hold_gt = int(np.sum(low_hold_mask & (abs_err > CLIFF_MM)))
    count_gt = int(np.sum(abs_err > CLIFF_MM))
    return {
        "n": n,
        "bias_mm": float(np.mean(err)),
        "sd_signed_mm": float(np.std(err, ddof=1)) if n > 1 else 0.0,
        "mae_mm": float(np.mean(abs_err)),
        "mae_ci95_mm": bootstrap_mean_ci95(abs_err, seed=seed, n_boot=n_boot),
        "rmse_mm": float(np.sqrt(np.mean(err**2))),
        "median_abs_err_mm": float(np.median(abs_err)),
        "p95_abs_err_mm": float(np.percentile(abs_err, 95)),
        "max_abs_err_mm": float(np.max(abs_err)),
        "count_gt_2p5mm": count_gt,
        "rate_gt_2p5mm": float(count_gt / n) if n else float("nan"),
        "low_pnp_n": low_pnp_n,
        "low_pnp_gt_2p5mm": low_pnp_gt,
        "low_pnp_gt_2p5mm_rate": float(low_pnp_gt / low_pnp_n) if low_pnp_n else None,
        "low_holdout_n": low_hold_n,
        "low_holdout_gt_2p5mm": low_hold_gt,
        "low_holdout_gt_2p5mm_rate": float(low_hold_gt / low_hold_n) if low_hold_n else None,
    }


def summarize_paired(
    e_planar: np.ndarray,
    e_cylinder: np.ndarray,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Compute paired difference `d_c = |e_planar| - |e_cylinder|` statistics."""
    d = np.abs(e_planar) - np.abs(e_cylinder)
    n = int(d.size)
    ties = int(np.sum(np.isclose(d, 0.0, atol=1e-12)))
    cyl_better = int(np.sum(d > 1e-12))
    planar_better = int(np.sum(d < -1e-12))

    if n > 1 and np.any(np.abs(d) > 1e-12):
        w_res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        w_stat = float(w_res.statistic)
        w_p = float(w_res.pvalue)
    else:
        w_stat, w_p = 0.0, 1.0

    if n > 1 and float(np.std(d, ddof=1)) > 0.0:
        t_res = stats.ttest_1samp(d, popmean=0.0, alternative="two-sided")
        t_stat = float(t_res.statistic)
        t_p = float(t_res.pvalue)
    else:
        t_stat, t_p = 0.0, 1.0

    return {
        "n": n,
        "mean_mm": float(np.mean(d)),
        "ci95_mm": bootstrap_mean_ci95(d, seed=seed, n_boot=n_boot),
        "median_mm": float(np.median(d)),
        "sd_mm": float(np.std(d, ddof=1)) if n > 1 else 0.0,
        "wilcoxon_W": w_stat,
        "wilcoxon_p": w_p,
        "paired_t": t_stat,
        "paired_t_p": t_p,
        "cyl_better": cyl_better,
        "planar_better": planar_better,
        "ties": ties,
    }


def station_key(row: dict[str, Any]) -> str:
    """Camera-station identifier `(session, elevation_band, distance_band)`.

    The camera is placed once per station; both fixture offsets and all five
    target rings (10 clicks in the balanced design) share that camera pose
    neighbourhood, so clicks within a station are not independent.
    """
    return f"{row['_session']}_{row['_elev_tag']}_{row['_dist_tag']}"


def exact_sign_flip_p(values: np.ndarray, max_exact: int = 20) -> dict[str, Any]:
    """Two-sided sign-flip permutation p for H0: mean = 0 (exact if k <= max_exact)."""
    arr = np.asarray(values, dtype=np.float64)
    k = int(arr.size)
    if k == 0:
        return {"k": 0, "n_flips": 0, "p_two_sided": float("nan"), "exact": True}
    obs = abs(float(np.mean(arr)))
    if k <= max_exact:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=k)), dtype=np.float64)
        exact = True
    else:  # pragma: no cover - not reached for the 12-station design
        rng = np.random.default_rng(DEFAULT_SEED)
        signs = rng.choice((1.0, -1.0), size=(200_000, k))
        exact = False
    flip_means = np.abs(signs @ arr) / k
    n_extreme = int(np.sum(flip_means >= obs - 1e-12))
    return {
        "k": k,
        "n_flips": int(signs.shape[0]),
        "n_as_or_more_extreme": n_extreme,
        "p_two_sided": float(n_extreme / signs.shape[0]),
        "exact": exact,
    }


def summarize_station_clusters(
    rows: list[dict[str, Any]],
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Cluster-level analysis of `d_c` with the camera station as the independent unit."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[station_key(r)].append(r)

    stations: list[dict[str, Any]] = []
    for key in sorted(groups.keys()):
        items = groups[key]
        d = np.array([abs(r["_e_planar_mm"]) - abs(r["_e_cylinder_mm"]) for r in items], dtype=np.float64)
        stations.append(
            {
                "station": key,
                "session": items[0]["_session"],
                "elev_tag": items[0]["_elev_tag"],
                "dist_tag": items[0]["_dist_tag"],
                "n_clicks": int(len(items)),
                "mean_elev_deg": float(np.mean([r["_elev_deg"] for r in items])),
                "mean_dist_cm": float(np.mean([r["_dist_cm"] for r in items])),
                "planar_mae_mm": float(np.mean([abs(r["_e_planar_mm"]) for r in items])),
                "cylinder_mae_mm": float(np.mean([abs(r["_e_cylinder_mm"]) for r in items])),
                "mean_d_c_mm": float(np.mean(d)),
            }
        )

    d_station = np.array([s["mean_d_c_mm"] for s in stations], dtype=np.float64)
    k = int(d_station.size)
    out: dict[str, Any] = {
        "unit": "camera station (session x elevation_band x distance_band)",
        "n_stations": k,
        "clicks_per_station": sorted({s["n_clicks"] for s in stations}),
        "mean_d_station_mm": float(np.mean(d_station)) if k else float("nan"),
        "median_d_station_mm": float(np.median(d_station)) if k else float("nan"),
        "sd_d_station_mm": float(np.std(d_station, ddof=1)) if k > 1 else 0.0,
        "ci95_bootstrap_stations_mm": bootstrap_mean_ci95(d_station, seed=seed, n_boot=n_boot),
        "sign_flip": exact_sign_flip_p(d_station),
        "stations_cyl_better": int(np.sum(d_station > 1e-12)),
        "stations_planar_better": int(np.sum(d_station < -1e-12)),
        "stations": stations,
    }
    if k > 1 and float(np.std(d_station, ddof=1)) > 0.0:
        t_res = stats.ttest_1samp(d_station, popmean=0.0, alternative="two-sided")
        out["station_t"] = float(t_res.statistic)
        out["station_t_p"] = float(t_res.pvalue)
        w_res = stats.wilcoxon(d_station, zero_method="wilcox", alternative="two-sided")
        out["station_wilcoxon_W"] = float(w_res.statistic)
        out["station_wilcoxon_p"] = float(w_res.pvalue)
    by_session: dict[str, Any] = {}
    for sess in EXPECTED_SESSIONS:
        vals = np.array([s["mean_d_c_mm"] for s in stations if s["session"] == sess], dtype=np.float64)
        if vals.size:
            by_session[sess] = {
                "n_stations": int(vals.size),
                "mean_d_station_mm": float(np.mean(vals)),
                "stations_cyl_better": int(np.sum(vals > 1e-12)),
                "sign_flip": exact_sign_flip_p(vals),
            }
    out["by_session"] = by_session
    return out


def fit_ols(y: np.ndarray, x_cols: list[tuple[str, np.ndarray]]) -> dict[str, Any]:
    """Ordinary least squares with classical SE, t, two-sided p, R^2, adj R^2."""
    n = int(y.size)
    names = [name for name, _ in x_cols]
    X = np.column_stack([col for _, col in x_cols]).astype(np.float64)
    p = X.shape[1]
    df_resid = n - p
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    resid = y - yhat
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    s2 = sse / df_resid if df_resid > 0 else float("nan")
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    t_vals = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_resid) if df_resid > 0 else np.full_like(beta, np.nan)
    r2 = 1.0 - (sse / sst) if sst > 0 else float("nan")
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid if df_resid > 0 and sst > 0 else float("nan")
    df_model = p - 1
    msr = (sst - sse) / df_model if df_model > 0 else float("nan")
    f_stat = msr / s2 if (df_model > 0 and df_resid > 0 and s2 > 0) else float("nan")
    f_p = float(stats.f.sf(f_stat, df_model, df_resid)) if np.isfinite(f_stat) else float("nan")

    terms = {}
    for nm, b, s, tv, pv in zip(names, beta, se, t_vals, p_vals):
        terms[nm] = {
            "coef": float(b),
            "se": float(s),
            "t": float(tv),
            "p": float(pv),
        }

    return {
        "formula": "d_c ~ " + " + ".join(names),
        "n": n,
        "df_model": int(df_model),
        "df_resid": int(df_resid),
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "residual_sd_mm": float(math.sqrt(s2)) if np.isfinite(s2) else float("nan"),
        "f_stat": float(f_stat),
        "f_p": float(f_p),
        "terms": terms,
    }


def _corr_pair(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(x) & np.isfinite(y)
    xm, ym = x[mask], y[mask]
    if xm.size < 3 or np.allclose(xm, xm[0]) or np.allclose(ym, ym[0]):
        return {"n": int(xm.size), "spearman_r": None, "spearman_p": None, "pearson_r": None, "pearson_p": None}
    sr = stats.spearmanr(xm, ym)
    pr = stats.pearsonr(xm, ym)
    return {
        "n": int(xm.size),
        "spearman_r": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "pearson_r": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
    }


def _dist_summary(vals: np.ndarray) -> dict[str, Any]:
    v = vals[np.isfinite(vals)]
    n = int(v.size)
    if n == 0:
        return {"n": 0}
    le2 = int(np.sum(v <= LOW_PNP_PX))
    return {
        "n": n,
        "mean": float(np.mean(v)),
        "sd": float(np.std(v, ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "count_le_2px": le2,
        "rate_le_2px": float(le2 / n),
    }


def summarize_rq2(
    e_planar: np.ndarray,
    e_cylinder: np.ndarray,
    pnp_rms: np.ndarray,
    holdout_rms: np.ndarray,
    offset_9mm: np.ndarray | None = None,
) -> dict[str, Any]:
    """RQ2 analysis: PnP / held-out marker RMS vs. height error."""
    abs_p = np.abs(e_planar)
    abs_c = np.abs(e_cylinder)
    low_pnp = np.isfinite(pnp_rms) & (pnp_rms <= LOW_PNP_PX)
    low_hold = np.isfinite(holdout_rms) & (holdout_rms <= LOW_PNP_PX)

    out: dict[str, Any] = {
        "pnp_reproj_err_px": _dist_summary(pnp_rms),
        "holdout_rms_px": _dist_summary(holdout_rms),
        "correlations": {
            "holdout_rms_vs_abs_cyl": _corr_pair(holdout_rms, abs_c),
            "holdout_rms_vs_abs_planar": _corr_pair(holdout_rms, abs_p),
            "pnp_rms_vs_abs_cyl": _corr_pair(pnp_rms, abs_c),
            "pnp_rms_vs_abs_planar": _corr_pair(pnp_rms, abs_p),
        },
        "danger_zone": {
            "pnp_le_2px_n": int(np.sum(low_pnp)),
            "pnp_le_2px_cyl_gt_2p5mm": int(np.sum(low_pnp & (abs_c > CLIFF_MM))),
            "pnp_le_2px_planar_gt_2p5mm": int(np.sum(low_pnp & (abs_p > CLIFF_MM))),
            "holdout_le_2px_n": int(np.sum(low_hold)),
            "holdout_le_2px_cyl_gt_2p5mm": int(np.sum(low_hold & (abs_c > CLIFF_MM))),
            "holdout_le_2px_planar_gt_2p5mm": int(np.sum(low_hold & (abs_p > CLIFF_MM))),
            "holdout_le_2px_cyl_rate": (
                float(np.sum(low_hold & (abs_c > CLIFF_MM)) / np.sum(low_hold))
                if np.sum(low_hold) > 0
                else None
            ),
            "holdout_le_2px_planar_rate": (
                float(np.sum(low_hold & (abs_p > CLIFF_MM)) / np.sum(low_hold))
                if np.sum(low_hold) > 0
                else None
            ),
        },
    }
    if offset_9mm is not None and offset_9mm.size == abs_c.size:
        by_off = {}
        for label, val in (("nominal_0mm", 0.0), ("shifted_9mm", 1.0)):
            m = offset_9mm == val
            lh = low_hold & m
            lp = low_pnp & m
            by_off[label] = {
                "n": int(np.sum(m)),
                "pnp_le_2px_n": int(np.sum(lp)),
                "pnp_le_2px_cyl_gt_2p5mm": int(np.sum(lp & (abs_c > CLIFF_MM))),
                "pnp_le_2px_planar_gt_2p5mm": int(np.sum(lp & (abs_p > CLIFF_MM))),
                "holdout_le_2px_n": int(np.sum(lh)),
                "holdout_le_2px_cyl_gt_2p5mm": int(np.sum(lh & (abs_c > CLIFF_MM))),
                "holdout_le_2px_planar_gt_2p5mm": int(np.sum(lh & (abs_p > CLIFF_MM))),
            }
        out["danger_zone_by_offset"] = by_off
    return out


def run_battery(
    rows: list[dict[str, Any]],
    *,
    include_ols: bool = False,
    include_station: bool = False,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Run the full Section 5 statistical battery on a list of enriched rows."""
    ep = np.array([r["_e_planar_mm"] for r in rows], dtype=np.float64)
    ec = np.array([r["_e_cylinder_mm"] for r in rows], dtype=np.float64)
    pnp = np.array([r["_pnp_rms_px"] for r in rows], dtype=np.float64)
    hold = np.array([r["_holdout_rms_px"] for r in rows], dtype=np.float64)
    off9 = np.array([r["_offset_9mm"] for r in rows], dtype=np.float64)

    result: dict[str, Any] = {
        "n": int(len(rows)),
        "planar": summarize_estimator(ep, pnp, hold, seed=seed, n_boot=n_boot),
        "cylinder": summarize_estimator(ec, pnp, hold, seed=seed, n_boot=n_boot),
        "paired": summarize_paired(ep, ec, seed=seed, n_boot=n_boot),
        "rq2": summarize_rq2(ep, ec, pnp, hold, offset_9mm=off9),
    }

    if include_station:
        result["station_cluster"] = summarize_station_clusters(rows, seed=seed, n_boot=n_boot)

    if include_ols:
        d = np.abs(ep) - np.abs(ec)
        ones = np.ones(len(rows), dtype=np.float64)
        elev = np.array([r["_elev_deg"] for r in rows], dtype=np.float64)
        dist_cm = np.array([r["_dist_cm"] for r in rows], dtype=np.float64)
        dist_nom = np.array([r["_dist_nominal_cm"] for r in rows], dtype=np.float64)
        h_true = np.array([r["_h_true_mm"] for r in rows], dtype=np.float64)
        sess2 = np.array([r["_session_2"] for r in rows], dtype=np.float64)
        result["ols_fixed_effects"] = fit_ols(
            d,
            [
                ("intercept", ones),
                ("elev_deg", elev),
                ("dist_cm", dist_cm),
                ("offset_9mm", off9),
                ("h_true_mm", h_true),
                ("session_2", sess2),
            ],
        )
        result["ols_fixed_effects_nominal_dist"] = fit_ols(
            d,
            [
                ("intercept", ones),
                ("elev_deg", elev),
                ("dist_nominal_cm", dist_nom),
                ("offset_9mm", off9),
                ("h_true_mm", h_true),
                ("session_2", sess2),
            ],
        )

    return result


def run_all_subsets(
    rows: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Run the identical statistical battery across every pre-specified stratum."""
    def _filter(pred: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        sub = [r for r in rows if pred(r)]
        return run_battery(sub, include_ols=False, seed=seed, n_boot=n_boot)

    return {
        "by_offset": {
            "nominal_0mm": _filter(lambda r: r["_offset_tag"] == "off0"),
            "shifted_9mm": _filter(lambda r: r["_offset_tag"] == "off9y"),
        },
        "by_elevation_band": {
            "low_lt29": _filter(lambda r: r["_elev_deg"] < 29.0),
            "mid_29_43": _filter(lambda r: 29.0 <= r["_elev_deg"] <= 43.0),
            "high_gt43": _filter(lambda r: r["_elev_deg"] > 43.0),
        },
        "by_distance": {
            "near": _filter(lambda r: r["_dist_tag"] == "near"),
            "far": _filter(lambda r: r["_dist_tag"] == "far"),
        },
        "by_session": {
            "session_1": _filter(lambda r: r["_session"] == "s1"),
            "session_2": _filter(lambda r: r["_session"] == "s2"),
        },
        "by_target_ring": {
            f"ring_{int(h)}mm": _filter(lambda r, hh=h: int(round(r["_h_true_mm"])) == int(hh))
            for h in TARGET_RINGS_MM
        },
        "nominal_0mm_elev_ge30": _filter(
            lambda r: r["_offset_tag"] == "off0" and r["_elev_deg"] >= 30.0
        ),
        "by_elevation_x_offset": {
            f"{band}_{off}": _filter(
                lambda r, b=band, o=off: r["_elev_band"] == b and r["_offset_tag"] == o
            )
            for band in ("low", "mid", "high")
            for off in ("off0", "off9y")
        },
    }


def _marker_world_corners(mid: int) -> np.ndarray:
    cx, cy = BOARD_MARKER_CENTERS[mid]
    h = MARKER_HALF_MM
    return np.array(
        [
            [cx - h, cy + h, 0.0],
            [cx + h, cy + h, 0.0],
            [cx + h, cy - h, 0.0],
            [cx - h, cy - h, 0.0],
        ],
        dtype=np.float64,
    )


def _project_click_ray(
    R: np.ndarray,
    t_mm: np.ndarray,
    d_cam: np.ndarray,
    tube_radius_mm: float = TUBE_RADIUS_MM,
) -> tuple[float, float, bool]:
    """Exact Python mirror of `projectClickToTubeHeight` in `aruco_pnp.js`."""
    C = -R.T @ t_mm.reshape(3)
    dw = R.T @ d_cam.reshape(3)
    a = float(dw[0] * dw[0] + dw[1] * dw[1])
    if a < 1e-10:
        return float("nan"), float("nan"), False
    s_axis = -float(C[0] * dw[0] + C[1] * dw[1]) / a
    z_axis = float(C[2] + s_axis * dw[2])

    b = 2.0 * float(C[0] * dw[0] + C[1] * dw[1])
    c = float(C[0] * C[0] + C[1] * C[1] - tube_radius_mm * tube_radius_mm)
    disc = b * b - 4.0 * a * c
    z_cyl = z_axis
    hit = False
    if disc >= 0.0:
        s_cyl = (-b - math.sqrt(disc)) / (2.0 * a)
        if s_cyl > 0.0:
            z_cyl = float(C[2] + s_cyl * dw[2])
            hit = True
    return z_axis, z_cyl, hit


def run_opencv_undistortion_sensitivity(
    balanced_rows: list[dict[str, Any]],
    intrinsics: dict[str, Any],
    calib_imgs_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    """Honest offline comparison: online browser pinhole vs. OpenCV undistortion."""
    # Step 1: Verify Python ray projection reproduces logged online browser estimates.
    max_diff_p = 0.0
    max_diff_c = 0.0
    for r in balanced_rows:
        R = np.asarray(r["pose"]["R"], dtype=np.float64)
        t = np.asarray(r["pose"]["t_mm"], dtype=np.float64)
        K_on = r["pose"]["K"]
        u, v = r["click_px"]
        d_cam = np.array([(u - K_on["cx"]) / K_on["fx"], (v - K_on["cy"]) / K_on["fy"], 1.0])
        zp, zc, _ = _project_click_ray(R, t, d_cam)
        max_diff_p = max(max_diff_p, abs(zp - float(r["planar_mm"])))
        max_diff_c = max(max_diff_c, abs(zc - float(r["cylinder_mm"])))

    out: dict[str, Any] = {
        "cv2_available": CV2_AVAILABLE,
        "online_raycast_replay_verification": {
            "max_abs_diff_planar_mm": round(max_diff_p, 6),
            "max_abs_diff_cylinder_mm": round(max_diff_c, 6),
            "exact_within_rounding_0p01mm": bool(max_diff_p <= 0.01 and max_diff_c <= 0.01),
        },
        "variants": {},
    }
    if not CV2_AVAILABLE:
        return out

    K_cal = np.asarray(intrinsics["K"], dtype=np.float64)
    dist5 = np.asarray(intrinsics["dist_coeffs"], dtype=np.float64)
    dist2_trunc = np.array([dist5[0], dist5[1], 0.0, 0.0, 0.0], dtype=np.float64)
    dist0 = np.zeros(5, dtype=np.float64)

    # Also refit a constrained 2-param radial model (k1, k2 only, no k3 or p1/p2)
    # on the saved chessboard images to avoid high-order k3 edge extrapolation.
    refit_meta: dict[str, Any] | None = None
    K_2p_refit: np.ndarray | None = None
    dist_2p_refit: np.ndarray | None = None
    if calib_imgs_dir.is_dir():
        img_paths = sorted(calib_imgs_dir.glob("*.jpg"))
        objp = np.zeros((7 * 5, 3), np.float32)
        objp[:, :2] = np.mgrid[0:7, 0:5].T.reshape(-1, 2) * 20.0
        objpoints: list[np.ndarray] = []
        imgpoints: list[np.ndarray] = []
        img_shape: tuple[int, int] | None = None
        for p in img_paths:
            gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            img_shape = (gray.shape[1], gray.shape[0])
            ret, corners = cv2.findChessboardCornersSB(gray, (7, 5), None)
            if not ret:
                ret, corners = cv2.findChessboardCorners(gray, (7, 5), None)
                if ret:
                    criteria = (
                        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                        30,
                        0.001,
                    )
                    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            if ret:
                objpoints.append(objp)
                imgpoints.append(corners)
        if objpoints and img_shape is not None:
            rms2, K_2p, d2, _, _ = cv2.calibrateCamera(
                objpoints,
                imgpoints,
                img_shape,
                None,
                None,
                flags=cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST,
            )
            K_2p_refit = K_2p
            dist_2p_refit = d2.ravel()
            refit_meta = {
                "images_used": len(objpoints),
                "rms_reproj_px": float(rms2),
                "fx": float(K_2p[0, 0]),
                "fy": float(K_2p[1, 1]),
                "cx": float(K_2p[0, 2]),
                "cy": float(K_2p[1, 2]),
                "dist_coeffs": [float(v) for v in dist_2p_refit],
            }
            out["opencv_2param_chessboard_refit"] = refit_meta

    def _eval_cv(
        K_mat: np.ndarray,
        dist_vec: np.ndarray,
        description: str,
    ) -> dict[str, Any]:
        recomputed: list[dict[str, Any]] = []
        for r in balanced_rows:
            obj_all, img_all = [], []
            obj_fit, img_fit = [], []
            m3_obj, m3_img = None, None
            for m in r["markers"]:
                wc = _marker_world_corners(int(m["id"]))
                ic = np.asarray(m["corners"], dtype=np.float64)
                obj_all.append(wc)
                img_all.append(ic)
                if int(m["id"]) == 3:
                    m3_obj, m3_img = wc, ic
                else:
                    obj_fit.append(wc)
                    img_fit.append(ic)

            obj_all_arr = np.vstack(obj_all)
            img_all_arr = np.vstack(img_all)
            _, rvec, tvec = cv2.solvePnP(
                obj_all_arr, img_all_arr, K_mat, dist_vec, flags=cv2.SOLVEPNP_ITERATIVE
            )
            R, _ = cv2.Rodrigues(rvec)
            proj, _ = cv2.projectPoints(obj_all_arr, rvec, tvec, K_mat, dist_vec)
            pnp_rms = float(
                np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_all_arr) ** 2, axis=1)))
            )

            hold_rms = float("nan")
            if m3_obj is not None and m3_img is not None and len(obj_fit) >= 2:
                _, rv_h, tv_h = cv2.solvePnP(
                    np.vstack(obj_fit),
                    np.vstack(img_fit),
                    K_mat,
                    dist_vec,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                pr_h, _ = cv2.projectPoints(m3_obj, rv_h, tv_h, K_mat, dist_vec)
                hold_rms = float(
                    np.sqrt(np.mean(np.sum((pr_h.reshape(-1, 2) - m3_img) ** 2, axis=1)))
                )

            pt = np.array([[r["click_px"]]], dtype=np.float64)
            und = cv2.undistortPoints(pt, K_mat, dist_vec).reshape(2)
            d_cam = np.array([und[0], und[1], 1.0], dtype=np.float64)
            zp, zc, _ = _project_click_ray(R, tvec, d_cam)
            h_true = float(r["_h_true_mm"])
            recomputed.append(
                {
                    **r,
                    "_e_planar_mm": zp - h_true,
                    "_e_cylinder_mm": zc - h_true,
                    "_abs_e_planar_mm": abs(zp - h_true),
                    "_abs_e_cylinder_mm": abs(zc - h_true),
                    "_d_c_mm": abs(zp - h_true) - abs(zc - h_true),
                    "_pnp_rms_px": pnp_rms,
                    "_holdout_rms_px": hold_rms,
                }
            )

        return {
            "description": description,
            "K": K_mat.tolist(),
            "dist_coeffs": [float(v) for v in dist_vec],
            "overall_n120": run_battery(
                recomputed, include_ols=False, include_station=True, seed=seed, n_boot=n_boot
            ),
            "nominal_0mm_n60": run_battery(
                [x for x in recomputed if x["_offset_tag"] == "off0"],
                include_ols=False,
                seed=seed,
                n_boot=n_boot,
            ),
            "shifted_9mm_n60": run_battery(
                [x for x in recomputed if x["_offset_tag"] == "off9y"],
                include_ols=False,
                seed=seed,
                n_boot=n_boot,
            ),
            "high_gt43_n40": run_battery(
                [x for x in recomputed if x["_elev_deg"] > 43.0],
                include_ols=False,
                seed=seed,
                n_boot=n_boot,
            ),
        }

    # Include the deployed browser pipeline in the same structure for direct table comparison.
    out["variants"]["online_browser_pinhole"] = {
        "description": "Deployed real-time WebAR browser pipeline (fovy=45.1571 deg, cx=400, cy=300, 0 distortion, pure-JS LM)",
        "overall_n120": run_battery(
            balanced_rows, include_ols=False, include_station=True, seed=seed, n_boot=n_boot
        ),
        "nominal_0mm_n60": run_battery(
            [x for x in balanced_rows if x["_offset_tag"] == "off0"],
            include_ols=False,
            seed=seed,
            n_boot=n_boot,
        ),
        "shifted_9mm_n60": run_battery(
            [x for x in balanced_rows if x["_offset_tag"] == "off9y"],
            include_ols=False,
            seed=seed,
            n_boot=n_boot,
        ),
        "high_gt43_n40": run_battery(
            [x for x in balanced_rows if x["_elev_deg"] > 43.0],
            include_ols=False,
            seed=seed,
            n_boot=n_boot,
        ),
    }
    out["variants"]["opencv_calibrated_K_0dist"] = _eval_cv(
        K_cal,
        dist0,
        "Offline OpenCV solvePnP with calibrated K (fx=722.93, fy=721.47, cx=403.66, cy=305.29) and zero distortion",
    )
    if K_2p_refit is not None and dist_2p_refit is not None:
        out["variants"]["opencv_2param_refit"] = _eval_cv(
            K_2p_refit,
            dist_2p_refit,
            "Offline OpenCV solvePnP + undistortPoints with 2-param radial (k1, k2) refit on 15 chessboard images",
        )
    out["variants"]["opencv_2param_truncated"] = _eval_cv(
        K_cal,
        dist2_trunc,
        "Offline OpenCV solvePnP + undistortPoints with truncated [k1, k2, 0, 0, 0] from camera_intrinsics.json",
    )
    out["variants"]["opencv_5param_full"] = _eval_cv(
        K_cal,
        dist5,
        "Offline OpenCV solvePnP + undistortPoints with full 5-param Brown-Conrady [k1, k2, p1, p2, k3] from camera_intrinsics.json",
    )

    out["diagnostic_note"] = (
        "Switching from centered browser pinhole (cy=300.0, 0-dist) to calibrated principal point "
        "(cy=305.29) and radial undistortion (k1=+0.295 pincushion) shifts both estimators upward "
        "by ~+0.8 to +1.15 mm. Because the physical phantom exhibits a ~+3 mm residual positive bias "
        "in cylinder-aware estimates (vs. -4.2 mm negative parallax bias in planar), this upward "
        "shift partially cancels planar's negative bias while adding to cylinder's positive residual, "
        "highlighting that principal-point/distortion handling and datum alignment should be reported "
        "explicitly in Threats to Validity. Crucially, RQ2 (low holdout RMS coexisting with >2.5 mm "
        "height error) holds even more strongly under OpenCV undistortion because OpenCV eliminates "
        "the 3-marker far-view holdout outliers."
    )
    return out


def _sig_stars(p_val: float) -> str:
    if p_val < 1e-3:
        return "***"
    if p_val < 1e-2:
        return "**"
    if p_val < 0.05:
        return "*"
    return "n.s."


def _fmt_sci(val: float) -> str:
    if val == 0.0:
        return "0"
    if abs(val) >= 1e-2 and abs(val) < 1e3:
        return f"{val:.3f}"
    exp = int(math.floor(math.log10(abs(val))))
    mant = val / (10**exp)
    return f"{mant:.1f}×10^{{{exp}}}"


def make_publication_figure(
    balanced_rows: list[dict[str, Any]],
    report: dict[str, Any],
    out_pdf: Path,
    out_png: Path,
) -> None:
    """Generate 3-panel Springer Virtual Reality vector figure and QA PNG."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.8,
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.4,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    col_planar = "#D55E00"  # Okabe-Ito vermilion
    col_cyl = "#0072B2"  # Okabe-Ito blue
    col_band = "#E2E8F0"  # Slate-200 threshold band
    col_danger = "#FEE2E2"  # Soft red danger zone
    col_danger_edge = "#B91C1C"

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11.5, 3.8),
        gridspec_kw={"width_ratios": [1.05, 1.18, 1.05], "wspace": 0.29},
    )
    ax_a, ax_b, ax_c = axes

    elev = np.array([r["_elev_deg"] for r in balanced_rows], dtype=np.float64)
    ep = np.array([r["_e_planar_mm"] for r in balanced_rows], dtype=np.float64)
    ec = np.array([r["_e_cylinder_mm"] for r in balanced_rows], dtype=np.float64)
    hold = np.array([r["_holdout_rms_px"] for r in balanced_rows], dtype=np.float64)
    is_off0 = np.array([r["_offset_tag"] == "off0" for r in balanced_rows], dtype=bool)
    is_off9 = ~is_off0

    # =========================================================================
    # Panel (a): Signed height error vs. camera elevation (N = 120)
    # =========================================================================
    ax_a.axhspan(-CLIFF_MM, CLIFF_MM, color=col_band, alpha=0.80, zorder=0)
    ax_a.axhline(0.0, color="#475569", linestyle="--", linewidth=0.9, zorder=1)
    ax_a.axhline(CLIFF_MM, color="#94A3B8", linestyle=":", linewidth=0.7, zorder=1)
    ax_a.axhline(-CLIFF_MM, color="#94A3B8", linestyle=":", linewidth=0.7, zorder=1)

    # Scatter: filled for Nominal 0 mm, hollow for +9 mm shift
    ax_a.scatter(
        elev[is_off0],
        ep[is_off0],
        marker="o",
        s=24,
        facecolors=col_planar,
        edgecolors="white",
        linewidths=0.45,
        alpha=0.85,
        zorder=3,
    )
    ax_a.scatter(
        elev[is_off9],
        ep[is_off9],
        marker="o",
        s=24,
        facecolors="white",
        edgecolors=col_planar,
        linewidths=1.0,
        alpha=0.92,
        zorder=3,
    )
    ax_a.scatter(
        elev[is_off0],
        ec[is_off0],
        marker="s",
        s=22,
        facecolors=col_cyl,
        edgecolors="white",
        linewidths=0.45,
        alpha=0.85,
        zorder=4,
    )
    ax_a.scatter(
        elev[is_off9],
        ec[is_off9],
        marker="s",
        s=22,
        facecolors="white",
        edgecolors=col_cyl,
        linewidths=1.0,
        alpha=0.92,
        zorder=4,
    )

    # Smooth OLS linear trend lines with 95% confidence band per estimator
    x_grid = np.linspace(float(elev.min()) - 0.8, float(elev.max()) + 0.8, 120)
    for vals, color in ((ep, col_planar), (ec, col_cyl)):
        slope, intercept = np.polyfit(elev, vals, 1)
        y_hat = slope * x_grid + intercept
        resid = vals - (slope * elev + intercept)
        s_err = math.sqrt(float(np.sum(resid**2)) / (len(elev) - 2))
        x_mean = float(np.mean(elev))
        sxx = float(np.sum((elev - x_mean) ** 2))
        t_crit = float(stats.t.ppf(0.975, df=len(elev) - 2))
        ci = t_crit * s_err * np.sqrt(1.0 / len(elev) + ((x_grid - x_mean) ** 2) / sxx)
        ax_a.fill_between(x_grid, y_hat - ci, y_hat + ci, color=color, alpha=0.14, zorder=2)
        ax_a.plot(x_grid, y_hat, color=color, linewidth=1.8, zorder=5)

    ax_a.text(
        55.1,
        -1.95,
        "±2.5 mm margin",
        fontsize=6.9,
        color="#475569",
        va="bottom",
        ha="right",
        style="italic",
        zorder=5,
    )

    handles_a = [
        mlines.Line2D(
            [], [], color=col_planar, marker="o", linestyle="-", linewidth=1.5, markersize=5.0,
            markerfacecolor=col_planar, markeredgecolor="white", markeredgewidth=0.4,
            label="Planar (0 mm)",
        ),
        mlines.Line2D(
            [], [], color=col_planar, marker="o", linestyle="None", markersize=5.0,
            markerfacecolor="white", markeredgecolor=col_planar, markeredgewidth=1.0,
            label="Planar (+9 mm)",
        ),
        mlines.Line2D(
            [], [], color=col_cyl, marker="s", linestyle="-", linewidth=1.5, markersize=4.8,
            markerfacecolor=col_cyl, markeredgecolor="white", markeredgewidth=0.4,
            label="Cylinder (0 mm)",
        ),
        mlines.Line2D(
            [], [], color=col_cyl, marker="s", linestyle="None", markersize=4.8,
            markerfacecolor="white", markeredgecolor=col_cyl, markeredgewidth=1.0,
            label="Cylinder (+9 mm)",
        ),
    ]
    ax_a.legend(
        handles=handles_a,
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.94,
        columnspacing=0.8,
        handletextpad=0.35,
        borderpad=0.35,
        fontsize=6.9,
    )

    ax_a.set_xlim(20.5, 55.8)
    ax_a.set_ylim(-15.8, 12.6)
    ax_a.set_xticks([25, 30, 35, 40, 45, 50, 55])
    ax_a.set_xlabel("Camera elevation (°)")
    ax_a.set_ylabel("Signed height error, $\\hat{h} - h_{\\mathrm{true}}$ (mm)")
    ax_a.set_title("(a) Signed error vs. elevation ($N=120$)", loc="left", fontweight="bold", pad=7)
    ax_a.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.35, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # =========================================================================
    # Panel (b): Paired MAE by elevation band & offset (N = 120)
    # =========================================================================
    subsets = report["primary_balanced_n120"]["subsets"]
    group_specs = [
        ("Low\n<29°\n(n=40)", subsets["by_elevation_band"]["low_lt29"]),
        ("Mid\n29–43°\n(n=40)", subsets["by_elevation_band"]["mid_29_43"]),
        ("High\n>43°\n(n=40)", subsets["by_elevation_band"]["high_gt43"]),
        ("Nominal\n0 mm\n(n=60)", subsets["by_offset"]["nominal_0mm"]),
        ("Shifted\n+9 mm\n(n=60)", subsets["by_offset"]["shifted_9mm"]),
    ]

    x_pos = np.array([0.0, 1.0, 2.0, 3.22, 4.22], dtype=np.float64)
    bar_w = 0.36

    p_maes = np.array([g["planar"]["mae_mm"] for _, g in group_specs])
    p_lo = np.array([g["planar"]["mae_mm"] - g["planar"]["mae_ci95_mm"][0] for _, g in group_specs])
    p_hi = np.array([g["planar"]["mae_ci95_mm"][1] - g["planar"]["mae_mm"] for _, g in group_specs])

    c_maes = np.array([g["cylinder"]["mae_mm"] for _, g in group_specs])
    c_lo = np.array([g["cylinder"]["mae_mm"] - g["cylinder"]["mae_ci95_mm"][0] for _, g in group_specs])
    c_hi = np.array([g["cylinder"]["mae_ci95_mm"][1] - g["cylinder"]["mae_mm"] for _, g in group_specs])

    ax_b.axhline(CLIFF_MM, color="#64748B", linestyle="--", linewidth=0.9, label="2.5 mm margin scale", zorder=1)
    ax_b.axvline(2.61, color="#CBD5E1", linestyle="--", linewidth=0.95, zorder=1)

    ax_b.bar(
        x_pos - bar_w / 2,
        p_maes,
        width=bar_w,
        color=col_planar,
        edgecolor="#7C2D12",
        linewidth=0.5,
        label="Planar raycast",
        zorder=3,
    )
    ax_b.bar(
        x_pos + bar_w / 2,
        c_maes,
        width=bar_w,
        color=col_cyl,
        edgecolor="#0C4A6E",
        linewidth=0.5,
        label="Cylinder-aware",
        zorder=3,
    )

    eb_kw = {"fmt": "none", "ecolor": "#1E293B", "elinewidth": 0.95, "capsize": 2.4, "capthick": 0.9, "zorder": 4}
    ax_b.errorbar(x_pos - bar_w / 2, p_maes, yerr=[p_lo, p_hi], **eb_kw)
    ax_b.errorbar(x_pos + bar_w / 2, c_maes, yerr=[c_lo, c_hi], **eb_kw)

    for i, (_, grp) in enumerate(group_specs):
        xp = x_pos[i] - bar_w / 2
        xc = x_pos[i] + bar_w / 2
        top_p = p_maes[i] + p_hi[i]
        top_c = c_maes[i] + c_hi[i]
        # Nudge the low-elevation pair slightly outward so 1.43 never crowds the 2.30 bar/CI
        dx = 0.045 if i == 0 else 0.0
        ax_b.text(
            xp - dx,
            top_p + 0.24,
            f"{p_maes[i]:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#7C2D12",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.12, "alpha": 0.88},
            zorder=5,
        )
        ax_b.text(
            xc + dx,
            top_c + 0.24,
            f"{c_maes[i]:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            color="#0C4A6E",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.12, "alpha": 0.88},
            zorder=5,
        )

        # Wilcoxon significance bracket strictly above the taller bar label
        wp = float(grp["paired"]["wilcoxon_p"])
        sig = _sig_stars(wp)
        y_brk = max(top_p, top_c) + 1.08
        ax_b.plot([xp, xp, xc, xc], [y_brk - 0.18, y_brk, y_brk, y_brk - 0.18], color="#334155", linewidth=0.75, zorder=5)
        ax_b.text(
            x_pos[i],
            y_brk + (0.05 if sig != "n.s." else 0.09),
            sig,
            ha="center",
            va="bottom",
            fontsize=7.8 if sig != "n.s." else 7.0,
            fontweight="bold" if sig != "n.s." else "normal",
            color="#1E293B",
        )

    ax_b.text(1.0, 11.75, "Elevation band", ha="center", va="top", fontsize=7.3, color="#475569", fontweight="bold")
    ax_b.text(3.72, 11.75, "Fixture offset", ha="center", va="top", fontsize=7.3, color="#475569", fontweight="bold")

    ax_b.set_xlim(-0.58, 4.78)
    ax_b.set_ylim(0.0, 12.10)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([lbl for lbl, _ in group_specs], fontsize=7.3)
    ax_b.set_ylabel("MAE with 95% bootstrap CI (mm)")
    ax_b.set_title("(b) Paired MAE by stratum ($N=120$)", loc="left", fontweight="bold", pad=7)
    handles_b = [
        mpatches.Patch(facecolor=col_planar, edgecolor="#7C2D12", linewidth=0.5, label="Planar raycast"),
        mpatches.Patch(facecolor=col_cyl, edgecolor="#0C4A6E", linewidth=0.5, label="Cylinder-aware"),
        mlines.Line2D([], [], color="#64748B", linestyle="--", linewidth=0.95, label="2.5 mm margin scale"),
    ]
    ax_b.legend(
        handles=handles_b,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.90),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.94,
        borderpad=0.35,
        handlelength=1.25,
        fontsize=7.0,
    )
    ax_b.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.35, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # =========================================================================
    # Panel (c): RQ2 — Held-out marker RMS vs. absolute height error (N = 120)
    # =========================================================================
    x_min_c, x_max_c = 0.78, 32.0
    y_max_c = 19.0

    danger_rect = mpatches.Rectangle(
        (x_min_c, CLIFF_MM),
        LOW_PNP_PX - x_min_c,
        y_max_c - CLIFF_MM,
        facecolor=col_danger,
        edgecolor="none",
        alpha=0.62,
        zorder=0,
    )
    ax_c.add_patch(danger_rect)
    ax_c.axvline(LOW_PNP_PX, color=col_danger_edge, linestyle="--", linewidth=1.05, zorder=2)
    ax_c.axhline(CLIFF_MM, color="#475569", linestyle="--", linewidth=0.95, zorder=2)

    abs_p = np.abs(ep)
    abs_c = np.abs(ec)

    ax_c.scatter(
        hold[is_off0],
        abs_p[is_off0],
        marker="o",
        s=24,
        facecolors=col_planar,
        edgecolors="white",
        linewidths=0.45,
        alpha=0.84,
        zorder=3,
    )
    ax_c.scatter(
        hold[is_off9],
        abs_p[is_off9],
        marker="o",
        s=24,
        facecolors="white",
        edgecolors=col_planar,
        linewidths=1.0,
        alpha=0.90,
        zorder=3,
    )
    ax_c.scatter(
        hold[is_off0],
        abs_c[is_off0],
        marker="s",
        s=22,
        facecolors=col_cyl,
        edgecolors="white",
        linewidths=0.45,
        alpha=0.84,
        zorder=4,
    )
    ax_c.scatter(
        hold[is_off9],
        abs_c[is_off9],
        marker="s",
        s=22,
        facecolors="white",
        edgecolors=col_cyl,
        linewidths=1.0,
        alpha=0.90,
        zorder=4,
    )

    ax_c.set_xscale("log")
    ax_c.set_xlim(x_min_c, x_max_c)
    ax_c.set_ylim(0.0, y_max_c)
    ax_c.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
    ax_c.xaxis.set_major_formatter(FixedFormatter(["1", "2", "5", "10", "20"]))
    ax_c.xaxis.set_minor_formatter(NullFormatter())

    # Danger-zone header kept strictly inside x < 2.0 px with generous headroom above 14.4 mm markers
    ax_c.text(
        0.86,
        18.55,
        "Low-PnP /\nHigh-Error\ndanger zone",
        color="#991B1B",
        fontsize=6.7,
        fontweight="bold",
        linespacing=1.18,
        va="top",
        ha="left",
        zorder=6,
    )

    rq2 = report["primary_balanced_n120"]["rq2"]
    dz = rq2["danger_zone"]
    sp_c = rq2["correlations"]["holdout_rms_vs_abs_cyl"]

    callout = (
        f"Holdout $\\leq 2.0$ px ($n={dz['holdout_le_2px_n']}$):\n"
        f"• {dz['holdout_le_2px_cyl_gt_2p5mm']}/{dz['holdout_le_2px_n']} cyl $>2.5$ mm\n"
        f"• {dz['holdout_le_2px_planar_gt_2p5mm']}/{dz['holdout_le_2px_n']} planar $>2.5$ mm\n"
        f"Spearman $r={sp_c['spearman_r']:.2f}$\n"
        f"  ($p={_fmt_sci(sp_c['spearman_p'])}$, cyl)"
    )
    ax_c.text(
        0.97,
        0.96,
        callout,
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=6.75,
        color="#0F172A",
        linespacing=1.34,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "white",
            "edgecolor": "#CBD5E1",
            "linewidth": 0.8,
            "alpha": 0.96,
        },
        zorder=6,
    )

    ax_c.text(
        5.6,
        CLIFF_MM + 0.30,
        "2.5 mm margin",
        fontsize=6.9,
        color="#475569",
        ha="center",
        va="bottom",
        style="italic",
        zorder=5,
    )

    ax_c.set_xlabel("Holdout Marker 3 RMS (px, log scale)")
    ax_c.set_ylabel("Absolute height error, $|\\hat{h} - h_{\\mathrm{true}}|$ (mm)")
    ax_c.set_title("(c) RQ2: Holdout RMS vs. abs. error ($N=120$)", loc="left", fontweight="bold", pad=7)
    ax_c.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.35, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.062, right=0.99, bottom=0.17, top=0.90, wspace=0.29)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def _fmt_p(p: float | None) -> str:
    if p is None or not math.isfinite(p):
        return "---"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def _fmt_ci_signed(ci: list[float]) -> str:
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def build_markdown_summary(report: dict[str, Any]) -> str:
    """Format a publication-ready Markdown summary for Section 5 integration."""
    acq = report["acquisition"]
    intr = report["intrinsics"]
    bal = report["primary_balanced_n120"]
    raw = report["raw_sensitivity_n139"]
    lines: list[str] = []

    lines.append("# Physical Tabletop Calibration Analysis Summary (Section 5)")
    lines.append("")
    lines.append(f"- **Generated (UTC)**: `{report['generated_at_utc']}`")
    lines.append(
        f"- **Camera calibration**: `{intr['calibration_id']}` "
        f"(`{intr['image_size_px'][0]}x{intr['image_size_px'][1]}`, "
        f"`fovy_deg_equiv = {intr['fovy_deg_equiv']:.4f}°`, "
        f"chessboard RMS `{intr['rms_reproj_px']:.4f} px` across {intr['num_images_used']} views)"
    )
    lines.append(
        f"- **Acquisition success rate**: `{acq['raw_measured']} / ({acq['raw_measured']} + {acq['failed_attempts']}) = "
        f"{100.0 * acq['success_rate']:.1f}%` (0 failed attempts; {acq['smoke_rows_excluded']} pre-collection smoke rows excluded)"
    )
    lines.append(
        f"- **Primary balanced design (`N = {acq['balanced_retained']}`)**: "
        "2 sessions (`s1`, `s2`) × 3 elevation bands (`low`, `mid`, `high`) × "
        "2 distances (`near`, `far`) × 2 offsets (`0 mm`, `+9 mm`) × 5 target rings (`70, 82, 95, 107, 115 mm`), "
        f"retaining the last (corrected) click per `(view_tag, h_true_mm)` cell "
        f"({acq['superseded_retakes']} superseded Session 1 retakes logged explicitly below)."
    )
    lines.append(
        f"- **Bootstrap settings**: `n_boot = {report['config']['n_boot']:,}`, "
        f"fixed seed `{report['config']['seed']}`, single-layout margin scale `{CLIFF_MM:.1f} mm` (Table S6), "
        f"low-PnP threshold `<= {LOW_PNP_PX:.1f} px`."
    )
    lines.append("")

    # Table 1: Headline Section 5 table (Primary N=120 and Sensitivity N=139)
    lines.append("## 1. Headline Results (Matches `tab:calibration_results`)")
    lines.append("")
    lines.append(
        "| Dataset | Estimator | N | Bias (mm) | MAE [95% CI] (mm) | RMSE (mm) | Median | P95 | Max | >2.5 mm | Low-PnP (≤2 px) >2.5 mm | Low-Holdout (≤2 px) >2.5 mm |"
    )
    lines.append("|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, ds in (("Primary (N=120)", bal), ("Sensitivity (N=139)", raw)):
        for est_label, key in (("Planar raycast", "planar"), ("Cylinder-aware", "cylinder")):
            m = ds[key]
            lines.append(
                f"| {label} | {est_label} | {m['n']} | {m['bias_mm']:+.2f} | "
                f"{m['mae_mm']:.2f} {_fmt_ci(m['mae_ci95_mm'])} | {m['rmse_mm']:.2f} | "
                f"{m['median_abs_err_mm']:.2f} | {m['p95_abs_err_mm']:.2f} | {m['max_abs_err_mm']:.2f} | "
                f"{m['count_gt_2p5mm']}/{m['n']} | "
                f"{m['low_pnp_gt_2p5mm']}/{m['low_pnp_n']} | "
                f"{m['low_holdout_gt_2p5mm']}/{m['low_holdout_n']} |"
            )
        pd = ds["paired"]
        lines.append(
            f"| {label} | **Paired diff `d_c`** | {pd['n']} | --- | "
            f"**{pd['mean_mm']:+.2f} {_fmt_ci_signed(pd['ci95_mm'])}** | --- | "
            f"{pd['median_mm']:+.2f} | --- | --- | "
            f"cyl>{pd['cyl_better']}, pl>{pd['planar_better']}, tie={pd['ties']} | "
            f"W={pd['wilcoxon_W']:.1f}, p={_fmt_p(pd['wilcoxon_p'])} | "
            f"t={pd['paired_t']:+.2f}, p={_fmt_p(pd['paired_t_p'])} |"
        )
    lines.append("")

    # Table 1b: Camera-station cluster analysis (12 independent camera placements)
    sc = bal["station_cluster"]
    sf = sc["sign_flip"]
    lines.append("## 1b. Camera-Station Cluster Analysis (`d_c` aggregated per `(session, elevation_band, distance_band)`)")
    lines.append("")
    lines.append(
        f"- **Primary balanced**: `n = {sc['n_stations']}` stations × {sc['clicks_per_station']} clicks; "
        f"mean `d_station = {sc['mean_d_station_mm']:+.2f} mm` "
        f"(station bootstrap 95% CI {_fmt_ci_signed(sc['ci95_bootstrap_stations_mm'])}, median {sc['median_d_station_mm']:+.2f}, "
        f"SD {sc['sd_d_station_mm']:.2f}); exact two-sided sign-flip `p = {sf['p_two_sided']:.4f}` "
        f"({sf['n_as_or_more_extreme']}/{sf['n_flips']} flips); station t = {sc.get('station_t', float('nan')):+.2f} "
        f"(p = {_fmt_p(sc.get('station_t_p'))}); station Wilcoxon p = {_fmt_p(sc.get('station_wilcoxon_p'))}; "
        f"cylinder better at {sc['stations_cyl_better']}/{sc['n_stations']} stations."
    )
    for sess, sv in sc["by_session"].items():
        lines.append(
            f"- **{sess}**: {sv['n_stations']} stations, mean `d_station = {sv['mean_d_station_mm']:+.2f} mm`, "
            f"cylinder better at {sv['stations_cyl_better']}/{sv['n_stations']} (exact sign-flip p = {sv['sign_flip']['p_two_sided']:.4f})."
        )
    rsc = raw["station_cluster"]
    lines.append(
        f"- **Raw sensitivity (`N = {raw['n']}`)**: {rsc['n_stations']} stations ({rsc['clicks_per_station']} clicks), "
        f"mean `d_station = {rsc['mean_d_station_mm']:+.2f} mm`, exact sign-flip `p = {rsc['sign_flip']['p_two_sided']:.4f}`."
    )
    sens_v = report.get("opencv_undistortion_sensitivity", {}).get("variants", {})
    for vkey, vdata in sens_v.items():
        vsc = vdata.get("overall_n120", {}).get("station_cluster")
        if not vsc:
            continue
        sess_txt = ", ".join(
            f"{s} {v['mean_d_station_mm']:+.2f}" for s, v in vsc["by_session"].items()
        )
        lines.append(
            f"- **`{vkey}`**: mean `d_station = {vsc['mean_d_station_mm']:+.2f} mm` "
            f"{_fmt_ci_signed(vsc['ci95_bootstrap_stations_mm'])}, exact sign-flip `p = {vsc['sign_flip']['p_two_sided']:.4f}`, "
            f"cyl better {vsc['stations_cyl_better']}/{vsc['n_stations']} (session means: {sess_txt})."
        )
    lines.append(
        "- **Interpretation**: the click-level Wilcoxon/t tests treat 120 clicks as independent; the 10 clicks per "
        "camera station share one camera placement, so the station-level test is the conservative inference unit."
    )
    lines.append("")
    lines.append("| Station | Clicks | Mean elev (°) | Mean dist (cm) | Planar MAE | Cyl MAE | Mean `d_c` (mm) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for st in sc["stations"]:
        lines.append(
            f"| `{st['station']}` | {st['n_clicks']} | {st['mean_elev_deg']:.1f} | {st['mean_dist_cm']:.1f} | "
            f"{st['planar_mae_mm']:.2f} | {st['cylinder_mae_mm']:.2f} | {st['mean_d_c_mm']:+.2f} |"
        )
    lines.append("")

    # Table 2: Stratified subsets (Primary Balanced N=120)
    lines.append("## 2. Stratified Breakdown — Primary Balanced (`N = 120`)")
    lines.append("")
    lines.append(
        "| Stratum | n | Planar Bias | Planar MAE [95% CI] | Cyl Bias | Cyl MAE [95% CI] | Paired `d_c` [95% CI] | Wilcoxon `p` | Paired `t` (`p`) | Cyl / Pl wins |"
    )
    lines.append("|---|---:|---:|---|---:|---|---|---:|---|---:|")
    subs = bal["subsets"]
    ordered_strata = [
        ("Nominal 0 mm", subs["by_offset"]["nominal_0mm"]),
        ("Shifted +9 mm", subs["by_offset"]["shifted_9mm"]),
        ("Elev Low (<29°)", subs["by_elevation_band"]["low_lt29"]),
        ("Elev Mid (29–43°)", subs["by_elevation_band"]["mid_29_43"]),
        ("Elev High (>43°)", subs["by_elevation_band"]["high_gt43"]),
        ("Distance Near", subs["by_distance"]["near"]),
        ("Distance Far", subs["by_distance"]["far"]),
        ("Session 1", subs["by_session"]["session_1"]),
        ("Session 2", subs["by_session"]["session_2"]),
        ("Ring 70 mm", subs["by_target_ring"]["ring_70mm"]),
        ("Ring 82 mm", subs["by_target_ring"]["ring_82mm"]),
        ("Ring 95 mm", subs["by_target_ring"]["ring_95mm"]),
        ("Ring 107 mm", subs["by_target_ring"]["ring_107mm"]),
        ("Ring 115 mm", subs["by_target_ring"]["ring_115mm"]),
        ("**Nominal 0 mm & Elev ≥30°**", subs["nominal_0mm_elev_ge30"]),
    ]
    for name, s in ordered_strata:
        pl, cy, pr = s["planar"], s["cylinder"], s["paired"]
        lines.append(
            f"| {name} | {s['n']} | {pl['bias_mm']:+.2f} | "
            f"{pl['mae_mm']:.2f} {_fmt_ci(pl['mae_ci95_mm'])} | "
            f"{cy['bias_mm']:+.2f} | {cy['mae_mm']:.2f} {_fmt_ci(cy['mae_ci95_mm'])} | "
            f"{pr['mean_mm']:+.2f} {_fmt_ci_signed(pr['ci95_mm'])} | "
            f"{_fmt_p(pr['wilcoxon_p'])} | {pr['paired_t']:+.2f} ({_fmt_p(pr['paired_t_p'])}) | "
            f"{pr['cyl_better']} / {pr['planar_better']} |"
        )
    lines.append("")

    # Table 3: 6-term OLS fixed-effects model
    lines.append("## 3. Six-Term OLS Fixed-Effects Model on `d_c = |e_planar| - |e_cylinder|`")
    lines.append("")
    for label, ds in (("Primary Balanced (N = 120)", bal), ("Raw Sensitivity (N = 139)", raw)):
        ols = ds["ols_fixed_effects"]
        lines.append(
            f"### {label}: `{ols['formula']}`  "
            f"(`R^2 = {ols['r2']:.4f}`, `adj R^2 = {ols['adj_r2']:.4f}`, "
            f"`F({ols['df_model']}, {ols['df_resid']}) = {ols['f_stat']:.2f}`, `p = {_fmt_p(ols['f_p'])}`)"
        )
        lines.append("")
        lines.append("| Term | Coef | SE | `t` | `p` |")
        lines.append("|---|---:|---:|---:|---:|")
        for term, vals in ols["terms"].items():
            lines.append(
                f"| `{term}` | {vals['coef']:+.4f} | {vals['se']:.4f} | "
                f"{vals['t']:+.3f} | {_fmt_p(vals['p'])} |"
            )
        lines.append("")

    # Table 4: RQ2 PnP vs height error
    lines.append("## 4. RQ2: PnP & Held-Out Marker RMS vs. Height Error")
    lines.append("")
    for label, ds in (("Primary Balanced (N = 120)", bal), ("Raw Sensitivity (N = 139)", raw)):
        rq2 = ds["rq2"]
        pnp_d = rq2["pnp_reproj_err_px"]
        hld_d = rq2["holdout_rms_px"]
        dz = rq2["danger_zone"]
        c = rq2["correlations"]
        lines.append(f"### {label}")
        lines.append(
            f"- **All-marker PnP RMS**: mean `{pnp_d['mean']:.3f} px`, median `{pnp_d['median']:.3f} px`, "
            f"max `{pnp_d['max']:.3f} px`, `<= 2.0 px`: `{pnp_d['count_le_2px']}/{pnp_d['n']}` "
            f"({100.0 * pnp_d['rate_le_2px']:.1f}%). Among `<= 2.0 px`: "
            f"`{dz['pnp_le_2px_cyl_gt_2p5mm']}/{dz['pnp_le_2px_n']}` cylinder and "
            f"`{dz['pnp_le_2px_planar_gt_2p5mm']}/{dz['pnp_le_2px_n']}` planar exceed `2.5 mm`."
        )
        lines.append(
            f"- **Held-out Marker 3 RMS**: mean `{hld_d['mean']:.3f} px`, median `{hld_d['median']:.3f} px`, "
            f"p95 `{hld_d['p95']:.3f} px`, max `{hld_d['max']:.3f} px`, `<= 2.0 px`: `{hld_d['count_le_2px']}/{hld_d['n']}` "
            f"({100.0 * hld_d['rate_le_2px']:.1f}%). Among `<= 2.0 px`: "
            f"**`{dz['holdout_le_2px_cyl_gt_2p5mm']}/{dz['holdout_le_2px_n']}` cylinder "
            f"({100.0 * dz['holdout_le_2px_cyl_rate']:.1f}%)** and "
            f"**`{dz['holdout_le_2px_planar_gt_2p5mm']}/{dz['holdout_le_2px_n']}` planar "
            f"({100.0 * dz['holdout_le_2px_planar_rate']:.1f}%)** exceed `2.5 mm`."
        )
        lines.append(
            f"- **Spearman correlations**: "
            f"`holdout_rms` vs `|e_cyl|`: `r = {c['holdout_rms_vs_abs_cyl']['spearman_r']:+.4f}` "
            f"(`p = {_fmt_p(c['holdout_rms_vs_abs_cyl']['spearman_p'])}`); "
            f"`holdout_rms` vs `|e_planar|`: `r = {c['holdout_rms_vs_abs_planar']['spearman_r']:+.4f}` "
            f"(`p = {_fmt_p(c['holdout_rms_vs_abs_planar']['spearman_p'])}`); "
            f"`pnp_rms` vs `|e_cyl|`: `r = {c['pnp_rms_vs_abs_cyl']['spearman_r']:+.4f}` "
            f"(`p = {_fmt_p(c['pnp_rms_vs_abs_cyl']['spearman_p'])}`)."
        )
        lines.append("")

    # Table 5: Superseded Session 1 retakes audit log
    lines.append("## 5. Superseded Session 1 Retake Audit Log (19 Rows Excluded from Balanced `N = 120`)")
    lines.append("")
    lines.append(
        "Counts by cell: "
        + ", ".join(f"`{k}` ({v})" for k, v in acq["superseded_by_view_tag"].items())
        + "."
    )
    lines.append("")
    lines.append(
        "| Raw Idx | Timestamp | `view_tag` | `h_true` | Superseded Planar / Cyl (mm) | Retained Planar / Cyl (mm) | Superseded `capture_id` |"
    )
    lines.append("|---:|---|---|---:|---|---|---|")
    for srow in report["superseded_retakes"]:
        lines.append(
            f"| {srow['raw_index']} | `{srow['timestamp']}` | `{srow['view_tag']}` | "
            f"{srow['h_true_mm']:.0f} | {srow['planar_mm']:.2f} / {srow['cylinder_mm']:.2f} | "
            f"{srow['retained_planar_mm']:.2f} / {srow['retained_cylinder_mm']:.2f} | "
            f"`{srow['capture_id'][:8]}` |"
        )
    lines.append("")

    # Table 6: Honest OpenCV undistortion sensitivity appendix
    sens = report["opencv_undistortion_sensitivity"]
    lines.append("## 6. Appendix / Sensitivity Check: Online Browser Pinhole vs. Offline OpenCV Undistortion (`N = 120`)")
    lines.append("")
    rv = sens["online_raycast_replay_verification"]
    lines.append(
        f"- **Online raycast replay check**: max absolute discrepancy vs. logged browser values is "
        f"`{rv['max_abs_diff_planar_mm']:.4f} mm` (planar) and `{rv['max_abs_diff_cylinder_mm']:.4f} mm` (cylinder)."
    )
    lines.append("")
    lines.append(
        "| Pipeline Variant (`N = 120`) | Planar Bias / MAE / RMSE (mm) | Cylinder Bias / MAE / RMSE (mm) | Paired `d_c` (mm) | Wilcoxon `p` | PnP / Holdout Mean (px) | Holdout ≤2 px >2.5 mm (Cyl / Pl) |"
    )
    lines.append("|---|---|---|---|---:|---|---|")
    for vkey, vdata in sens["variants"].items():
        ov = vdata["overall_n120"]
        pl, cy, pr, rq = ov["planar"], ov["cylinder"], ov["paired"], ov["rq2"]
        dz = rq["danger_zone"]
        lines.append(
            f"| `{vkey}` | {pl['bias_mm']:+.2f} / {pl['mae_mm']:.2f} / {pl['rmse_mm']:.2f} | "
            f"{cy['bias_mm']:+.2f} / {cy['mae_mm']:.2f} / {cy['rmse_mm']:.2f} | "
            f"{pr['mean_mm']:+.2f} | {_fmt_p(pr['wilcoxon_p'])} | "
            f"{rq['pnp_reproj_err_px']['mean']:.2f} / {rq['holdout_rms_px']['mean']:.2f} | "
            f"{dz['holdout_le_2px_cyl_gt_2p5mm']}/{dz['holdout_le_2px_n']} / "
            f"{dz['holdout_le_2px_planar_gt_2p5mm']}/{dz['holdout_le_2px_n']} |"
        )
    lines.append("")
    lines.append(f"> **Interpretation note**: {sens['diagnostic_note']}")
    lines.append("")
    return "\n".join(lines)


def run_analysis(args: argparse.Namespace) -> dict[str, Any]:
    """Execute end-to-end calibration analysis and write JSON, MD, PDF, and PNG."""
    raw_loaded = read_jsonl(args.input)
    failed_loaded = read_jsonl(args.failed)
    smoke_loaded = read_jsonl(args.smoke)
    intrinsics = json.loads(args.intrinsics.read_text(encoding="utf-8"))

    raw_enriched = [enrich_row(r, i) for i, r in enumerate(raw_loaded)]
    balanced_rows, superseded_log, superseded_by_tag = construct_balanced_dataset(raw_enriched)

    raw_n = len(raw_enriched)
    fail_n = len(failed_loaded)
    attempted = raw_n + fail_n

    primary_overall = run_battery(
        balanced_rows, include_ols=True, include_station=True, seed=args.seed, n_boot=args.n_boot
    )
    primary_overall["subsets"] = run_all_subsets(
        balanced_rows, seed=args.seed, n_boot=args.n_boot
    )

    raw_overall = run_battery(
        raw_enriched, include_ols=True, include_station=True, seed=args.seed, n_boot=args.n_boot
    )
    raw_overall["subsets"] = run_all_subsets(
        raw_enriched, seed=args.seed, n_boot=args.n_boot
    )

    opencv_sensitivity = run_opencv_undistortion_sensitivity(
        balanced_rows,
        intrinsics,
        args.calib_imgs,
        seed=args.seed,
        n_boot=args.n_boot,
    )

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": {
            "seed": int(args.seed),
            "n_boot": int(args.n_boot),
            "cliff_mm": CLIFF_MM,
            "margin_scale_mm": CLIFF_MM,
            "margin_scale_note": "2.5 mm observed single-layout margin scale (nearest fail gap in the Table S6 grasp-height sweep); a reporting scale, not a validated decision threshold",
            "low_pnp_px": LOW_PNP_PX,
            "tube_radius_mm": TUBE_RADIUS_MM,
            "elevation_band_thresholds_deg": {"low_lt": 29.0, "mid_range": [29.0, 43.0], "high_gt": 43.0},
        },
        "inputs": {
            "trials_path": str(args.input),
            "trials_sha256": sha256_file(args.input),
            "failed_path": str(args.failed),
            "failed_sha256": sha256_file(args.failed),
            "intrinsics_path": str(args.intrinsics),
            "intrinsics_sha256": sha256_file(args.intrinsics),
            "smoke_path": str(args.smoke),
        },
        "intrinsics": {
            "calibration_id": intrinsics.get("calibration_id"),
            "sha256": intrinsics.get("sha256"),
            "image_size_px": intrinsics.get("image_size_px"),
            "fovy_deg_equiv": intrinsics.get("fovy_deg_equiv"),
            "fovx_deg_equiv": intrinsics.get("fovx_deg_equiv"),
            "K": intrinsics.get("K"),
            "dist_coeffs": intrinsics.get("dist_coeffs"),
            "rms_reproj_px": intrinsics.get("rms_reproj_px"),
            "num_images_used": intrinsics.get("num_images_used"),
        },
        "acquisition": {
            "raw_measured": raw_n,
            "failed_attempts": fail_n,
            "attempted_total": attempted,
            "success_rate": float(raw_n / attempted) if attempted else None,
            "failure_reasons": dict(
                sorted(Counter(str(r.get("failure_reason", "unknown")) for r in failed_loaded).items())
            ),
            "smoke_rows_excluded": len(smoke_loaded),
            "superseded_retakes": len(superseded_log),
            "superseded_by_view_tag": superseded_by_tag,
            "balanced_retained": len(balanced_rows),
        },
        "superseded_retakes": superseded_log,
        "primary_balanced_n120": primary_overall,
        "raw_sensitivity_n139": raw_overall,
        "opencv_undistortion_sensitivity": opencv_sensitivity,
        "outputs": {
            "report_json": str(args.out_json),
            "summary_md": str(args.out_md),
            "figure_pdf": str(args.out_pdf),
            "figure_qa_png": str(args.out_png),
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    md_text = build_markdown_summary(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text + "\n", encoding="utf-8")

    make_publication_figure(balanced_rows, report, args.out_pdf, args.out_png)
    return report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=DEFAULT_TRIALS_PATH)
    ap.add_argument("--failed", type=Path, default=DEFAULT_FAILED_PATH)
    ap.add_argument("--intrinsics", type=Path, default=DEFAULT_INTRINSICS_PATH)
    ap.add_argument("--smoke", type=Path, default=DEFAULT_SMOKE_PATH)
    ap.add_argument("--calib-imgs", type=Path, default=DEFAULT_CALIB_IMGS_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    report = run_analysis(args)
    bal = report["primary_balanced_n120"]
    pl, cy, pr, rq = bal["planar"], bal["cylinder"], bal["paired"], bal["rq2"]
    print(f"Wrote JSON: {args.out_json}")
    print(f"Wrote MD:   {args.out_md}")
    print(f"Wrote PDF:  {args.out_pdf}")
    print(f"Wrote PNG:  {args.out_png}")
    print(
        f"Primary N={bal['n']}: "
        f"Planar MAE={pl['mae_mm']:.2f} {pl['mae_ci95_mm']} (bias={pl['bias_mm']:+.2f}, RMSE={pl['rmse_mm']:.2f}) | "
        f"Cyl MAE={cy['mae_mm']:.2f} {cy['mae_ci95_mm']} (bias={cy['bias_mm']:+.2f}, RMSE={cy['rmse_mm']:.2f}) | "
        f"Paired d={pr['mean_mm']:+.2f} (W={pr['wilcoxon_W']:.1f}, p={pr['wilcoxon_p']:.3e}) | "
        f"RQ2 holdout<=2px: {rq['danger_zone']['holdout_le_2px_cyl_gt_2p5mm']}/{rq['danger_zone']['holdout_le_2px_n']} cyl, "
        f"{rq['danger_zone']['holdout_le_2px_planar_gt_2p5mm']}/{rq['danger_zone']['holdout_le_2px_n']} planar >2.5mm"
    )
    sc = bal["station_cluster"]
    print(
        f"Station clusters: n={sc['n_stations']} mean d_station={sc['mean_d_station_mm']:+.4f} "
        f"CI={sc['ci95_bootstrap_stations_mm']} exact sign-flip p={sc['sign_flip']['p_two_sided']:.4f} "
        f"({sc['sign_flip']['n_as_or_more_extreme']}/{sc['sign_flip']['n_flips']}) | "
        + ", ".join(f"{s}={v['mean_d_station_mm']:+.4f}" for s, v in sc["by_session"].items())
    )


if __name__ == "__main__":
    main()
