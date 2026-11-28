"""Paired physical-camera analysis for the two height estimators.

Reads camera_oblique JSONL rows that contain h_true_mm, planar_mm, cylinder_mm,
pnp_reproj_err_px, and optional holdout_marker.rms_px.  A sidecar JSON keyed by
capture_id supplies layout/session/distance/offset metadata.  Reports bias,
MAE, RMSE, median, bootstrap CI, the paired planar-minus-cylinder difference,
strata, and low-PnP/high-error tails.

Usage:
  third_party/.venv_autobio/bin/python analysis/analyze_camera_paired.py \
    --input camera_oblique_trials.jsonl --meta layout_meta.json \
    --failed camera_oblique_failed_attempts.jsonl --out camera_paired.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

CLIFF_MM = 2.5
LOW_PNP_PX = 2.0


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = 20000) -> list[float] | None:
    if len(values) == 0:
        return None
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize(errors: np.ndarray, rng: np.random.Generator) -> dict:
    abs_err = np.abs(errors)
    return {
        "n": int(len(errors)),
        "bias_mm": float(np.mean(errors)),
        "mae_mm": float(np.mean(abs_err)),
        "mae_ci95": _ci(abs_err, rng),
        "rmse_mm": float(np.sqrt(np.mean(errors ** 2))),
        "median_abs_mm": float(np.median(abs_err)),
        "p95_abs_mm": float(np.percentile(abs_err, 95)),
        "max_abs_mm": float(np.max(abs_err)),
        "over_2_5mm": int(np.sum(abs_err > CLIFF_MM)),
    }


def stratify(rows: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(key, "unknown"))].append(r)
    out = {}
    for name, group in sorted(groups.items()):
        ep = np.array([r["planar_mm"] - r["h_true_mm"] for r in group])
        ec = np.array([r["cylinder_mm"] - r["h_true_mm"] for r in group])
        out[name] = {
            "n": len(group),
            "planar_mae": float(np.mean(np.abs(ep))),
            "cylinder_mae": float(np.mean(np.abs(ec))),
            "paired_diff_mae": float(np.mean(np.abs(ep) - np.abs(ec))),
        }
    return out


def analyze(input_path: Path, meta_path: Path | None, failed_path: Path | None, out_path: Path,
            seed: int = 20261126) -> dict:
    rows = _read(input_path)
    failures = _read(failed_path) if failed_path else []
    meta = json.loads(meta_path.read_text()) if meta_path and meta_path.is_file() else {}
    rng = np.random.default_rng(seed)

    usable = []
    provenance = Counter()
    for r in rows:
        key = r.get("capture_id")
        m = meta.get(key, {}) if key else {}
        merged = {**r, **{k: v for k, v in m.items() if k not in r}}
        if "h_true_mm" not in merged or "planar_mm" not in merged or "cylinder_mm" not in merged:
            provenance["missing_estimate_fields"] += 1
            continue
        if merged.get("is_live_webcam") is False:
            provenance["non_live_rejected"] += 1
            continue
        provenance["usable"] += 1
        usable.append(merged)

    report: dict = {
        "input": str(input_path),
        "meta": str(meta_path) if meta_path else None,
        "failed": str(failed_path) if failed_path else None,
        "provenance": dict(provenance),
        "attempts": {
            "measured": len(usable),
            "recorded_failures": len(failures),
            "attempted": len(usable) + len(failures),
            "detection_success": (len(usable) / (len(usable) + len(failures))) if (len(usable) + len(failures)) else None,
            "failure_reasons": dict(sorted(Counter(str(r.get("failure_reason", "unknown")) for r in failures).items())),
        },
        "estimators": {},
        "paired": {},
        "strata": {},
        "correlation": {},
        "low_pnp_tail": {},
    }
    if not usable:
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        return report

    ep = np.array([r["planar_mm"] - r["h_true_mm"] for r in usable], dtype=float)
    ec = np.array([r["cylinder_mm"] - r["h_true_mm"] for r in usable], dtype=float)
    report["estimators"]["planar"] = summarize(ep, rng)
    report["estimators"]["cylinder"] = summarize(ec, rng)

    d = np.abs(ep) - np.abs(ec)
    report["paired"] = {
        "mean_abs_diff_mm": float(np.mean(d)),
        "ci95": _ci(d, rng),
        "median_abs_diff_mm": float(np.median(d)),
        "planar_worse_count": int(np.sum(d > 0)),
        "cylinder_worse_count": int(np.sum(d < 0)),
        "ties": int(np.sum(np.isclose(d, 0))),
        "wilcoxon_p": float(stats.wilcoxon(np.abs(ep), np.abs(ec), zero_method="wilcox").pvalue) if len(d) > 1 else None,
    }

    for key in ("view_tag", "elev_deg", "distance_cm", "offset_mm", "target_height_mm", "session_id"):
        if any(key in r for r in usable):
            report["strata"][key] = stratify(usable, key)

    pnp_key = None
    pnp = []
    for r in usable:
        hold = r.get("holdout_marker") or {}
        pnp.append(float(hold.get("rms_px", r.get("pnp_reproj_err_px", np.nan))))
    pnp = np.array(pnp, dtype=float)
    report["correlation"]["pnp_metric"] = "holdout_marker.rms_px" if any((r.get("holdout_marker") or {}).get("rms_px") for r in usable) else "pnp_reproj_err_px"
    for name, err in (("planar", np.abs(ep)), ("cylinder", np.abs(ec))):
        mask = np.isfinite(pnp)
        report["correlation"][name] = {
            "spearman_rho": float(stats.spearmanr(pnp[mask], err[mask]).statistic),
            "spearman_p": float(stats.spearmanr(pnp[mask], err[mask]).pvalue),
            "pearson_r": float(stats.pearsonr(pnp[mask], err[mask]).statistic),
            "pearson_p": float(stats.pearsonr(pnp[mask], err[mask]).pvalue),
        }
        report["low_pnp_tail"][name] = {
            "low_pnp_over_cliff": int(np.sum((pnp[mask] <= LOW_PNP_PX) & (err[mask] > CLIFF_MM))),
            "low_pnp_n": int(np.sum(pnp[mask] <= LOW_PNP_PX)),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def self_test(out_path: Path) -> None:
    rng = np.random.default_rng(3)
    tmp = out_path.parent / "camera_synthetic"
    tmp.mkdir(parents=True, exist_ok=True)
    rows, meta = [], {}
    for i in range(36):
        cid = f"{i:08d}-0000-0000-0000-{i:012d}"
        true = float(70 + 5 * (i % 10))
        planar = true + rng.normal(5.0, 2.0)
        cylinder = true + rng.normal(1.0, 1.0)
        rows.append({"capture_id": cid, "h_true_mm": true, "planar_mm": planar,
                     "cylinder_mm": cylinder, "pnp_reproj_err_px": float(abs(rng.normal(1.5, 0.5))),
                     "is_live_webcam": True, "view_tag": f"elev_{[20,35,50][i % 3]}"})
        meta[cid] = {"distance_cm": [40, 60][i % 2], "offset_mm": [0, 9][(i // 2) % 2],
                     "session_id": f"s{i % 2}", "target_height_mm": true}
    inp = tmp / "camera_oblique_trials.jsonl"
    inp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp / "layout_meta.json").write_text(json.dumps(meta))
    (tmp / "camera_oblique_failed_attempts.jsonl").write_text(json.dumps({"failure_reason": "no_markers"}) + "\n")
    result = analyze(inp, tmp / "layout_meta.json", tmp / "camera_oblique_failed_attempts.jsonl", out_path)
    print(json.dumps(result["estimators"], indent=2))
    print(json.dumps(result["paired"], indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path)
    ap.add_argument("--meta", type=Path)
    ap.add_argument("--failed", type=Path)
    ap.add_argument("--out", type=Path, default=Path("camera_paired_analysis.json"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test(args.out)
        return
    if not args.input:
        raise SystemExit("Provide --input or --self-test.")
    report = analyze(args.input, args.meta, args.failed, args.out)
    print(json.dumps(report["estimators"], indent=2))


if __name__ == "__main__":
    main()
