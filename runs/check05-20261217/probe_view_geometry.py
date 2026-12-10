#!/usr/bin/env python3
"""Ray-geometry bound on the "which side to look" hypothesis.

For each probed episode, place a tube in the slot between the front camera and the
target, then trace the camera ray to two decision-relevant features of the target:
the receptacle bore (z = 57 mm) and the cap top plane (z = 121 mm). The tube body is
114.65 mm tall and its cap tops out at 121 mm, so the cap is the highest point of a
tube. The measured quantity is the ray height at the occluding slot: if it is below
the tube top the feature is blocked.

Reports medians over the probe set and writes v2_vr_sprint/view_geometry_probe.json.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

DSP = Path(__file__).resolve().parent / "v2_vr_sprint"
R_TUBE = 0.01457
H_TUBE = 0.121            # cap top = highest point of the tube
Z_BORE = 0.057            # receptacle mouth
Z_CAP = 0.121             # cap top plane
GAP = 0.036


def ray_height_at(cam, target, other_xy):
    p0 = np.asarray(cam, float)[:2]
    p1 = np.asarray(target, float)[:2]
    d = p1 - p0
    L = np.linalg.norm(d)
    if L < 1e-9:
        return None
    w = np.asarray(other_xy, float) - p0
    t = float(np.clip(np.dot(w, d) / (L * L), 0.0, 1.0))
    if not (0.02 < t < 0.985):
        return None
    z = np.asarray(cam, float)[2] + t * (np.asarray(target, float)[2] - np.asarray(cam, float)[2])
    return z


def main() -> None:
    rows = []
    for f in sorted(glob.glob(str(Path(__file__).resolve().parent / "wrist2" / "wrist2_*.npz"))):
        d = np.load(f, allow_pickle=True)
        cam = np.asarray(d["cp_front"], float)
        holes = np.asarray(d["holes_true"], float)
        ti = 0
        v = cam[:2] - holes[ti, :2]
        v = v / max(1e-9, np.linalg.norm(v))
        occl_xy = holes[ti, :2] + v * GAP
        elev = np.degrees(np.arctan2(cam[2] - Z_CAP, np.linalg.norm(cam[:2] - holes[ti, :2])))
        hb = ray_height_at(cam, holes[ti] + np.array([0, 0, Z_BORE]), occl_xy)
        hc = ray_height_at(cam, holes[ti] + np.array([0, 0, Z_CAP]), occl_xy)
        if hb is None or hc is None:
            continue
        rows.append({
            "eid": Path(f).stem.replace("wrist2_", ""),
            "cam_z": float(cam[2]),
            "elev_deg": float(elev),
            "ray_at_bore_mm": float(hb * 1000),
            "ray_at_cap_mm": float(hc * 1000),
            "bore_blocked": bool(hb < H_TUBE),
            "cap_blocked": bool(hc < H_TUBE),
        })
    out = {
        "n": len(rows),
        "cam_z_median": float(np.median([r["cam_z"] for r in rows])),
        "elev_deg_median": float(np.median([r["elev_deg"] for r in rows])),
        "ray_at_bore_mm_median": float(np.median([r["ray_at_bore_mm"] for r in rows])),
        "ray_at_cap_mm_median": float(np.median([r["ray_at_cap_mm"] for r in rows])),
        "tube_top_mm": H_TUBE * 1000,
        "bore_blocked_all": all(r["bore_blocked"] for r in rows),
        "cap_blocked_any": any(r["cap_blocked"] for r in rows),
        "rows": rows,
    }
    (DSP / "view_geometry_probe.json").write_text(json.dumps(out, indent=1))
    print(f"episodes={out['n']}  camera z median {out['cam_z_median']:.3f} m  "
          f"elevation median {out['elev_deg_median']:.0f} deg")
    print(f"ray height at the occluding slot: bore {out['ray_at_bore_mm_median']:.0f} mm, "
          f"cap {out['ray_at_cap_mm_median']:.0f} mm   (tube top {out['tube_top_mm']:.0f} mm)")
    print(f"bore blocked in all episodes: {out['bore_blocked_all']}    "
          f"cap blocked in any episode: {out['cap_blocked_any']}")


if __name__ == "__main__":
    main()
