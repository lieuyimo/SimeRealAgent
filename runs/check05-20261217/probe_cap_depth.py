#!/usr/bin/env python3
"""Test whether the opaque tube cap gives a usable depth echo at the cap plane.

For every saved front-camera depth map, project the ideal cap-top position of
each slot and compare the measured range with the analytic range to the
horizontal cap plane. A tube present produces a surface at that plane; an empty
slot lets the ray pass over the rack and hit something far beyond, and a slot
blocked by the arm hits something nearer than the plane. Both alternatives are
hundreds of millimetres away, so the residual is a clean presence test.

Run after generate_xhand_360.py --dump-depth-n N.
"""

import glob
import pathlib
import sys

import numpy as np

CAP_TOP_Z = 0.006 + 0.115  # tube root 6 mm + body 114.65 mm above the rack base
RAD = 2


def main(pattern: str = "depth_probe/depth_*.npz") -> None:
    files = sorted(glob.glob(pattern))
    if not files:
        print("no depth maps found", file=sys.stderr)
        return
    hits, misses, fp, tn = [], [], [], []
    print(f"{'episode':22} {'regime':24} {'slot':12} {'meas':>8} {'exp':>8} {'err(mm)':>9}")
    for f in files:
        d = np.load(f, allow_pickle=True)
        dep, k, cp, rc = d["depth_range"], d["k"], d["cp"], d["rc"]
        holes = d["holes_true"]
        tube = tuple(int(x) for x in d["gt_actual_rc"])
        fx, fy, cx, cy = [float(v) for v in k]
        R = rc.reshape(3, 3)

        def ray(u, v):
            dv = R @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
            return dv / np.linalg.norm(dv)

        def proj(pw):
            pc = R.T @ (np.asarray(pw, float) - cp)
            z = -pc[2]
            return None if z <= 1e-6 else (cx + fx * pc[0] / z, cy - fy * pc[1] / z)

        def sample(uv):
            u, v = int(round(uv[0])), int(round(uv[1]))
            if not (RAD <= u < dep.shape[1] - RAD and RAD <= v < dep.shape[0] - RAD):
                return None
            w = dep[v - RAD: v + RAD + 1, u - RAD: u + RAD + 1]
            if np.isnan(w).mean() > 0.4:
                return None
            return float(np.nanmedian(w))

        name = pathlib.Path(f).stem.replace("depth_", "")
        for idx in range(10):
            r, c = divmod(idx, 2)
            uv = proj(holes[idx] + np.array([0.0, 0.0, 0.115]))
            if uv is None:
                continue
            dv = ray(*uv)
            if abs(dv[2]) < 1e-6:
                continue
            t_exp = (CAP_TOP_Z - cp[2]) / dv[2]
            if t_exp <= 0:
                continue
            meas = sample(uv)
            err = None if meas is None else (meas - t_exp) * 1000.0
            present = (r, c) == tube
            ok = err is not None and abs(err) <= 10.0
            (hits if present and ok else misses if present else fp if ok else tn).append(err)
            if present:
                print(f"{name:22} {str(d['regime']):24} R{r+1}C{c+1}{'(tgt)' if present else '':6} "
                      f"{'nan' if meas is None else '%.4f' % meas:>8} {t_exp:8.4f} "
                      f"{'n/a' if err is None else '%+.1f' % err:>9}")
    print(f"\ncap-echo test  |err| <= 10 mm:")
    print(f"  detected {len(hits)}/{len(hits) + len(misses)} filled slots")
    print(f"  false positives {len(fp)}/{len(fp) + len(tn)} empty slots")
    if hits:
        print(f"  hit residual bias {np.mean(hits):+.1f} mm (systematic, calibratable)")
    if misses:
        print(f"  missed residuals: {[round(x, 1) if x is not None else None for x in misses]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
