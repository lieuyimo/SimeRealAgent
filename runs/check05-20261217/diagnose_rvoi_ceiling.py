#!/usr/bin/env python3
"""Is R-VOI's shortfall estimation error, or a weaker statistic?

R-VOI fits a monotone map E[y | u(x)] on Val-60 and relooks when it exceeds the
move cost. Its ceiling is therefore the best threshold rule on whatever statistic
u it is given. This script compares, on Dev-180 (POST only, no budget coupling):

  * R-VOI with u in {g, action entropy, normalised entropy}, map fitted on Val-60
  * the CEILING of each statistic, obtained by sweeping its threshold directly

The gap between the two columns is the irreducible cost of estimating a map and
inverting it instead of optimising the deployed objective directly. Any remaining
distance from the ceiling is estimation error that more labels would remove.

Finding: with u = action entropy the fitted map is only ~1.7 pp from its ceiling,
so most of R-VOI's earlier deficit was the weak statistic g plus fit noise, not an
impossibility. But it can never BEAT the directly tuned threshold on the same u,
because both converge to a threshold on u. Its value is the cost-free threshold
curve (no per-cost retuning) and robustness to a miscalibrated belief, not a
stronger gate.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import offline_conformal_crc as base
import offline_capdepth_belief as cd

DSP = Path(__file__).resolve().parent / "v2_vr_sprint"
TOL_MM, RHO = 10.0, 3.0
KEYS = ("g", "acth", "norm")


def feats(cfg, m):
    po = m["post_release"]
    tgt = int(m["target_rc"][0]) * 2 + int(m["target_rc"][1])
    occl_w = float(cfg["occl_prior_weight"])
    est = _EST
    files = _FILES
    eid = m["episode_id"]
    out = {}
    for ud in (False, True):
        probs = po["front_probs_cal"]
        if ud and eid in files:
            probs = cd.adjust_probs(probs, cd.cap_test(files[eid], est[eid], TOL_MM), RHO)
        h = base.post_belief(probs, po["in_frame_front"], tgt, occl_w)
        hf = base.fuse_post(h, po["back_probs_cal"], po["in_frame_back"], occl_w)
        ev, gt = m["gt_event"], m["gt_post_slot_index"]
        gtd = base.FM if ev == "neighbor" else (base.AC if (ev != "occluded" or gt == tgt) else base.FM)
        a_f, a_u = base.best_disposition(h)[0], base.best_disposition(hf)[0]
        out[ud] = {
            "y": base.disp_loss(a_f, gtd) - base.disp_loss(a_u, gtd),
            "g": base.g_exec(h), "acth": base.action_entropy(h), "norm": base.norm_entropy(h),
            "_a_f": a_f, "_a_u": a_u, "_gt": gtd,
        }
    return out


def pava(xs, ys):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    x = [xs[i] for i in order]
    y = [float(ys[i]) for i in order]
    w = [1.0] * len(y)
    i = 0
    while i < len(y) - 1:
        if y[i] > y[i + 1] + 1e-15:
            t = w[i] + w[i + 1]
            y[i] = (y[i] * w[i] + y[i + 1] * w[i + 1]) / t
            w[i] = t
            del y[i + 1], w[i + 1], x[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    return x, y


def look(kx, ky, u):
    if u <= kx[0]:
        return ky[0]
    for i in range(len(kx) - 1, -1, -1):
        if u >= kx[i]:
            return ky[i]
    return ky[0]


def curve(mset, ud, key, kx, ky, costs):
    out = []
    for c in costs:
        relook = ok = 0
        for m in mset:
            f = _F[m["episode_id"]][ud]
            r = look(kx, ky, f[key]) > c
            relook += r
            ok += (f["_a_u"] if r else f["_a_f"]) == f["_gt"]
        out.append((relook / len(mset), ok / len(mset), c))
    return out


def ceiling(mset, ud, key):
    vals = sorted({round(_F[m["episode_id"]][ud][key], 4) for m in mset})
    best = None
    for th in vals + [max(vals) + 1e-3]:
        relook = ok = 0
        for m in mset:
            f = _F[m["episode_id"]][ud]
            r = f[key] >= th
            relook += r
            ok += (f["_a_u"] if r else f["_a_f"]) == f["_gt"]
        if ok == len(mset) and (best is None or relook < best):
            best = relook
    return None if best is None else best / len(mset)


_EST = {}
_FILES = {}
_F = {}


def main() -> None:
    global _EST, _FILES, _F
    cfg = json.loads((DSP / "frozen_config_v2.json").read_text())
    cfg = cfg.get("frozen_params", cfg)
    raw = [json.loads(l) for l in (DSP / "episode_dump_v2.jsonl").read_text().splitlines() if l.strip()]
    raw = [r for r in raw if r["split"] in ("val", "dev")]
    _EST = json.loads(cd.EST_HOLES.read_text())
    _FILES = {Path(p).stem.replace("depth_", ""): Path(p)
              for p in glob.glob(str(cd.DEPTH_DIR / "depth_*.npz"))}
    for m in raw:
        _F[m["episode_id"]] = feats(cfg, m)
    val = [m for m in raw if m["split"] == "val"]
    dev = [m for m in raw if m["split"] == "dev"]
    costs = [0.005 + i * 0.01 for i in range(40)]

    print("=== R-VOI vs the ceiling of its own statistic (Val-60 fit, Dev-180 eval, POST only)")
    for ud in (False, True):
        print(f"\n  {'+ cap depth' if ud else 'RGB only'}")
        for key in KEYS:
            kx, ky = pava([_F[m["episode_id"]][ud][key] for m in val],
                          [_F[m["episode_id"]][ud]["y"] for m in val])
            cur = curve(dev, ud, key, kx, ky, costs)
            full = [(r, a, c) for r, a, c in cur if a >= 0.9999]
            cel = ceiling(dev, ud, key)
            got = min(full)[0] if full else None
            if got is None:
                print(f"    u={key:5}  never reaches 100% acc (max {max(a for _, a, _ in cur) * 100:.1f}%)"
                      f"   ceiling {cel * 100:.1f}%")
            else:
                print(f"    u={key:5}  R-VOI {got * 100:5.1f}%   ceiling {cel * 100:5.1f}%"
                      f"   gap {(got - cel) * 100:+5.1f} pp")


if __name__ == "__main__":
    main()
