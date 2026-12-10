#!/usr/bin/env python3
"""Diagnose which uncertainty statistic best predicts "a relook was worth it".

Answers two questions without touching the sealed split or fitting any policy:

  1. Ranking quality: AUC of each statistic for predicting y > 0 on Dev-180,
     where y is the realized value of information measured against the true
     disposition. This is sample-efficient information, not threshold tuning.
  2. Ceiling: for each statistic, the minimum relook rate that still attains
     100% accuracy when only that statistic gates the POST_RELEASE decision.

Run for both modalities: the route is a diagnostic, never a candidate method.
The headline result is that the ranking FLIPS with the input modality, so no
claim of the form "gate X is best" is stable.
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


def build(cfg, use_depth: bool):
    raw = [json.loads(l) for l in (DSP / "episode_dump_v2.jsonl").read_text().splitlines() if l.strip()]
    raw = [r for r in raw if r["split"] == "dev"]
    est = json.loads(cd.EST_HOLES.read_text())
    files = {Path(p).stem.replace("depth_", ""): Path(p)
             for p in glob.glob(str(cd.DEPTH_DIR / "depth_*.npz"))}
    occl_w = float(cfg["occl_prior_weight"])
    rows = []
    for m in raw:
        po = m["post_release"]
        tgt = int(m["target_rc"][0]) * 2 + int(m["target_rc"][1])
        probs = po["front_probs_cal"]
        eid = m["episode_id"]
        if use_depth and eid in files:
            probs = cd.adjust_probs(probs, cd.cap_test(files[eid], est[eid], TOL_MM), RHO)
        h = base.post_belief(probs, po["in_frame_front"], tgt, occl_w)
        hf = base.fuse_post(h, po["back_probs_cal"], po["in_frame_back"], occl_w)
        ev, gt = m["gt_event"], m["gt_post_slot_index"]
        gtd = base.FM if ev == "neighbor" else (base.AC if (ev != "occluded" or gt == tgt) else base.FM)
        a_f, a_u = base.best_disposition(h)[0], base.best_disposition(hf)[0]
        rows.append({
            "y": base.disp_loss(a_f, gtd) - base.disp_loss(a_u, gtd),
            "g": base.g_exec(h), "acth": base.action_entropy(h), "norm": base.norm_entropy(h),
            "_a_f": a_f, "_a_u": a_u, "_gt": gtd,
        })
    return rows


def auc(rows, key):
    pos = [r[key] for r in rows if r["y"] > 1e-9]
    neg = [r[key] for r in rows if r["y"] <= 1e-9]
    if not pos or not neg:
        return float("nan")
    s = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def ceiling(rows, key):
    vals = sorted({round(r[key], 4) for r in rows}) + [max(r[key] for r in rows) + 1e-3]
    best = None
    for th in vals:
        relook = sum(1 for r in rows if r[key] >= th)
        ok = sum(1 for r in rows if (r["_a_u"] if r[key] >= th else r["_a_f"]) == r["_gt"])
        if ok == len(rows) and (best is None or relook < best):
            best = relook
    return None if best is None else best / len(rows)


def main() -> None:
    cfg = json.loads((DSP / "frozen_config_v2.json").read_text())
    cfg = cfg.get("frozen_params", cfg)
    for tag, use_depth in (("RGB only", False), ("+ cap depth", True)):
        rows = build(cfg, use_depth)
        print(f"\n=== {tag}  (Dev-180, POST only, same belief, statistic swapped)")
        print(f"    episodes with y > 0 : {sum(1 for r in rows if r['y'] > 1e-9)}/{len(rows)}")
        for k in KEYS:
            c = ceiling(rows, k)
            print(f"    {k:5} AUC={auc(rows, k):.4f}   min relook @100% acc = "
                  f"{'none' if c is None else f'{c * 100:.1f}%'}")


if __name__ == "__main__":
    main()
