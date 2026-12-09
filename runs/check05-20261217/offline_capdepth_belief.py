#!/usr/bin/env python3
"""Method two: test whether the depth cap echo moves the relook/accuracy frontier.

Mechanism (deliberately conservative, in response to the counterfactual-collapse
failure that drove false-accept to 28%):

  * NEVER delete a slot.
  * NEVER move probability mass between slots.
  * Only adjust the three class probabilities WITHIN a slot, then hand the result
    to the frozen slot_probs_to_post_belief(), so the single-tube invariant and
    all normalisation machinery are untouched.

Per slot the depth test at the ideal cap plane returns one of
  PRESENT  |err| <= TOL      -> a cap surface is there, the tube is in this slot
  BLOCKED  err < -TOL        -> the ray hit something nearer, line of sight blocked
  ABSENT   err > +TOL        -> the ray passed over the rack, no tube here
  UNKNOWN  no valid sample

Adjustment with a single a-priori strength rho (3.0, sensitivity at 2 and 5):
  PRESENT: occupied *= rho,  empty /= rho,  occluded /= rho
  ABSENT : empty    *= rho,  occupied /= rho, occluded /= rho
  BLOCKED / UNKNOWN: unchanged

Projection uses the ESTIMATED hole positions from the manifest (registration P95
0.82-0.90 mm), never the simulator ground truth.

SEALED-SET DISCIPLINE: test120 is never read. Thresholds are calibrated on val60,
evaluation is on dev180.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np

import offline_conformal_crc as base

ROOT = Path(__file__).resolve().parent
DSP = ROOT / "v2_vr_sprint"
DEPTH_DIR = ROOT / "depth_probe" / "maps"
EST_HOLES = ROOT / "depth_probe" / "est_holes.json"
OUT = DSP / "capdepth_probe_v2.json"

CAP_TOP_Z = 0.006 + 0.115
TOL_MM = 10.0
RHO = 3.0
RHO_SENS = (2.0, 3.0, 5.0)
TAU_EMP = 0.020


# --------------------------------------------------------------- depth test
def cap_test(npz_path: Path, est_holes, tol_mm=TOL_MM):
    """Return per-slot ('present'|'absent'|'blocked'|'unknown', err_mm)."""
    d = np.load(npz_path, allow_pickle=True)
    dep, k, cp, rc = d["depth_range"], d["k"], d["cp"], d["rc"]
    fx, fy, cx, cy = [float(v) for v in k]
    R = rc.reshape(3, 3)
    rad = 2
    out = []
    for idx in range(10):
        hp = np.asarray(est_holes[idx], dtype=float)
        pw = hp + np.array([0.0, 0.0, 0.115])
        pc = R.T @ (pw - cp)
        z = -pc[2]
        if z <= 1e-6:
            out.append(("unknown", None))
            continue
        u = cx + fx * pc[0] / z
        v = cy - fy * pc[1] / z
        ui, vi = int(round(u)), int(round(v))
        if not (rad <= ui < dep.shape[1] - rad and rad <= vi < dep.shape[0] - rad):
            out.append(("unknown", None))
            continue
        dv = R @ np.array([(u - cx) / fx, -(v - cy) / fy, -1.0])
        dv = dv / np.linalg.norm(dv)
        if abs(dv[2]) < 1e-6:
            out.append(("unknown", None))
            continue
        t_exp = (CAP_TOP_Z - cp[2]) / dv[2]
        win = dep[vi - rad: vi + rad + 1, ui - rad: ui + rad + 1]
        if t_exp <= 0 or np.isnan(win).mean() > 0.4:
            out.append(("unknown", None))
            continue
        meas = float(np.nanmedian(win))
        err = (meas - t_exp) * 1000.0
        if abs(err) <= tol_mm:
            out.append(("present", err))
        elif err < -tol_mm:
            out.append(("blocked", err))
        else:
            out.append(("absent", err))
    return out


def adjust_probs(slot_probs, classes, rho=RHO):
    """Within-slot likelihood adjustment only. No mass leaves a slot."""
    out = []
    for i, row in enumerate(slot_probs):
        p_empty, p_occ, p_occl = [float(x) for x in row]
        c = classes[i][0]
        if c == "present":
            p_occ *= rho
            p_empty /= rho
            p_occl /= rho
        elif c == "absent":
            p_empty *= rho
            p_occ /= rho
            p_occl /= rho
        tot = p_empty + p_occ + p_occl
        if tot <= 0:
            out.append([float(x) for x in row])
        else:
            out.append([p_empty / tot, p_occ / tot, p_occl / tot])
    return out


# --------------------------------------------------------------- runner
def gt_dispositions(ep):
    ev = ep["gt_event"]
    if ev == "neighbor":
        return base.PC, base.FM
    if ev == "occluded":
        return base.PC, (base.AC if ep["gt_actual_idx"] == ep["target_idx"] else base.FM)
    if ev == "moved":
        return base.UT, base.AC
    return base.PC, base.AC


def run_episode_depth(ep, policy, cfg, depth_classes, rho=RHO, use_depth=True):
    shift_th = float(cfg["shift_thresh_mm"])
    vis_th = float(cfg["vis_occl_thresh"])
    occl_w = float(cfg["occl_prior_weight"])
    gt_pre, gt_post = gt_dispositions(ep)
    budget = 1

    h = base.pre_belief(
        ep["pre_front_shift"], ep["pre_front_vis"], ep["pre_nsol"], ep["pre_margin"],
        shift_th, vis_th, ep["target_idx"],
    )
    rel_pre = base.decide(policy, "pre", h, budget, cfg) and budget > 0
    if rel_pre:
        budget -= 1
        h = base.fuse_pre(h, ep["pre_back_shift"], ep["pre_back_vis"], shift_th, 0.50, 1.0)
    a_pre, _ = base.best_disposition(h)

    probs = ep["front_probs"]
    if use_depth and depth_classes is not None:
        probs = adjust_probs(probs, depth_classes, rho)
    h = base.post_belief(probs, ep["in_frame_front"], ep["target_idx"], occl_w)
    rel_post = base.decide(policy, "post", h, budget, cfg) and budget > 0
    if rel_post:
        budget -= 1
        h = base.fuse_post(h, ep["back_probs"], ep["in_frame_back"], occl_w)
    a_post, _ = base.best_disposition(h)

    tot = 0.0
    if a_pre != gt_pre:
        tot += base.LOSS["handoff_human"] if a_pre == base.HO else (
            base.LOSS["wrong_slot"] if a_pre == base.PC else base.LOSS["false_alarm"])
    if a_post != gt_post:
        tot += base.LOSS["false_accept"] if (a_post == base.AC and gt_post == base.FM) else (
            base.LOSS["handoff_human"] if a_post == base.HO else base.LOSS["false_alarm"])
    fa = (a_pre in base.ACCEPT_LIKE and gt_pre in base.ALERT_LIKE) or (
        a_post in base.ACCEPT_LIKE and gt_post in base.ALERT_LIKE)
    return {
        "relook_count": int(rel_pre) + int(rel_post),
        "loss": tot,
        "false_accept": bool(fa),
        "both_ok": bool(a_pre == gt_pre and a_post == gt_post),
    }


def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "relook": sum(r["relook_count"] for r in rows) / n,
        "acc": sum(1 for r in rows if r["both_ok"]) / n,
        "loss": sum(r["loss"] for r in rows) / n,
        "fa": sum(1 for r in rows if r["false_accept"]) / n,
    }


def by_regime(rows, regime_of):
    out = {}
    for reg in sorted({regime_of[r["eid"]] for r in rows}):
        sub = [r for r in rows if regime_of[r["eid"]] == reg]
        out[reg] = summarize(sub)
    return out


# ------------------------------------------------------------------ main
def main():
    cfg_all = json.loads((DSP / "frozen_config_v2.json").read_text())
    cfg = cfg_all.get("frozen_params", cfg_all)
    raw = [json.loads(l) for l in (DSP / "episode_dump_v2.jsonl").read_text().splitlines() if l.strip()]
    raw = [r for r in raw if r["split"] in ("val", "dev")]
    est = json.loads(EST_HOLES.read_text())

    def mk(m):
        pr, po = m["pre_grasp"], m["post_release"]
        return {
            "eid": m["episode_id"], "split": m["split"], "regime": m["regime"],
            "gt_event": m["gt_event"],
            "target_idx": int(m["target_rc"][0]) * 2 + int(m["target_rc"][1]),
            "gt_actual_idx": m["gt_post_slot_index"],
            "pre_front_shift": pr["front_shift_est_mm"],
            "pre_front_vis": pr["front_visible_ratio"],
            "pre_nsol": pr["front_n_sol_mod180"], "pre_margin": pr["front_margin"],
            "pre_back_shift": pr["back_shift_est_mm"],
            "pre_back_vis": pr["back_visible_ratio"],
            "front_probs": po["front_probs_cal"], "back_probs": po["back_probs_cal"],
            "in_frame_front": po["in_frame_front"], "in_frame_back": po["in_frame_back"],
        }

    eps = [mk(m) for m in raw]
    regime_of = {e["eid"]: e["regime"] for e in eps}

    # ---- depth classes
    files = {Path(p).stem.replace("depth_", ""): Path(p) for p in glob.glob(str(DEPTH_DIR / "depth_*.npz"))}
    missing = [e["eid"] for e in eps if e["eid"] not in files and e["eid"] in est]
    dcls = {}
    for e in eps:
        p = files.get(e["eid"])
        if p is None or e["eid"] not in est:
            dcls[e["eid"]] = None
            continue
        dcls[e["eid"]] = cap_test(p, est[e["eid"]])
    covered = sum(1 for v in dcls.values() if v is not None)
    print(f"episodes={len(eps)}  depth coverage={covered}  missing={len(missing)}")

    # ---- class distribution by regime
    print("\n[cap test] per-slot class distribution by regime")
    for reg in sorted(set(regime_of.values())):
        cnt = {"present": 0, "absent": 0, "blocked": 0, "unknown": 0}
        ep_cnt = 0
        for e in eps:
            if e["regime"] != reg or dcls[e["eid"]] is None:
                continue
            ep_cnt += 1
            for c, _ in dcls[e["eid"]]:
                cnt[c] += 1
        if ep_cnt:
            print(f"  {reg:24} episodes={ep_cnt:3}  " +
                  "  ".join(f"{k}={v}" for k, v in cnt.items()))

    # ---- does the depth test agree with the truth?
    print("\n[cap test vs truth] for the slot that actually holds the tube")
    agree = present = blocked = absent = 0
    for e in eps:
        dc = dcls[e["eid"]]
        if dc is None:
            continue
        c, _ = dc[e["gt_actual_idx"]]
        agree += 1
        present += c == "present"
        blocked += c == "blocked"
        absent += c == "absent"
    print(f"  present {present}/{agree}   blocked {blocked}/{agree}   absent {absent}/{agree}")

    val = [e for e in eps if e["split"] == "val"]
    dev = [e for e in eps if e["split"] == "dev"]

    def evaluate(e_list, policy, use_depth, rho=RHO):
        return [dict(run_episode_depth(e, policy, cfg, dcls[e["eid"]], rho, use_depth), eid=e["eid"])
                for e in e_list]

    def calibrate(key, kind, use_depth, rho=RHO):
        """Pick the threshold on val with loss <= TAU and FA = 0, maximise the threshold."""
        best = None
        grid = [0.25 + i * 0.02 for i in range(38)] if kind == "action_h" else [0.02 + i * 0.005 for i in range(60)]
        for th in grid:
            pol = (kind, th) if kind != "evoi" else "evoi"
            s = summarize(evaluate(val, pol, use_depth, rho))
            if s["loss"] <= TAU_EMP and s["fa"] <= 0.0:
                best = (th, s)
        return best

    print("\n=== val60 calibration -> dev180 evaluation ===")
    print(f"{'gate':12} {'depth':>6} {'param':>7} {'val loss':>9} {'val relk':>9} | "
          f"{'dev relk':>9} {'dev acc':>8} {'dev loss':>9} {'dev FA':>7}")
    table = {}
    for kind in ("evoi", "action_h", "g_lambda"):
        for use_depth in (False, True):
            cal = calibrate(kind, kind, use_depth)
            tag = f"{kind}{'+depth' if use_depth else ''}"
            if cal is None:
                print(f"{kind:12} {str(use_depth):>6} {'INFEASIBLE':>7}")
                table[tag] = None
                continue
            th, sv = cal
            pol = (kind, th) if kind != "evoi" else "evoi"
            rows = evaluate(dev, pol, use_depth)
            sd = summarize(rows)
            table[tag] = {"param": th, "val": sv, "dev": sd,
                          "by_regime": by_regime(rows, regime_of)}
            print(f"{kind:12} {str(use_depth):>6} {th:7.3f} {sv['loss']:9.4f} {sv['relook']*100:8.1f}% | "
                  f"{sd['relook']*100:8.1f}% {sd['acc']:8.4f} {sd['loss']:9.4f} {sd['fa']:7.4f}")

    # ---- rho sensitivity for the best gate
    print("\n=== rho sensitivity (gate = evoi) ===")
    for rho in RHO_SENS:
        cal = calibrate("evoi", "evoi", True, rho)
        if cal is None:
            print(f"  rho={rho:.1f}  INFEASIBLE")
            continue
        sd = summarize(evaluate(dev, "evoi", True, rho))
        print(f"  rho={rho:.1f}  dev relook={sd['relook']*100:5.1f}%  acc={sd['acc']:.4f}  "
              f"loss={sd['loss']:.4f}  FA={sd['fa']:.4f}")

    OUT.write_text(json.dumps({"covered": covered, "table": table,
                               "tol_mm": TOL_MM, "rho": RHO}, indent=2))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
