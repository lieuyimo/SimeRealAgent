#!/usr/bin/env python3
"""R-VOI probe: fit one monotone map from a 1-D uncertainty statistic to the
REALIZED value of information, then gate relooking on V_hat(u) > c_move.

Distinction from plug-in EVOI
-----------------------------
Plug-in EVOI evaluates  R_now(b) - R_after(b,v)  which (a) inherits every
miscalibration of b, (b) is capped at R_now <= L_handoff = 0.24 because handoff
is in the action set, and (c) assumes a constant scalar confusion channel. The
realized value

  y_i = L(a_front(x_i), s_i) - L(a_fused(x_i, o_v), s_i)          in [-1.65, +1.65]

is measured against the TRUE disposition, so it is not capped at 0.24 and does not
inherit the belief's optimism. Fitting E[y | u(x)] once on val60 and thresholding
at c_move therefore needs NO per-cost retuning, whereas Action-H(c) needs one
retuning per cost.

Both observations (front and back) exist for every episode in the dump, so the
realized label is available offline for all episodes, not only those a policy
happened to relook on.

SEALED-SET DISCIPLINE: test120 is never read. Fit on val60, evaluate on dev180.
dev180 trained the classifier, so absolute numbers are optimistic for every method
equally; the paired ranking is what is informative.
"""

from __future__ import annotations

import json
from pathlib import Path

import offline_conformal_crc as base

ROOT = Path(__file__).resolve().parent
DSP = ROOT / "v2_vr_sprint"
OUT = DSP / "rvoi_probe_v2.json"

PC, UT, AC, FM, HO = base.PC, base.UT, base.AC, base.FM, base.HO
LOSS = base.LOSS
C_GRID = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]


# ------------------------------------------------------------------ utilities
def pava(xs, ys):
    """Isotonic (non-decreasing) regression by pool-adjacent-violators.

    Returns (knots_x, knots_y) sorted by x, suitable for step interpolation.
    """
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    x = [xs[i] for i in order]
    y = [float(ys[i]) for i in order]
    w = [1.0] * len(y)
    # PAVA with weights
    i = 0
    while i < len(y) - 1:
        if y[i] > y[i + 1] + 1e-15:
            tot = w[i] + w[i + 1]
            y[i] = (y[i] * w[i] + y[i + 1] * w[i + 1]) / tot
            w[i] = tot
            del y[i + 1]
            del w[i + 1]
            del x[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    return x, y


def lookup(knots_x, knots_y, u):
    """Right-continuous step lookup, clamped at the ends."""
    if not knots_x:
        return 0.0
    if u <= knots_x[0]:
        return knots_y[0]
    for i in range(len(knots_x) - 1, -1, -1):
        if u >= knots_x[i]:
            return knots_y[i]
    return knots_y[0]


# ---------------------------------------------------------------- state build
def gt_dispositions(ep):
    ev = ep["gt_event"]
    if ev == "neighbor":
        return PC, FM
    if ev == "occluded":
        return PC, (AC if ep["gt_actual_idx"] == ep["target_idx"] else FM)
    if ev == "moved":
        return UT, AC
    return PC, AC


def checkpoint_state(ep, cfg):
    """Return per-checkpoint (front loss, fused loss, u statistics)."""
    shift_th = float(cfg["shift_thresh_mm"])
    vis_th = float(cfg["vis_occl_thresh"])
    occl_w = float(cfg["occl_prior_weight"])
    gt_pre, gt_post = gt_dispositions(ep)

    # ---- PRE_GRASP
    h_pre = base.pre_belief(
        ep["pre_front_shift"], ep["pre_front_vis"], ep["pre_nsol"], ep["pre_margin"],
        shift_th, vis_th, ep["target_idx"],
    )
    a_pre_f, _ = base.best_disposition(h_pre)
    h_pre_fused = base.fuse_pre(h_pre, ep["pre_back_shift"], ep["pre_back_vis"], shift_th, 0.50, 1.0)
    a_pre_u, _ = base.best_disposition(h_pre_fused)

    # ---- POST_RELEASE
    h_post = base.post_belief(ep["front_probs"], ep["in_frame_front"], ep["target_idx"], occl_w)
    a_post_f, _ = base.best_disposition(h_post)
    h_post_fused = base.fuse_post(h_post, ep["back_probs"], ep["in_frame_back"], occl_w)
    a_post_u, _ = base.best_disposition(h_post_fused)

    return {
        "pre": {
            "loss_front": base.disp_loss(a_pre_f, gt_pre),
            "loss_fused": base.disp_loss(a_pre_u, gt_pre),
            "u_g": base.g_exec(h_pre),
            "u_acth": base.action_entropy(h_pre),
            "u_norm": base.norm_entropy(h_pre),
        },
        "post": {
            "loss_front": base.disp_loss(a_post_f, gt_post),
            "loss_fused": base.disp_loss(a_post_u, gt_post),
            "u_g": base.g_exec(h_post),
            "u_acth": base.action_entropy(h_post),
            "u_norm": base.norm_entropy(h_post),
        },
    }


# ------------------------------------------------------------------- R-VOI
def build_rvoi(fit_rows, u_key):
    """Fit V_hat(u) separately for each checkpoint on the calibration split."""
    folds = {}
    for ck in ("pre", "post"):
        xs = [r[ck][u_key] for r in fit_rows]
        ys = [r[ck]["loss_front"] - r[ck]["loss_fused"] for r in fit_rows]
        folds[ck] = pava(xs, ys)
    return folds


def rvoi_decide(folds, ck, u, c_move):
    kx, ky = folds[ck]
    return lookup(kx, ky, u) > c_move


def run_rvoi(ep, state, folds, c_move, cfg):
    """Two-checkpoint run with budget 1, gating each checkpoint on V_hat(u)."""
    shift_th = float(cfg["shift_thresh_mm"])
    vis_th = float(cfg["vis_occl_thresh"])
    occl_w = float(cfg["occl_prior_weight"])
    gt_pre, gt_post = gt_dispositions(ep)
    budget = 1

    h = base.pre_belief(
        ep["pre_front_shift"], ep["pre_front_vis"], ep["pre_nsol"], ep["pre_margin"],
        shift_th, vis_th, ep["target_idx"],
    )
    rel_pre = bool(rvoi_decide(folds, "pre", state["pre"]["u_g"], c_move)) and budget > 0
    if rel_pre:
        budget -= 1
        h = base.fuse_pre(h, ep["pre_back_shift"], ep["pre_back_vis"], shift_th, 0.50, 1.0)
    a_pre, _ = base.best_disposition(h)

    h = base.post_belief(ep["front_probs"], ep["in_frame_front"], ep["target_idx"], occl_w)
    rel_post = bool(rvoi_decide(folds, "post", state["post"]["u_g"], c_move)) and budget > 0
    if rel_post:
        budget -= 1
        h = base.fuse_post(h, ep["back_probs"], ep["in_frame_back"], occl_w)
    a_post, _ = base.best_disposition(h)

    tot = 0.0
    if a_pre != gt_pre:
        tot += LOSS["handoff_human"] if a_pre == HO else (
            LOSS["wrong_slot"] if a_pre == PC else LOSS["false_alarm"])
    if a_post != gt_post:
        tot += LOSS["false_accept"] if (a_post == AC and gt_post == FM) else (
            LOSS["handoff_human"] if a_post == HO else LOSS["false_alarm"])
    fa = (a_pre in base.ACCEPT_LIKE and gt_pre in base.ALERT_LIKE) or (
        a_post in base.ACCEPT_LIKE and gt_post in base.ALERT_LIKE)
    return {
        "relook_count": int(rel_pre) + int(rel_post),
        "loss": tot,
        "false_accept": bool(fa),
        "both_ok": bool(a_pre == gt_pre and a_post == gt_post),
    }


def summarize(rows, c=0.0):
    n = len(rows)
    loss = sum(r["loss"] for r in rows) / n
    rel = sum(r["relook_count"] for r in rows) / n
    return {
        "relook": rel,
        "acc": sum(1 for r in rows if r["both_ok"]) / n,
        "loss": loss,
        "fa": sum(1 for r in rows if r["false_accept"]) / n,
        "total": loss + c * rel,
    }


# ---------------------------------------------------------------------- main
def main():
    cfg_all = json.loads((DSP / "frozen_config_v2.json").read_text())
    cfg = cfg_all.get("frozen_params", cfg_all)
    eps_all = [json.loads(l) for l in (DSP / "episode_dump_v2.jsonl").read_text().splitlines() if l.strip()]
    eps_all = [e for e in eps_all if e["split"] in ("val", "dev")]
    val_meta = [e for e in eps_all if e["split"] == "val"]
    dev_meta = [e for e in eps_all if e["split"] == "dev"]
    print(f"val={len(val_meta)}  dev={len(dev_meta)}   (test120 SEALED, not read)")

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

    val = [mk(m) for m in val_meta]
    dev = [mk(m) for m in dev_meta]
    st_val = [checkpoint_state(e, cfg) for e in val]
    st_dev = [checkpoint_state(e, cfg) for e in dev]

    # ---- what does the realized value of information actually look like?
    print("\n[realized VOI]  y = L(front) - L(fused), measured against the true disposition")
    for ck in ("pre", "post"):
        ys = [s[ck]["loss_front"] - s[ck]["loss_fused"] for s in st_val]
        pos = sum(1 for y in ys if y > 1e-9)
        neg = sum(1 for y in ys if y < -1e-9)
        print(f"  {ck:5}  mean={sum(ys)/len(ys):+.4f}  max={max(ys):+.4f}  "
              f"positive={pos}/{len(ys)}  negative={neg}/{len(ys)}")
    folds = build_rvoi(st_val, "u_g")
    print("\n  fitted monotone map V_hat(u_g):")
    for ck in ("pre", "post"):
        kx, ky = folds[ck]
        pts = ", ".join(f"{x:.3f}->{y:+.3f}" for x, y in list(zip(kx, ky))[:8])
        print(f"    {ck:5} knots={len(kx)}  {pts}{' ...' if len(kx) > 8 else ''}")
        print(f"          max V_hat = {max(ky):+.4f}   (plug-in EVOI is capped at L_handoff = 0.24)")

    # ---- baselines: per-cost retuning on val (they get 10 retunings)
    def baseline_rows(pol):
        return [dict(base.run_episode(e, pol, cfg), eid=e["eid"]) for e in dev]

    print("\n[cross-cost comparison on dev180]  total = loss + c * relook_rate")
    print(f"{'c':>5} | {'R-VOI (1 fit)':>22} | {'Action-H(c) retuned':>22} | {'EVOI (no retune)':>22}")
    table = {}
    for c in C_GRID:
        # R-VOI, one fit for all costs
        rv = [dict(run_rvoi(e, s, folds, c, cfg), eid=e["eid"]) for e, s in zip(dev, st_dev)]
        s_rv = summarize(rv, c)

        # action_h retuned per cost on val
        best = None
        for th in [0.25 + i * 0.02 for i in range(38)]:
            rows_v = [dict(base.run_episode(e, ("action_h", th), cfg), eid=e["eid"]) for e in val]
            sv = summarize(rows_v, c)
            if best is None or sv["total"] < best[1]["total"]:
                best = (th, sv)
        s_ah = summarize(baseline_rows(("action_h", best[0])), c)

        # EVOI, frozen c_move inside the policy, no retuning knob
        s_ev = summarize(baseline_rows("evoi"), c)

        table[str(c)] = {"rvoi": s_rv, "action_h": s_ah, "evoi": s_ev,
                         "action_h_thresh": best[0]}
        def fmt(s):
            return f"{s['total']:.4f} ({s['acc']*100:.1f}/{s['relook']*100:.1f})"
        print(f"{c:5.2f} | {fmt(s_rv):>22} | {fmt(s_ah):>22} | {fmt(s_ev):>22}")

    # ---- verdict at the two operating points that matter
    print("\n[verdict]  accuracy / relook% at matched accuracy")
    for c in (0.04, 0.12, 0.25):
        r = table[str(c)]
        print(f"  c={c:.2f}  R-VOI {r['rvoi']['acc']*100:.1f}/{r['rvoi']['relook']*100:.1f}   "
              f"Action-H {r['action_h']['acc']*100:.1f}/{r['action_h']['relook']*100:.1f}   "
              f"EVOI {r['evoi']['acc']*100:.1f}/{r['evoi']['relook']*100:.1f}")

    OUT.write_text(json.dumps({"table": table,
                               "max_vhat": {ck: max(folds[ck][1]) for ck in folds}}, indent=2))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
