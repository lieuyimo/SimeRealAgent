#!/usr/bin/env python3
"""CC-VOI probe: test whether Counterfactual Credal-Gap VOI beats the baselines.

SEALED-SET DISCIPLINE
---------------------
This script NEVER reads the sealed test120 split. Calibration uses val60, and the
evaluation split is dev180. dev180 was used to TRAIN the slot classifier, so all
absolute numbers here are optimistic -- but the contamination applies equally to
every method, so the PAIRED ranking on dev180 is still informative. A definitive
test needs the fresh hardware dataset.

Three mechanisms under test, separately and combined:
  M1  counterfactual witness collapse (drop decision-irrelevant slots)
  M2  credal-gap VOI: max_{b in B_delta} [R_now(b) - R_after(b,v)] - c_move
  M3  directional one-parameter credal set B_delta = {(1-eta)b + eta*b_adv}

Baselines (norm_h / action_h / evoi / decision-risk g) are computed with the
frozen primitives imported from offline_conformal_crc.py, so their behaviour is
bit-identical to the sealed run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import offline_conformal_crc as base

ROOT = Path(__file__).resolve().parent
DSP = ROOT / "v2_vr_sprint"
DUMP = DSP / "episode_dump_v2.jsonl"
CFG = DSP / "frozen_config_v2.json"
OUT = DSP / "ccvoi_probe_v2.json"

PC, UT, AC, FM, HO = base.PC, base.UT, base.AC, base.FM, base.HO
LOSS = base.LOSS
TAU_EMP = 0.020

ETA_GRID = [i / 20.0 for i in range(21)]     # eta in [0, 1]
DELTA_GRID = [i / 20.0 for i in range(0, 17)]  # delta in [0, 0.80]
TILT_LAMBDA = 3.0                              # adversarial log-likelihood tilt


# --------------------------------------------------------------- data loading
def load_eps():
    rows = [json.loads(l) for l in DUMP.read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        if r["split"] == "test":
            continue  # sealed: never touched by this probe
        po = r["post_release"]
        pr = r["pre_grasp"]
        out.append(
            {
                "eid": r["episode_id"],
                "pid": int(r["pid"]),
                "split": r["split"],
                "regime": r["regime"],
                "gt_event": r["gt_event"],
                "target_idx": int(r["target_rc"][0]) * 2 + int(r["target_rc"][1]),
                "gt_actual_idx": r["gt_post_slot_index"],
                "pre_front_shift": pr["front_shift_est_mm"],
                "pre_front_vis": pr["front_visible_ratio"],
                "pre_nsol": pr["front_n_sol_mod180"],
                "pre_margin": pr["front_margin"],
                "pre_back_shift": pr["back_shift_est_mm"],
                "pre_back_vis": pr["back_visible_ratio"],
                "front_probs": po["front_probs_cal"],
                "back_probs": po["back_probs_cal"],
                "in_frame_front": po["in_frame_front"],
                "in_frame_back": po["in_frame_back"],
            }
        )
    return out


# ------------------------------------------------------ M1 witness collapse
def witness_collapse(hyps, target_idx):
    """Drop slots whose empty/occupied substitution cannot change the argmin action.

    For a non-target slot j, forcing it occupied makes the tube certainly be at j
    (action FLAG); forcing it empty removes it. If both give the same Bayes action
    as the current belief, j carries no decision-relevant information and is
    collapsed out of the variational自由度.
    """
    keep = [dict(h) for h in hyps]
    base_action, _ = base.best_disposition(keep)
    dropped = []
    for h in hyps:
        j = h["slot"]
        if j is None or j == target_idx or h["p"] <= 1e-9:
            continue
        # substitute: all mass on j
        alt = [{"p": 1.0 if x["slot"] == j else 0.0, "slot": x["slot"], "disp": x["disp"]} for x in hyps]
        alt = [x for x in alt if x["p"] > 0.0]
        a_occ, _ = base.best_disposition(alt)
        # substitute: j removed
        alt2 = [dict(x) for x in hyps if x["slot"] != j]
        if not alt2:
            continue
        alt2 = base.norm_hyps(alt2)
        a_emp, _ = base.best_disposition(alt2)
        if a_occ == base_action and a_emp == base_action:
            dropped.append(j)
    if not dropped:
        return hyps, dropped
    kept = [h for h in hyps if h["slot"] not in dropped]
    if not kept:
        return hyps, []
    return base.norm_hyps(kept), dropped


# ------------------------------------------------------------ M3 credal set
def adversarial_belief(hyps, lam=TILT_LAMBDA):
    """Tilt the belief toward states where the current Bayes action is most costly."""
    a_star, _ = base.best_disposition(hyps)
    w = []
    for h in hyps:
        ell = base.disp_loss(a_star, h["disp"])
        w.append(float(h["p"]) * math.exp(lam * ell))
    tot = sum(w)
    if tot <= 0:
        return [dict(h) for h in hyps]
    return [{"p": w[i] / tot, "slot": h["slot"], "disp": h["disp"]} for i, h in enumerate(hyps)]


def mix(b, b_adv, eta):
    return base.norm_hyps(
        [{"p": (1 - eta) * x["p"] + eta * y["p"], "slot": x["slot"], "disp": x["disp"]}
         for x, y in zip(b, b_adv)]
    )


# ---------------------------------------------------------------- M2 CC-VOI
def ccvoi_gain(hyps, p_vis, eps, delta, n_eta=None):
    """max_{eta in [0, delta]} [R_now(b_eta) - R_after(b_eta, v)]."""
    b_adv = adversarial_belief(hyps)
    gain0 = None
    best = -1e9
    for eta in ETA_GRID:
        if eta > delta + 1e-12:
            break
        b = hyps if eta == 0.0 else mix(hyps, b_adv, eta)
        r_now = base.best_disposition(b)[1]
        r_after = base.expected_post_obs_risk(b, p_vis, eps)
        g = r_now - r_after
        if gain0 is None:
            gain0 = g
        if g > best:
            best = g
    return float(best), float(gain0 if gain0 is not None else 0.0)


# ------------------------------------------------------------- episode runner
def run_episode_custom(ep, decide_pre, decide_post, cfg, collapse=False):
    shift_th = float(cfg["shift_thresh_mm"])
    vis_th = float(cfg["vis_occl_thresh"])
    occl_w = float(cfg["occl_prior_weight"])
    budget = 1

    hyps = base.pre_belief(
        ep["pre_front_shift"], ep["pre_front_vis"], ep["pre_nsol"], ep["pre_margin"],
        shift_th, vis_th, ep["target_idx"],
    )
    relook_pre = bool(decide_pre(hyps, budget)) and budget > 0
    if relook_pre:
        budget -= 1
        hyps = base.fuse_pre(hyps, ep["pre_back_shift"], ep["pre_back_vis"], shift_th, 0.50, 1.0)
    pre_act, _ = base.best_disposition(hyps)

    hyps = base.post_belief(ep["front_probs"], ep["in_frame_front"], ep["target_idx"], occl_w)
    if collapse:
        hyps, _ = witness_collapse(hyps, ep["target_idx"])
    relook_post = bool(decide_post(hyps, budget)) and budget > 0
    if relook_post:
        budget -= 1
        hyps = base.fuse_post(hyps, ep["back_probs"], ep["in_frame_back"], occl_w)
    post_act, _ = base.best_disposition(hyps)

    gt_pre, gt_post = gt_dispositions(ep)
    total = 0.0
    if pre_act != gt_pre:
        total += LOSS["handoff_human"] if pre_act == HO else (
            LOSS["wrong_slot"] if pre_act == PC else LOSS["false_alarm"])
    if post_act != gt_post:
        total += LOSS["false_accept"] if (post_act == AC and gt_post == FM) else (
            LOSS["handoff_human"] if post_act == HO else LOSS["false_alarm"])
    fa = (pre_act in base.ACCEPT_LIKE and gt_pre in base.ALERT_LIKE) or (
        post_act in base.ACCEPT_LIKE and gt_post in base.ALERT_LIKE)
    return {
        "relook_count": int(relook_pre) + int(relook_post),
        "loss": total,
        "false_accept": bool(fa),
        "both_ok": bool(pre_act == gt_pre and post_act == gt_post),
        "relook_post": bool(relook_post),
    }


def gt_dispositions(ep):
    ev = ep["gt_event"]
    if ev == "neighbor":
        return PC, FM
    if ev == "occluded":
        return PC, (AC if ep["gt_actual_idx"] == ep["target_idx"] else FM)
    if ev == "moved":
        return UT, AC
    return PC, AC


def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "relook_rate": sum(r["relook_count"] for r in rows) / n,
        "accuracy": sum(1 for r in rows if r["both_ok"]) / n,
        "loss": sum(r["loss"] for r in rows) / n,
        "fa": sum(1 for r in rows if r["false_accept"]) / n,
    }


def by_regime(rows, eps_by_eid):
    out = {}
    for reg in sorted({eps_by_eid[r["eid"]]["regime"] for r in rows}):
        sub = [r for r in rows if eps_by_eid[r["eid"]]["regime"] == reg]
        out[reg] = summarize(sub)
    return out


# --------------------------------------------------------------------- main
def main():
    cfg_all = json.loads(CFG.read_text())
    cfg = cfg_all.get("frozen_params", cfg_all)
    eps = load_eps()
    by_eid = {e["eid"]: e for e in eps}
    val = [e for e in eps if e["split"] == "val"]
    ev = [e for e in eps if e["split"] == "dev"]
    dev_pids = sorted({e["pid"] for e in ev})
    print(f"split sizes  val={len(val)}  dev={len(ev)}  (test120 SEALED, not read)")

    p_vis = float(cfg["p_vis_back"])
    eps_ch = float(cfg["obs_error_rate_val"])
    c_move = float(cfg["c_move_back"])

    results = {"sealed_test_touched": False, "eval_split": "dev", "calib_split": "val"}

    # ---------- mathematical sanity: is the credal max ever below point EVOI?
    print("\n[math] credal max vs point estimate of [R_now - R_after]")
    checked = 0
    viol = 0
    for e in val:
        hyps = base.post_belief(e["front_probs"], e["in_frame_front"], e["target_idx"], float(cfg["occl_prior_weight"]))
        gmax, g0 = ccvoi_gain(hyps, p_vis, eps_ch, 0.5)
        checked += 1
        if gmax < g0 - 1e-12:
            viol += 1
    print(f"       episodes checked = {checked}, cases with max_gain < point_gain = {viol}")
    print("       (0 violations confirms the credal max is monotone: it can only raise the gain)")
    results["credal_max_violations"] = viol

    # ---------- calibrate every method on val60 under the same constraint
    def calibrate(fn, grid):
        best = None
        for th in grid:
            rows = [dict(fn(e, th), eid=e["eid"]) for e in val]
            s = summarize(rows)
            if s["loss"] <= TAU_EMP and s["fa"] <= 0.0:
                best = (th, s)
        return best

    def make_ccvoi(delta, collapse):
        def decide(hyps, budget):
            g, _ = ccvoi_gain(hyps, p_vis, eps_ch, delta)
            return g > c_move
        def run(e, th=None):
            return run_episode_custom(
                e,
                lambda h, b: (ccvoi_gain(h, p_vis, eps_ch, delta)[0] > c_move),
                decide, cfg, collapse=collapse)
        return run

    def make_baseline(kind):
        """Build the policy from the swept threshold (must NOT be captured at 0)."""
        def f(e, th=None):
            pol = "evoi" if kind == "evoi" else (kind if th is None else (kind, th))
            return base.run_episode(e, pol, cfg)
        return f

    methods = {}
    # baselines with their natural one-parameter calibration
    methods["norm_h"] = (calibrate(make_baseline("norm_h"), [0.25 + i * 0.02 for i in range(38)]),
                         lambda th: ("norm_h", th))
    methods["action_h"] = (calibrate(make_baseline("action_h"), [0.25 + i * 0.02 for i in range(38)]),
                           lambda th: ("action_h", th))
    methods["evoi"] = (calibrate(make_baseline("evoi"), [0.0]), lambda th: "evoi")
    methods["decision_g"] = (calibrate(make_baseline("g_lambda"), [0.02 + i * 0.005 for i in range(60)]),
                             lambda th: ("g_lambda", th))

    # CC-VOI variants
    for tag, collapse in (("ccvoi_collapse", True), ("ccvoi_plain", False)):
        best = None
        for delta in DELTA_GRID:
            fn = make_ccvoi(delta, collapse)
            rows = [dict(fn(e), eid=e["eid"]) for e in val]
            s = summarize(rows)
            if s["loss"] <= TAU_EMP and s["fa"] <= 0.0:
                best = (delta, s)
        methods[tag] = (best, lambda th: th)

    # M1 alone: collapse with the plain EVOI gate
    def evoi_collapse(e, th=None):
        return run_episode_custom(
            e,
            lambda h, b: base.decide("evoi", "pre", h, b, cfg),
            lambda h, b: base.decide("evoi", "post", h, b, cfg),
            cfg, collapse=True)
    methods["evoi_collapse_only"] = (calibrate(evoi_collapse, [0.0]), lambda th: th)

    # ---------- evaluate on dev180
    print("\n=== CALIBRATION (val60) + EVALUATION (dev180, proxy holdout) ===")
    print(f"{'method':22} {'param':>8} {'val loss':>9} {'val relk':>9} | "
          f"{'dev relk':>9} {'dev acc':>8} {'dev loss':>9} {'dev FA':>7}")
    table = {}
    for name, (cal, build) in methods.items():
        if cal is None:
            print(f"{name:22} {'INFEASIBLE':>8}")
            table[name] = None
            continue
        th, s_val = cal
        if isinstance(build(th), str):
            pol = build(th)
            fn = lambda e, _t=None, _p=pol: base.run_episode(e, _p, cfg)
        elif name.startswith("ccvoi"):
            fn = lambda e, _d=th, _c=(name == "ccvoi_collapse"): run_episode_custom(
                e,
                lambda h, b, d=_d, cc=_c: (ccvoi_gain(h, p_vis, eps_ch, d)[0] > c_move),
                lambda h, b, d=_d, cc=_c: (ccvoi_gain(h, p_vis, eps_ch, d)[0] > c_move),
                cfg, collapse=_c)
        elif name == "evoi_collapse_only":
            fn = evoi_collapse
        else:
            pol = build(th)
            fn = lambda e, _t=None, _p=pol: base.run_episode(e, _p, cfg)

        rows = [dict(fn(e), eid=e["eid"]) for e in ev]
        s = summarize(rows)
        table[name] = {
            "param": th, "val": s_val, "dev": s, "by_regime": by_regime(rows, by_eid)
        }
        print(f"{name:22} {th:8.3f} {s_val['loss']:9.4f} {s_val['relook_rate']*100:8.1f}% | "
              f"{s['relook_rate']*100:8.1f}% {s['accuracy']:8.4f} {s['loss']:9.4f} {s['fa']:7.4f}")

    # ---------- per-regime focus on the non-target occlusion failure
    print("\n=== post_nontarget_occluded relook rate (the claimed M1 win) ===")
    for name in ("action_h", "decision_g", "evoi", "ccvoi_collapse", "ccvoi_plain", "evoi_collapse_only"):
        t = table.get(name)
        if not t:
            continue
        r = t["by_regime"].get("post_nontarget_occluded")
        if r:
            print(f"  {name:22} relook {r['relook_rate']*100:5.1f}%  acc {r['accuracy']:.3f}  n={r['n']}")

    results["table"] = table
    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
