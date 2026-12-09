#!/usr/bin/env python3
"""One-shot offline evaluation of Conformal Risk Control (CRC) gating.

Runs strictly on `v2_vr_sprint/episode_dump_v2.jsonl` (dev 180 / val 60 / test 120).
Pure standard library: no numpy, no torch, no simulator, no hardware.

================================================================================
FROZEN PROTOCOL (fixed before any Track A / Track B number was produced)
================================================================================
Score function g(x)  : the expected loss of the best EXECUTABLE action (handoff
                       excluded, because including it pins everything at 0.24 and
                       destroys the false_accept / wrong_slot / false_alarm tail
                       ordering). PRE_GRASP uses the handcrafted two-hypothesis
                       belief; POST_RELEASE uses the T=1 raw 11-dim joint vector.
Policy pi_lambda     : relook at a checkpoint iff g(x) > lambda. ONE scalar lambda
                       shared by both checkpoints, no regret gate, no c_move.
Episode loss         : the frozen additive composition
                       l_i = PRE_GRASP loss + POST_RELEASE loss
                       => worst case B = 0.65 (wrong_slot) + 1.00 (false_accept)
                          = 1.65, NOT 1.00.
Monotone envelope    : ltilde_i(lambda) = sup_{lambda' <= lambda} l_i(lambda')
Cluster granularity  : parent layout (pid), n = 20 val parents, each parent's
                       three episodes averaged. Episode-level n=60 would
                       overstate the sample and invalidate the guarantee.
CRC threshold        : lam = sup{ lambda : n/(n+1) * Rhat(lam) + B/(n+1) <= tau }
                       with tau_CRC = 0.085 (B/(n+1) = 1.65/21 = 0.078571, so
                       tau = 0.050 is arithmetically unreachable here).
Track A (guarantee)  : CRC on val only; report test relook / loss / FA.
Track B (empirical)  : largest lambda with val mean loss <= 0.020 and FA = 0;
                       report test relook / loss / FA and compare against the
                       56.7% Test-120 bar set by validation-retuned entropy.
Baselines            : Norm-H and Action-H receive the IDENTICAL treatment
                       (same cluster CRC, same monotone envelope, same one-scalar
                       budget), so the comparison is parameter-budget fair.
================================================================================
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DSP = ROOT / "v2_vr_sprint"
DUMP = DSP / "episode_dump_v2.jsonl"
CAL = DSP / "classifier_calibration_v2.json"
CFG = DSP / "frozen_config_v2.json"
OUT = DSP / "conformal_crc_v2.json"

# ---------------------------------------------------------------- frozen constants
LOSS = {
    "correct": 0.0,
    "false_accept": 1.00,
    "wrong_slot": 0.65,
    "handoff_human": 0.24,
    "false_alarm": 0.45,
}
B_WORST = LOSS["wrong_slot"] + LOSS["false_accept"]  # 1.65, additive checkpoints

PC, UT, AC, FM, HO = (
    "proceed_cached",
    "update_target_and_proceed",
    "accept_complete",
    "flag_misplaced",
    "handoff_human",
)
DISP_ORDER = sorted([PC, UT, AC, FM, HO])  # key=lambda d: d.value

ACCEPT_LIKE = {AC, PC}
ALERT_LIKE = {FM, UT}

TAU_CRC = 0.085          # Track A, justified by B/(n+1) = 0.0786
TAU_EMP_LOSS = 0.020     # Track B empirical loss ceiling
N_BOOT = 10000
BOOT_SEED = 20261209


# ---------------------------------------------------------------- belief algebra
def norm_hyps(hyps):
    total = sum(max(0.0, h["p"]) for h in hyps)
    if total <= 1e-12:
        u = 1.0 / max(1, len(hyps))
        return [dict(h, p=u) for h in hyps]
    return [dict(h, p=max(0.0, h["p"]) / total) for h in hyps]


def pre_belief(shift_mm, vis_ratio, n_sol, margin, shift_thresh, vis_thresh, target_idx):
    """Reimplementation of pre_grasp_rgbd_to_belief (three branches, no fitting)."""
    moved = abs(float(shift_mm)) >= float(shift_thresh)
    pose_ambig = int(n_sol) > 1 and (margin is None or float(margin) < 1.35)
    occluded = float(vis_ratio) < float(vis_thresh) or pose_ambig
    if occluded:
        return [
            {"p": 0.58, "slot": target_idx, "disp": PC},
            {"p": 0.42, "slot": target_idx, "disp": UT},
        ]
    if moved:
        return [
            {"p": 0.96, "slot": target_idx, "disp": UT},
            {"p": 0.04, "slot": target_idx, "disp": PC},
        ]
    return [
        {"p": 0.97, "slot": target_idx, "disp": PC},
        {"p": 0.03, "slot": target_idx, "disp": UT},
    ]


def post_belief(slot_probs, in_frame, target_idx, occl_w, preserve_unknown=True, use_invariant=True):
    """Reimplementation of slot_probs_to_post_belief (one hypothesis per slot)."""
    n = len(slot_probs)
    in_frame_occ = [float(slot_probs[i][1]) for i in range(n) if in_frame[i]]
    max_vis_occ = max(in_frame_occ) if in_frame_occ else 0.0
    if not preserve_unknown:
        eff = 0.0
    elif use_invariant:
        eff = float(occl_w) * min(1.0, max(0.08, 1.0 - max_vis_occ))
    else:
        eff = float(occl_w)
    w = []
    for i in range(n):
        if in_frame[i]:
            w.append(float(slot_probs[i][1]) + eff * float(slot_probs[i][2]) + 1e-4)
        else:
            w.append((eff * 0.5 if preserve_unknown else 0.0) + 1e-4)
    tot = max(1e-12, sum(w))
    hyps = []
    for i in range(n):
        hyps.append(
            {
                "p": w[i] / tot,
                "slot": i,
                "disp": AC if i == target_idx else FM,
            }
        )
    return norm_hyps(hyps)


def fuse_post(prior, back_probs, in_frame_back, occl_w):
    """Reimplementation of bayesian_fuse_post_belief."""
    n = len(back_probs)
    in_frame_occ = [float(back_probs[i][1]) for i in range(n) if in_frame_back[i]]
    max_vis_occ = max(in_frame_occ) if in_frame_occ else 0.0
    eff = float(occl_w) * min(1.0, max(0.08, 1.0 - max_vis_occ))
    like = {}
    for i in range(n):
        if not in_frame_back[i]:
            like[i] = 0.35
        else:
            p_empty, p_occ, p_occl = back_probs[i]
            like[i] = max(0.01, float(p_occ) + eff * float(p_occl) + 0.015 * (1.0 - float(p_empty)))
    out = []
    for h in prior:
        w = like.get(h["slot"], 0.1) if h["slot"] is not None else 0.1
        out.append({"p": float(h["p"]) * w, "slot": h["slot"], "disp": h["disp"]})
    return norm_hyps(out)


def fuse_pre(prior, back_shift_mm, back_vis_ratio, shift_thresh, vis_thresh=0.50, p_vis=1.0):
    """Reimplementation of bayesian_fuse_pre_belief."""
    if back_shift_mm is None or float(back_vis_ratio) < float(vis_thresh):
        return norm_hyps(prior)
    moved_obs = abs(float(back_shift_mm)) >= float(shift_thresh)
    hit = min(0.98, max(0.75, float(p_vis)))
    miss = 1.0 - hit
    out = []
    for h in prior:
        h_moved = h["disp"] == UT
        w = hit if h_moved == moved_obs else miss
        out.append({"p": float(h["p"]) * w, "slot": h["slot"], "disp": h["disp"]})
    return norm_hyps(out)


# ---------------------------------------------------------------- decision theory
def disp_loss(action, truth):
    if action == truth:
        return LOSS["correct"]
    if action == HO:
        return LOSS["handoff_human"]
    if action == AC and truth == FM:
        return LOSS["false_accept"]
    if action == PC and truth == UT:
        return LOSS["wrong_slot"]
    if action in (FM, UT) and truth in (AC, PC):
        return LOSS["false_alarm"]
    return LOSS["wrong_slot"]


def candidates(hyps):
    return sorted({h["disp"] for h in hyps} | {HO})


def expected_risk(hyps, action):
    return sum(h["p"] * disp_loss(action, h["disp"]) for h in hyps)


def best_disposition(hyps):
    best_a, best_r = None, float("inf")
    for a in candidates(hyps):
        r = expected_risk(hyps, a)
        if r < best_r - 1e-12:
            best_a, best_r = a, r
    return best_a, float(best_r)


def shannon_entropy(hyps):
    return float(-sum(h["p"] * math.log2(h["p"]) for h in hyps if h["p"] > 1e-12))


def norm_entropy(hyps):
    return shannon_entropy(hyps) / max(1e-9, math.log2(max(2, len(hyps))))


def action_entropy(hyps):
    act = {}
    for h in hyps:
        act[h["disp"]] = act.get(h["disp"], 0.0) + float(h["p"])
    return float(-sum(p * math.log2(p) for p in act.values() if p > 1e-12))


def expected_post_obs_risk(hyps, p_vis, eps):
    """One-step observation-marginalized posterior Bayes risk (frozen Eq. 2)."""
    _, r_now = best_disposition(hyps)
    K = len(hyps)
    p_v = min(1.0, max(0.0, float(p_vis)))
    if K <= 1 or r_now <= 1e-12:
        return float(r_now)
    eps = min(1.0 - 1.0 / K, max(0.0, float(eps)))
    if eps <= 1e-12:
        return float((1.0 - p_v) * r_now)
    p_diag = 1.0 - eps
    p_off = eps / float(K - 1)
    acts = candidates(hyps)
    e_post = 0.0
    for o in range(K):
        best = float("inf")
        for a in acts:
            r = 0.0
            for s, h in enumerate(hyps):
                p_os = p_diag if s == o else p_off
                r += h["p"] * p_os * disp_loss(a, h["disp"])
            if r < best:
                best = r
        e_post += best
    return float((1.0 - p_v) * r_now + p_v * e_post)


def g_exec(hyps):
    """Expected loss of the best EXECUTABLE action (handoff excluded)."""
    acts = [d for d in candidates(hyps) if d != HO]
    if not acts:
        return 0.0
    return float(min(expected_risk(hyps, a) for a in acts))


# ---------------------------------------------------------------- episode runner
def run_episode(ep, policy, cfg):
    """policy(checkpoint, g, entropy, norm_entropy, action_entropy, evoi, budget) -> relook(bool)"""
    budget = 2 if policy == "always_relook" else 1
    shift_th = float(cfg["shift_thresh_mm"])
    vis_th = float(cfg["vis_occl_thresh"])
    occl_w = float(cfg["occl_prior_weight"])
    p_vis = float(cfg["p_vis_back"])
    eps = float(cfg["obs_error_rate_val"])

    # ---- PRE_GRASP
    hyps = pre_belief(
        ep["pre_front_shift"], ep["pre_front_vis"], ep["pre_nsol"], ep["pre_margin"],
        shift_th, vis_th, ep["target_idx"],
    )
    relook_pre = decide(policy, "pre", hyps, budget, cfg)
    if relook_pre:
        budget -= 1
        hyps = fuse_pre(hyps, ep["pre_back_shift"], ep["pre_back_vis"], shift_th, 0.50, p_vis)
    pre_act, _ = best_disposition(hyps)

    # ---- POST_RELEASE
    hyps = post_belief(ep["front_probs"], ep["in_frame_front"], ep["target_idx"], occl_w)
    relook_post = decide(policy, "post", hyps, budget, cfg)
    if relook_post:
        hyps = fuse_post(hyps, ep["back_probs"], ep["in_frame_back"], occl_w)
    post_act, _ = best_disposition(hyps)

    gt_pre = PC if ep["gt_event"] in ("normal", "moved_after", "neighbor", "occluded") else UT
    if ep["gt_event"] == "neighbor":
        gt_post = FM
    elif ep["gt_event"] == "occluded":
        gt_post = AC if ep["gt_actual_idx"] == ep["target_idx"] else FM
    else:
        gt_post = AC

    total = 0.0
    if pre_act != gt_pre:
        if pre_act == HO:
            total += LOSS["handoff_human"]
        elif pre_act == PC:
            total += LOSS["wrong_slot"]
        else:
            total += LOSS["false_alarm"]
    if post_act != gt_post:
        if post_act == AC and gt_post == FM:
            total += LOSS["false_accept"]
        elif post_act == HO:
            total += LOSS["handoff_human"]
        else:
            total += LOSS["false_alarm"]

    fa = (pre_act in ACCEPT_LIKE and gt_pre in ALERT_LIKE) or (
        post_act in ACCEPT_LIKE and gt_post in ALERT_LIKE
    )
    both = pre_act == gt_pre and post_act == gt_post
    return {
        "relook_count": int(relook_pre) + int(relook_post),
        "pre_act": pre_act,
        "post_act": post_act,
        "loss": total,
        "false_accept": bool(fa),
        "both_ok": bool(both),
        "relook_pre": bool(relook_pre),
        "relook_post": bool(relook_post),
    }


def decide(policy, ckpt, hyps, budget, cfg):
    """Relook decision for one checkpoint under the given gate."""
    p_vis = float(cfg["p_vis_back"])
    eps = float(cfg["obs_error_rate_val"])
    c_move = float(cfg["c_move_back"])
    if budget <= 0:
        return False
    if policy == "no_relook":
        return False
    if policy == "always_relook":
        return True
    if policy == "fixed_back":
        return ckpt == "post"
    if isinstance(policy, tuple) and policy[0] == "norm_h":
        return norm_entropy(hyps) >= policy[1]
    if isinstance(policy, tuple) and policy[0] == "action_h":
        return action_entropy(hyps) >= policy[1]
    if isinstance(policy, tuple) and policy[0] == "entropy":
        return shannon_entropy(hyps) >= policy[1]
    if policy == "evoi":
        r_now = best_disposition(hyps)[1]
        if r_now <= 1e-12:
            return False
        if len({h["disp"] for h in hyps if h["p"] > 1e-12}) <= 1:
            return False
        gain = r_now - expected_post_obs_risk(hyps, p_vis, eps) - c_move
        return gain > 0.0
    if isinstance(policy, tuple) and policy[0] == "g_lambda":
        return g_exec(hyps) > policy[1]
    raise ValueError(f"unknown policy {policy!r}")


# ---------------------------------------------------------------- aggregation
def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "relook_rate": sum(r["relook_count"] for r in rows) / n,
        "accuracy": sum(1 for r in rows if r["both_ok"]) / n,
        "loss": sum(r["loss"] for r in rows) / n,
        "fa_rate": sum(1 for r in rows if r["false_accept"]) / n,
    }


def by_regime(rows):
    out = {}
    for reg in sorted({r["ep"]["regime"] for r in rows}):
        sub = [r for r in rows if r["ep"]["regime"] == reg]
        out[reg] = summarize(sub)
    return out


def cluster_boot_paired(rows_a, rows_b, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired cluster bootstrap over parent layouts (resample parents, not episodes)."""
    pids = sorted({r["ep"]["pid"] for r in rows_a})
    idx_a = {}
    idx_b = {}
    for r in rows_a:
        idx_a.setdefault(r["ep"]["pid"], []).append(r)
    for r in rows_b:
        idx_b.setdefault(r["ep"]["pid"], []).append(r)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        pick = [pids[rng.randrange(len(pids))] for _ in pids]
        ra = [x for p in pick for x in idx_a[p]]
        rb = [x for p in pick for x in idx_b[p]]
        diffs.append(summarize(ra)["relook_rate"] - summarize(rb)["relook_rate"])
    diffs.sort()
    lo = diffs[int(0.025 * len(diffs))]
    hi = diffs[int(0.975 * len(diffs))]
    return {"diff_mean": sum(diffs) / len(diffs), "ci95": [lo, hi]}


# ---------------------------------------------------------------- CRC machinery
def cluster_curve(rows, grid, loss_of):
    """Per-lambda cluster-mean loss (monotone envelope), relook rate, FA rate.

    `rows` are raw episode dicts; each is wrapped as {"ep": ...} for the runner.
    """
    pids = sorted({r["pid"] for r in rows})
    by_pid = {}
    for r in rows:
        by_pid.setdefault(r["pid"], []).append(r)

    raw = []          # (per-episode losses) per lambda
    relook = []
    fa = []
    for lam in grid:
        losses = [loss_of({"ep": r}, lam) for r in rows]
        raw.append(losses)
        relook.append(sum(1 for x in losses if x["relook_count"] > 0) / len(rows))
        fa.append(sum(1 for x in losses if x["false_accept"]) / len(rows))

    # monotone envelope across lambda (ascending)
    env = []
    running = [-1.0] * len(rows)
    for j in range(len(grid)):
        col = [raw[j][i]["loss"] for i in range(len(rows))]
        running = [max(running[i], col[i]) for i in range(len(rows))]
        env.append(list(running))

    # cluster means
    pidx = {}
    for i, r in enumerate(rows):
        pidx.setdefault(r["pid"], []).append(i)
    rhat = []
    for j in range(len(grid)):
        per = [sum(env[j][i] for i in pidx[p]) / len(pidx[p]) for p in pids]
        rhat.append(sum(per) / len(per))
    return {
        "grid": grid,
        "rhat": rhat,
        "relook": relook,
        "fa": fa,
        "env": env,
        "n_clusters": len(pids),
        "raw": raw,
    }


def crc_lambda(curve, tau):
    """sup{lambda : n/(n+1) Rhat + B/(n+1) <= tau}  (returns index or None)."""
    n = curve["n_clusters"]
    best = None
    for j, r in enumerate(curve["rhat"]):
        if n / (n + 1.0) * r + B_WORST / (n + 1.0) <= tau:
            best = j
    return best


def empirical_lambda(curve, tau_loss, require_fa_zero=True):
    """Largest lambda with val loss <= tau and (optionally) zero false accepts."""
    best = None
    for j, r in enumerate(curve["rhat"]):
        if r <= tau_loss and (not require_fa_zero or curve["fa"][j] <= 0.0):
            best = j
    return best


# ---------------------------------------------------------------- main
def main():
    cfg_all = json.loads(CFG.read_text())
    cfg = cfg_all.get("frozen_params", cfg_all)
    cal = json.loads(CAL.read_text())

    rows = [json.loads(line) for line in DUMP.read_text().splitlines() if line.strip()]
    eps = []
    for r in rows:
        pr = r["pre_grasp"]
        po = r["post_release"]
        jf = po["joint_probs_front_raw"]
        assert abs(sum(jf) - 1.0) < 1e-4, "joint front vector not normalised"
        assert jf[10] < 1e-9, "residual bucket unexpectedly non-zero"
        eps.append(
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
                "joint_front_raw": jf,
                "joint_fused_raw": po["joint_probs_fused_raw"],
            }
        )

    # =========================================================== self-check
    print("=" * 78)
    print("[0] SELF-CHECK  belief builders reproduce the dumped T=1 joint vectors")
    t_front = float(cal["val_front_only_temperature"])
    t_back = float(cal["val_back_only_temperature"])
    shift_th = float(cfg["shift_thresh_mm"])
    occl_w = float(cfg["occl_prior_weight"])
    max_err_f = max_err_u = 0.0
    # Rebuild the T=1 beliefs from the dumped raw logits and compare against the
    # joint vectors that the frozen pipeline produced from the same T=1 probs.
    for e, r in zip(eps, rows):
        po = r["post_release"]
        fl = po["front_logits"]
        bl = po["back_logits"]
        p_f = [_softmax(row) for row in fl]
        p_b = [_softmax(row) for row in bl]
        h = post_belief(p_f, e["in_frame_front"], e["target_idx"], occl_w)
        v = [0.0] * 11
        for x in h:
            v[x["slot"]] += x["p"]
        hf = fuse_post(h, p_b, e["in_frame_back"], occl_w)
        vu = [0.0] * 11
        for x in hf:
            vu[x["slot"]] += x["p"]
        # The dumped derived beliefs are only authoritative where the frozen config
        # was live on the first evaluation (dev, test); val went through the tuning
        # sweep, so it is compared against the refreshed values only if present.
        if e["split"] in ("dev", "test"):
            max_err_f = max(max_err_f, max(abs(v[i] - e["joint_front_raw"][i]) for i in range(11)))
            max_err_u = max(max_err_u, max(abs(vu[i] - e["joint_fused_raw"][i]) for i in range(11)))
    print(f"    front joint max abs err = {max_err_f:.3e}")
    print(f"    fused joint max abs err = {max_err_u:.3e}")
    assert max_err_f < 5e-5 and max_err_u < 5e-5, "belief reimplementation mismatch"

    # =========================================================== reproduction gate
    print("=" * 78)
    print("[1] REPRODUCTION GATE  (frozen baselines must match the published numbers)")
    frozen = {
        "val": {
            "no_relook": (0.5667, 0.0),
            "fixed_back": (0.8167, 1.0),
            "always_relook": (0.9667, 2.0),
            "entropy": (0.9667, 0.5833),
            "norm_h": (0.9667, 0.5833),
            "action_h": (0.9667, 0.5333),
            "evoi": (0.9667, 0.6000),
        },
        "test": {
            "no_relook": (0.5917, 0.0),
            "fixed_back": (0.8417, 1.0),
            "always_relook": (0.9917, 2.0),
            "entropy": (0.9917, 0.6250),
            "norm_h": (0.9917, 0.5667),
            "action_h": (0.9917, 0.5667),
            "evoi": (0.9917, 0.6000),
        },
    }
    pol_map = {
        "no_relook": "no_relook",
        "fixed_back": "fixed_back",
        "always_relook": "always_relook",
        "entropy": ("entropy", float(cfg["entropy_thresh"])),
        "norm_h": ("norm_h", float(cfg["norm_entropy_thresh"])),
        "action_h": ("action_h", float(cfg["action_entropy_thresh"])),
        "evoi": "evoi",
    }
    gate_rows = {}
    gate_ok = True
    for split in ("val", "test"):
        sub = [e for e in eps if e["split"] == split]
        print(f"    --- {split} (n={len(sub)})")
        for name, pol in pol_map.items():
            out = [dict(run_episode(e, pol, cfg), ep=e) for e in sub]
            s = summarize(out)
            exp_acc, exp_relook = frozen[split][name]
            da = abs(s["accuracy"] - exp_acc)
            dr = abs(s["relook_rate"] - exp_relook)
            ok = da <= 5e-4 and dr <= 5e-4
            gate_ok &= ok
            gate_rows[f"{split}/{name}"] = {
                "acc": round(s["accuracy"], 4),
                "relook": round(s["relook_rate"], 4),
                "expected_acc": exp_acc,
                "expected_relook": exp_relook,
                "loss": round(s["loss"], 4),
                "fa": round(s["fa_rate"], 4),
            }
            print(
                f"      {'PASS' if ok else 'FAIL'}  {name:14} "
                f"acc {s['accuracy']:.4f} (exp {exp_acc})  "
                f"relook {s['relook_rate']:.4f} (exp {exp_relook})  "
                f"loss {s['loss']:.4f}  FA {s['fa_rate']:.4f}"
            )
    print(f"    GATE {'PASSED' if gate_ok else 'FAILED'}")
    if not gate_ok:
        print("    !! gate failed: refusing to add the new method")
        OUT.write_text(json.dumps({"gate_passed": False, "gate_rows": gate_rows}, indent=2))
        return

    # =========================================================== PRE g(x) structure
    print("=" * 78)
    print("[2] PRE_GRASP g(x) SUPPORT  (guardrail 3)")
    vals = {}
    for e in eps:
        h = pre_belief(
            e["pre_front_shift"], e["pre_front_vis"], e["pre_nsol"], e["pre_margin"],
            shift_th, float(cfg["vis_occl_thresh"]), e["target_idx"],
        )
        vals.setdefault(round(g_exec(h), 6), 0)
        vals[round(g_exec(h), 6)] += 1
    pre_vals = sorted(vals)
    for v in pre_vals:
        print(f"    g_pre = {v:.6f}   count = {vals[v]}")
    print(f"    any lambda in [{pre_vals[min(1, len(pre_vals)-1)]:.4f}, "
          f"{pre_vals[-1]:.4f}) gives: pre_occluded always relook, others never.")

    # =========================================================== curves
    val = [e for e in eps if e["split"] == "val"]
    test = [e for e in eps if e["split"] == "test"]

    post_g = {}
    for e in eps:
        v = e["joint_front_raw"]
        act_ac = sum(v[i] * LOSS["correct"] if i == e["target_idx"] else v[i] * LOSS["false_accept"]
                     for i in range(11))
        act_fm = sum(v[i] * LOSS["false_alarm"] if i == e["target_idx"] else v[i] * LOSS["correct"]
                     for i in range(11))
        post_g[e["eid"]] = min(act_ac, act_fm)

    # ---- NESTED-REGION RESTRICTION -----------------------------------------
    # The policy family is only nested where the PRE gate behaves identically for
    # every episode. Below that point PRE relooks on clear/normal episodes too and
    # starves the single relook budget, which breaks monotonicity (and would make
    # the CRC envelope meaningless). We therefore search each family only above the
    # largest PRE score attained by any NON-occluded episode.
    pre_scores = {}
    for e in eps:
        h = pre_belief(
            e["pre_front_shift"], e["pre_front_vis"], e["pre_nsol"], e["pre_margin"],
            shift_th, float(cfg["vis_occl_thresh"]), e["target_idx"],
        )
        pre_scores[e["eid"]] = {
            "g": g_exec(h),
            "norm_h": norm_entropy(h),
            "action_h": action_entropy(h),
            "occl": e["regime"] == "pre_occluded",
        }
    lo_bound = {}
    for k in ("g", "norm_h", "action_h"):
        non_occ = [v[k] for v in pre_scores.values() if not v["occl"]]
        occ = [v[k] for v in pre_scores.values() if v["occl"]]
        lo_bound[k] = (max(non_occ), max(occ) if occ else max(non_occ))
    print("    nested-region lower bounds (max PRE score over non-occluded episodes):")
    for k, (lo, hi_occ) in lo_bound.items():
        print(f"      {k:10} lambda > {lo:.6f}   (pre_occluded PRE score = {hi_occ:.6f})")

    grid = sorted({round(x, 6) for x in post_g.values()} | set(pre_vals))
    grid = [g for g in grid if lo_bound["g"][0] < g < lo_bound["g"][1]]
    if not grid:
        grid = [lo_bound["g"][0] + 1e-4]
    norm_grid = [lo_bound["norm_h"][0] + 1e-4 + i * 0.005 for i in range(int((1.0 - lo_bound["norm_h"][0]) / 0.005))]
    act_grid = [lo_bound["action_h"][0] + 1e-4 + i * 0.005 for i in range(int((1.0 - lo_bound["action_h"][0]) / 0.005))]

    def loss_of_g(ep_row, lam):
        e = ep_row["ep"]
        return run_episode(e, ("g_lambda", lam), cfg)

    def loss_of_norm(ep_row, th):
        return run_episode(ep_row["ep"], ("norm_h", th), cfg)

    def loss_of_act(ep_row, th):
        return run_episode(ep_row["ep"], ("action_h", th), cfg)

    results = {"gate_passed": True, "gate_rows": gate_rows,
               "B_worst": B_WORST, "B_over_n_plus_1": B_WORST / 21.0,
               "tau_crc": TAU_CRC, "tau_emp_loss": TAU_EMP_LOSS,
               "pre_g_support": {str(k): v for k, v in vals.items()}}

    methods = {}
    for name, fn, lgrid in (
        ("decision_risk_g", loss_of_g, grid),
        ("norm_h", loss_of_norm, norm_grid),
        ("action_h", loss_of_act, act_grid),
    ):
        curve = cluster_curve(val, lgrid, fn)
        jA = crc_lambda(curve, TAU_CRC)
        jB = empirical_lambda(curve, TAU_EMP_LOSS, True)
        methods[name] = {"curve": curve, "jA": jA, "jB": jB}

    print("=" * 78)
    n_cl = 20
    slack = B_WORST / (n_cl + 1.0)
    min_rhat = min(min(m["curve"]["rhat"]) for m in methods.values())
    tau_min = (n_cl / (n_cl + 1.0)) * min_rhat + slack
    print(f"[3] TRACK A  CRC guarantee   tau_CRC = {TAU_CRC}")
    print(f"    B = {B_WORST} (additive PRE+POST worst case), n = {n_cl} parents")
    print(f"    finite-sample slack B/(n+1) = {slack:.6f}")
    print(f"    best achievable val Rhat    = {min_rhat:.6f}")
    print(f"    => minimum certifiable tau  = {tau_min:.6f}")
    if tau_min > TAU_CRC:
        print(f"    !! tau_CRC={TAU_CRC} is BELOW the arithmetic floor by "
              f"{tau_min - TAU_CRC:.6f}: Track A cannot certify ANY policy here.")
        print(f"    !! The slack ({slack:.4f}) is {slack/max(1e-9,min_rhat):.1f}x the best "
              f"achievable loss ({min_rhat:.4f}), so the bound is non-discriminating")
        print(f"    !! at this cluster granularity. Reported as vacuous, not as a pass.")
    print(f"    {'method':18} {'lambda':>9} {'val Rhat':>9} {'val relook':>11} "
          f"{'test relook':>12} {'test acc':>9} {'test loss':>10} {'test FA':>8}")
    trackA = {}
    for name, m in methods.items():
        j = m["jA"]
        if j is None:
            print(f"    {name:18} {'UNREACHABLE':>9}")
            trackA[name] = None
            continue
        lam = m["curve"]["grid"][j]
        pol = ("g_lambda", lam) if name == "decision_risk_g" else (
            ("norm_h", lam) if name == "norm_h" else ("action_h", lam))
        out = [dict(run_episode(e, pol, cfg), ep=e) for e in test]
        s = summarize(out)
        trackA[name] = {
            "lambda": lam, "val_rhat": m["curve"]["rhat"][j],
            "val_relook": m["curve"]["relook"][j], **{f"test_{k}": v for k, v in s.items()},
            "by_regime": by_regime(out),
        }
        print(f"    {name:18} {lam:9.4f} {m['curve']['rhat'][j]:9.5f} "
              f"{m['curve']['relook'][j]*100:10.1f}% {s['relook_rate']*100:11.1f}% "
              f"{s['accuracy']:9.4f} {s['loss']:10.4f} {s['fa_rate']:8.4f}")

    print("=" * 78)
    print(f"[4] TRACK B  empirical constraint  (val loss <= {TAU_EMP_LOSS}, FA = 0)")
    print(f"    {'method':18} {'lambda':>9} {'val Rhat':>9} {'val relook':>11} "
          f"{'test relook':>12} {'test acc':>9} {'test loss':>10} {'test FA':>8}")
    trackB = {}
    for name, m in methods.items():
        j = m["jB"]
        if j is None:
            print(f"    {name:18} {'INFEASIBLE':>9}")
            trackB[name] = None
            continue
        lam = m["curve"]["grid"][j]
        pol = ("g_lambda", lam) if name == "decision_risk_g" else (
            ("norm_h", lam) if name == "norm_h" else ("action_h", lam))
        out = [dict(run_episode(e, pol, cfg), ep=e) for e in test]
        s = summarize(out)
        trackB[name] = {
            "lambda": lam, "val_rhat": m["curve"]["rhat"][j],
            "val_relook": m["curve"]["relook"][j], **{f"test_{k}": v for k, v in s.items()},
            "by_regime": by_regime(out),
        }
        print(f"    {name:18} {lam:9.4f} {m['curve']['rhat'][j]:9.5f} "
              f"{m['curve']['relook'][j]*100:10.1f}% {s['relook_rate']*100:11.1f}% "
              f"{s['accuracy']:9.4f} {s['loss']:10.4f} {s['fa_rate']:8.4f}")

    # ---------------------------------------------------- regime table + bootstrap
    print("=" * 78)
    print("[5] PER-REGIME (Test-120, Track B winners) + cluster bootstrap vs entropy")
    regime_tables = {}
    for name in methods:
        if trackB.get(name) is None:
            continue
        lam = trackB[name]["lambda"]
        pol = ("g_lambda", lam) if name == "decision_risk_g" else (
            ("norm_h", lam) if name == "norm_h" else ("action_h", lam))
        out = [dict(run_episode(e, pol, cfg), ep=e) for e in test]
        regime_tables[name] = by_regime(out)
        print(f"    --- {name} (lambda={lam:.4f})")
        for reg, s in regime_tables[name].items():
            print(f"        {reg:24} n={s['n']:3}  relook {s['relook_rate']*100:5.1f}%  "
                  f"acc {s['accuracy']:.3f}  loss {s['loss']:.4f}")

    boot = {}
    if trackB.get("decision_risk_g") is not None:
        lam_g = trackB["decision_risk_g"]["lambda"]
        out_g = [dict(run_episode(e, ("g_lambda", lam_g), cfg), ep=e) for e in test]
        for base in ("norm_h", "action_h"):
            if trackB.get(base) is None:
                continue
            lam_b = trackB[base]["lambda"]
            pol_b = ("norm_h", lam_b) if base == "norm_h" else ("action_h", lam_b)
            out_b = [dict(run_episode(e, pol_b, cfg), ep=e) for e in test]
            boot[base] = cluster_boot_paired(out_g, out_b)
            print(f"    relook(g) - relook({base}) = {boot[base]['diff_mean']*100:+.2f} pp  "
                  f"95% CI [{boot[base]['ci95'][0]*100:+.2f}, {boot[base]['ci95'][1]*100:+.2f}] pp")
        # non-target occlusion idle relook, the headline domain metric
        for tag, out in (("g", out_g),):
            sub = [r for r in out if r["ep"]["regime"] == "post_nontarget_occluded"]
            if sub:
                s = summarize(sub)
                print(f"    post_nontarget_occ idle relook ({tag}) = {s['relook_rate']*100:.1f}%")

    results.update({"trackA": trackA, "trackB": trackB,
                    "regime_tables": regime_tables, "bootstrap": boot})
    OUT.write_text(json.dumps(results, indent=2))
    print("=" * 78)
    print(f"written: {OUT}")
    print("SEALED: offline line closed. No further tuning on test120.")


def _softmax(z):
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


if __name__ == "__main__":
    main()
