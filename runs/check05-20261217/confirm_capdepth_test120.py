#!/usr/bin/env python3
"""Single locked confirmation of the depth cap echo on the sealed Test-120 split.

DISCIPLINE
----------
Every parameter was fixed BEFORE this split was read, and none of them is fitted
here:

  TOL  = 10 mm          (cap-plane tolerance, fixed on Dev-180)
  rho  = 3.0            (within-slot reweighting strength, fixed on Dev-180)
  EVOI        c_move   = 0.04   (frozen Stage-1 config)
  Action-H    tau      = 0.650 with depth / 0.510 RGB only   (calibrated on Val-60)
  Decision-g  lambda   = 0.075 with depth / 0.050 RGB only   (calibrated on Val-60)

No threshold is swept on Test-120, so none of the 100%-accuracy minima that the
paper reports for Dev-180 can be recomputed here. This script answers exactly one
question: at the locked operating points, does the cap-plane depth channel reduce
relooking on the held-out split, and at what accuracy cost.

Reported whether favourable or not.
"""

from __future__ import annotations

import glob
import json
import random
from pathlib import Path

import offline_conformal_crc as base
import offline_capdepth_belief as cd

ROOT = Path(__file__).resolve().parent
DSP = ROOT / "v2_vr_sprint"
DEPTH = ROOT / "depth_probe" / "maps_test"
EST = ROOT / "depth_probe" / "est_holes_test.json"
OUT = DSP / "capdepth_test120_confirmation.json"

TOL_MM = 10.0
RHO = 3.0
LOCKED = {
    ("evoi", False): 0.04,
    ("evoi", True): 0.04,
    ("action_h", False): 0.510,
    ("action_h", True): 0.650,
    ("g_lambda", False): 0.050,
    ("g_lambda", True): 0.075,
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


def paired_boot(a, b, n_boot=10000, seed=20261210):
    pids = sorted({r["pid"] for r in a})
    ga, gb = {}, {}
    for r in a:
        ga.setdefault(r["pid"], []).append(r)
    for r in b:
        gb.setdefault(r["pid"], []).append(r)
    rng = random.Random(seed)
    dr, da = [], []
    for _ in range(n_boot):
        pick = [pids[rng.randrange(len(pids))] for _ in pids]
        ra = [x for p in pick for x in ga[p]]
        rb = [x for p in pick for x in gb[p]]
        sa, sb = summarize(ra), summarize(rb)
        dr.append(sa["relook"] - sb["relook"])
        da.append(sa["acc"] - sb["acc"])
    dr.sort()
    da.sort()
    q = lambda v: (v[int(0.025 * len(v))], v[int(0.975 * len(v))])
    return (sum(dr) / len(dr), q(dr)), (sum(da) / len(da), q(da))


def main() -> None:
    cfg_all = json.loads((DSP / "frozen_config_v2.json").read_text())
    cfg = cfg_all.get("frozen_params", cfg_all)
    raw = [json.loads(l) for l in (DSP / "episode_dump_v2.jsonl").read_text().splitlines() if l.strip()]
    raw = [r for r in raw if r["split"] == "test"]
    est = json.loads(EST.read_text())

    def mk(m):
        pr, po = m["pre_grasp"], m["post_release"]
        return {
            "eid": m["episode_id"], "split": m["split"], "pid": int(m["pid"]),
            "regime": m["regime"], "gt_event": m["gt_event"],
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
    files = {Path(p).stem.replace("depth_", ""): Path(p)
             for p in glob.glob(str(DEPTH / "depth_*.npz"))}
    covered = sum(1 for e in eps if e["eid"] in files)
    print(f"Test-120 episodes: {len(eps)}   depth maps: {covered}")
    # One episode of the 120 is missing because of an off-by-one in the dump-skip
    # gate (the 240th schedule entry is the last Val-60 episode, so the last Test
    # entry was never rasterised). Rather than re-run the whole schedule for one
    # frame, that episode falls back to the RGB-only belief, which is exactly the
    # documented behaviour when depth is unavailable. 1/120 is 0.83% of the split.
    if covered < len(eps):
        print(f"  WARNING missing depth for {len(eps)-covered} episode(s): "
              f"{[e['eid'] for e in eps if e['eid'] not in files]} -> RGB fallback")

    dcls = {e["eid"]: (cd.cap_test(files[e["eid"]], est[e["eid"]], TOL_MM)
                       if e["eid"] in files else None)
            for e in eps}

    # ---- cap test fidelity on the occupied slot
    present = blocked = absent = 0
    for e in eps:
        if dcls[e["eid"]] is None:
            continue
        c, _ = dcls[e["eid"]][e["gt_actual_idx"]]
        present += c == "present"
        blocked += c == "blocked"
        absent += c == "absent"
    print(f"cap test on the occupied slot: present {present}  blocked {blocked}  absent {absent}")

    rows = {}
    print(f"\n{'gate':12} {'depth':>6} {'param':>7} | {'relook':>8} {'acc':>8} {'loss':>8} {'FA':>7}")
    for (kind, use_depth), th in LOCKED.items():
        pol = (kind, th) if kind != "evoi" else "evoi"
        if kind == "evoi":
            cfg2 = dict(cfg)
            cfg2["c_move_back"] = float(th)
        else:
            cfg2 = cfg
        out = [
            dict(cd.run_episode_depth(e, pol, cfg2, dcls[e["eid"]], RHO, use_depth),
                 eid=e["eid"], pid=e["pid"])
            for e in eps
        ]
        s = summarize(out)
        rows[f"{kind}{'+depth' if use_depth else ''}"] = {**s, "param": th, "by_ep": out}
        print(f"{kind:12} {str(use_depth):>6} {th:7.3f} | {s['relook']*100:7.1f}% "
              f"{s['acc']:8.4f} {s['loss']:8.4f} {s['fa']:7.3f}")

    print("\n=== depth effect on Test-120 (locked points, paired parent bootstrap)")
    verdict = {}
    for kind in ("evoi", "action_h", "g_lambda"):
        a = rows[f"{kind}+depth"]["by_ep"]
        b = rows[f"{kind}"]["by_ep"]
        (mr, cr), (ma, ca) = paired_boot(a, b)
        verdict[kind] = {"relook_diff": mr, "relook_ci": list(cr),
                         "acc_diff": ma, "acc_ci": list(ca)}
        print(f"  {kind:12} relook {mr*100:+6.2f} pp  CI [{cr[0]*100:+6.2f}, {cr[1]*100:+6.2f}]   "
              f"acc {ma*100:+6.2f} pp  CI [{ca[0]*100:+6.2f}, {ca[1]*100:+6.2f}]")

    for k in rows:
        rows[k].pop("by_ep")
    OUT.write_text(json.dumps({"locked": {f"{k[0]}{'+depth' if k[1] else ''}": v for k, v in LOCKED.items()},
                               "tol_mm": TOL_MM, "rho": RHO,
                               "cap_test": {"present": present, "blocked": blocked, "absent": absent},
                               "rows": rows, "verdict": verdict}, indent=2))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
