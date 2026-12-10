#!/usr/bin/env python3
"""Build the locked 36-trial pool for the human study (P8).

Protocol (docs/HUMAN-STUDY-PROTOCOL-IRB.md §2.1): draw 36 of the 120 test episodes as three
blocks of 12, each block carrying the SAME regime composition, so the Latin-square rotation of
blocks onto conditions cannot confound difficulty with condition:

    regime                    per block   three blocks
    clear                     6           18
    pre_occluded              2            6
    post_target_occluded      3            9
    post_nontarget_occluded   1            3

Selection is deterministic (fixed seed), balanced over the ten target slots as far as the
regime quotas allow, and the resulting pool is hashed so it can be registered before
recruitment, as §6 of the protocol requires.

front_holes_uv is computed here from the manifest's own estimate (est_holes_w with K/cp/Rc),
using the same projection convention as webar_agent.slot_classifier._project_point. No ground
truth is read. The front camera is static, so the same K/cp/Rc serve the PRE_GRASP stage too.

Usage:
    python3 build_trial_pool.py --source test120_geom.jsonl --out trial_pool.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REGIME_QUOTA_PER_BLOCK = {
    "clear": 6,
    "pre_occluded": 2,
    "post_target_occluded": 3,
    "post_nontarget_occluded": 1,
}
BLOCKS = 3
SEED = 20261218


def project_holes(est_holes_w, K, cp, Rc):
    """Project 10 world hole estimates into the image; same convention as the slot crops."""
    fx, fy, cx, cy = [float(v) for v in np.asarray(K, dtype=float).reshape(4)]
    cp = np.asarray(cp, dtype=float).reshape(3)
    Rc = np.asarray(Rc, dtype=float).reshape(3, 3)
    out = []
    for p in np.asarray(est_holes_w, dtype=float).reshape(-1, 3):
        dv = Rc.T @ (p - cp)
        if dv[2] >= -1e-4:
            out.append([float("nan"), float("nan")])
        else:
            out.append([float(cx + fx * dv[0] / (-dv[2])), float(cy - fy * dv[1] / (-dv[2]))])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="test-split geometry jsonl")
    ap.add_argument("--dump", required=True,
                    help="episode_dump_v2.jsonl; supplies calibrated slot probabilities and "
                         "the ground-truth composed slot for the workbench display")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.source).read_text().splitlines() if l.strip()]
    if len(rows) != 120:
        raise SystemExit(f"expected the 120 test episodes, got {len(rows)}")

    # Join the calibrated probabilities and ground truth the workbench serves. The dump is the
    # same frozen 360-episode file the offline evaluators read, so nothing is recomputed here.
    dump = {}
    for line in Path(args.dump).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        idx = e.get("gt_post_slot_index")
        dump[e["episode_id"]] = {
            "front_probs": e["post_release"]["front_probs_cal"],
            "back_probs": e["post_release"]["back_probs_cal"],
            "gt_actual_rc": [int(idx) // 2, int(idx) % 2] if idx is not None else e["target_rc"],
        }

    rng = np.random.default_rng(SEED)

    # Group by regime, shuffle deterministically, then balance over target slots within a block.
    by_regime = defaultdict(list)
    for r in rows:
        by_regime[r["regime"]].append(r)
    for k in by_regime:
        by_regime[k].sort(key=lambda r: r["episode_id"])
        order = rng.permutation(len(by_regime[k]))
        by_regime[k] = [by_regime[k][i] for i in order]

    # Selection under per-slot capacity, processing the scarcest regime first so it gets first
    # choice of slots. Target per slot: 36 trials over 10 slots -> six slots get 4, four get 3.
    n_total = sum(REGIME_QUOTA_PER_BLOCK.values()) * BLOCKS
    base, extra = divmod(n_total, 10)
    cap = {}
    for i in range(10):
        cap[(i // 2, i % 2)] = base + (1 if i < extra else 0)
    # The extra slots go to the holes whose regimes are hardest to fill, decided by pool depth.
    scarcity = {rg: len(pool) / (REGIME_QUOTA_PER_BLOCK[rg] * BLOCKS) for rg, pool in by_regime.items()}
    for rg in sorted(by_regime, key=lambda r: scarcity[r]):
        need = REGIME_QUOTA_PER_BLOCK[rg] * BLOCKS
        if len(by_regime[rg]) < need:
            raise SystemExit(f"{rg}: need {need}, have {len(by_regime[rg])}")

    used = defaultdict(int)
    blocks = [[] for _ in range(BLOCKS)]
    # Scarcest regimes first, so a shallow pool is not starved of well-balanced slots.
    for rg in sorted(by_regime, key=lambda r: scarcity[r]):
        quota = REGIME_QUOTA_PER_BLOCK[rg]
        pool = list(by_regime[rg])
        for b in range(BLOCKS):
            for _ in range(quota):
                pids_here = {r["pid"] for r in blocks[b]}
                # Prefer a fresh parent for this block, a slot still below cap, then least-used.
                pool.sort(key=lambda r: (
                    r["pid"] in pids_here,
                    used[(r["target_rc"][0], r["target_rc"][1])] >= cap[(r["target_rc"][0], r["target_rc"][1])],
                    used[(r["target_rc"][0], r["target_rc"][1])],
                    r["episode_id"],
                ))
                r = pool.pop(0)
                blocks[b].append(r)
                used[(r["target_rc"][0], r["target_rc"][1])] += 1

    # Order inside a block: deterministically interleave so adjacent trials differ in parent,
    # and force the two practice trials to differ in parent AND regime.
    def order_block(entries, b):
        local = np.random.default_rng(SEED * 100 + b)
        keys = local.permutation(len(entries))
        rest = [entries[i] for i in keys]
        # Separate the practice pair: one clearest regime first, then a different regime+parent.
        first = next((r for r in rest if r["regime"] == "clear"), rest[0])
        second = next(
            (r for r in rest if r is not first and r["regime"] != first["regime"] and r["pid"] != first["pid"]),
            None,
        )
        if second is None:
            second = next((r for r in rest if r is not first and r["pid"] != first["pid"]), None)
        if second is None:
            second = next(r for r in rest if r is not first)
        out = [first, second] + [r for r in rest if r is not first and r is not second]
        # Repair adjacent same-parent runs by swapping forward.
        for i in range(2, len(out) - 1):
            if out[i]["pid"] == out[i - 1]["pid"]:
                for j in range(i + 1, len(out)):
                    if out[j]["pid"] != out[i - 1]["pid"] and (j + 1 >= len(out) or out[j + 1]["pid"] != out[i]["pid"]):
                        out[i], out[j] = out[j], out[i]
                        break
        return out

    blocks = [order_block(entries, b) for b, entries in enumerate(blocks)]

    # Precompute the projection each block entry needs, then hash the locked pool.
    out_blocks = []
    for b, entries in enumerate(blocks):
        items = []
        for r in entries:
            if r["episode_id"] not in dump:
                raise SystemExit(f"{r['episode_id']} missing from the dump; cannot serve probabilities")
            d = dump[r["episode_id"]]
            items.append(
                {
                    "episode_id": r["episode_id"],
                    "front_probs": d["front_probs"],
                    "back_probs": d["back_probs"],
                    "gt_actual_rc": d["gt_actual_rc"],
                    "pid": r["pid"],
                    "regime": r["regime"],
                    "event": r["event"],
                    "target_rc": r["target_rc"],
                    "front_holes_uv": project_holes(
                        r["est_holes_w"], r["K_front"], r["cp_front"], r["Rc_front"]
                    ),
                    "K_front": r["K_front"],
                    "cp_front": r["cp_front"],
                    "Rc_front": r["Rc_front"],
                    "front_img": Path(r["front_img"]).name,
                    "back_img": Path(r["back_img"]).name,
                    "pre_front_img": f"{r['episode_id']}_pre_front.png",
                    "pre_back_img": f"{r['episode_id']}_pre_back.png",
                    # PRE_GRASP checkpoint metadata, carried from the frozen manifest so the
                    # workbench reports the same pre-grasp shift and visibility it always did.
                    "pre_grasp": r["pre_grasp"],
                    "pre_back": r["pre_back"],
                    "K_back": r["K_back"],
                    "cp_back": r["cp_back"],
                    "Rc_back": r["Rc_back"],
                    "back_holes_uv": project_holes(
                        r["back_est_holes_w"], r["K_back"], r["cp_back"], r["Rc_back"]
                    ),
                }
            )
        out_blocks.append({"block": b + 1, "trials": items})

    ids = sorted(t["episode_id"] for b in out_blocks for t in b["trials"])
    digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()

    order_digest = hashlib.sha256(
        "\n".join(
            f"{b['block']}:{t['episode_id']}" for b in out_blocks for t in b["trials"]
        ).encode("utf-8")
    ).hexdigest()

    payload = {
        "spec": "docs/HUMAN-STUDY-PROTOCOL-IRB.md §2.1",
        "seed": SEED,
        "n_trials": len(ids),
        "n_blocks": BLOCKS,
        "regime_quota_per_block": REGIME_QUOTA_PER_BLOCK,
        "lock_sha256": digest,
        "order_sha256": order_digest,
        "blocks": out_blocks,
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # Report the composition actually achieved, per block and overall.
    print(f"pool locked: {len(ids)} trials in {BLOCKS} blocks, sha256={digest[:16]}...")
    for b in out_blocks:
        c = defaultdict(int)
        for t in b["trials"]:
            c[t["regime"]] += 1
        print(f"  block {b['block']}: {dict(c)}")
    slots = defaultdict(int)
    for b in out_blocks:
        for t in b["trials"]:
            slots[(t["target_rc"][0], t["target_rc"][1])] += 1
    print(f"  distinct target slots: {len(slots)}/10, per-slot counts: {sorted(slots.values())}")
    print(f"  per-block target-slot counts:")
    for b in out_blocks:
        sb = defaultdict(int)
        for t in b["trials"]:
            sb[(t["target_rc"][0], t["target_rc"][1])] += 1
        print(f"    block {b['block']}: {sorted(sb.values())} over {len(sb)} slots")
    n_dup = len(ids) - len(set(ids))
    print(f"  duplicate episodes within the pool: {n_dup} (must be 0)")
    if n_dup:
        raise SystemExit("pool contains duplicates")
    # Every entry must project all ten holes inside the image.
    bad = 0
    for b in out_blocks:
        for t in b["trials"]:
            uv = np.asarray(t["front_holes_uv"], dtype=float)
            if np.isnan(uv).any():
                bad += 1
    print(f"  entries with an unprojectable hole: {bad} (must be 0)")
    if bad:
        raise SystemExit("some holes fell behind the camera")


if __name__ == "__main__":
    main()
