#!/usr/bin/env python3
"""Williams-design trial scheduler for the three-condition within-subjects study (P8).

Protocol (docs/HUMAN-STUDY-PROTOCOL-IRB.md §2):
  conditions  A = Baseline (no relook), B = Uniform (forced relook), C = Selective (agent-decided)
  sequences   Williams design, all six orders: ABC, ACB, BAC, BCA, CAB, CBA
  blocks      the 36-trial pool is three blocks of 12 with identical regime composition
  rotation    the three blocks are rotated onto the three positions of a sequence, so each
              condition receives the same difficulty composition

Consequence to preserve: each block appears twice in each condition across the six sequences,
and therefore each episode appears three times in each condition across N=18 participants.

Per block the first two trials are practice and are not scored (§2.1 block design), so each
condition yields 10 scored trials and a participant yields 30 scored of 36 run.

Usage:
    python3 scheduler.py --pool trial_pool.json --sequence 0            # print the schedule
    python3 scheduler.py --pool trial_pool.json --verify                # check the design
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SEQUENCES = ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"]
CONDITION_NAMES = {
    "A": "baseline_no_relook",
    "B": "uniform_relook",
    "C": "selective_agent",
}
PRACTICE_PER_BLOCK = 2


def schedule_for(pool: dict, sequence_id: int) -> list[dict]:
    """Return the 36 trials in run order for one participant sequence."""
    if not 0 <= sequence_id < len(SEQUENCES):
        raise SystemExit(f"sequence must be 0..{len(SEQUENCES) - 1}")
    order = SEQUENCES[sequence_id]
    out: list[dict] = []
    for pos, cond in enumerate(order):
        block = pool["blocks"][pos]
        for idx, t in enumerate(block["trials"]):
            out.append(
                {
                    "sequence_id": sequence_id,
                    "sequence": order,
                    "block": block["block"],
                    "condition": cond,
                    "condition_name": CONDITION_NAMES[cond],
                    "trial_index_in_block": idx,
                    "scored": idx >= PRACTICE_PER_BLOCK,
                    "episode_id": t["episode_id"],
                    "regime": t["regime"],
                    "event": t["event"],
                    "target_rc": t["target_rc"],
                    "front_holes_uv": t["front_holes_uv"],
                    "front_img": t["front_img"],
                    "back_img": t["back_img"],
                }
            )
    return out


def verify(pool: dict) -> None:
    from collections import Counter, defaultdict

    cond_blocks = defaultdict(Counter)
    episode_cond = Counter()
    for s in range(len(SEQUENCES)):
        sched = schedule_for(pool, s)
        assert len(sched) == 36, f"sequence {s} has {len(sched)} trials"
        for t in sched:
            cond_blocks[t["condition"]][t["block"]] += 1
            episode_cond[(t["episode_id"], t["condition"])] += 1

    print("block -> condition appearances across the six sequences:")
    for c in "ABC":
        print(f"  {c}: {dict(sorted(cond_blocks[c].items()))}")
        for b, n in cond_blocks[c].items():
            # Each block fills 12 trials, and under the Latin rotation every block meets every
            # condition exactly twice across the six sequences -> 24 trials per cell.
            assert n == 24, f"condition {c} saw block {b} {n} trials, expected 24"

    counts = sorted(set(episode_cond.values()))
    print(f"each episode appears in each condition {counts} time(s) across the six sequences")
    # Williams rotation puts each block into each condition exactly twice, so an episode
    # (which lives in one block) meets each condition twice across the six sequences.
    assert counts == [2], f"expected 2 per episode per condition across sequences, got {counts}"
    print("  -> at N=18 (3 per sequence): 2 sequences x 3 participants = 6 appearances per condition")
    print("  -> at N=24 (4 per sequence): 2 sequences x 4 participants = 8 appearances per condition")
    print("  NOTE: protocol §2.1 states 3 (N=18) / 4 (N=24); that does not follow from the block")
    print("        structure it also specifies. Flagged for the check 06 protocol freeze.")

    # Per participant (one sequence) each condition contributes 10 scored trials of 12 run.
    scored = Counter()
    for t in schedule_for(pool, 0):
        if t["scored"]:
            scored[t["condition"]] += 1
    print(f"scored trials per condition, per participant: {dict(sorted(scored.items()))}")
    assert all(v == 10 for v in scored.values()), scored

    regimes = Counter()
    for t in schedule_for(pool, 0):
        regimes[(t["condition"], t["regime"])] += 1
    names = sorted({t["regime"] for t in schedule_for(pool, 0)})
    print("regime composition per condition (identical by construction):")
    for c in "ABC":
        print(f"  {c}: { {r: regimes[(c, r)] for r in names} }")
    # Practice pair must not repeat a parent or a regime, and no adjacent pair may repeat a parent.
    for s in range(len(SEQUENCES)):
        by_block = defaultdict(list)
        for t in schedule_for(pool, s):
            by_block[t["block"]].append(t)
        for b, ts in by_block.items():
            p0, p1 = ts[0], ts[1]
            assert p0["episode_id"].split("_")[0] != p1["episode_id"].split("_")[0], (
                f"sequence {s} block {b}: practice pair shares a parent"
            )
            assert p0["regime"] != p1["regime"], (
                f"sequence {s} block {b}: practice pair shares a regime"
            )
            for a, c in zip(ts, ts[1:]):
                assert a["episode_id"].split("_")[0] != c["episode_id"].split("_")[0], (
                    f"sequence {s} block {b}: adjacent trials share a parent"
                )
    print("practice pair: distinct parent and distinct regime in every block; no adjacent same parent")
    print("PASS: Williams design, block rotation and practice exclusion all consistent")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--sequence", type=int, default=None)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    if args.verify:
        verify(pool)
        return
    if args.sequence is None:
        raise SystemExit("need --sequence or --verify")
    for t in schedule_for(pool, args.sequence):
        flag = "" if t["scored"] else "  (practice)"
        print(
            f"  blk{t['block']} {t['condition']} #{t['trial_index_in_block']:02d} "
            f"{t['episode_id']:32s} {t['regime']:24s} target={tuple(t['target_rc'])}{flag}"
        )


if __name__ == "__main__":
    main()
