#!/usr/bin/env python3
"""Compare the live MuJoCo subset with the recorded counterfactuals and free-agent actions."""
from __future__ import annotations

import json
from pathlib import Path

REC = Path("/home/yimo/Proj/My/VR-webAR/experiments/recovery_action_selection/revision_20261130_observation_matched/heldout/physical_pairs.jsonl")
LIVE = Path("/tmp/webar_live12/physical_pairs.jsonl")
FREE = Path("/tmp/webar_agent_spike/free48.jsonl")

SELECTED = [
    (424, "true_drift", "control: physical failure"),
    (424, "wrong_click", "fixed: threshold false positive"),
    (434, "true_drift", "fixed: occluded fallback"),
    (437, "wrong_click", "fixed: occluded fallback"),
    (443, "wrong_click", "fixed: occluded fallback"),
    (447, "true_drift", "fixed: invalid spread"),
    (453, "wrong_click", "fixed: occluded fallback"),
    (456, "true_drift", "fixed: occluded fallback"),
    (463, "true_drift", "control: physical failure"),
    (466, "true_drift", "fixed: occluded fallback"),
    (468, "true_drift", "fixed: occluded fallback"),
    (469, "true_drift", "fixed: occluded fallback"),
]


def load_pairs(path: Path) -> dict[int, dict]:
    return {r["env_seed"]: r for r in map(json.loads, path.read_text().splitlines())}


def main() -> None:
    rec = load_pairs(REC)
    live = load_pairs(LIVE)
    free = {}
    for line in FREE.read_text().splitlines():
        r = json.loads(line)
        free[(r["seed"], r["cause"])] = r
    print(f"recorded rows={len(rec)} live rows={len(live)} free rows={len(free)}")
    print("\nseed cause | free action | recorded | live | match | note")
    all_ok = True
    for seed, cause, note in SELECTED:
        f = free.get((seed, cause))
        if f is None or seed not in live or seed not in rec:
            print(f"{seed} {cause} | MISSING | | | | {note}")
            all_ok = False
            continue
        action = f["action"]
        rec_tr = rec[seed]["episodes"][cause]["continuations"][action]["trace"]
        live_tr = live[seed]["episodes"][cause]["continuations"][action]["trace"]
        rec_succ = bool(rec_tr.get("final_success"))
        live_succ = bool(live_tr.get("final_success"))
        match = rec_succ == live_succ
        all_ok &= match
        print(f"{seed} {cause} | {action} | {rec_succ} | {live_succ} | {match} | {note}")
    print("\nall selected actions reproduced:", all_ok)
    # Hash and full counterfactual checks.
    hash_ok = 0
    action_ok = 0
    n = 0
    for seed, row in live.items():
        if seed not in rec:
            continue
        n += 1
        if row.get("decision_input_sha256") == rec[seed].get("decision_input_sha256"):
            hash_ok += 1
        for cause in ("true_drift", "wrong_click"):
            for action in ("REALIGN", "REPICK"):
                a = row["episodes"][cause]["continuations"][action]["trace"].get("final_success")
                b = rec[seed]["episodes"][cause]["continuations"][action]["trace"].get("final_success")
                if bool(a) == bool(b):
                    action_ok += 1
    print(f"\nmatched decision-input hashes: {hash_ok}/{n}")
    print(f"matching counterfactual outcomes (both causes x both actions): {action_ok}/{n*4}")


if __name__ == "__main__":
    main()
