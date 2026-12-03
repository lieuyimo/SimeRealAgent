#!/usr/bin/env python3
"""Analyze the 48-scene PydanticAI replay against rule and Qwen-selector baselines."""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("/home/yimo/Proj/My/VR-webAR/experiments/recovery_action_selection/revision_20261130_observation_matched/heldout")
OUT = Path("/tmp/webar_agent_spike/replay48.jsonl")


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def signflip_p(deltas: list[float], n_perm: int = 20000, seed: int = 20261201) -> float:
    obs = abs(sum(deltas))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in deltas)
        if abs(s) >= obs - 1e-12:
            extreme += 1
    return (extreme + 1) / (n_perm + 1)


def main() -> None:
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    pairs = {r["env_seed"]: r for r in map(json.loads, (BASE / "physical_pairs.jsonl").read_text().splitlines())}
    strata = {s: p["stratum"] for s, p in pairs.items()}
    print(f"rows={len(rows)}")
    for label, fn in [
        ("agent", lambda r: (r.get("correct"), (r.get("selected_outcome") or {}).get("placement_success"))),
        ("rule_check", lambda r: ((r.get("rule_check") or {}).get("correct"), (r.get("rule_check") or {}).get("completed"))),
        ("qwen_check", lambda r: ((r.get("qwen_check") or {}).get("correct"), (r.get("qwen_check") or {}).get("completed"))),
    ]:
        corr = sum(1 for r in rows if fn(r)[0])
        comp = sum(1 for r in rows if fn(r)[1])
        print(f"{label}: correct {corr}/{len(rows)}, completed {comp}/{len(rows)}")

    print("\nby stratum (completed):")
    for stratum in ("nominal", "near_tolerance", "occluded"):
        rs = [r for r in rows if strata.get(r["seed"]) == stratum]
        a = sum(1 for r in rs if (r.get("selected_outcome") or {}).get("placement_success"))
        ru = sum(1 for r in rs if (r.get("rule_check") or {}).get("completed"))
        q = sum(1 for r in rs if (r.get("qwen_check") or {}).get("completed"))
        print(f"  {stratum}: n={len(rs)} agent={a} rule={ru} qwen={q}")

    diffs = [r for r in rows if r.get("action") != (r.get("rule_check") or {}).get("action")]
    print(f"\nagent vs rule action differences: {len(diffs)}")
    for r in diffs:
        print(f"  {r['case_id']} seed={r['seed']} {r['cause']} agent={r.get('action')} rule={(r.get('rule_check') or {}).get('action')} oracle={r['oracle']} agent_ok={r.get('correct')}")

    # Paired case-level comparisons.
    for label, key in [("rule_check", "rule_check"), ("qwen_check", "qwen_check")]:
        b = c = 0
        for r in rows:
            a = bool((r.get("selected_outcome") or {}).get("placement_success"))
            q = bool((r.get(key) or {}).get("completed"))
            b += int(a and not q)
            c += int(q and not a)
        print(f"agent completion vs {label}: +{b} / -{c}, exact McNemar p={exact_mcnemar(b,c):.6g}")

    # Paired pair-level completion deltas (2 causes per seed).
    by_seed = defaultdict(list)
    for r in rows:
        by_seed[r["seed"]].append(r)
    for label, key in [("rule_check", "rule_check"), ("qwen_check", "qwen_check")]:
        deltas = []
        for seed, rs in by_seed.items():
            a = sum(1 for r in rs if (r.get("selected_outcome") or {}).get("placement_success"))
            q = sum(1 for r in rs if (r.get(key) or {}).get("completed"))
            deltas.append(a - q)
        print(f"agent vs {label}: pair deltas={deltas}, sign-flip p={signflip_p(deltas):.6g}")

    print("\ntool-call stats:")
    print("  check_calls", Counter(r.get("check_calls") for r in rows))
    print("  fallback_calls", Counter(r.get("fallback_calls") for r in rows))
    print("  apply_calls", Counter(r.get("apply_calls") for r in rows))
    print("  rejected_fallback", Counter(r.get("rejected_fallback") for r in rows))
    print("  invalid", Counter(r.get("invalid") for r in rows))
    print("  errors", Counter(bool(r.get("error")) for r in rows))
    print("  mean latency", round(sum(r.get("latency_s", 0) for r in rows) / len(rows), 2))
    print("  tokens in/out", sum((r.get("usage") or {}).get("input_tokens", 0) or 0 for r in rows),
          sum((r.get("usage") or {}).get("output_tokens", 0) or 0 for r in rows))

    print("\nagent failures:")
    for r in rows:
        if not r.get("correct"):
            print(f"  {r['case_id']} seed={r['seed']} {r['cause']} action={r.get('action')} oracle={r['oracle']} rule={(r.get('rule_check') or {}).get('action')} qwen={(r.get('qwen_check') or {}).get('action')} reason={(r.get('output') or {}).get('reason','')[:180]}")


if __name__ == "__main__":
    main()
