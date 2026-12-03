#!/usr/bin/env python3
"""Compare the no-world-model ablation against the full free-agent 12-case run."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

BASE = Path("/tmp/webar_agent_spike/free12_clean.jsonl")
ABL = Path("/tmp/webar_agent_ablations/no_wm/episodes.jsonl")


def load(path: Path) -> dict[str, dict]:
    return {r["case_id"]: r for r in map(json.loads, path.read_text().splitlines()) if r.get("case_id")}


def toolseq(r: dict) -> list[str]:
    return [t["tool"] for t in r.get("tool_calls", [])]


def counters(rows: list[dict]) -> dict:
    n = len(rows)
    tools = Counter()
    for r in rows:
        for t in r.get("tool_calls", []):
            tools[t["tool"]] += 1
    return {
        "n": n,
        "correct": sum(1 for r in rows if r.get("correct")),
        "completed": sum(1 for r in rows if (r.get("selected_outcome") or {}).get("placement_success")),
        "body": sum(1 for r in rows if (r.get("selected_outcome") or {}).get("body_compliant")),
        "check": sum(r.get("check_calls", 0) for r in rows),
        "reacq": sum(r.get("reacq_calls", 0) for r in rows),
        "fallback": sum(r.get("fallback_calls", 0) for r in rows),
        "apply": sum(r.get("apply_calls", 0) for r in rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "invalid": sum(1 for r in rows if r.get("invalid")),
        "mean_lat": round(sum(r.get("latency_s", 0) for r in rows) / max(1, n), 2),
        "in_tok": sum((r.get("usage") or {}).get("input_tokens", 0) or 0 for r in rows),
        "out_tok": sum((r.get("usage") or {}).get("output_tokens", 0) or 0 for r in rows),
        "tools": dict(tools),
    }


def main() -> None:
    base = load(BASE)
    abl = load(ABL)
    order = sorted(set(base) | set(abl), key=lambda c: int(c.split("_")[1]))
    print("PER-CASE")
    print("case|seed|cause|evail|base_act|base_ok|base_done|base_reacq|abl_act|abl_ok|abl_done|abl_reacq|same_act|same_ok|same_done")
    for cid in order:
        b, a = base.get(cid, {}), abl.get(cid, {})
        bo, ao = b.get("selected_outcome") or {}, a.get("selected_outcome") or {}
        print("|".join(str(x) for x in [
            cid, b.get("seed", a.get("seed")), b.get("cause", a.get("cause")),
            (b.get("evidence") or a.get("evidence") or {}).get("available"),
            b.get("action"), b.get("correct"), bo.get("placement_success"), b.get("reacq_calls"),
            a.get("action"), a.get("correct"), ao.get("placement_success"), a.get("reacq_calls"),
            b.get("action") == a.get("action"), b.get("correct") == a.get("correct"),
            bo.get("placement_success") == ao.get("placement_success"),
        ]))

    print("\nTOOL SEQUENCES")
    for cid in order:
        b, a = base.get(cid, {}), abl.get(cid, {})
        print(f"{cid} base: {' -> '.join(toolseq(b))}")
        print(f"{cid} abl : {' -> '.join(toolseq(a))}")

    print("\nAGGREGATES")
    for label, rows in (("baseline_full", list(base.values())), ("ablation_no_wm", list(abl.values()))):
        print(label, json.dumps(counters(rows), sort_keys=True))
    if base and abl:
        print("\nDELTAS (ablation - baseline)")
        cb, ca = counters(list(base.values())), counters(list(abl.values()))
        for k in ("correct", "completed", "body", "check", "reacq", "fallback", "apply", "errors", "invalid", "in_tok", "out_tok"):
            print(f"{k}: {ca[k] - cb[k]:+d}")
        print(f"mean_lat: {ca['mean_lat'] - cb['mean_lat']:+.2f} s")
        print("tool-count delta compensations:")
        for t in sorted(set(cb["tools"]) | set(ca["tools"])):
            print(f"  {t}: {cb['tools'].get(t,0)} -> {ca['tools'].get(t,0)}")

    print("\nREASON WM MENTIONS")
    for label, rows in (("baseline_full", order and list(base.values())), ("ablation_no_wm", list(abl.values()))):
        for r in rows:
            reason = ((r.get("output") or {}).get("reason") or "")
            low = reason.lower()
            if "world model" in low or "world-model" in low or " wm " in low or "wm " in low:
                print(f"{label} {r['case_id']}: {reason}")


if __name__ == "__main__":
    main()
