#!/usr/bin/env python3
"""Analyze the 12-scene free-orchestration pilot."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

OUT = Path("/tmp/webar_agent_spike/free12_clean.jsonl")


def main() -> None:
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    print(f"rows={len(rows)}")
    print("\nper case:")
    print("case seed cause | free | oracle | rule | qwen | reacq check fb apply | latency")
    for r in rows:
        print(
            f"{r['case_id']} {r['seed']} {r['cause']} | {r.get('action')} | {r['oracle']} | "
            f"{(r.get('rule_check') or {}).get('action')} | {(r.get('qwen_check') or {}).get('action')} | "
            f"{r.get('reacq_calls')} {r.get('check_calls')} {r.get('fallback_calls')} {r.get('apply_calls')} | {r.get('latency_s')}"
        )
    for label, key in [("free", "selected_outcome"), ("rule_check", "rule_check"), ("qwen_check", "qwen_check")]:
        if label == "free":
            corr = sum(1 for r in rows if r.get("correct"))
            comp = sum(1 for r in rows if (r.get(key) or {}).get("placement_success"))
            body = sum(1 for r in rows if (r.get(key) or {}).get("body_compliant"))
        else:
            corr = sum(1 for r in rows if (r.get(key) or {}).get("correct"))
            comp = sum(1 for r in rows if (r.get(key) or {}).get("completed"))
            body = sum(1 for r in rows if (r.get(key) or {}).get("body_zone_completed"))
        print(f"\n{label}: correct {corr}/{len(rows)}, completed {comp}/{len(rows)}, body {body}/{len(rows)}")
    print("\ntool calls:", {k: sum(r.get(k, 0) for r in rows) for k in ("check_calls", "reacq_calls", "fallback_calls", "apply_calls")})
    print("errors", sum(1 for r in rows if r.get("error")), "invalid", sum(1 for r in rows if r.get("invalid")))
    print("mean latency", round(sum(r.get("latency_s", 0) for r in rows) / len(rows), 2))
    print("tokens", sum((r.get("usage") or {}).get("input_tokens", 0) or 0 for r in rows),
          sum((r.get("usage") or {}).get("output_tokens", 0) or 0 for r in rows))
    print("\nfree vs rule differences:")
    for r in rows:
        if (r.get("action") or "") != ((r.get("rule_check") or {}).get("action") or ""):
            print(f"  {r['case_id']} {r['seed']} {r['cause']}: free={r.get('action')} rule={(r.get('rule_check') or {}).get('action')} qwen={(r.get('qwen_check') or {}).get('action')} oracle={r['oracle']} free_ok={r.get('correct')} free_completed={(r.get('selected_outcome') or {}).get('placement_success')}")
    print("\nfree failures / physical-only failures:")
    for r in rows:
        comp = (r.get("selected_outcome") or {}).get("placement_success")
        if not r.get("correct") or not comp:
            print(f"  {r['case_id']} {r['seed']} {r['cause']}: action={r.get('action')} correct={r.get('correct')} completed={comp} reason={(r.get('output') or {}).get('reason','')[:180]}")


if __name__ == "__main__":
    main()
