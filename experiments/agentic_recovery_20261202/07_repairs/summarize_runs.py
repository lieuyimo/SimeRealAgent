#!/usr/bin/env python3
"""Summarize baseline/repair live runs and write REPORT_repair.md."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import time

OUT = Path("/tmp/webar_repair")
RUN_FILES = [
    "baseline_424.json", "repair_424.json",
    "baseline_463.json", "repair_463.json",
    "local_baseline_424.json", "local_repair_424.json",
    "local_baseline_463.json", "local_repair_463.json",
]


def stage_counts(outcome):
    return dict(Counter(
        trial["failed_stage"] for trial in outcome["trials"]
        if trial["failed_stage"] is not None
    ))


REMOTE_PRIMARY = {"baseline_424.json", "repair_424.json", "baseline_463.json", "repair_463.json"}


def host_key(name):
    if name in REMOTE_PRIMARY or name.startswith("remote_"):
        return "remote_webar4070"
    return "local"


def summarize(path: Path):
    record = json.loads(path.read_text())
    outcome = record["outcome"]
    return {
        "file": path.name,
        "host_key": host_key(path.name),
        "host": record.get("host"),
        "seed": record["env_seed"],
        "policy": record["policy"],
        "stratum": record["stratum"],
        "action": record["action"],
        "attempts": outcome["n_trials"],
        "final_success": outcome["final_success"],
        "body_compliant_success_12": outcome["body_compliant_success_12"],
        "first_success_trial": outcome["first_success_trial"],
        "first_body_success_trial": outcome["first_body_success_trial"],
        "n_success_trials": outcome["n_success_trials"],
        "n_body_success_trials": outcome["n_body_success_trials"],
        "failed_stage_counts": stage_counts(outcome),
        "recovery_action": outcome["first_recovery_action"],
        "recovery_trial": outcome["first_recovery_trial"],
        "repair_events": len(record.get("repair_log", [])),
        "repair_rules": [event["events"][0]["rule"] for event in record.get("repair_log", [])],
        "recorded_counterfactual": record.get("recorded_counterfactual"),
        "wall_sec": record["wall_sec"],
        "action_anchor_mm": record["action_anchor_mm"],
        "trials": record.get("trials_compact", []),
    }


def md_table(rows):
    header = ("| file | host | seed | policy | completed | body-zone | first success | "
              "success trials | failed stages | repair events |\n"
              "|---|---|---|---|---|---|---|---|---|---|\n")
    body = ""
    for row in rows:
        body += (
            f"| {row['file']} | {row['host_key']} | {row['seed']} | {row['policy']} | "
            f"{row['final_success']} | {row['body_compliant_success_12']} | "
            f"{row['first_success_trial']} | {row['n_success_trials']}/12 | "
            f"{row['failed_stage_counts']} | {row['repair_events']} |\n"
        )
    return header + body


def main():
    rows = []
    for name in RUN_FILES:
        path = OUT / name
        if path.exists():
            rows.append(summarize(path))
    (OUT / "summary_runs.json").write_text(json.dumps(rows, indent=2) + "\n")

    # Pair baseline and repair rows by host+seed.
    pairs = {}
    for row in rows:
        key = (row["host_key"], row["seed"])
        pairs.setdefault(key, {})[row["policy"]] = row

    lines = [
        "# Prototype repair: live MuJoCo baseline vs stage-conditional bounds",
        "",
        f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}.",
        "",
        "All rows are **live MuJoCo 3.3.0** 12-attempt REALIGN episodes. "
        "The repair changes only post-recovery 7-D search bounds; the selected "
        "action (REALIGN), the decision hook, and the 12-attempt budget are unchanged. "
        "This is a **prototype**, not a sweep.",
        "",
        "## Runs",
        "",
        md_table(rows),
        "## Per-seed comparison",
        "",
    ]
    for (host, seed), by_policy in sorted(pairs.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        baseline = by_policy.get("baseline")
        repair = by_policy.get("repair_a_stage") or by_policy.get("repair_b_stage_slip")
        lines.append(f"### seed {seed} on {host}")
        lines.append("")
        if baseline and repair:
            lines.append(
                f"- baseline: completed={baseline['final_success']}, "
                f"body={baseline['body_compliant_success_12']}, "
                f"first_success={baseline['first_success_trial']}, "
                f"stages={baseline['failed_stage_counts']}"
            )
            lines.append(
                f"- repair ({repair['policy']}): completed={repair['final_success']}, "
                f"body={repair['body_compliant_success_12']}, "
                f"first_success={repair['first_success_trial']}, "
                f"stages={repair['failed_stage_counts']}, "
                f"repairs={repair['repair_events']}"
            )
            lines.append(
                f"- verdict: {'REPAIRED' if repair['final_success'] and not baseline['final_success'] else 'NO COMPLETION GAIN'}"
            )
        else:
            lines.append(f"- available: {sorted(by_policy)}")
        lines.append("")
    (OUT / "REPORT_repair.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
