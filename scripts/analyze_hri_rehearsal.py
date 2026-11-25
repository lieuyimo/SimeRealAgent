"""Audit rehearsal events and convert them to one record per participant and round."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from webar_bbo.hri_rehearsal import TLX_ITEMS, rehearsal_assignment


def analyze(path: Path) -> dict:
    by_round = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["dataset"] != "synthetic_hri_rehearsal":
                raise ValueError("Expected synthetic rehearsal events")
            by_round[row["participant"], row["period"]].append(row)
    trials = []
    for (participant, period), events in sorted(by_round.items()):
        if not 1 <= period <= 4:
            raise ValueError(f"{participant}: invalid period {period}")
        assignment = rehearsal_assignment(participant)[period - 1]
        if any(any(row[key] != value for key, value in assignment.items()) for row in events):
            raise ValueError(f"{participant}: assignment mismatch for period {period}")
        counts = Counter(row["event"] for row in events)
        if counts["start"] != 1 or any(counts[event] > 1 for event in ("finish", "ratings")):
            raise ValueError(f"{participant}: duplicate or missing events for period {period}")
        if events[0]["event"] != "start" or (
            counts["ratings"] and ([row["event"] for row in events[-2:]] != ["finish", "ratings"])
        ) or (counts["finish"] and not counts["ratings"] and events[-1]["event"] != "finish"):
            raise ValueError(f"{participant}: invalid event order for period {period}")
        finish = next((row for row in events if row["event"] == "finish"), {})
        ratings = next((row["ratings"] for row in events if row["event"] == "ratings"), {})
        last_click = next((row for row in reversed(events) if "pixel" in row), {})
        if ratings and set(ratings) != set(TLX_ITEMS):
            raise ValueError(f"{participant}: incomplete ratings for period {period}")
        trials.append({
            "participant": participant, **assignment,
            "backdrop_id": events[0].get("backdrop_id"),
            "presentation": events[0].get("presentation", "orbit_canvas" if assignment["orbit"] else "fixed_canvas"),
            "outcome": finish.get("reason", "in_progress"),
            "elapsed_sec": finish.get("elapsed_sec"),
            "clicks": counts["click"] + int(finish.get("reason") == "success"),
            "realigns": counts["realign"],
            "repicks": counts["repick"],
            "last_click_error_mm": last_click.get("error_mm"),
            "ratings": ratings or None,
        })
    by_condition = {}
    for condition in "ABCD":
        rows = [row for row in trials if row["condition"] == condition]
        successes = [row["elapsed_sec"] for row in rows if row["outcome"] == "success"]
        by_condition[condition] = {
            "rounds": len(rows),
            "outcomes": dict(Counter(row["outcome"] for row in rows)),
            "median_success_sec": median(successes) if successes else None,
            "rated_rounds": sum(row["ratings"] is not None for row in rows),
        }
    completed = Counter(row["participant"] for row in trials if row["ratings"] is not None)
    return {
        "dataset": "synthetic_hri_rehearsal",
        "participants_with_all_four_ratings": sorted(code for code, n in completed.items() if n == 4),
        "by_condition": by_condition,
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.events), indent=2, allow_nan=False))
