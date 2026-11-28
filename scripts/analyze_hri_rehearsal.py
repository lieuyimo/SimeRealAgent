"""Audit rehearsal events and convert them to one record per participant and round."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median

from webar_bbo.hri_rehearsal import TLX_ITEMS, rehearsal_assignment


def factorial_effects(trials: list[dict]) -> dict:
    """Compute within-participant contrasts for complete foursomes."""
    groups = defaultdict(dict)
    for trial in trials:
        groups[trial["participant"]][trial["condition"]] = trial
    metrics = (
        "time_to_success_or_limit_sec", "solved", "realigns", "repicks", "raw_tlx", "trust",
    )
    result = {}
    for metric in metrics:
        participants = []
        for participant, group in sorted(groups.items()):
            if set(group) != set("ABCD") or any(group[c][metric] is None for c in "ABCD"):
                continue
            if len({group[c]["backdrop_id"] for c in "ABCD"}) != 1:
                raise ValueError(f"{participant}: backdrop changed across conditions")
            a, b, c, d = (group[condition][metric] for condition in "ABCD")
            participants.append({
                "participant": participant,
                "belief_on_minus_off": ((b - a) + (d - c)) / 2,
                "orbit_minus_fixed": ((c - a) + (d - b)) / 2,
                "interaction": (d - c) - (b - a),
            })
        result[metric] = {
            "paired_participants": len(participants),
            "mean_contrasts": {
                key: mean(row[key] for row in participants) if participants else None
                for key in ("belief_on_minus_off", "orbit_minus_fixed", "interaction")
            },
            "per_participant": participants,
        }
    return result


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
        rating_event = next((row for row in events if row["event"] == "ratings"), {})
        ratings = rating_event.get("ratings", {})
        trust = rating_event.get("trust")
        last_click = next((row for row in reversed(events) if "pixel" in row), {})
        if rating_event and (set(ratings) != set(TLX_ITEMS)
                or any(type(value) is not int or not 0 <= value <= 100 for value in ratings.values())):
            raise ValueError(f"{participant}: invalid workload ratings for period {period}")
        if rating_event and (events[0].get("trust_required") or trust is not None) and (
            type(trust) is not int or not 0 <= trust <= 100
        ):
            raise ValueError(f"{participant}: invalid trust rating for period {period}")
        solved = finish.get("reason") == "success" if finish else None
        trials.append({
            "participant": participant, **assignment,
            "backdrop_id": events[0].get("backdrop_id"),
            "presentation": events[0].get("presentation", "orbit_canvas" if assignment["orbit"] else "fixed_canvas"),
            "outcome": finish.get("reason", "in_progress"),
            "elapsed_sec": finish.get("elapsed_sec"),
            "solved": solved,
            "time_to_success_or_limit_sec": (finish["elapsed_sec"] if solved else events[0]["limit_sec"]) if finish else None,
            "clicks": counts["click"] + int(finish.get("reason") == "success"),
            "realigns": counts["realign"] if finish else None,
            "repicks": counts["repick"] if finish else None,
            "last_click_error_mm": last_click.get("error_mm"),
            "ratings": ratings or None,
            "raw_tlx": mean(ratings.values()) if ratings else None,
            "trust": trust,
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
        "within_participant_descriptive": factorial_effects(trials),
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.events), indent=2, allow_nan=False))
