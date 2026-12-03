"""Recompute the v11 tool-recovery table from the transferred ledgers."""

import argparse
from collections import Counter
import json
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def scene_key(row):
    return row["seed"], row["cause"]


def index_scenes(rows):
    index = {scene_key(row): row for row in rows}
    assert len(index) == len(rows) == 48
    return index


def recorded_flags(episode, action):
    trace = episode["continuations"][action]["trace"]
    return bool(trace["final_success"]), bool(trace["body_compliant_success_12"])


def prescribed_action(cause):
    return {"true_drift": "REALIGN", "wrong_click": "REPICK"}[cause]


def deterministic_replay(episodes, free, band_mm):
    counts = Counter(requests=0, correct=0, placement=0, body_zone=0)
    requests = set()
    actions = {}
    for key, episode in episodes.items():
        reading = episode["diagnostic"]["evidence"]
        assert free[key]["evidence"]["vertical_offset_mm"] == reading["vertical_offset_mm"]
        assert free[key]["evidence"]["available"] == reading["available"]
        if (
            not reading["available"]
            or abs(abs(reading["vertical_offset_mm"]) - reading["tolerance_mm"]) <= band_mm
        ):
            requests.add(key)
            reading = episode["execution_calibration"]["evidence"]
            assert free[key]["reacquisition"]["vertical_offset_mm"] == reading["vertical_offset_mm"]
            assert free[key]["reacquisition"]["available"] == reading["available"]

        assert reading["available"], f"Selected reading unavailable in {key}"
        action = "REALIGN" if abs(reading["vertical_offset_mm"]) > reading["tolerance_mm"] else "REPICK"
        placement, body_zone = recorded_flags(episode, action)
        actions[key] = action
        counts["correct"] += action == prescribed_action(key[1])
        counts["placement"] += placement
        counts["body_zone"] += body_zone
    counts["requests"] = len(requests)
    return dict(counts), requests, actions


def score_replay(episodes, rows, action_key):
    counts = Counter(correct=0, placement=0, body_zone=0)
    for key, row in rows.items():
        action = row[action_key]
        placement, body_zone = recorded_flags(episodes[key], action)
        counts["correct"] += action == prescribed_action(key[1])
        counts["placement"] += placement
        counts["body_zone"] += body_zone
    return dict(counts)


def score_fresh(episodes, rows):
    counts = Counter(correct=0, applied=0, applied_correct=0, placement=0, body_zone=0, match=0)
    for key, row in rows.items():
        action = row["action"]
        applied = row["applied_action"]
        assert (row["apply_calls"] == 1) == (applied is not None)
        if applied:
            assert applied == action == row["live_result"]["action"]
        oracle = prescribed_action(key[1])
        placement, body_zone = row["live_completion"], row["live_body"]
        match = applied is not None and (placement, body_zone) == recorded_flags(episodes[key], action)
        assert match == row["matches_recorded"]
        counts["correct"] += action == oracle
        counts["applied"] += applied is not None
        counts["applied_correct"] += applied == oracle
        counts["placement"] += placement
        counts["body_zone"] += body_zone
        counts["match"] += match
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Path to the agentic recovery handoff directory")
    root = parser.parse_args().data
    pairs = read_rows(root / "07_repairs/slip_430/physical_pairs.jsonl")
    episodes = {
        (pair["env_seed"], cause): episode
        for pair in pairs
        for cause, episode in pair["episodes"].items()
    }
    assert len(pairs) == 24 and len(episodes) == 48
    sources = {
        "constrained": "01_agent_spike/replay48.jsonl",
        "free": "01_agent_spike/free48.jsonl",
        "original": "04_full48_raw_guarded/episodes.jsonl",
        "targeted": "04_full48_raw_guarded/episodes_guarded.jsonl",
        "revised": "09_remote_full48_skill/results/episodes.jsonl",
    }
    ledgers = {name: index_scenes(read_rows(root / source)) for name, source in sources.items()}
    for index in ledgers.values():
        assert index.keys() == episodes.keys()

    constrained, free = ledgers["constrained"], ledgers["free"]
    assert all(row["action"] == row["rule_action"] for row in constrained.values())
    assert all(row["rule_action"] == free[key]["rule_action"] for key, row in constrained.items())
    deterministic, requests, actions = deterministic_replay(episodes, free, band_mm=2)
    assert requests == {key for key, row in free.items() if row["reacq_calls"]}
    assert actions == {key: row["action"] for key, row in free.items()}
    gains = Counter(
        "initially_available" if free[key]["evidence"]["available"] else "initially_unavailable"
        for key, row in free.items()
        if recorded_flags(episodes[key], row["action"])[0]
        and not recorded_flags(episodes[key], row["rule_action"])[0]
    )

    original, targeted, revised = (ledgers[name] for name in ("original", "targeted", "revised"))
    corrections = sorted(key for key in episodes if original[key] != targeted[key])
    revised_failures = sorted(key for key, row in revised.items() if not row["live_completion"])
    print(json.dumps({
        "fixed_rule": score_replay(episodes, constrained, "rule_action"),
        "constrained_agent": score_replay(episodes, constrained, "action"),
        "free_agent": score_replay(episodes, free, "action"),
        "deterministic_replay_2mm": deterministic,
        "deterministic_replay_1mm": deterministic_replay(episodes, free, band_mm=1)[0],
        "equal_requests_and_actions": True,
        "free_agent_placement_gains": dict(gains),
        "original_execution": score_fresh(episodes, original),
        "targeted_corrections": score_fresh(episodes, targeted),
        "targeted_scenes": corrections,
        "revised_execution": score_fresh(episodes, revised),
        "revised_requests": sum(row["reacq_calls"] for row in revised.values()),
        "revised_mean_seconds": round(sum(row["latency_s"] for row in revised.values()) / len(revised), 2),
        "revised_failures": revised_failures,
    }, indent=2))


if __name__ == "__main__":
    main()
