#!/usr/bin/env python3
"""Verify the matched recovery ledgers and recompute action and placement contrasts."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import median, quantiles


ORACLE = {"true_drift": "REALIGN", "wrong_click": "REPICK"}
ARMS = ("rule_no_check", "rule_check", "qwen_no_check", "qwen_check")
METRICS = ("correct", "completed", "body_zone_completed")
CONTRASTS = (
    ("qwen_check", "rule_check"), ("qwen_no_check", "rule_no_check"),
    ("rule_check", "rule_no_check"), ("qwen_check", "qwen_no_check"),
)
SERVICE_FIELDS = ("calls", "fallback_count", "api_error_count", "downgrade_count")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_ledger(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    indexed = {row["env_seed"]: row for row in rows}
    require(len(indexed) == len(rows), f"Repeated seed in {path}")
    return indexed


def request_hash(state):
    wire = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(wire.encode()).hexdigest()


def verify_probe(record, location):
    probe = record["evidence"]
    errors = [mark["error_mm"] for mark in record["observations"]]
    require(probe["visible_marks"] == len(errors), f"Incorrect visible mark count at {location}")
    spread = round(max(errors) - min(errors), 3) if errors else None
    require(probe["spread_mm"] == spread, f"Incorrect mark spread at {location}")
    if probe["available"]:
        require(len(errors) >= 2 and probe["vertical_offset_mm"] == round(median(errors), 3),
                f"Incorrect offset estimate at {location}")
    else:
        require(probe["vertical_offset_mm"] is None, f"Unavailable probe disclosed an offset at {location}")
    return probe


def sign_flip(deltas):
    counts = Counter({0: 1})
    for delta in deltas:
        counts = Counter({
            subtotal: counts[subtotal - delta] + counts[subtotal + delta]
            for subtotal in {s + shift for s in counts for shift in (delta, -delta)}
        })
    return sum(n for subtotal, n in counts.items() if abs(subtotal) >= abs(sum(deltas))) / (2 ** len(deltas))


def placement_difference(policies, repeats=20_000, seed=73921):
    """Summarize the primary rule-minus-Qwen contrast by resampling rack pairs."""
    deltas = [
        sum(int(w["rule_check"]["completed"]) - int(w["qwen_check"]["completed"])
            for w in policies[index]["results"].values())
        for index in sorted(policies)
    ]
    rng = Random(seed)
    scale = 100 / (2 * len(deltas))
    samples = [sum(rng.choices(deltas, k=len(deltas))) * scale for _ in range(repeats)]
    cuts = quantiles(samples, n=40, method="inclusive")
    return {
        "rule_minus_qwen_pct_points": sum(deltas) * scale,
        "percentile_ci95_pct_points": [cuts[0], cuts[-1]],
        "bootstrap_repeats": repeats,
        "bootstrap_seed": seed,
        "rack_pair_sign_flip_p": sign_flip(deltas),
    }


def audit(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    physical = load_ledger(directory / "physical_pairs.jsonl")
    policies = load_ledger(directory / "policy_outcomes.jsonl")
    require(set(physical) == set(policies) == set(manifest["seeds"]), "Incomplete cohort")
    if manifest["cohort"] == "heldout":
        preflight = json.loads((directory.parent / "slot_preflight.json").read_text())
        planned = {row["seed"]: row for row in preflight["heldout_layouts"]}
        require(set(physical) == set(planned), "Cohort does not match slot preflight")
        for seed, pair in physical.items():
            for field in ("source_pos_m", "target_pos_m"):
                require(all(math.isclose(a, b, abs_tol=1e-8) for a, b in zip(pair[field], planned[seed][field], strict=True)),
                        f"Actual slot differs from preflight at {seed}/{field}")
    budget = manifest["budget"]
    forced, strata, service = Counter(), Counter(), Counter()
    by_arm = {arm: Counter() for arm in ARMS}
    probe_counts = Counter()
    threshold_replay = Counter()
    stratum_counts = {name: {arm: Counter() for arm in ARMS} for name in set(manifest["strata"].values())}
    diagnostics, slots = [], set()
    for seed in manifest["seeds"]:
        pair, policy = physical[seed], policies[seed]
        stratum = pair["stratum"]
        require(stratum == policy["stratum"] == manifest["strata"][str(seed)], f"Stratum mismatch at {seed}")
        strata[stratum] += 1
        slots.add((tuple(pair["source_pos_m"]), tuple(pair["target_pos_m"])))
        base = pair["decision_input"]
        baseline_key = request_hash(base)
        require(baseline_key == pair["decision_input_sha256"], f"Observation hash mismatch at {seed}")
        require(pair["paired_warmup_verified"], f"Missing trajectory verification at {seed}")
        require(len(bytes.fromhex(pair["warmup_sampled_trajectory_sha256"])) == 32, f"Invalid trajectory hash at {seed}")
        require(set(pair["episodes"]) == set(policy["results"]) == set(ORACLE), f"Fault mismatch at {seed}")
        probes = {
            fault: verify_probe(episode["diagnostic"], f"{seed}/{fault}")
            for fault, episode in pair["episodes"].items()
        }
        initial_heights = {
            sum(episode["pointing"][field] for field in ("click_mm", "mapping_offset_mm"))
            for episode in pair["episodes"].values()
        }
        require(len(initial_heights) == 1, f"Initial heights differ at {seed}")
        probe_counts["distinct_within_pair"] += probes["true_drift"] != probes["wrong_click"]
        warmup = None
        expected_requests = {baseline_key}
        for fault, prescribed in ORACLE.items():
            episode, results = pair["episodes"][fault], policy["results"][fault]
            require(set(results) == set(ARMS), f"Missing arm at {seed}/{fault}")
            probe = probes[fault]
            execution = verify_probe(episode["execution_calibration"], f"{seed}/{fault}/execution")
            require(execution["available"], f"Missing execution calibration at {seed}/{fault}")
            with_probe = request_hash({**base, "registration_reference_check": probe})
            expected_requests.add(with_probe)
            by_action = {}
            for action, recorded in episode["continuations"].items():
                trace = recorded["trace"]
                trials = trace["trials"]
                require(len(trials) == budget and trace["n_trials"] == budget, f"Budget mismatch at {seed}/{fault}/{action}")
                require(not trace["runtime_error_count"] and trace["first_recovery_action"] == action,
                        f"Invalid continuation at {seed}/{fault}/{action}")
                if warmup is None:
                    warmup = trials[:2]
                require(trials[:2] == warmup and all(t["failed_stage"] == "grasp" for t in warmup),
                        f"Unmatched warm-up at {seed}/{fault}/{action}")
                first_success = next((t["trial_index"] for t in trials if t["success"]), None)
                body = any(t["body_compliant_success"] for t in trials)
                require((first_success, first_success is not None, body) ==
                        (trace["first_success_trial"], trace["final_success"], trace["body_compliant_success_12"]),
                        f"Placement mismatch at {seed}/{fault}/{action}")
                by_action[action] = {
                    "correct": action == prescribed, "completed": first_success is not None,
                    "body_zone_completed": body, "first_success_trial": first_success,
                }
            alternate = "REPICK" if prescribed == "REALIGN" else "REALIGN"
            correct, other = by_action[prescribed]["completed"], by_action[alternate]["completed"]
            forced[f"prescribed_success={int(correct)},alternate_success={int(other)}"] += 1
            for arm, outcome in results.items():
                action = outcome["action"]
                observed = {metric: outcome[metric] for metric in (*METRICS, "first_success_trial")}
                require(observed == by_action[action], f"Arm result mismatch at {seed}/{fault}/{arm}")
                key = outcome["model_request"]
                if arm.startswith("qwen"):
                    require(key == (with_probe if arm == "qwen_check" else baseline_key),
                            f"Qwen input mismatch at {seed}/{fault}/{arm}")
                    require(action == policy["responses"][key]["action"], f"Qwen result mismatch at {seed}/{fault}/{arm}")
                else:
                    require(key is None, f"Unexpected model request at {seed}/{fault}/{arm}")
                counts = {metric: int(outcome[metric]) for metric in METRICS}
                counts["false_realign"] = int(fault == "wrong_click" and action == "REALIGN")
                by_arm[arm].update(counts)
                stratum_counts[stratum][arm].update(counts)
            if probe["available"]:
                threshold_action = "REALIGN" if abs(probe["vertical_offset_mm"]) > probe["tolerance_mm"] else "REPICK"
                require(results["rule_check"]["action"] == threshold_action, f"Unexpected rule decision at {seed}/{fault}")
                probe_counts["available"] += 1
                probe_counts["threshold_correct"] += threshold_action == prescribed
                probe_counts["qwen_follows_threshold"] += results["qwen_check"]["action"] == threshold_action
            else:
                threshold_action = results["qwen_check"]["action"]
            threshold_replay.update({metric: int(by_action[threshold_action][metric]) for metric in METRICS})
            threshold_replay["false_realign"] += fault == "wrong_click" and threshold_action == "REALIGN"
            diagnostics.append({
                "env_seed": seed, "fault": fault, "stratum": stratum, "probe": probe,
                "actions": {arm: results[arm]["action"] for arm in ARMS},
                "prescribed_success": correct, "alternate_success": other,
                "prescribed_failed_stages": dict(Counter(
                    t["failed_stage"] for t in episode["continuations"][prescribed]["trace"]["trials"][2:]
                    if not t["success"]
                )),
                "qwen_rationale": policy["responses"][with_probe]["response"]["rationale"],
            })
        require(set(policy["responses"]) == expected_requests, f"Unexpected request records at {seed}")
        for response in policy["responses"].values():
            service.update({name: response["llm"][name] for name in SERVICE_FIELDS})
        for arm in ("rule_no_check", "qwen_no_check"):
            require(sum(policy["results"][fault][arm]["correct"] for fault in ORACLE) == 1,
                    f"Unobservable pair exceeded ceiling at {seed}/{arm}")
    require(len(slots) == len(physical), "Repeated physical slot pair")
    paired = {}
    for new, old in CONTRASTS:
        contrast = {}
        for metric in METRICS:
            differences = [
                [int(outcomes[new][metric]) - int(outcomes[old][metric]) for outcomes in row["results"].values()]
                for row in policies.values()
            ]
            contrast[metric] = {
                "gains": sum(delta == 1 for pair in differences for delta in pair),
                "losses": sum(delta == -1 for pair in differences for delta in pair),
                "layout_sign_flip_p": sign_flip([sum(pair) for pair in differences]),
            }
        paired[f"{new}_vs_{old}"] = contrast
    independent = {
        "pairs": len(physical), "worlds": 2 * len(physical), "paired_warmups_verified": len(physical),
        "distinct_slot_pairs": len(slots), "physical_rollouts": 4 * budget * len(physical),
        "forced_action_outcomes": dict(forced), "probe_strata": dict(strata), "by_arm": by_arm,
        "paired": paired, "llm": dict(service), "scored_worlds": 2 * len(policies),
    }
    require(independent == json.loads((directory / "summary.json").read_text()), "Independent summary disagrees with runner")
    return {
        **independent, "probe_diagnostics": probe_counts, "by_stratum": stratum_counts,
        "retrospective_qwen_threshold_override": threshold_replay,
        "primary_placement_difference": placement_difference(policies), "scenes": diagnostics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    print(json.dumps(audit(parser.parse_args().run_directory), indent=2))
