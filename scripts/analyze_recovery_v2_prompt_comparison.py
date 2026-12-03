#!/usr/bin/env python3
"""Recompute the post-hoc Stage B v2 prompt comparison from archived ledgers."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path


REGIMES = ("true_drift", "wrong_click", "false_alarm")
LAYOUTS = tuple(range(300, 312))
CONDITIONS = set(itertools.product(LAYOUTS, REGIMES))
METRICS = (
    "first_action_correct",
    "false_realign_episode",
    "final_success",
    "body_compliant_success_12",
)
LLM_FIELDS = ("calls", "fallback_count", "api_error_count", "downgrade_count")
PRE_RECOVERY_FIELDS = (
    "initial_residual_mm",
    "spoken_feedback",
    "vision_grounding",
    "physical_scene",
    "wm_scene",
    "oracle_action",
    "post_recovery_mechanics",
)


def load_arm(path, arm):
    rows = {}
    with path.open(encoding="utf-8") as ledger:
        for line in ledger:
            row = json.loads(line)
            if row["arm"] != arm:
                continue
            key = row["env_seed"], row["regime"]
            if key in rows:
                raise ValueError(f"{path}: duplicate {arm} condition {key}")
            if (
                row["budget"] != 12
                or len(row["trials"]) != 12
                or row["human_budget"] != 1
                or row["first_recovery_trial"] != 3
                or not row["reached_recovery"]
                or row["runtime_error_count"]
            ):
                raise ValueError(f"{path}: invalid rollout ledger for {arm} {key}")
            action = row["first_recovery_action"]
            if (
                row["first_action_correct"] != (action == row["oracle_action"])
                or row["false_realign_episode"] != (key[1] != "true_drift" and action == "REALIGN")
            ):
                raise ValueError(f"{path}: inconsistent first-action metrics for {arm} {key}")
            rows[key] = row
    if set(rows) != CONDITIONS:
        raise ValueError(f"{path}: incomplete or unexpected conditions for {arm}")
    return rows


def check_pre_recovery(reference, comparator):
    for key, original in reference.items():
        paired = comparator[key]
        if any(original[field] != paired[field] for field in PRE_RECOVERY_FIELDS):
            raise ValueError(f"Mismatched pre-recovery inputs at {key}")
        if original["trials"][:2] != paired["trials"][:2]:
            raise ValueError(f"Mismatched pre-recovery rollouts at {key}")


def summarize(rows):
    return {
        "episodes": len(rows),
        "rollouts": sum(len(row["trials"]) for row in rows.values()),
        **{metric: sum(row[metric] for row in rows.values()) for metric in METRICS},
        "non_drift_episodes": sum(row["regime"] != "true_drift" for row in rows.values()),
        "llm": {field: sum(row["llm_stats"][field] for row in rows.values()) for field in LLM_FIELDS},
        "by_regime": {
            regime: {
                "first_action_correct": sum(
                    row["first_action_correct"] for row in rows.values() if row["regime"] == regime
                ),
                "first_actions": dict(Counter(
                    row["first_recovery_action"] for row in rows.values() if row["regime"] == regime
                )),
            }
            for regime in REGIMES
        },
    }


def paired_tests(revised, reference):
    results = {}
    for metric in METRICS:
        layout_deltas = dict.fromkeys(LAYOUTS, 0)
        changes = Counter()
        for key in sorted(revised):
            seed, regime = key
            if metric == "false_realign_episode" and regime == "true_drift":
                continue
            delta = int(revised[key][metric]) - int(reference[key][metric])
            if metric == "false_realign_episode":
                delta = -delta
            changes[delta] += 1
            layout_deltas[seed] += delta
        gains, losses = changes[1], changes[-1]
        discordant = gains + losses
        mcnemar = 2 * sum(math.comb(discordant, i) for i in range(min(gains, losses) + 1))
        deltas = tuple(layout_deltas.values())
        observed = abs(sum(deltas))
        extreme = sum(
            abs(sum(sign * delta for sign, delta in zip(signs, deltas))) >= observed
            for signs in itertools.product((-1, 1), repeat=len(deltas))
        )
        results[metric] = {
            "pairs": changes.total(),
            "gains": gains,
            "losses": losses,
            "exact_mcnemar_p": min(1.0, mcnemar / 2**discordant),
            "layout_sign_flip_p": extreme / 2**len(deltas),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--revised", type=Path, required=True)
    args = parser.parse_args()

    original = load_arm(args.original, "full_policy")
    gate = load_arm(args.original, "stage_gated_rule")
    revised = load_arm(args.revised, "full_policy")
    check_pre_recovery(original, gate)
    check_pre_recovery(original, revised)
    print(json.dumps({
        "identical_pre_recovery_conditions": len(revised),
        "original_prompt": summarize(original),
        "revised_prompt": summarize(revised),
        "stage_gated_rule": summarize(gate),
        "revised_vs_original": paired_tests(revised, original),
        "revised_vs_stage_gated_rule": paired_tests(revised, gate),
    }, indent=2))


if __name__ == "__main__":
    main()
