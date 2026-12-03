#!/usr/bin/env python3
"""Evaluate a frozen recovery repair on held-out states and actual MuJoCo outcomes."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import eval_recovery_prompt_evidence as replay


BENCHMARK = replay.benchmark
SEEDS = tuple(range(320, 332))
ARMS = ("stage_gate", "qwen_matched", "evidence_hybrid")
INPUT_FIELDS = (
    "trial_index", "remaining_rollouts", "remaining_queries", "grounding_residual_mm",
    "bottleneck_stage", "spoken_feedback", "allowed_actions",
)
TELEMETRY_FIELDS = (
    "app_disp_mm", "app_tilt_deg", "app_z_err_mm", "lift_in_hand_slip_mm",
    "lift_rise_mm", "lift_tilt_deg", "max_lift_vz", "realized_contact_mode",
    "trans_end_slip_mm", "trans_end_z_sag_mm", "trans_horiz_err_mm",
    "trans_tilt_deg", "trans_z_drop_mm",
)


def observable_input(state):
    """Use measured telemetry and model checks, with no command or bound proxies."""
    def observed_trial(trial):
        compact = {
            key: trial[key]
            for key in ("t", "success", "failed_stage", "executed", "tele_stage_peaks", "physical_cues")
        }
        compact["tele_scalars"] = {
            name: trial["tele_scalars"][name] for name in TELEMETRY_FIELDS
            if name in trial["tele_scalars"]
        }
        if "wm_surprise" in trial:
            compact["wm_surprise"] = trial["wm_surprise"]
        return compact

    result = {key: state[key] for key in INPUT_FIELDS}
    result["latest_trial"] = observed_trial(state["latest_trial"])
    result["recent_rollouts"] = [observed_trial(trial) for trial in state["recent_rollouts"]]
    BENCHMARK.assert_no_oracle_leak(result)
    return result


def hybrid_decision(record, qwen):
    recent = record["original_input"]["recent_rollouts"]
    cues = [trial["physical_cues"] for trial in recent]
    approach = all(
        trial["failed_stage"] == "grasp"
        and any("APPROACH_Z_ERR_HIGH" in cue for cue in trial["physical_cues"])
        for trial in recent
    )
    air_grasp = any("NO_GRIP_CONTACT_AIR_GRASP" in cue for group in cues for cue in group)
    gate = record["stage_gated_rule"]
    if approach and not air_grasp and not record["decision_evidence"]["latest_world_model_bad_suggestion"]:
        return {
            "action": "OVERRIDE_WITH_PHYSICAL_REFINEMENT",
            "target_stage": "transport",
            "canonical_action": "PHYSICAL_REFINE",
            "rationale": "Repeated approach-height failure warrants reopening physical search.",
        }, "reopen_transport_search"
    if air_grasp and gate["canonical_action"] == "REALIGN":
        return gate, "retain_corroborated_realign"
    return qwen, "qwen_decision"


def execute_decision(record, config, decision):
    original = BENCHMARK._decide_recovery_for_arm

    def replay_choice(**kwargs):
        state = json.loads(json.dumps(kwargs["state"], allow_nan=False))
        if state != record["original_input"]:
            raise ValueError(f"Simulation warm-up changed at {replay.slot_key(record)}")
        return {"arm": kwargs["arm"], **decision}

    BENCHMARK._decide_recovery_for_arm = replay_choice
    try:
        row, = BENCHMARK._run_slot_worker({
            **config,
            "env_seed": record["env_seed"],
            "regime": record["regime"],
            "arms": ["stage_gated_rule"],
            "budget": 12,
            "human_budget": 1,
        })
    finally:
        BENCHMARK._decide_recovery_for_arm = original
    if row["first_recovery_action"] != decision["canonical_action"] or row["runtime_error_count"]:
        raise ValueError(f"Unexpected execution result at {replay.slot_key(record)}")
    return row


def evaluate_slot(job):
    record, config = job
    model_record = {**record, "original_input": observable_input(record["original_input"])}
    online, = replay.replay_slot((model_record, config, ["evidence_matched"]))
    qwen = {**online["model_decision"], "canonical_action": online["canonical_action"]}
    hybrid, reason = hybrid_decision(record, qwen)
    policies = {"stage_gate": record["stage_gated_rule"], "qwen_matched": qwen, "evidence_hybrid": hybrid}
    executions = {}
    outcomes = {}
    for arm, decision in policies.items():
        action = decision["canonical_action"]
        stage = decision["target_stage"] if action == "PHYSICAL_REFINE" else None
        key = action, stage
        if key not in executions:
            executions[key] = execute_decision(record, config, decision)
        row = executions[key]
        outcomes[arm] = {
            "first_recovery_action": action,
            "target_stage": stage,
            "correct_first_action": action == record["oracle_action"],
            "completed": row["final_success"],
            "first_success_trial": row["first_success_trial"],
            "body_zone_completed": row["body_compliant_success_12"],
        }
    return {
        "env_seed": record["env_seed"], "regime": record["regime"],
        "oracle_action": record["oracle_action"], "hybrid_reason": reason,
        "model_input": {**model_record["original_input"], "decision_evidence": record["decision_evidence"]},
        "online_qwen": online, "outcomes": outcomes, "unique_executions": list(executions.values()),
    }


def summarize(rows):
    metrics = ("completed", "body_zone_completed", "correct_first_action")
    by_arm = {
        arm: {
            **{metric: sum(row["outcomes"][arm][metric] for row in rows) for metric in metrics},
            "non_drift_false_realign": sum(
                row["regime"] != "true_drift" and row["outcomes"][arm]["first_recovery_action"] == "REALIGN"
                for row in rows
            ),
        }
        for arm in ARMS
    }
    comparisons = {}
    for comparator in ("stage_gate", "qwen_matched"):
        results = {}
        for metric in metrics:
            deltas = Counter()
            gained = []
            lost = []
            for row in rows:
                delta = int(row["outcomes"]["evidence_hybrid"][metric]) - int(row["outcomes"][comparator][metric])
                deltas[row["env_seed"]] += delta
                if delta:
                    (gained if delta > 0 else lost).append(replay.slot_key(row))
            results[metric] = {
                "gained": gained,
                "lost": lost,
                "layout_sign_flip_p": BENCHMARK.exact_sign_flip_permutation_p(list(deltas.values())),
            }
        comparisons[comparator] = results
    return {
        "conditions": len(rows), "by_arm": by_arm, "hybrid_vs": comparisons,
        "hybrid_routes": dict(Counter(row["hybrid_reason"] for row in rows)),
        "model": {name: sum(row["online_qwen"]["llm"][name] for row in rows)
                  for name in ("calls", "fallback_count", "api_error_count", "downgrade_count")},
        "unique_mujoco_rollouts": sum(
            execution["n_trials"] for row in rows for execution in row["unique_executions"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    expected = {(seed, regime) for seed in SEEDS for regime in BENCHMARK.REGIMES}
    states = replay.read_ledger(args.states, replay.slot_key)
    if set(states) != expected or args.workers < 1:
        parser.error("use the full held-out states file for seeds 320–331 and a positive worker count")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "autobio_dir": str(BENCHMARK.DEFAULT_AUTOBIO_DIR),
        "stage_wm": str(BENCHMARK.DEFAULT_STAGE_WM),
        "vision_npz": str(BENCHMARK.DEFAULT_VISION_NPZ),
        "llm_base_url": BENCHMARK.DEFAULT_LLM_BASE_URL,
        "llm_model": BENCHMARK.DEFAULT_LLM_MODEL,
        "llm_api_key_file": str(BENCHMARK.DEFAULT_LLM_KEY_FILE),
        "llm_timeout_sec": BENCHMARK.DEFAULT_LLM_TIMEOUT_SEC,
    }
    manifest = args.out_dir / "manifest.json"
    design = {
        "seeds": SEEDS, "primary": "completed in 12 rollouts",
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "replay_sha256": sha256(Path(replay.__file__).read_bytes()).hexdigest(),
        "states_sha256": sha256(args.states.read_bytes()).hexdigest(),
        "model": config["llm_model"],
    }
    design_text = json.dumps(design, indent=2) + "\n"
    if manifest.exists() and manifest.read_text(encoding="utf-8") != design_text:
        raise ValueError("held-out run design changed; use a separate directory")
    manifest.write_text(design_text, encoding="utf-8")
    results = args.out_dir / "held_out_episodes.jsonl"
    done = replay.read_ledger(results, replay.slot_key)
    replay.write_jobs(
        evaluate_slot, [(states[key], config) for key in sorted(expected - done.keys())], args.workers, results,
    )
    rows = replay.read_ledger(results, replay.slot_key)
    if set(rows) != expected:
        raise ValueError("held-out run is incomplete")
    summary = json.dumps(summarize([rows[key] for key in sorted(rows)]), indent=2) + "\n"
    (args.out_dir / "held_out_summary.json").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
