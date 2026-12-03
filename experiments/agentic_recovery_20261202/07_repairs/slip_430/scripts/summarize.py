#!/usr/bin/env python3
"""Summarize the seed-430 and seed-463 prototype repair runs.

Reads the live run records and the matched-observation ledger, reports official
body-zone completion alongside the stricter realized pure-body contact metric,
and checks baseline trial-by-trial equality with the recorded counterfactual.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path("/tmp/webar_repair/slip_430")
LEDGER = ROOT / "physical_pairs.jsonl"

RUNS = {
    "463_baseline_ref": ROOT / "baseline/baseline_463_ref.json",
    "463_repair_c": ROOT / "repair/repair_c_463_body.json",
    "430_baseline_repick": ROOT / "baseline/baseline_430_repick.json",
    "430_repair_b_repick": ROOT / "repair/repair_b_430_repick.json",
}


def load_ledger():
    rows = {}
    for line in LEDGER.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["env_seed"]] = row
    return rows


def compare_recorded(record, ledger):
    row = ledger.get(record["env_seed"])
    if row is None:
        return None
    trace = row["episodes"][record["regime"]]["continuations"][record["action"]]["trace"]
    diffs = []
    fields = ("success", "failed_stage", "grasp_height_zone", "realized_contact_mode")
    for live, recorded in zip(record["outcome"]["trials"], trace["trials"], strict=True):
        for field in fields:
            if live.get(field) != recorded.get(field):
                diffs.append({
                    "trial": live["trial_index"], "field": field,
                    "live": live.get(field), "recorded": recorded.get(field),
                })
        for name, value in recorded["params"].items():
            if abs(float(live["params"][name]) - float(value)) > 1e-9:
                diffs.append({
                    "trial": live["trial_index"], "field": f"params.{name}",
                    "live": live["params"][name], "recorded": value,
                })
    return {
        "recorded_final_success": trace["final_success"],
        "recorded_body_zone": trace["body_compliant_success_12"],
        "recorded_first_success_trial": trace["first_success_trial"],
        "trial_param_stage_zone_mode_diffs": len(diffs),
        "diff_examples": diffs[:5],
    }


def summarize_run(name, path, ledger):
    record = json.loads(path.read_text())
    outcome = record["outcome"]
    trials = outcome["trials"]
    successes = [t for t in trials if t["success"]]
    branch_sequence = [
        {
            "after_trial": event["trial_after_evaluate"],
            "failed_stage": event["failed_stage"],
            "rules": [item["rule"] for item in event["events"]],
            "transport_slip": event["telemetry_flags"].get("transport_slip"),
        }
        for event in record["repair_log"]
    ]
    pure_body = [
        t for t in successes
        if t["realized_contact_mode"] == "body" and t["pad_cap_hits"] == 0
    ]
    return {
        "run": name,
        "file": str(path.relative_to(ROOT)),
        "host": record["host"],
        "seed": record["env_seed"],
        "stratum": record["stratum"],
        "regime": record["regime"],
        "action": record["action"],
        "policy": record["policy"],
        "action_anchor_mm": record["action_anchor_mm"],
        "attempts": outcome["n_trials"],
        "completed": outcome["final_success"],
        "body_zone_completed_official": outcome["body_compliant_success_12"],
        "pure_body_success_trials": len(pure_body),
        "first_success_trial": outcome["first_success_trial"],
        "first_body_success_trial": outcome["first_body_success_trial"],
        "n_success_trials": outcome["n_success_trials"],
        "n_body_success_trials": outcome["n_body_success_trials"],
        "failed_stages": dict(Counter(
            t["failed_stage"] for t in trials if t["failed_stage"]
        )),
        "success_grasp_zones": dict(Counter(t["grasp_height_zone"] for t in successes)),
        "success_contact_modes": dict(Counter(t["realized_contact_mode"] for t in successes)),
        "success_pad_body_hits": [t["pad_body_hits"] for t in successes],
        "success_pad_cap_hits": [t["pad_cap_hits"] for t in successes],
        "success_trials": [
            {
                "trial": t["trial_index"],
                "grasp_height_m": t["params"]["grasp_height"],
                "grasp_height_zone": t["grasp_height_zone"],
                "contact_mode": t["realized_contact_mode"],
                "pad_body_hits": t["pad_body_hits"],
                "pad_cap_hits": t["pad_cap_hits"],
                "params": t["params"],
                "physical_cues": t["physical_cues"],
            }
            for t in successes
        ],
        "repair_branches": branch_sequence,
        "persistent_bounds": (
            record["repair_log"][-1]["persistent_bounds"]
            if record["repair_log"] else None
        ),
        "post_recovery_trials": [
            {
                "trial": t["trial_index"],
                "success": t["success"],
                "failed_stage": t["failed_stage"],
                "grasp_height_m": t["params"]["grasp_height"],
                "grasp_height_zone": t["grasp_height_zone"],
                "contact_mode": t["realized_contact_mode"],
                "physical_cues": t["physical_cues"],
            }
            for t in trials if t["trial_index"] >= 3
        ],
        "recorded_comparison": compare_recorded(record, ledger),
        "decision_input_sha256": record["decision_input_sha256"],
        "warmup_sampled_trajectory_sha256": record["warmup_sampled_trajectory_sha256"],
        "wall_sec": record["wall_sec"],
        "versions": record["provenance"]["versions"],
        "code_sha256": record["provenance"]["code_sha256"],
        "imported_module_sha256": record["provenance"].get("imported_module_sha256"),
        "dataset_sha256": record["provenance"]["dataset_sha256"],
        "stage_wm_sha256": record["provenance"]["stage_wm_sha256"],
        "runner_sha256": record["provenance"].get("repair_runner_sha256"),
    }


def paired_check(baseline_path, repair_path):
    baseline = json.loads(baseline_path.read_text())
    repair = json.loads(repair_path.read_text())
    diffs = []
    for base_trial, repair_trial in zip(
        baseline["outcome"]["trials"][:2], repair["outcome"]["trials"][:2], strict=True,
    ):
        for field in (
            "success", "failed_stage", "executed_stages", "grasp_height_zone",
            "realized_contact_mode", "pad_body_hits", "pad_cap_hits", "params",
        ):
            if base_trial.get(field) != repair_trial.get(field):
                diffs.append({"trial": base_trial["trial_index"], "field": field})
    return {
        "decision_input_sha256_equal": (
            baseline["decision_input_sha256"] == repair["decision_input_sha256"]
        ),
        "warmup_sampled_trajectory_sha256_equal": (
            baseline["warmup_sampled_trajectory_sha256"]
            == repair["warmup_sampled_trajectory_sha256"]
        ),
        "first_two_trial_field_diffs": len(diffs),
        "diff_examples": diffs[:5],
    }


def main():
    ledger = load_ledger()
    summary = {
        "prototype": True,
        "live_mujoco": True,
        "note": (
            "One live 12-attempt episode per condition on webar4070 (YiLoong15Pro, WSL2). "
            "Official body-zone completion follows the study metric "
            "(success and commanded+telemetry grasp_height_zone == body_zone); the stricter "
            "pure-body metric additionally requires realized_contact_mode == body and "
            "pad_cap_hits == 0. No statistical claim."
        ),
        "runs": {
            name: summarize_run(name, path, ledger)
            for name, path in RUNS.items()
        },
        "paired_checks": {
            "463_baseline_vs_repair_c": paired_check(
                RUNS["463_baseline_ref"], RUNS["463_repair_c"],
            ),
            "430_baseline_vs_repair_b": paired_check(
                RUNS["430_baseline_repick"], RUNS["430_repair_b_repick"],
            ),
        },
    }
    out = ROOT / "summary_runs.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    for name, row in summary["runs"].items():
        print(
            f"{name}: completed={row['completed']} "
            f"official_body={row['body_zone_completed_official']} "
            f"pure_body_trials={row['pure_body_success_trials']} "
            f"first={row['first_success_trial']} "
            f"success={row['n_success_trials']}/{row['attempts']} "
            f"stages={row['failed_stages']} "
            f"branches={[b['rules'] for b in row['repair_branches']]}"
        )
        if row["recorded_comparison"] is not None:
            print(
                f"  recorded baseline diff fields: "
                f"{row['recorded_comparison']['trial_param_stage_zone_mode_diffs']}"
            )
    print("wrote", out)


if __name__ == "__main__":
    main()
