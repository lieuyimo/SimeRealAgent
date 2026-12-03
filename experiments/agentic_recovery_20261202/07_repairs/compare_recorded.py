#!/usr/bin/env python3
"""Check whether the remote live baselines reproduce the recorded counterfactuals."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("/tmp/webar_repair")
DATASET = (Path("/home/yimo/Proj/My/VR-webAR") / "experiments" /
           "recovery_action_selection" / "revision_20261130_observation_matched" /
           "heldout" / "physical_pairs.jsonl")
PAIRS = {
    424: OUT / "baseline_424.json",
    463: OUT / "baseline_463.json",
}
FIELDS = ("success", "failed_stage", "body_compliant_success", "executed_stages", "physical_cues")


def main():
    recorded = {row["env_seed"]: row for row in map(json.loads, DATASET.read_text().splitlines())}
    checks = {}
    for seed, path in PAIRS.items():
        live = json.loads(path.read_text())
        rec_tr = recorded[seed]["episodes"]["true_drift"]["continuations"]["REALIGN"]["trace"]
        live_tr = live["outcome"]
        diffs = []
        for rec_trial, live_trial in zip(rec_tr["trials"], live_tr["trials"]):
            for field in FIELDS:
                if rec_trial.get(field) != live_trial.get(field):
                    diffs.append({"trial": rec_trial["trial_index"], "field": field,
                                  "recorded": rec_trial.get(field),
                                  "live": live_trial.get(field)})
            for name, rec_value in rec_trial.get("params", {}).items():
                if abs(rec_value - live_trial["params"][name]) > 1e-9:
                    diffs.append({"trial": rec_trial["trial_index"], "field": f"param:{name}",
                                  "recorded": rec_value, "live": live_trial["params"][name]})
        checks[str(seed)] = {
            "live_file": path.name,
            "decision_input_sha256_equal": (
                live.get("decision_input_sha256") == recorded[seed].get("decision_input_sha256")
            ),
            "trial_param_stage_cue_diffs": len(diffs),
            "diff_examples": diffs[:5],
            "recorded": {
                "final_success": rec_tr.get("final_success"),
                "body_compliant_success_12": rec_tr.get("body_compliant_success_12"),
                "first_success_trial": rec_tr.get("first_success_trial"),
            },
            "live": {
                "final_success": live_tr.get("final_success"),
                "body_compliant_success_12": live_tr.get("body_compliant_success_12"),
                "first_success_trial": live_tr.get("first_success_trial"),
            },
        }
    (OUT / "reproduction_check.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
