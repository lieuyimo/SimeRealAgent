#!/usr/bin/env python3
"""Summarize the relaxed-window pure-body feasibility experiment.

Primary claim is pure-body: success with realized_contact_mode == "body" and
pad_cap_hits == 0. Official body-zone is reported only as a secondary field and
is not called a success unless pure-body is true.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/tmp/webar_repair/pure_body")
REFERENCE = ROOT / "reference"
RUNS = {
    "463": (ROOT / "runs/relaxed_463.json", REFERENCE / "standard_repair_463_c.json"),
    "430": (ROOT / "runs/relaxed_430.json", REFERENCE / "standard_repair_430_b.json"),
}
APPROACH_RE = re.compile(r"APPROACH_Z_ERR_HIGH:([0-9.]+)mm")


def first_two_diffs(live, reference):
    diffs = []
    for live_trial, ref_trial in zip(
        live["outcome"]["trials"][:2], reference["outcome"]["trials"][:2], strict=True,
    ):
        for field in (
            "success", "failed_stage", "executed_stages", "grasp_height_zone",
            "realized_contact_mode", "pad_body_hits", "pad_cap_hits", "params",
        ):
            if live_trial.get(field) != ref_trial.get(field):
                diffs.append({"trial": live_trial["trial_index"], "field": field})
    return diffs


def rack_peaks(trial, telemetry):
    peaks = telemetry.get("stage_peaks") or {}
    values = {}
    for stage in ("grasp", "lift", "transport", "insert"):
        stage_peaks = peaks.get(stage) or {}
        values[stage] = float(stage_peaks.get("peak_rack_contact_N", 0.0) or 0.0)
    return values


def summarize(seed, run_path, reference_path):
    record = json.loads(run_path.read_text())
    reference = json.loads(reference_path.read_text())
    outcome = record["outcome"]
    trials = outcome["trials"]
    telemetry_log = record.get("telemetry_log") or []
    telemetry_by_trial = {
        int(row["trial_index"]): row for row in telemetry_log if "trial_index" in row
    }
    successes = [t for t in trials if t["success"]]
    pure_body = [
        t for t in successes
        if t["realized_contact_mode"] == "body" and t["pad_cap_hits"] == 0
    ]
    official_body = [
        t for t in successes
        if t.get("body_compliant_success")
        and t["grasp_height_zone"] == "body_zone"
        and t["commanded_grasp_height_zone"] == "body_zone"
    ]
    post = [t for t in trials if t["trial_index"] >= 3]
    rack_rows = []
    approach_errors = []
    for trial in trials:
        telemetry = telemetry_by_trial.get(int(trial["trial_index"]), {})
        racks = rack_peaks(trial, telemetry)
        max_rack = max(racks.values()) if racks else 0.0
        rack_rows.append({
            "trial": trial["trial_index"],
            "success": trial["success"],
            "failed_stage": trial["failed_stage"],
            "grasp_height_m": trial["params"]["grasp_height"],
            "contact_mode": trial["realized_contact_mode"],
            "pad_body_hits": trial["pad_body_hits"],
            "pad_cap_hits": trial["pad_cap_hits"],
            "rack_peaks_N": racks,
            "max_rack_N": max_rack,
        })
        for cue in trial.get("physical_cues") or []:
            match = APPROACH_RE.search(cue)
            if match:
                approach_errors.append(float(match.group(1)))
    rack_trials = [row for row in rack_rows if row["max_rack_N"] >= 0.5]
    standard_anchor = float(record["action_anchor_mm"])
    standard_window = (standard_anchor - 2.0, standard_anchor + 2.0)
    relaxed_window_mm = [1000.0 * value for value in record["post_recovery_grasp_window_m"]]
    return {
        "seed": seed,
        "run_file": str(run_path.relative_to(ROOT)),
        "reference_file": str(reference_path.relative_to(ROOT)),
        "experiment": record["experiment"],
        "action": record["action"],
        "action_label": record["action_label"],
        "standard_action_window": record["standard_action_window"],
        "relaxed_window_experiment": record["relaxed_window_experiment"],
        "policy": record["policy"],
        "standard_action_anchor_mm": standard_anchor,
        "standard_action_window_mm": list(standard_window),
        "relaxed_post_recovery_window_mm": relaxed_window_mm,
        "relaxed_window_outside_standard_action_window": (
            relaxed_window_mm[1] < standard_window[0]
            or relaxed_window_mm[0] > standard_window[1]
        ),
        "attempts": outcome["n_trials"],
        "any_success": bool(successes),
        "completed": outcome["final_success"],
        "n_success_trials": len(successes),
        "first_success_trial": outcome["first_success_trial"],
        "official_body_zone_success_trials": len(official_body),
        "official_body_zone_completed_secondary": outcome["body_compliant_success_12"],
        "pure_body_success_trials": len(pure_body),
        "pure_body_achieved": bool(pure_body),
        "first_pure_body_success_trial": (
            pure_body[0]["trial_index"] if pure_body else None
        ),
        "failed_stages": dict(Counter(
            trial["failed_stage"] for trial in trials if trial["failed_stage"]
        )),
        "post_recovery_trial_count": len(post),
        "post_recovery_grasp_height_range_m": (
            [min(t["params"]["grasp_height"] for t in post),
             max(t["params"]["grasp_height"] for t in post)]
            if post else None
        ),
        "post_recovery_contact_modes": dict(Counter(
            t["realized_contact_mode"] for t in post
        )),
        "post_recovery_pad_cap_hits": [t["pad_cap_hits"] for t in post],
        "rack_contact_trial_count": len(rack_trials),
        "rack_contact_peak_N_range": (
            [min(row["max_rack_N"] for row in rack_trials),
             max(row["max_rack_N"] for row in rack_trials)]
            if rack_trials else None
        ),
        "rack_contact_trials": rack_rows,
        "approach_z_err_high_count": len(approach_errors),
        "approach_z_err_high_mm_range": (
            [min(approach_errors), max(approach_errors)] if approach_errors else None
        ),
        "decision_input_sha256": record["decision_input_sha256"],
        "warmup_sampled_trajectory_sha256": record["warmup_sampled_trajectory_sha256"],
        "reference_decision_input_sha256": reference["decision_input_sha256"],
        "reference_warmup_sampled_trajectory_sha256": (
            reference["warmup_sampled_trajectory_sha256"]
        ),
        "decision_input_sha256_equal_to_standard": (
            record["decision_input_sha256"] == reference["decision_input_sha256"]
        ),
        "warmup_sha256_equal_to_standard": (
            record["warmup_sampled_trajectory_sha256"]
            == reference["warmup_sampled_trajectory_sha256"]
        ),
        "first_two_trial_field_diffs": first_two_diffs(record, reference),
        "versions": record["provenance"]["versions"],
        "runner_sha256": record["provenance"].get("repair_runner_sha256"),
        "dataset_sha256": record["provenance"].get("dataset_sha256"),
        "code_sha256": record["provenance"].get("code_sha256"),
        "imported_module_sha256": record["provenance"].get("imported_module_sha256"),
    }


def main():
    summary = {
        "prototype": True,
        "live_mujoco": True,
        "note": (
            "Relaxed-window pure-body feasibility experiment. One live 12-attempt "
            "episode per seed. The post-recovery grasp window [0.068, 0.082] m is "
            "explicitly outside the standard REALIGN/REPICK action window; these "
            "are not standard-action results. Primary claim is pure-body: success "
            "with realized_contact_mode == body and pad_cap_hits == 0. Official "
            "body-zone is secondary and is not called a success unless pure-body "
            "is true. No statistical claim."
        ),
        "geometry": {
            "source_cryo_collar_z_range_above_table_m": [0.058, 0.092],
            "source_cryo_collar_inner_half_width_m": 0.021,
            "tube_radius_m": 0.014,
            "radial_gap_between_tube_and_collar_m": 0.007,
            "cap_lower_lip_m": 0.10725,
            "strict_zero_cap_pure_body_ceiling_m": 0.082,
            "note": (
                "The tested strict band (0.068-0.082 m) lies entirely inside the "
                "source cryo-collar z-span (0.058-0.092 m). The audit's zero-cap "
                "pure-body ceiling is 0.082 m, so grasps above the collar "
                "(>= 0.092 m) are in the cap-contact region. Heights below the "
                "collar (< 0.058 m) were not part of this test and lie in/near "
                "the source rack; reaching them would require a different "
                "approach/scene, not just a relaxed grasp window."
            ),
        },
        "runs": {
            seed: summarize(seed, run_path, reference_path)
            for seed, (run_path, reference_path) in RUNS.items()
        },
    }
    out = ROOT / "summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    for seed, row in summary["runs"].items():
        print(
            f"seed {seed}: any_success={row['any_success']} "
            f"pure_body={row['pure_body_achieved']} "
            f"pure_body_trials={row['pure_body_success_trials']} "
            f"official_body_secondary={row['official_body_zone_completed_secondary']} "
            f"failed={row['failed_stages']} "
            f"rack_trials={row['rack_contact_trial_count']} "
            f"rack_peak={row['rack_contact_peak_N_range']} "
            f"approach_err={row['approach_z_err_high_mm_range']} "
            f"pairing=sha:{row['decision_input_sha256_equal_to_standard']}/"
            f"warm:{row['warmup_sha256_equal_to_standard']}/"
            f"diffs:{len(row['first_two_trial_field_diffs'])}"
        )
    print("wrote", out)


if __name__ == "__main__":
    main()
