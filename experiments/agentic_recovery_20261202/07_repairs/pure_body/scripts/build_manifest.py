#!/usr/bin/env python3
"""Build the hashes/versions manifest for the relaxed-window pure-body experiment."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import time

ROOT = Path("/tmp/webar_repair/pure_body")
SUMMARY = ROOT / "summary.json"
MANIFEST = ROOT / "manifest.json"

RUNS = {
    "463_relaxed": (
        ROOT / "runs/relaxed_463.json",
        ROOT / "raw/relaxed_463.outcome.json",
        ROOT / "reference/standard_repair_463_c.json",
        ROOT / "reference/standard_repair_463_c.outcome.json",
    ),
    "430_relaxed": (
        ROOT / "runs/relaxed_430.json",
        ROOT / "raw/relaxed_430.outcome.json",
        ROOT / "reference/standard_repair_430_b.json",
        ROOT / "reference/standard_repair_430_b.outcome.json",
    ),
}


def sha(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    summary = json.loads(SUMMARY.read_text())
    runs = {}
    for name, (record_path, raw_path, ref_path, ref_raw_path) in RUNS.items():
        record = json.loads(record_path.read_text())
        outcome = record["outcome"]
        runs[name] = {
            "record": str(record_path.relative_to(ROOT)),
            "record_sha256": sha(record_path),
            "raw_outcome": str(raw_path.relative_to(ROOT)),
            "raw_outcome_sha256": sha(raw_path),
            "standard_reference_record": str(ref_path.relative_to(ROOT)),
            "standard_reference_record_sha256": sha(ref_path),
            "standard_reference_raw_outcome": str(ref_raw_path.relative_to(ROOT)),
            "standard_reference_raw_outcome_sha256": sha(ref_raw_path),
            "seed": record["env_seed"],
            "stratum": record["stratum"],
            "regime": record["regime"],
            "action": record["action"],
            "action_label": record["action_label"],
            "experiment": record["experiment"],
            "policy": record["policy"],
            "standard_action_window": record["standard_action_window"],
            "relaxed_window_experiment": record["relaxed_window_experiment"],
            "standard_action_anchor_mm": record["action_anchor_mm"],
            "relaxed_post_recovery_window_m": record["post_recovery_grasp_window_m"],
            "attempts": outcome["n_trials"],
            "any_success": bool(outcome["n_success_trials"]),
            "official_body_zone_secondary": outcome["body_compliant_success_12"],
            "first_success_trial": outcome["first_success_trial"],
            "failed_stages": summary["runs"][name.split("_")[0]]["failed_stages"],
            "pure_body_achieved": summary["runs"][name.split("_")[0]]["pure_body_achieved"],
            "pure_body_success_trials": summary["runs"][name.split("_")[0]][
                "pure_body_success_trials"
            ],
            "rack_contact_trial_count": summary["runs"][name.split("_")[0]][
                "rack_contact_trial_count"
            ],
            "rack_contact_peak_N_range": summary["runs"][name.split("_")[0]][
                "rack_contact_peak_N_range"
            ],
            "approach_z_err_high_mm_range": summary["runs"][name.split("_")[0]][
                "approach_z_err_high_mm_range"
            ],
            "decision_input_sha256": record["decision_input_sha256"],
            "warmup_sampled_trajectory_sha256": record[
                "warmup_sampled_trajectory_sha256"
            ],
            "pairing": {
                "decision_input_sha256_equal_to_standard": summary["runs"][
                    name.split("_")[0]
                ]["decision_input_sha256_equal_to_standard"],
                "warmup_sha256_equal_to_standard": summary["runs"][
                    name.split("_")[0]
                ]["warmup_sha256_equal_to_standard"],
                "first_two_trial_field_diffs": len(
                    summary["runs"][name.split("_")[0]]["first_two_trial_field_diffs"]
                ),
            },
            "versions": record["provenance"]["versions"],
            "code_sha256": record["provenance"].get("code_sha256"),
            "imported_module_sha256": record["provenance"].get(
                "imported_module_sha256"
            ),
            "dataset_sha256": record["provenance"].get("dataset_sha256"),
            "runner_sha256": record["provenance"].get("repair_runner_sha256"),
        }

    standard_context = {}
    for seed, ref_name in (("463", "standard_repair_463_c"), ("430", "standard_repair_430_b")):
        ref = json.loads((ROOT / f"reference/{ref_name}.json").read_text())
        outcome = ref["outcome"]
        standard_context[seed] = {
            "reference_record": f"reference/{ref_name}.json",
            "reference_record_sha256": sha(ROOT / f"reference/{ref_name}.json"),
            "action": ref["action"],
            "policy": ref["policy"],
            "official_body_zone": outcome["body_compliant_success_12"],
            "first_success_trial": outcome["first_success_trial"],
            "n_success_trials": outcome["n_success_trials"],
            "pure_body_success_trials": sum(
                1 for trial in outcome["trials"]
                if trial["success"]
                and trial["realized_contact_mode"] == "body"
                and trial["pad_cap_hits"] == 0
            ),
            "note": (
                "Standard-action context from the previous follow-up: official "
                "body-zone true but pure-body false."
            ),
        }

    manifest = {
        "prototype": True,
        "live_mujoco": True,
        "note": (
            "Relaxed-window pure-body feasibility experiment. One live 12-attempt "
            "episode per seed. The post-recovery grasp window [0.068, 0.082] m is "
            "explicitly outside the standard REALIGN/REPICK action window; these "
            "are not standard-action results. The full report is delivered in the "
            "final response because report-file writing is blocked by the agent "
            "tool policy."
        ),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": "webar4070 / YiLoong15Pro (WSL2)",
        "primary_environment": {
            "python": "3.12.15",
            "numpy": "2.5.5",
            "scipy": "1.18.1",
            "mujoco": "3.3.0",
            "platform": "Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43",
            "venv": "third_party/.venv_autobio/bin/python",
            "mujoco_gl": "egl",
            "git_note": (
                "git is not installed on the remote host; repo_git_commit is null "
                "in the run records. Relevant source and imported-module SHA-256 "
                "hashes are recorded per run."
            ),
        },
        "experiment_design": {
            "relaxed_post_recovery_window_m": [0.068, 0.082],
            "relaxed_window_center_m": 0.075,
            "relaxed_prior_std_m": 0.005,
            "policy": "repair_d_slip_clearance",
            "policy_note": (
                "The same stage-conditional insert/slip/clearance repairs as the "
                "previous prototype; no body ceiling, because the relaxed window "
                "is already below the cap lip."
            ),
            "standard_action_window": False,
            "not_standard_realign_or_repick": True,
        },
        "pure_body_definition": (
            "Success with realized_contact_mode == body and pad_cap_hits == 0. "
            "Official body-zone is a secondary field and is not called a success "
            "unless pure-body is true."
        ),
        "geometry": summary["geometry"],
        "dataset": {
            "path": "/tmp/webar_repair/slip_430/physical_pairs.jsonl",
            "sha256": sha(Path("/tmp/webar_repair/slip_430/physical_pairs.jsonl")),
            "rows": 24,
            "note": "Same 24-seed matched-observation ledger used by the prior follow-up.",
        },
        "runner": {
            "path": "scripts/pure_body_runner.py",
            "sha256": sha(ROOT / "scripts/pure_body_runner.py"),
        },
        "summarizer": {
            "path": "scripts/summarize.py",
            "sha256": sha(ROOT / "scripts/summarize.py"),
        },
        "summary": {
            "path": "summary.json",
            "sha256": sha(SUMMARY),
        },
        "runs": runs,
        "standard_action_context": standard_context,
        "conclusion": {
            "pure_body_achieved_on_either_seed": any(
                row["pure_body_achieved"] for row in summary["runs"].values()
            ),
            "any_success_on_either_seed": any(
                row["any_success"] for row in summary["runs"].values()
            ),
            "finding": (
                "Relaxing the post-recovery grasp window to the strict body band "
                "[0.068, 0.082] m did not produce a successful grasp in 12 "
                "attempts per seed. Seed 463 showed 80.5-184.0 N source "
                "cryo-collar rack contact and 8.7-12.5 mm approach Z error; seed "
                "430 showed 49.4-51.8 mm approach Z error and one lift failure "
                "with cap contact. The tested band lies inside the cryo-collar "
                "z-span (0.058-0.092 m), and the audit's zero-cap pure-body ceiling "
                "is 0.082 m, so the above-collar band (>= 0.092 m) is in the "
                "cap-contact region. Within this scene and gripper, relaxing the "
                "grasp window alone is insufficient; pure-body requires a new "
                "action/window plus a scene or gripper change (for example "
                "disabling/raising the source cryo-collar as the strict pilot did, "
                "or a different approach/gripper that fits the approximately 7 mm "
                "tube-collar gap). Heights below the collar (< 0.058 m) were not "
                "tested and lie in/near the source rack. This is a one-run-per-seed "
                "prototype observation, not a statistical claim."
            ),
        },
        "files": {
            str(path.relative_to(ROOT)): sha(path)
            for path in sorted(ROOT.rglob("*"))
            if path.is_file() and path != MANIFEST and "__pycache__" not in path.parts
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "manifest": str(MANIFEST),
        "manifest_sha256": sha(MANIFEST),
        "files": len(manifest["files"]),
        "conclusion": manifest["conclusion"],
    }, indent=2))


if __name__ == "__main__":
    main()
