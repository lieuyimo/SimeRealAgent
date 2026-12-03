#!/usr/bin/env python3
"""Build the hashes/versions manifest for the slip_430 follow-up artifacts."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path("/tmp/webar_repair/slip_430")
SUMMARY = ROOT / "summary_runs.json"
MANIFEST = ROOT / "manifest.json"

RUN_FILES = {
    "463_baseline_ref": (
        ROOT / "baseline/baseline_463_ref.json",
        ROOT / "raw/baseline_463_ref.outcome.json",
    ),
    "463_repair_c": (
        ROOT / "repair/repair_c_463_body.json",
        ROOT / "raw/repair_c_463_body.outcome.json",
    ),
    "430_baseline_repick": (
        ROOT / "baseline/baseline_430_repick.json",
        ROOT / "raw/baseline_430_repick.outcome.json",
    ),
    "430_repair_b_repick": (
        ROOT / "repair/repair_b_430_repick.json",
        ROOT / "raw/repair_b_430_repick.outcome.json",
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
    for name, (record_path, raw_path) in RUN_FILES.items():
        record = json.loads(record_path.read_text())
        outcome = record["outcome"]
        provenance = record["provenance"]
        runs[name] = {
            "record": str(record_path.relative_to(ROOT)),
            "record_sha256": sha(record_path),
            "raw_outcome": str(raw_path.relative_to(ROOT)),
            "raw_outcome_sha256": sha(raw_path),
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
            "first_success_trial": outcome["first_success_trial"],
            "first_body_success_trial": outcome["first_body_success_trial"],
            "n_success_trials": outcome["n_success_trials"],
            "n_body_success_trials": outcome["n_body_success_trials"],
            "repair_branch_rules": [
                [event["rule"] for event in repair["events"]]
                for repair in record["repair_log"]
            ],
            "decision_input_sha256": record["decision_input_sha256"],
            "warmup_sampled_trajectory_sha256": record["warmup_sampled_trajectory_sha256"],
            "versions": provenance["versions"],
            "code_sha256": provenance["code_sha256"],
            "imported_module_sha256": provenance.get("imported_module_sha256"),
            "dataset_sha256": provenance["dataset_sha256"],
            "stage_wm_sha256": provenance["stage_wm_sha256"],
            "runner_sha256": provenance.get("repair_runner_sha256"),
            "reference_prototype_sha256": provenance.get("reference_prototype_sha256"),
        }

    manifest = {
        "prototype": True,
        "live_mujoco": True,
        "note": (
            "One live 12-attempt episode per condition on webar4070 "
            "(YiLoong15Pro, WSL2). No statistical claim. The full report is "
            "delivered in the final response because report-file writing is "
            "blocked by the agent tool policy."
        ),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": "webar4070 / YiLoong15Pro (WSL2)",
        "primary_environment": {
            "python": "3.12.15",
            "numpy": "2.5.5",
            "scipy": "1.18.1",
            "mujoco": "3.3.0",
            "platform": (
                "Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43"
            ),
            "venv": "third_party/.venv_autobio/bin/python",
            "mujoco_gl": "egl",
            "git_note": (
                "git is not installed on the remote host; repo_git_commit is null "
                "in the run records. Relevant source and imported-module SHA-256 "
                "hashes are recorded per run and below."
            ),
        },
        "dataset": {
            "repository_path": (
                "/home/yimo/Proj/My/VR-webAR/experiments/"
                "recovery_action_selection/revision_20261130_observation_matched/"
                "heldout/physical_pairs.jsonl"
            ),
            "local_working_copy": "physical_pairs.jsonl",
            "remote_working_copy": "/tmp/webar_repair/slip_430/physical_pairs.jsonl",
            "sha256": sha(ROOT / "physical_pairs.jsonl"),
            "rows": 24,
            "note": "Local and remote working copies have the same SHA-256.",
        },
        "prototype_reference": {
            "path": "/tmp/webar_repair/repair_action.py",
            "sha256": sha(Path("/tmp/webar_repair/repair_action.py")),
        },
        "runner": {
            "path": "scripts/repair_runner.py",
            "sha256": sha(ROOT / "scripts/repair_runner.py"),
        },
        "summarizer": {
            "path": "scripts/summarize.py",
            "sha256": sha(ROOT / "scripts/summarize.py"),
        },
        "body_zone_definition": (
            "Official: success and telemetry grasp_height_zone == body_zone and "
            "commanded grasp_height_zone == body_zone. Strict pure-body: "
            "realized_contact_mode == body and pad_cap_hits == 0."
        ),
        "runs": runs,
        "paired_checks": summary["paired_checks"],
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
        "runs": {
            name: {
                "completed": row["completed"],
                "body_zone_official": row["body_zone_completed_official"],
                "first_success_trial": row["first_success_trial"],
                "n_success_trials": row["n_success_trials"],
            }
            for name, row in runs.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
