#!/usr/bin/env python3
"""Build /tmp/webar_repair/manifest.json from artifacts and source hashes."""
from __future__ import annotations

import json
from hashlib import file_digest
from pathlib import Path
import platform
import subprocess
import sys
import time

OUT = Path("/tmp/webar_repair")
REPO = Path("/home/yimo/Proj/My/VR-webAR")
DATASET = (REPO / "experiments" / "recovery_action_selection" /
           "revision_20261130_observation_matched" / "heldout" / "physical_pairs.jsonl")
RUNS = (
    "baseline_424.json", "repair_424.json", "baseline_463.json", "repair_463.json",
    "local_baseline_424.json", "local_baseline_463.json",
    "pilot_nonpersistent_repair_424.json", "pilot_nonpersistent_repair_463.json",
)
RUN_ROLES = {
    "baseline_424.json": "primary_remote_baseline_reproduces_recorded",
    "repair_424.json": "primary_remote_repair_policy_A_persistent",
    "baseline_463.json": "primary_remote_baseline_reproduces_recorded",
    "repair_463.json": "primary_remote_repair_policy_A_persistent",
    "local_baseline_424.json": "local_sensitivity_baseline",
    "local_baseline_463.json": "local_sensitivity_baseline",
    "pilot_nonpersistent_repair_424.json": "pilot_repair_policy_A_nonpersistent",
    "pilot_nonpersistent_repair_463.json": "pilot_repair_policy_A_nonpersistent",
}
SOURCE_FILES = (
    "scripts/eval_observation_matched_recovery.py",
    "paper/revision_20261126/tools/eval_recovery_v2_overlapping.py",
    "scripts/eval_recovery_evidence_hybrid.py",
    "scripts/eval_recovery_prompt_evidence.py",
    "scripts/eval_recovery_registration_check.py",
    "src/webar_bbo/autobio_evaluator.py",
    "src/webar_bbo/gp_bo.py",
    "src/webar_bbo/protocol.py",
    "src/webar_bbo/spatial_guidance.py",
    "src/webar_bbo/stage_iii_agent.py",
)
STAGE_WM = REPO / "experiments" / "stage_ii_virtual_space" / "models" / "stage_wm_portable.json"


def sha(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            return file_digest(handle, "sha256").hexdigest()
    except OSError:
        return None


def main() -> None:
    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip() or None
    status = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain"],
        capture_output=True, text=True, check=False,
    ).stdout
    artifacts = {}
    environments = {}
    for name in RUNS:
        path = OUT / name
        if not path.exists():
            artifacts[name] = {"exists": False}
            continue
        record = json.loads(path.read_text())
        environments[name] = record.get("provenance", {}).get("versions")
        outcome = record["outcome"]
        run_platform = (record.get("provenance", {}).get("versions", {}) or {}).get("platform", "")
        host = record.get("host")
        host_inferred = None
        if host is None:
            host_inferred = "YiLoong15Pro" if "WSL2" in run_platform else "local-workstation"
        artifacts[name] = {
            "exists": True,
            "role": RUN_ROLES.get(name),
            "sha256": sha(path),
            "host": host,
            "host_inferred": host_inferred,
            "seed": record["env_seed"],
            "policy": record["policy"],
            "live_mujoco": record["live_mujoco"],
            "prototype": record["prototype"],
            "wall_sec": record["wall_sec"],
            "final_success": outcome["final_success"],
            "body_compliant_success_12": outcome["body_compliant_success_12"],
            "first_success_trial": outcome["first_success_trial"],
            "n_success_trials": outcome["n_success_trials"],
            "recovery_events": [
                {
                    "trial_index": event["trial_index"],
                    "failed_stage": record["outcome"]["trials"][event["trial_index"] - 1]["failed_stage"],
                    "executed_bound_overrides": event.get("executed_bound_overrides"),
                }
                for event in outcome.get("recovery_events", [])
            ],
            "repair_log_events": len(record.get("repair_log", [])),
        }
    manifest = {
        "prototype": True,
        "live_mujoco": True,
        "note": (
            "Prototype repair experiment on two known matched-observation physical "
            "failures. Each row is one live MuJoCo 12-attempt REALIGN episode. "
            "The repair variants change only post-recovery 7-D search bounds. "
            "Primary baseline/repair artifacts are remote webar4070 runs; local_* files "
            "are a machine-sensitivity check."
        ),
        "primary_environment": {
            "host": "webar4070 (YiLoong15Pro, WSL2)",
            "python": "3.12.15", "numpy": "2.5.5", "mujoco": "3.3.0",
            "why": "baselines reproduce the recorded counterfactual bit-for-bit here",
        },
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "mujoco": "3.3.0",
            "numpy": "2.5.4",
            "scipy": "1.17.1",
            "repo_git_commit": commit,
            "repo_status_porcelain_sha256": sha_bytes(status.encode()),
            "repo_status_porcelain": status.splitlines(),
        },
        "data": {
            "heldout_physical_pairs": str(DATASET),
            "heldout_physical_pairs_sha256": sha(DATASET),
        },
        "stage_world_model": {
            "path": str(STAGE_WM),
            "sha256": sha(STAGE_WM),
        },
        "sources_sha256": {rel: sha(REPO / rel) for rel in SOURCE_FILES},
        "run_environments": environments,
        "reproduction_check": (
            json.loads((OUT / "reproduction_check.json").read_text())
            if (OUT / "reproduction_check.json").exists() else None
        ),
        "artifacts": artifacts,
        "files": {
            str(path.relative_to(OUT)): sha(path)
            for path in sorted(OUT.rglob("*"))
            if path.is_file() and path.name != "manifest.json"
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def sha_bytes(data: bytes) -> str:
    from hashlib import sha256

    return sha256(data).hexdigest()


if __name__ == "__main__":
    main()
