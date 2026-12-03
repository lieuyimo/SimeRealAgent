#!/usr/bin/env python3
"""Validate that the stepwise runner reproduces the recorded live baseline exactly.

Starts the remote stepwise server for a seed, runs the remaining trials through
one run_trial command each with no bound changes, and compares the trace with
the already-recorded baseline artifact.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from remote_episode import (
    HOST, REMOTE_DIR, RemoteEpisode, kill_remote_pid, start_server,
)


def compare_trial(base: dict, step: dict) -> list[dict]:
    diffs = []
    for field in ("success", "failed_stage", "body_compliant_success",
                  "executed_stages", "physical_cues"):
        if base.get(field) != step.get(field):
            diffs.append({
                "trial": base.get("trial_index"), "field": field,
                "baseline": base.get(field), "stepwise": step.get(field),
            })
    for name, value in (base.get("params") or {}).items():
        step_value = (step.get("params") or {}).get(name)
        if step_value is None or abs(float(value) - round(float(step_value), 5)) > 1e-5:
            diffs.append({
                "trial": base.get("trial_index"), "field": f"param:{name}",
                "baseline": value, "stepwise": step_value,
            })
    return diffs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ready_path = f"{REMOTE_DIR}/ready_{args.port}.json"
    remote_out = f"{REMOTE_DIR}/validation_{args.seed}_dump.json"
    log_path = f"{REMOTE_DIR}/validation_{args.seed}_server.log"
    baseline = json.loads(args.baseline.read_text())
    base_outcome = baseline["outcome"]
    pid = start_server(
        args.seed, "near_tolerance" if args.seed == 424 else "nominal",
        args.port, remote_out, ready_path, log_path,
    )
    client = RemoteEpisode(args.port)
    try:
        client.wait_ready(ready_path, timeout=300)
        ready = client.read_remote_json(ready_path)
        state = client.call("state", timeout=60)
        print("first pause:", {
            "trial_index": state.get("trial_index"),
            "current_bounds": state.get("current_bounds"),
            "last_failed": (state.get("last_trial") or {}).get("failed_stage"),
        })
        trials = list(ready.get("first_trials") or [])
        for step in range(9):
            resp = client.call("run_trial", timeout=600)
            if resp.get("error"):
                raise RuntimeError(f"run_trial error: {resp['error']}")
            if resp.get("trial") is not None:
                trials.append(resp["trial"])
            print(
                f"step {step + 1}: trial={resp.get('trial', {}).get('trial_index')} "
                f"failed={resp.get('trial', {}).get('failed_stage')} "
                f"finished={resp.get('finished')} "
                f"completed={resp.get('outcome_summary', {}).get('completed')}"
            )
            if resp.get("finished"):
                break
        dump = client.call("dump", timeout=60)
        client.call("shutdown", timeout=30)
    finally:
        kill_remote_pid(pid)
    args.out.write_text(json.dumps({
        "validation": True,
        "seed": args.seed,
        "host": HOST,
        "ready": ready,
        "trials": trials,
        "dump": dump,
    }, indent=2) + "\n")
    diffs = []
    for base_t, step_t in zip(base_outcome["trials"], trials):
        diffs.extend(compare_trial(base_t, step_t))
    if len(base_outcome["trials"]) != len(trials):
        diffs.append({
            "trial": None, "field": "n_trials",
            "baseline": len(base_outcome["trials"]), "stepwise": len(trials),
        })
    check = {
        "n_trials_baseline": len(base_outcome["trials"]),
        "n_trials_stepwise": len(trials),
        "trace_diffs": diffs,
        "trace_identical_rounded": len(diffs) == 0,
        "decision_input_sha256_equal": (
            dump.get("decision_input_sha256") == baseline.get("decision_input_sha256")
        ),
        "warmup_sha256_equal": (
            dump.get("warmup_sampled_trajectory_sha256")
            == baseline.get("warmup_sampled_trajectory_sha256")
        ),
        "baseline_outcome": {
            "completed": base_outcome.get("final_success"),
            "body": base_outcome.get("body_compliant_success_12"),
            "first_success": base_outcome.get("first_success_trial"),
        },
        "stepwise_outcome": {
            "completed": any(t.get("success") for t in trials),
            "body": any(t.get("body_compliant_success") for t in trials),
            "first_success": next(
                (t["trial_index"] for t in trials if t.get("success")), None
            ),
        },
    }
    print(json.dumps(check, indent=2))
    print("VALIDATION", "PASS" if check["trace_identical_rounded"] else "FAIL")


if __name__ == "__main__":
    main()
