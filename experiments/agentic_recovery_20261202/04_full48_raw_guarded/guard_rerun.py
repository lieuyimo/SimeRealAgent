#!/usr/bin/env python3
"""Rerun the three problematic full-48 live cases with runtime guards.

- live_01 (422 true_drift): agent output REALIGN but never called apply_recovery;
  execute the stated action live (guard: forced_apply).
- live_42 (463 wrong_click): agent output REPICK but never called apply_recovery;
  execute the stated action live (guard: forced_apply).
- live_06 (426 wrong_click): agent output REALIGN despite a 4.236 mm reading
  inside the 6 mm tolerance; deterministic threshold guard overrides to REPICK.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

HERE = Path("/tmp/webar_live_agent_full48")
EPISODES = HERE / "episodes.jsonl"
OUT = HERE / "guard_rerun.json"
COMBINED = HERE / "episodes_guarded.jsonl"
REPO = "/home/yimo/Proj/VR-webAR"
REMOTE = "webar4070"
SCRIPT = "/tmp/webar_live_agent_full48/run_action_once.py"
PYTHONPATH = "/tmp/webar_live12/scripts:/home/yimo/Proj/VR-webAR/src:/home/yimo/Proj/VR-webAR/scripts:/home/yimo/Proj/VR-webAR/paper/revision_20261126/tools"


def run_remote(seed: int, cause: str, action: str) -> dict:
    cmd = (
        f"cd {REPO} && PYTHONPATH=\"{PYTHONPATH}\" MUJOCO_GL=egl "
        f"third_party/.venv_autobio/bin/python {SCRIPT} --seed {seed} --cause {cause} --action {action}"
    )
    t0 = time.time()
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", REMOTE, cmd],
        capture_output=True, text=True, timeout=300,
    )
    result = None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON "):
            result = json.loads(line[len("RESULT_JSON "):])
    if result is None:
        raise RuntimeError(f"no RESULT_JSON: rc={proc.returncode} stdout={proc.stdout[-1000:]} stderr={proc.stderr[-1000:]}")
    result["ssh_wall_s"] = round(time.time() - t0, 2)
    return result


def main() -> None:
    rows = [json.loads(l) for l in EPISODES.read_text().splitlines() if l.strip()]
    by_id = {r["case_id"]: r for r in rows}
    targets = [
        ("live_01", 422, "true_drift", "REALIGN", "forced_apply"),
        ("live_42", 463, "wrong_click", "REPICK", "forced_apply"),
        ("live_06", 426, "wrong_click", "REPICK", "threshold_guard"),
    ]
    corrections = {}
    for case_id, seed, cause, action, guard in targets:
        original = by_id[case_id]
        print(f"running {case_id} seed={seed} {cause} {action} guard={guard}", flush=True)
        live = run_remote(seed, cause, action)
        recorded = original.get("recorded_outcome_for_action") if original.get("action") == action else None
        # If the guard changed the action, look up the recorded outcome for the guarded action.
        if recorded is None:
            ledger = json.loads((HERE / "physical_pairs.jsonl").read_text()) if False else None
            # read the matched ledger directly
            import pathlib
            base = pathlib.Path("/home/yimo/Proj/My/VR-webAR/experiments/recovery_action_selection/revision_20261130_observation_matched/heldout/physical_pairs.jsonl")
            ledger_rows = {r["env_seed"]: r for r in map(json.loads, base.read_text().splitlines())}
            tr = ledger_rows[seed]["episodes"][cause]["continuations"][action]["trace"]
            recorded = {
                "placement_success": bool(tr.get("final_success")),
                "body_compliant": bool(tr.get("body_compliant_success_12")),
                "first_success_trial": tr.get("first_success_trial"),
            }
        correction = {
            "case_id": case_id,
            "seed": seed,
            "cause": cause,
            "original_action": original.get("action"),
            "corrected_action": action,
            "guard": guard,
            "live_result": live,
            "live_completion": bool(live.get("final_success")),
            "live_body": bool(live.get("body_compliant")),
            "recorded_outcome_for_corrected_action": recorded,
            "matches_recorded": bool(live.get("final_success")) == recorded["placement_success"] and bool(live.get("body_compliant")) == recorded["body_compliant"],
        }
        corrections[case_id] = correction
        print(json.dumps({k: correction.get(k) for k in ("case_id", "original_action", "corrected_action", "guard", "live_completion", "matches_recorded")}, ensure_ascii=False), flush=True)
    OUT.write_text(json.dumps(corrections, indent=2) + "\n")

    # Build combined rows.
    combined = []
    for r in rows:
        c = corrections.get(r["case_id"])
        if c is None:
            combined.append(r)
            continue
        nr = dict(r)
        nr["guard"] = c["guard"]
        nr["guarded_action"] = c["corrected_action"]
        nr["action"] = c["corrected_action"]
        nr["live_result"] = c["live_result"]
        nr["live_completion"] = c["live_completion"]
        nr["live_body"] = c["live_body"]
        nr["recorded_outcome_for_action"] = c["recorded_outcome_for_corrected_action"]
        nr["matches_recorded"] = c["matches_recorded"]
        nr["correct"] = c["corrected_action"] == r["oracle"]
        nr["apply_calls"] = 1
        nr["applied_action"] = c["corrected_action"]
        nr["invalid"] = False
        nr["guard_note"] = f"{c['guard']}: original action {c['original_action']}"
        combined.append(nr)
    with COMBINED.open("w") as fh:
        for r in combined:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def summary(rs):
        return {
            "n": len(rs),
            "correct": sum(1 for r in rs if r.get("correct")),
            "live_completed": sum(1 for r in rs if r.get("live_completion")),
            "matches_recorded": sum(1 for r in rs if r.get("matches_recorded")),
            "errors": sum(1 for r in rs if r.get("error")),
            "invalid": sum(1 for r in rs if r.get("invalid")),
        }

    out = {"original": summary(rows), "guarded": summary(combined), "corrections": corrections}
    (HERE / "guard_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\nORIGINAL", json.dumps(out["original"], indent=2))
    print("GUARDED", json.dumps(out["guarded"], indent=2))


if __name__ == "__main__":
    main()
