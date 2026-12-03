#!/usr/bin/env python3
"""Compare baseline, deterministic A, and the PydanticAI tool agent; build manifest/report."""
from __future__ import annotations

import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import platform
import subprocess
import time

HERE = Path("/tmp/webar_repair/tool_agent_body")
ROOT = Path("/tmp/webar_repair")
REPO = Path("/home/yimo/Proj/My/VR-webAR")
DATASET = (REPO / "experiments" / "recovery_action_selection" /
           "revision_20261130_observation_matched" / "heldout" / "physical_pairs.jsonl")
STAGE_WM = REPO / "experiments" / "stage_ii_virtual_space" / "models" / "stage_wm_portable.json"
KEY_PATH = HERE / "qwen38.key"
BASE_URL = "http://100.64.0.64:8001/v1"
MODEL = "qwen38"
RUNS = {
    424: {
        "baseline": ROOT / "baseline_424.json",
        "deterministic_A": ROOT / "repair_424.json",
        "tool_agent": HERE / "agent_424.json",
    },
    463: {
        "baseline": ROOT / "baseline_463.json",
        "deterministic_A": ROOT / "repair_463.json",
        "tool_agent": HERE / "agent_463.json",
    },
}
SOURCE_FILES = (
    "paper/revision_20261126/tools/eval_recovery_v2_overlapping.py",
    "scripts/eval_observation_matched_recovery.py",
    "scripts/eval_recovery_evidence_hybrid.py",
    "scripts/eval_recovery_prompt_evidence.py",
    "scripts/eval_recovery_registration_check.py",
    "src/webar_bbo/autobio_evaluator.py",
    "src/webar_bbo/diagnostic_agent.py",
    "src/webar_bbo/gp_bo.py",
    "src/webar_bbo/protocol.py",
    "src/webar_bbo/spatial_guidance.py",
    "src/webar_bbo/stage_iii_agent.py",
)


def sha(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            return file_digest(handle, "sha256").hexdigest()
    except OSError:
        return None


def stage_counts(trials):
    return dict(Counter(t["failed_stage"] for t in trials if t.get("failed_stage")))


def trace_diff(reference_trials, candidate_trials):
    fields = ("success", "failed_stage", "body_compliant_success",
              "executed_stages", "physical_cues")
    diffs = []
    for ref, cand in zip(reference_trials, candidate_trials):
        for field in fields:
            if ref.get(field) != cand.get(field):
                diffs.append({
                    "trial": ref.get("trial_index"), "field": field,
                    "deterministic_A": ref.get(field), "tool_agent": cand.get(field),
                })
        for name, value in (ref.get("params") or {}).items():
            cand_value = (cand.get("params") or {}).get(name)
            if cand_value is None or abs(float(value) - round(float(cand_value), 5)) > 2e-5:
                diffs.append({
                    "trial": ref.get("trial_index"), "field": f"param:{name}",
                    "deterministic_A": value, "tool_agent": cand_value,
                })
    if len(reference_trials) != len(candidate_trials):
        diffs.append({
            "trial": None, "field": "n_trials",
            "deterministic_A": len(reference_trials),
            "tool_agent": len(candidate_trials),
        })
    return diffs


def summarize_run(seed, run, path):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if run == "tool_agent":
        dump = record["dump"]
        trials = dump["trials"]
        summary = dump["outcome_summary"]
        row = {
            "seed": seed,
            "run": run,
            "file": str(path),
            "completed": bool(summary.get("completed")),
            "body": bool(summary.get("body_compliant_completed")),
            "first_success": summary.get("first_success_trial"),
            "first_body_success": summary.get("first_body_success_trial"),
            "attempts_used": summary.get("first_success_trial") or summary.get("n_trials"),
            "n_trials": summary.get("n_trials"),
            "n_success": summary.get("n_success_trials"),
            "n_body_success": summary.get("n_body_success_trials"),
            "failed_stages": stage_counts(trials),
            "stopped": bool(summary.get("stopped")),
            "finished": bool(summary.get("finished")),
            "agent_finished": record["agent"].get("agent_finished"),
            "agent_stopped": record["agent"].get("agent_stopped"),
            "max_turns_exceeded": record["agent"].get("max_turns_exceeded"),
            "usage": record["agent"].get("usage"),
            "turns": record["agent"].get("turns"),
            "tool_calls": record["agent"].get("tool_calls"),
            "control_calls": record["agent"].get("control_calls"),
            "wall_sec": record.get("wall_sec"),
            "pre_decision_checks": record.get("pre_decision_checks"),
        }
        det_path = RUNS[seed]["deterministic_A"]
        if det_path.exists():
            det_outcome = json.loads(det_path.read_text())["outcome"]
            diffs = trace_diff(det_outcome["trials"], trials)
            shared = min(len(det_outcome["trials"]), len(trials))
            prefix_diffs = trace_diff(
                det_outcome["trials"][:shared], trials[:shared]
            )
            row["shared_prefix_trials"] = shared
            row["shared_prefix_diff_count"] = len(prefix_diffs)
            row["shared_prefix_identical"] = len(prefix_diffs) == 0
            row["prefix_diffs"] = prefix_diffs[:12]
            row["stopped_before_budget"] = len(trials) < 12
            row["trace_diff_count"] = len(diffs)
            row["trace_identical_to_deterministic_A"] = len(diffs) == 0
            row["trace_diffs"] = diffs[:12]
            row["completion_matches_deterministic_A"] = (
                row["completed"] == bool(det_outcome.get("final_success"))
            )
            row["body_matches_deterministic_A"] = (
                row["body"] == bool(det_outcome.get("body_compliant_success_12"))
            )
            row["first_body_matches_deterministic_A"] = (
                row["first_body_success"] == det_outcome.get("first_body_success_trial")
            )
            row["first_success_matches_deterministic_A"] = (
                row["first_success"] == det_outcome.get("first_success_trial")
            )
            row["outcome_matches_deterministic_A"] = (
                row["completed"] == bool(det_outcome.get("final_success"))
                and row["body"] == bool(det_outcome.get("body_compliant_success_12"))
                and row["first_success"] == det_outcome.get("first_success_trial")
            )
        calls = row["tool_calls"] or []
        row["tool_counts"] = dict(Counter(c["tool"] for c in calls))
        row["tool_errors"] = [
            {"tool": c["tool"], "args": c["args"],
             "error": (c.get("response_summary") or {}).get("error")}
            for c in calls if (c.get("response_summary") or {}).get("error")
        ]
        repair_tools = ("impact_refine", "set_stage_bounds", "restore_best", "stop")
        row["repair_tool_sequence"] = [
            c["tool"] for c in calls if c["tool"] in repair_tools
        ]
        row["run_trial_calls"] = sum(1 for c in calls if c["tool"] == "run_trial")
        row["stop_rejections"] = sum(
            1 for c in calls
            if c["tool"] == "stop"
            and (c.get("response_summary") or {}).get("stop_rejected")
        )
        row["restore_rejections"] = sum(
            1 for c in calls
            if c["tool"] == "restore_best"
            and (c.get("response_summary") or {}).get("restore_rejected")
        )
        row["final_objective_state"] = (record.get("dump") or {}).get("objective_state")
        row["tool_latency_s"] = round(sum(float(c.get("latency_s", 0)) for c in calls), 2)
        row["turn_latency_s"] = round(
            sum(float(t.get("latency_s", 0)) for t in (row["turns"] or [])), 2
        )
        return row
    outcome = record["outcome"]
    trials = outcome["trials"]
    return {
        "seed": seed,
        "run": run,
        "file": str(path),
        "completed": bool(outcome.get("final_success")),
        "body": bool(outcome.get("body_compliant_success_12")),
        "first_success": outcome.get("first_success_trial"),
        "first_body_success": outcome.get("first_body_success_trial"),
        "attempts_used": outcome.get("first_success_trial") or outcome.get("n_trials"),
        "n_trials": outcome.get("n_trials"),
        "n_success": outcome.get("n_success_trials"),
        "n_body_success": outcome.get("n_body_success_trials"),
        "failed_stages": stage_counts(trials),
        "stopped": False,
        "finished": True,
        "wall_sec": record.get("wall_sec"),
    }


def main():
    rows = []
    for seed, paths in RUNS.items():
        for run, path in paths.items():
            summary = summarize_run(seed, run, path)
            if summary is not None:
                rows.append(summary)
    (HERE / "summary_tool_agent.json").write_text(json.dumps(rows, indent=2) + "\n")

    lines = [
        "# PydanticAI tool-calling agent on the live stepwise runner",
        "",
        f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}.",
        "",
        "Prototype: one live 12-attempt REALIGN episode per seed per run on remote "
        "webar4070, with a real PydanticAI tool loop. No statistical claim.",
        "",
        "## Run summary",
        "",
        "| seed | run | completed | body | first success | attempts | successes | failed stages | notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        notes = ""
        if row["run"] == "tool_agent":
            notes = (
                f"tools: {' -> '.join(row.get('repair_tool_sequence') or [])}; "
                f"run_trial={row.get('run_trial_calls')}; "
                f"tool_errors={len(row.get('tool_errors') or [])}; "
                f"requests={row.get('usage', {}).get('requests')}; "
                f"tokens={row.get('usage', {}).get('input_tokens')}/"
                f"{row.get('usage', {}).get('output_tokens')}; "
                f"stopped_early={row.get('stopped_before_budget')}; "
                f"stop_rejections={row.get('stop_rejections')}; "
                f"restore_rejections={row.get('restore_rejections')}"
            )
        lines.append(
            f"| {row['seed']} | {row['run']} | {row['completed']} | {row['body']} | "
            f"{row['first_success']} | {row['attempts_used']} | "
            f"{row['n_success']}/{row['n_trials']} | {row['failed_stages']} | {notes} |"
        )
    lines.append("")

    for seed in (424, 463):
        agent = next((r for r in rows if r["seed"] == seed and r["run"] == "tool_agent"), None)
        if agent is None:
            continue
        lines.append(f"## Seed {seed} tool calls")
        lines.append("")
        lines.append("| # | tool | args | latency s | summary |")
        lines.append("|---|---|---|---|---|")
        for index, call in enumerate(agent.get("tool_calls") or [], 1):
            summary = json.dumps(call.get("response_summary"), default=str)
            summary = summary.replace("|", "/")[:240]
            args = json.dumps(call.get("args"), default=str).replace("|", "/")[:200]
            lines.append(
                f"| {index} | {call.get('tool')} | {args} | {call.get('latency_s')} | {summary} |"
            )
        lines.append("")
        lines.append(
            f"- Tool counts: {agent.get('tool_counts')}; errors: {len(agent.get('tool_errors') or [])}; "
            f"max_turns_exceeded: {agent.get('max_turns_exceeded')}; "
            f"agent_finished: {agent.get('agent_finished')}; agent_stopped: {agent.get('agent_stopped')}."
        )
        lines.append(
            f"- Usage: {agent.get('usage')}; turn latency: {agent.get('turn_latency_s')} s; "
            f"tool latency: {agent.get('tool_latency_s')} s; wall: {agent.get('wall_sec')} s."
        )
        lines.append(
            f"- Deterministic A full trace identical: {agent.get('trace_identical_to_deterministic_A')} "
            f"(diffs {agent.get('trace_diff_count')}); shared prefix identical: "
            f"{agent.get('shared_prefix_identical')} over {agent.get('shared_prefix_trials')} trials "
            f"(prefix diffs {agent.get('shared_prefix_diff_count')}); outcome matches: "
            f"{agent.get('outcome_matches_deterministic_A')}; stopped before budget: "
            f"{agent.get('stopped_before_budget')}."
        )
        lines.append(
            f"- Body-zone objective: body={agent.get('body')} "
            f"first_body_success={agent.get('first_body_success')} "
            f"stop_rejections={agent.get('stop_rejections')} "
            f"restore_rejections={agent.get('restore_rejections')} "
            f"final_objective_state={json.dumps(agent.get('final_objective_state'), default=str)[:300]}."
        )
        lines.append(
            f"- Deterministic A components: completion_match="
            f"{agent.get('completion_matches_deterministic_A')} "
            f"body_match={agent.get('body_matches_deterministic_A')} "
            f"first_body_match={agent.get('first_body_matches_deterministic_A')} "
            f"first_success_match={agent.get('first_success_matches_deterministic_A')}."
        )
        if agent.get("trace_diffs"):
            lines.append(
                "- First trace differences: "
                + json.dumps(agent["trace_diffs"][:5], default=str)
            )
        lines.append("")
    (HERE / "REPORT_tool_agent.md").write_text("\n".join(lines) + "\n")

    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip() or None
    agent_records = {}
    for seed in (424, 463):
        path = HERE / f"agent_{seed}.json"
        if path.exists():
            agent_records[str(seed)] = json.loads(path.read_text())
    sample = next(iter(agent_records.values()), None)
    manifest = {
        "prototype": True,
        "live_mujoco": True,
        "pydantic_ai_tool_agent": True,
        "note": (
            "One live 12-attempt REALIGN episode per seed. Baseline and deterministic A "
            "are reused artifacts. The tool agent uses PydanticAI + Qwen and a per-trial "
            "SSH stepwise runner. The objective is body-zone-compliant completion; the "
            "runner rejects stop before body_compliant or budget exhaustion. "
            "agent_424_restore_best_lockout.json is the first body-objective attempt: "
            "early stop was fixed, but restore_best locked the cap-zone search; the "
            "primary agent_424.json uses the body-zone restore guard. No statistical "
            "claim."
        ),
        "objective": "body_zone_completion",
        "stop_guard": "reject stop before body_compliant or budget exhaustion",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "repo_git_commit": commit,
            "pydantic_ai": "2.77.0",
            "pydantic": "2.14.4",
        },
        "run_host": None if sample is None else sample.get("host"),
        "run_environment": None if sample is None else {
            "python": "3.12.15",
            "platform": "Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43",
            "mujoco": "3.3.0",
            "numpy": "2.5.5",
        },
        "llm": {
            "framework": "pydantic-ai",
            "model": MODEL,
            "base_url": BASE_URL,
            "key_path": str(KEY_PATH),
            "key_contents_recorded": False,
            "key_deleted_after_runs": not KEY_PATH.exists(),
            "system_prompt": None if sample is None else sample["agent"]["system_prompt"],
            "system_prompt_sha256": None if sample is None else sha_from_text(
                sample["agent"]["system_prompt"]
            ),
            "tools": None if sample is None else sample["agent"]["tools"],
        },
        "data": {
            "heldout_physical_pairs": str(DATASET),
            "heldout_physical_pairs_sha256": sha(DATASET),
            "stage_world_model": str(STAGE_WM),
            "stage_world_model_sha256": sha(STAGE_WM),
        },
        "sources_sha256": {
            **{rel: sha(REPO / rel) for rel in SOURCE_FILES},
            "/tmp/webar_repair/tool_agent_body/episode_server.py": sha(HERE / "episode_server.py"),
            "/tmp/webar_repair/tool_agent_body/rpc_client.py": sha(HERE / "rpc_client.py"),
            "/tmp/webar_repair/tool_agent_body/remote_episode.py": sha(HERE / "remote_episode.py"),
            "/tmp/webar_repair/tool_agent_body/tool_agent_run.py": sha(HERE / "tool_agent_run.py"),
            "/tmp/webar_repair/tool_agent_body/compare_tool_agent.py": sha(HERE / "compare_tool_agent.py"),
            "/tmp/webar_repair/repair_action.py": sha(ROOT / "repair_action.py"),
        },
        "artifacts": {
            str(path.relative_to(HERE)): {"sha256": sha(path), "exists": path.exists()}
            for path in sorted(HERE.rglob("*"))
            if path.is_file() and path.name not in ("manifest.json", "qwen38.key")
        },
        "reference_runs": {
            f"{run}_{seed}": {
                "path": str(path),
                "sha256": sha(path),
            }
            for seed, paths in RUNS.items()
            for run, path in paths.items()
            if run in ("baseline", "deterministic_A")
        },
        "validation": {
            "file": str(HERE / "validation_stepwise_424.json"),
            "sha256": sha(HERE / "validation_stepwise_424.json"),
            "exists": (HERE / "validation_stepwise_424.json").exists(),
            "note": (
                "Validation of the unchanged stepwise episode mechanics (12/12 trials, "
                "exact stage/cue/outcome fields, max parameter delta 5e-6, decision and "
                "warmup hashes equal). The body-objective server adds objective/stop-guard "
                "views without changing trial execution."
            ),
        },
        "summary": rows,
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print("\n".join(lines))


def sha_from_text(text: str) -> str:
    from hashlib import sha256

    return sha256(text.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
