#!/usr/bin/env python3
"""Compare baseline, deterministic repair A, and the live LLM-in-the-loop repair."""
from __future__ import annotations

import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import platform
import subprocess
import sys
import time

HERE = Path("/tmp/webar_repair/llm_loop")
ROOT = Path("/tmp/webar_repair")
REPO = Path("/home/yimo/Proj/My/VR-webAR")
DATASET = (REPO / "experiments" / "recovery_action_selection" /
           "revision_20261130_observation_matched" / "heldout" / "physical_pairs.jsonl")
STAGE_WM = REPO / "experiments" / "stage_ii_virtual_space" / "models" / "stage_wm_portable.json"

RUNS = {
    424: {
        "baseline": ROOT / "baseline_424.json",
        "deterministic_A": ROOT / "repair_424.json",
        "llm": HERE / "llm_repair_424.json",
    },
    463: {
        "baseline": ROOT / "baseline_463.json",
        "deterministic_A": ROOT / "repair_463.json",
        "llm": HERE / "llm_repair_463.json",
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


def stage_counts(outcome):
    return dict(Counter(
        trial["failed_stage"] for trial in outcome["trials"]
        if trial.get("failed_stage") is not None
    ))


def trace_diff(reference_outcome, candidate_outcome):
    """Compare trial parameters/outcomes between deterministic A and the LLM run."""
    fields = ("success", "failed_stage", "body_compliant_success", "executed_stages", "physical_cues")
    diffs = []
    for ref, cand in zip(reference_outcome["trials"], candidate_outcome["trials"]):
        for field in fields:
            if ref.get(field) != cand.get(field):
                diffs.append({
                    "trial": ref.get("trial_index"), "field": field,
                    "reference": ref.get(field), "candidate": cand.get(field),
                })
        for name, ref_value in (ref.get("params") or {}).items():
            cand_value = (cand.get("params") or {}).get(name)
            if cand_value is None or abs(float(ref_value) - float(cand_value)) > 1e-9:
                diffs.append({
                    "trial": ref.get("trial_index"), "field": f"param:{name}",
                    "reference": ref_value, "candidate": cand_value,
                })
    if len(reference_outcome["trials"]) != len(candidate_outcome["trials"]):
        diffs.append({
            "trial": None, "field": "n_trials",
            "reference": len(reference_outcome["trials"]),
            "candidate": len(candidate_outcome["trials"]),
        })
    return diffs


def row_summary(seed, run, path):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    outcome = record["outcome"]
    first = outcome.get("first_success_trial")
    used = first if first is not None else outcome.get("n_trials")
    summary = {
        "seed": seed,
        "run": run,
        "file": str(path),
        "host": record.get("host"),
        "completed": bool(outcome.get("final_success")),
        "body": bool(outcome.get("body_compliant_success_12")),
        "first_success": first,
        "first_body_success": outcome.get("first_body_success_trial"),
        "attempts_used": used,
        "n_trials": outcome.get("n_trials"),
        "n_success": outcome.get("n_success_trials"),
        "n_body_success": outcome.get("n_body_success_trials"),
        "failed_stages": stage_counts(outcome),
        "terminated_early": bool(record.get("terminated_early", False)),
        "wall_sec": record.get("wall_sec"),
    }
    if run == "llm":
        llm = record["llm"]
        decisions = llm.get("decisions", [])
        trace_latencies = [
            (d.get("llm_trace") or {}).get("elapsed_ms", 0.0) for d in decisions
        ]
        det_path = RUNS[seed]["deterministic_A"]
        trace_diffs: list[dict] = []
        if det_path.exists():
            det_outcome = json.loads(det_path.read_text())["outcome"]
            trace_diffs = trace_diff(det_outcome, outcome)
        summary.update({
            "trace_diff_count": len(trace_diffs),
            "trace_identical_to_deterministic_A": len(trace_diffs) == 0,
            "trace_diffs": trace_diffs[:10],
            "tool_sequence": llm.get("tool_sequence", []),
            "n_decisions": len(decisions),
            "llm_calls": llm.get("stats", {}).get("calls"),
            "prompt_tokens": llm.get("stats", {}).get("prompt_tokens"),
            "completion_tokens": llm.get("stats", {}).get("completion_tokens"),
            "api_error_count": llm.get("stats", {}).get("api_error_count"),
            "client_fallback_count": llm.get("stats", {}).get("fallback_count"),
            "fallback_count_invalid_or_api": llm.get("fallback_count_invalid_or_api"),
            "fallback_breakdown": llm.get("fallback_breakdown"),
            "decisions_matching_deterministic_A": llm.get("decisions_matching_deterministic_A"),
            "insert_failures": llm.get("insert_failures"),
            "insert_decisions_using_repair_insert": llm.get("insert_decisions_using_repair_insert"),
            "sum_trace_latency_ms": round(sum(trace_latencies), 2),
            "mean_trace_latency_ms": round(sum(trace_latencies) / len(trace_latencies), 2) if trace_latencies else None,
            "decisions": decisions,
        })
    return summary


def main():
    rows = []
    for seed, paths in RUNS.items():
        for run, path in paths.items():
            summary = row_summary(seed, run, path)
            if summary is not None:
                rows.append(summary)
    (HERE / "summary_llm_loop.json").write_text(json.dumps(rows, indent=2) + "\n")

    lines = [
        "# LLM-in-the-loop repair prototype: live Qwen tool selection",
        "",
        f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}.",
        "",
        "Prototype: one live 12-attempt REALIGN episode per seed per run, remote webar4070. "
        "No statistical claim. Baseline and deterministic A reuse the already-executed artifacts.",
        "",
        "## Run summary",
        "",
        "| seed | run | completed | body | first success | attempts used | successes | failed stages | tools / notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        tools = ""
        if row["run"] == "llm":
            tools = " -> ".join(row.get("tool_sequence") or [])
            if row.get("fallback_count_invalid_or_api"):
                tools += f" (fallbacks {row['fallback_count_invalid_or_api']})"
        lines.append(
            f"| {row['seed']} | {row['run']} | {row['completed']} | {row['body']} | "
            f"{row['first_success']} | {row['attempts_used']} | {row['n_success']}/{row['n_trials']} | "
            f"{row['failed_stages']} | {tools} |"
        )
    lines.append("")

    for seed in (424, 463):
        llm = next((r for r in rows if r["seed"] == seed and r["run"] == "llm"), None)
        if llm is None:
            continue
        lines.append(f"## Seed {seed} LLM decisions")
        lines.append("")
        lines.append(
            "| trial | failed stage | deterministic A | LLM tool | match | fallback | latency ms | prompt/completion tokens | rationale |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for decision in llm["decisions"]:
            trace = decision.get("llm_trace") or {}
            rationale = str(decision.get("rationale") or "").replace("|", "/")[:160]
            lines.append(
                f"| {decision['trial_index']} | {decision['failed_stage']} | "
                f"{decision['expected_deterministic_tool']} | {decision['tool']} | "
                f"{decision['matches_deterministic_A']} | {decision.get('fallback')} | "
                f"{decision.get('wall_ms')} | {trace.get('prompt_tokens')}/{trace.get('completion_tokens')} | "
                f"{rationale} |"
            )
        lines.append("")
        lines.append(
            f"- Insert failures: {llm['insert_failures']}; "
            f"repair_insert chosen: {llm['insert_decisions_using_repair_insert']}; "
            f"decisions matching deterministic A: {llm['decisions_matching_deterministic_A']}/{llm['n_decisions']}."
        )
        lines.append(
            f"- LLM calls={llm['llm_calls']}, prompt_tokens={llm['prompt_tokens']}, "
            f"completion_tokens={llm['completion_tokens']}, "
            f"client_fallbacks={llm['client_fallback_count']}, "
            f"api_errors={llm['api_error_count']}, "
            f"invalid/fallback decisions={llm['fallback_count_invalid_or_api']}."
        )
        lines.append("")
    (HERE / "REPORT_llm_loop.md").write_text("\n".join(lines) + "\n")

    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip() or None
    llm_record = next((json.loads(RUNS[s]["llm"].read_text()) for s in (424, 463) if RUNS[s]["llm"].exists()), None)
    manifest = {
        "prototype": True,
        "live_mujoco": True,
        "llm_in_the_loop": True,
        "note": (
            "One live 12-attempt REALIGN episode per seed for the LLM loop. "
            "Qwen diagnoses and chooses a tool; deterministic code applies it. "
            "No statistical claim. Baseline and deterministic A are reused artifacts."
        ),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "mujoco": "3.3.0",
            "numpy": "2.5.5",
            "repo_git_commit": commit,
            "note": "version block is the local analysis host; run_environment is the remote live-run host",
        },
        "run_host": None if llm_record is None else llm_record.get("host"),
        "run_environment": None if llm_record is None else llm_record.get("provenance", {}).get("versions"),
        "llm": None if llm_record is None else {
            "model": llm_record["llm"]["model"],
            "base_url": llm_record["llm"]["base_url"],
            "key_path": llm_record["llm"]["key_path"],
            "key_contents_recorded": False,
            "system_prompt": llm_record["llm"]["system_prompt"],
            "system_prompt_sha256": llm_record["llm"]["system_prompt_sha256"],
            "schema_sha256": llm_record["llm"]["schema_sha256"],
            "tools": llm_record["llm"]["tools"],
        },
        "data": {
            "heldout_physical_pairs": str(DATASET),
            "heldout_physical_pairs_sha256": sha(DATASET),
            "stage_world_model": str(STAGE_WM),
            "stage_world_model_sha256": sha(STAGE_WM),
        },
        "sources_sha256": {
            **{rel: sha(REPO / rel) for rel in SOURCE_FILES},
            "/tmp/webar_repair/repair_action.py": sha(ROOT / "repair_action.py"),
            "/tmp/webar_repair/llm_loop/llm_repair_action.py": sha(HERE / "llm_repair_action.py"),
            "/tmp/webar_repair/llm_loop/compare_llm.py": sha(HERE / "compare_llm.py"),
        },
        "artifacts": {
            str(path.relative_to(HERE)): {"sha256": sha(path), "exists": path.exists()}
            for path in sorted(HERE.rglob("*"))
            if path.is_file() and path.name not in ("manifest.json",)
        },
        "reference_runs": {
            "baseline_424": str(ROOT / "baseline_424.json"),
            "baseline_424_sha256": sha(ROOT / "baseline_424.json"),
            "deterministic_A_424": str(ROOT / "repair_424.json"),
            "deterministic_A_424_sha256": sha(ROOT / "repair_424.json"),
            "baseline_463": str(ROOT / "baseline_463.json"),
            "baseline_463_sha256": sha(ROOT / "baseline_463.json"),
            "deterministic_A_463": str(ROOT / "repair_463.json"),
            "deterministic_A_463_sha256": sha(ROOT / "repair_463.json"),
        },
        "summary": rows,
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
