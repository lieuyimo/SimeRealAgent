#!/usr/bin/env python3
"""Structural validation of the full-tool agent smoke artifacts.

Checks:
  * trace.jsonl / episodes.jsonl parse and every tool_call has a result or error;
  * summary.json lists the full expected tool surface and a table entry for each;
  * every live rollout is labeled live_mujoco; ask_human stays simulated;
  * apply_recovery is called at most once; stop is called;
  * recorded SHA-256 values match the actual files.

Exit code 0 means the artifacts are structurally consistent, not that the
physics rollout succeeded.  The smoke status is printed separately.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
TRACE = BASE / "trace.jsonl"
EPISODES = BASE / "episodes.jsonl"
SUMMARY = BASE / "summary.json"

EXPECTED = [
    "get_belief_state",
    "get_telemetry",
    "query_world_model",
    "get_history",
    "check_registration",
    "request_reacquisition",
    "fallback_recovery",
    "compile_instruction",
    "propose_candidates",
    "rank_candidates",
    "set_stage_bounds",
    "set_trust",
    "ask_human",
    "run_rollout",
    "apply_recovery",
    "stop",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    problems: list[str] = []
    warnings: list[str] = []

    for path in (TRACE, EPISODES, SUMMARY):
        if not path.is_file():
            problems.append(f"missing artifact: {path}")
    if problems:
        print(json.dumps({"structural_pass": False, "problems": problems}, indent=2))
        return 1

    trace = load_jsonl(TRACE)
    episodes = load_jsonl(EPISODES)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))

    calls = [row for row in trace if row.get("event") == "tool_call"]
    terminals = {
        row.get("call_id"): row
        for row in trace
        if row.get("event") in ("tool_result", "tool_error")
    }
    missing_terminals = [row.get("call_id") for row in calls if row.get("call_id") not in terminals]
    if missing_terminals:
        problems.append(f"tool calls without result/error: {missing_terminals}")
    for row in terminals.values():
        if row.get("event") == "tool_error" and not row.get("error"):
            problems.append(f"tool_error without error text: {row.get('call_id')}")
        if row.get("event") == "tool_result" and row.get("result") is None:
            problems.append(f"tool_result without result payload: {row.get('call_id')}")

    tool_names = [row.get("tool") for row in calls]
    unknown = sorted({name for name in tool_names if name not in EXPECTED})
    if unknown:
        problems.append(f"unexpected tool names in trace: {unknown}")

    table = ((summary.get("tools") or {}).get("table") or {})
    missing_table = [name for name in EXPECTED if name not in table]
    if missing_table:
        problems.append(f"summary tool table missing entries: {missing_table}")
    called_from_trace = sorted(set(tool_names))
    if (summary.get("tools") or {}).get("called") != [name for name in EXPECTED if name in called_from_trace]:
        warnings.append("summary.tools.called does not exactly match the trace's first-seen tool set")

    if tool_names.count("run_rollout") > 1:
        warnings.append(f"run_rollout called {tool_names.count('run_rollout')} times")
    if tool_names.count("apply_recovery") > 1:
        problems.append(f"apply_recovery called {tool_names.count('apply_recovery')} times")
    if "stop" not in tool_names:
        problems.append("stop was not called")
    else:
        stop_index = tool_names.index("stop")
        later = tool_names[stop_index + 1 :]
        if later:
            warnings.append(f"tools called after stop: {later}")

    live_rows = [
        row
        for row in terminals.values()
        if row.get("event") == "tool_result" and row.get("tool") == "run_rollout"
    ]
    for row in live_rows:
        result = row.get("result") or {}
        if result.get("source") != "live_mujoco" or not result.get("live"):
            warnings.append(
                f"run_rollout did not execute live MuJoCo: source={result.get('source')!r}, live={result.get('live')!r}"
            )
    human_rows = [
        row
        for row in terminals.values()
        if row.get("event") == "tool_result" and row.get("tool") == "ask_human"
    ]
    for row in human_rows:
        result = row.get("result") or {}
        if result.get("simulated") is not True or result.get("human_study") is not False:
            problems.append("ask_human result is not explicitly labeled simulated/non-human-study")

    hashes = summary.get("sha256") or {}
    hash_paths = summary.get("sha256_paths") or {}
    hash_mismatches = []
    for label, expected_digest in hashes.items():
        path = Path(hash_paths.get(label, ""))
        if not path.is_file():
            hash_mismatches.append(f"{label}: missing file {path}")
            continue
        actual = sha256_file(path)
        if actual != expected_digest:
            hash_mismatches.append(f"{label}: expected {expected_digest}, actual {actual}")
    if hash_mismatches:
        problems.append("SHA-256 mismatches: " + "; ".join(hash_mismatches))

    if len(episodes) != 1:
        problems.append(f"expected exactly one episode record, found {len(episodes)}")

    verdict = {
        "structural_pass": not problems,
        "smoke_status": summary.get("status"),
        "smoke_error": summary.get("error"),
        "tools_called": called_from_trace,
        "tools_not_called": [name for name in EXPECTED if name not in called_from_trace],
        "live_rollout_calls": len(live_rows),
        "apply_recovery_calls": tool_names.count("apply_recovery"),
        "stop_called": "stop" in tool_names,
        "problems": problems,
        "warnings": warnings,
    }
    print(json.dumps(verdict, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
