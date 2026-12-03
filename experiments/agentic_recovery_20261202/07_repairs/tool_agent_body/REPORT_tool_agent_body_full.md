# Body-aware stop tool agent — final result (424/463)

Date: 2026-12-02. One successful live body-objective tool-agent episode per seed
on webar4070/4070; prototype, no statistical claim. Repo not modified. Artifacts
under `/tmp/webar_repair/tool_agent_body/`.

## Result: both seeds pass body-zone completion

| seed | run | completed | body | first success | first body | attempts | successes | failed stages |
|---|---|---|---|---|---|---|---|---|
| 424 | baseline | False | False | — | — | 12 | 0/12 | grasp 2, insert 10 |
| 424 | deterministic A | True | True | 6 | 8 | 6 | 5/12 | grasp 2, insert 5 |
| 424 | body-objective tool agent | True | True | 5 | **8** | 8 | 2/8 | grasp 2, insert 4 |
| 463 | baseline | False | False | — | — | 12 | 0/12 | grasp 2, insert 9, transport 1 |
| 463 | deterministic A | True | False | 10 | — | 10 | 3/12 | grasp 2, insert 7 |
| 463 | body-objective tool agent | True | True | **7** | **7** | 7 | 1/7 | grasp 2, insert 4 |

- 424: body-zone true at trial 8, matching deterministic A's body trial; first
  placement earlier (5 vs 6) due to custom `set_stage_bounds`.
- 463: body-zone true at trial 7, **better than deterministic A** (which never
  found body-zone, first placement 10, body false). Single-run positive
  deviation; no statistical claim.
- Both final runs used `impact_refine` once, then `set_stage_bounds` to narrow
  grip/insert/grasp/lift, and stopped only after `get_objective_state` reported
  `body_compliant=true`.

## What changed

- `get_episode_state` exposes `placement_completed`, `body_compliant`,
  `current_trial_body_compliant`, `first_body_success_trial`, `can_stop`,
  `should_continue`, and the body-zone objective.
- `get_execution_trace` reports body/placement status and trials.
- New real tool `get_objective_state` returns compact body objective status,
  first body success, attempts remaining, can_stop/should_continue, guidance.
- System prompt: objective is BODY-ZONE-COMPLIANT completion; placement-only is
  not enough; continue `run_trial` until body or budget; stop only at body,
  budget, or unrecoverable error.
- Deterministic stop guard: rejects stop before body/budget with guidance.
- Deterministic restore guard: restores the best BODY-ZONE success; before any
  body success returns `restore_rejected` because restoring a cap-zone
  placement-only success locks out body exploration.

## First attempt and fix

The first 424 body-objective run fixed early stopping but after a trial-7
failure called `restore_best`; this restored the trial-6 cap-zone success,
locked the search into the cap zone, and all later trials were cap-zone
successes; final body false at 12. Preserved as
`agent_424_restore_best_lockout.json/.log`. The final server adds the body-zone
restore guard and prompt guidance; the successful 424 run used
`set_stage_bounds`, found body at trial 8, and stopped after body. Final 424/463
runs had zero stop rejections and zero restore rejections.

## Tool calls / tokens / latency

- 424 final: 21 tool calls (state 1, diagnose 3, impact_refine 1, run_trial 5,
  set_stage_bounds 7, get_objective_state 2, trace 1, stop 1); 0 tool errors;
  0 forced stops; 22 LLM requests; 334,114 input / 2,520 output tokens; turn
  159.81 s; tool latency 40.48 s; wall 161.23 s; run_trial 7.2–8.1 s.
- 463 final: 14 tool calls (state 1, diagnose 2, impact_refine 1,
  set_stage_bounds 4, run_trial 4, get_objective_state 1, stop 1); 0 errors;
  15 LLM requests; 145,020 input / 1,536 output tokens; turn 109.72 s; tool
  latency 34.87 s; wall 111.71 s; run_trial 7.8–9.4 s.
- All `set_stage_bounds` arguments valid; runner clamped to current bounds
  (e.g. 424 grasp_height [0.10635,0.14] applied as [0.10635,0.11035], preserving
  the REALIGN window and body lower edge). Input tokens include repeated tool
  history; measured.

## Oracle-free / validation

- Audits of 21 (424) and 14 (463) tool responses found zero hits for
  true_drift/wrong_click/false_alarm/regime/oracle/oracle_action/
  decision_evidence/wm_surprise/wm_mismatch/is_drifted/is_good_suggestion.
- Stepwise runner unchanged; `validation_stepwise_424.json` reproduces 12/12
  baseline trials (max parameter delta 5e-6, decision/warmup SHA-256 equal).
- Final runs passed pre-decision checks: first-three diffs [], hashes equal.

## Key / cleanup

Local Qwen key copied from `webar4070:~/.config/webar-bbo/qwen38.key` to
`/tmp/webar_repair/tool_agent_body/qwen38.key` (mode 600), used, deleted after
runs; contents never printed/recorded. No repo artifacts; remote agent/ready
files and episode servers cleaned; no other agents killed.

## Artifacts

- `/tmp/webar_repair/tool_agent_body/agent_424.json`, `agent_463.json`
- `agent_424_restore_best_lockout.json`, `.log`
- `validation_stepwise_424.json`
- `summary_tool_agent.json`
- `REPORT_tool_agent.md` (summary) and this full report
- `manifest.json` (hashes, sources, model/endpoint, prompt hash, tool list,
  objective/stop-guard fields, key-deleted flag; key contents absent)
- `episode_server.py`, `rpc_client.py`, `remote_episode.py`,
  `tool_agent_run.py`, `compare_tool_agent.py`
- Logs: `agent_424_stdout.log`, `agent_463_stdout.log`, server logs
- Reference: `/tmp/webar_repair/baseline_424.json`, `repair_424.json`,
  `baseline_463.json`, `repair_463.json`
