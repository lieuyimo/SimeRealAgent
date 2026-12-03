# PydanticAI tool-calling repair agent on a real stepwise episode runner

Date: 2026-12-02. One successful live tool-agent episode per seed on the
webar4070/4070 environment; prototype, no statistical claim. Repository not
modified. Artifacts under `/tmp/webar_repair/tool_agent/`.

## Pass/fail

- **Stepwise runner: PASS.** Trials 1–2 and the REALIGN trial 3 run
  automatically; each later trial executes only through a real `run_trial` tool
  call; state persists; no reset. A no-bounds-change validation on seed 424
  executed all 12 trials and reproduced the recorded live baseline exactly
  (0 stage/cue/outcome field differences, max parameter diff 5e-6, decision and
  warmup SHA-256 equal). Seed 463 pre-decision checks also passed.
- **Baseline:** both seeds fail (0/12).
- **Deterministic A:** both seeds complete; 424 first 6, body-zone success at
  trial 8; 463 first 10, body false.
- **Tool agent:** both seeds complete placement; 424 first 6 but body-zone
  **false** because the agent stopped right after the trial-6 success;
  463 first 10, body false. If "pass" means placement completion, both pass; if
  body-zone is required, 424 is partial.

## Run summary

| seed | run | completed | body | first success | attempts | successes | failed stages |
|---|---|---|---|---|---|---|---|
| 424 | baseline | False | False | — | 12 | 0/12 | grasp 2, insert 10 |
| 424 | deterministic A | True | True | 6 | 6 | 5/12 | grasp 2, insert 5 |
| 424 | PydanticAI tool agent | True | False | 6 | 6 | 1/6 | grasp 2, insert 3 |
| 463 | baseline | False | False | — | 12 | 0/12 | grasp 2, insert 9, transport 1 |
| 463 | deterministic A | True | False | 10 | 10 | 3/12 | grasp 2, insert 7 |
| 463 | PydanticAI tool agent | True | False | 10 | 10 | 1/10 | grasp 2, insert 7 |

## Match with deterministic A

- Both tool-agent runs chose `impact_refine` after every failure; this is the
  deterministic policy-A insert repair (`insert_speed [0.02,0.12]`,
  `release_height [0.002,0.010]`). Later calls were idempotent no-ops; no errors.
  It never used `set_stage_bounds`, `restore_best`, or a different insert band.
- 424: shared trial prefix identical to deterministic A over trials 1–6 (prefix
  diffs 0); full trace differs only by `n_trials` (6 vs 12) because the agent
  called `stop` right after trial-6 success. Deterministic A continued and found
  the body-zone success at trial 8. **The body-zone difference is attributable
  to early stop, not a different repair.**
- 463: shared prefix identical to deterministic A over trials 1–10; full trace
  differs only by `n_trials` (10 vs 12); completion/body/first success match;
  success count lower (1 vs 3) because the agent did not use the remaining two
  attempts.

## Tool-calling reliability

- PydanticAI 2.77.0, `qwen38`, OpenAI-compatible endpoint. Eight real tools:
  `get_episode_state`, `get_execution_trace`, `diagnose_failure`,
  `impact_refine`, `set_stage_bounds`, `run_trial`, `restore_best`, `stop`.
  Tools call a remote stepwise runner over SSH; sequential (`parallel_tool_calls
  = False`); deterministic server applies bounds.
- 424 successful retry: 11 tool calls (state 1, diagnose 3, impact_refine 3,
  run_trial 3, stop 1); 0 tool errors; 0 forced stops; 1 agent turn; 12 LLM
  requests; 90,014 input / 443 output tokens; turn 59.94 s; wall 61.42 s;
  tool-call latency 25.79 s; run_trial ~7.7–8.8 s each.
- 463: 23 tool calls (state 1, diagnose 7, impact_refine 7, run_trial 7,
  stop 1); 0 tool errors; 1 agent turn; 24 LLM requests; 367,658 input / 667
  output tokens; turn 136.9 s; wall 138.34 s; tool-call latency 63.35 s;
  run_trial ~8.2–9.1 s each.
- Input tokens include full tool history resent per request; measured.
- One configuration failure before the 424 retry: `max_tokens=1024` caused
  `OutputTokenLimitExceeded` after three read-only tool calls; no repair or
  post-recovery trial ran. Retry used `max_tokens=4096` and
  `chat_template_kwargs.enable_thinking=False`; both runs then had zero tool
  errors. Preserved as `agent_424_max1024_fail.json/.log`; not hidden.

## Oracle-free state

Tool responses contain only observed state: trial index, remaining attempts,
failed stage, parameters, selected telemetry, physical cues, current bounds,
best-known successful params. Audits of all 11 tool responses on 424 and 23 on
463 found no `true_drift`/`wrong_click`/`false_alarm`, regime, oracle,
`decision_evidence`, `wm_surprise`, `wm_mismatch`, `is_drifted`, or
`is_good_suggestion` strings. Top-level provenance records seed/regime for audit
only; never sent to model. System prompt instructs observed-state-only.

## Stepwise runner

The unchanged benchmark `run_recovery_episode` loop runs in a worker thread on
the remote host. A gate inside `sample_candidates` pauses before each trial after
trial 3; a `run_trial` command resumes exactly one trial and blocks at the next
gate. Benchmark RNG, GP state, hints, evaluator state persist; nothing reset.
Outputs use absolute `/tmp` paths; no repository files.

## Key / cleanup

Local Qwen key copied from `webar4070:~/.config/webar-bbo/qwen38.key` to
`/tmp/webar_repair/tool_agent/qwen38.key` (mode 600), used by PydanticAI, deleted
after both runs. Contents never printed/recorded; manifest records
`key_contents_recorded=false`, `key_deleted_after_runs=true`. No repo artifacts;
remote agent/ready files cleaned; only our episode servers/SSH masters stopped.

## Artifacts

- `/tmp/webar_repair/tool_agent/agent_424.json`, `agent_463.json`
- `agent_424_max1024_fail.json`, `agent_424_max1024_fail.log`
- `validation_stepwise_424.json`
- `summary_tool_agent.json`
- `REPORT_tool_agent.md` (summary) and this full report
- `manifest.json` (hashes, source hashes, model/endpoint, prompt hash, tool list,
  key-deleted flag; key contents absent)
- `episode_server.py`, `rpc_client.py`, `remote_episode.py`, `tool_agent_run.py`,
  `compare_tool_agent.py`
- Logs: `agent_424_retry_stdout.log`, `agent_463_stdout.log`, server logs
- Reference: `/tmp/webar_repair/baseline_424.json`, `repair_424.json`,
  `baseline_463.json`, `repair_463.json`
