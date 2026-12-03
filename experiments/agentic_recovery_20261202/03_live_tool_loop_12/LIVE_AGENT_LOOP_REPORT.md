# Live tool-loop agent — 12 scenes (2026-12-02)

## Result

| Metric | Value |
|---|---:|
| First-action correct | **12/12** |
| Live placement completed | **10/12** |
| Live body-zone completed | **7/12** |
| Matches recorded counterfactual | **12/12** |
| Errors / invalid | 0 / 0 |
| check / reacq / fallback / apply calls | 12 / 10 / 0 / 12 |
| Mean latency | 135.4 s |
| Tokens (input/output) | 117,599 / 20,560 |

The two live placement failures are the two physical-failure controls:

- 424 true_drift: action REALIGN (correct), live completion false.
- 463 true_drift: action REALIGN (correct), live completion false.

All 10 rule-error-fix cases completed live:

- 424 wrong_click: REPICK, live success.
- 434 true_drift: REALIGN, live success.
- 437 wrong_click: REPICK, live success.
- 443 wrong_click: REPICK, live success.
- 447 true_drift: REALIGN, live success.
- 453 wrong_click: REPICK, live success.
- 456 true_drift: REALIGN, live success.
- 466 true_drift: REALIGN, live success.
- 468 true_drift: REALIGN, live success.
- 469 true_drift: REALIGN, live success.

## What is live vs recorded

- **Live:** `apply_recovery` executed the chosen action in a fresh AutoBio MuJoCo
  evaluator on `webar4070` via `run_action_once.py`; the returned trace is the
  actual 12-attempt execution.
- **Recorded:** the decision-time observation tools and the reacquisition reading
  use the deterministic matched-observation inputs/acquisition. This run tests
  the live action tool and agent loop, not a new camera measurement.
- Every live action's completion/body matched the recorded counterfactual for the
  same action (12/12).

## Context

- Selected panel: 10 cases where the free agent fixed a rule error, plus 2
  physical-failure controls (424 TD, 463 TD). It is a confirmation subset, not a
  representative 12-scene sample.
- Offline reference: free 48-scene 48/48 first-action, 45/48 placement; selected
  12 offline would be 12/12 action, 10/12 placement because both controls fail
  physically.
- The full 48-scene result remains an offline policy evaluation; this run
  confirms the live execution of the selected key cases.

## Caveats

- Observations are recorded deterministic inputs; only action execution is live.
- n=12 selected cases; one run per case; no repeated live seeds.
- The agent's decisions were not re-timed against live MuJoCo latency; the tool
  waits for the live action before continuing.
- The three physical failures in the full 48 are 424 TD, 430 WC, 463 TD; this
  subset includes 424 and 463, not 430.

## Artifacts

- `/tmp/webar_live_agent_loop/run_live_agent.py`
- `/tmp/webar_live_agent_loop/run_action_once.py`
- `/tmp/webar_live_agent_loop/episodes.jsonl` (12 rows)
- `/tmp/webar_live_agent_loop/manifest.json`
- `/tmp/webar_live_agent_loop/summary.json`
- `/tmp/webar_live_agent_loop/system_prompt.txt`
- `/tmp/webar_live_agent_loop/run.log`
- remote action results: `/tmp/webar_live_action/` on `webar4070`
