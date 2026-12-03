# No-WM observation ablation (12 scenes)

Status: completed 2026-12-02. All 12 cases ran on the same seeds/causes, same system prompt, same data, same endpoint, one worker. 12/12 first-action correct, 11/12 placement, 7/12 body — identical to the full free agent. Only behavioral difference: one extra reacquisition in free_06. No errors, no invalid applies, no fallback calls.

## Headline

| Strategy | First action correct | Placement completed | Body-zone |
|---|---:|---:|---:|
| Full free agent (8 tools incl. WM) | 12/12 | 11/12 | 7/12 |
| No-WM ablation (7 tools) | 12/12 | 11/12 | 7/12 |
| Delta | 0 | 0 | 0 |

424 true_drift is the sole placement failure in both: correct REALIGN, prescribed-action physical failure.

Aggregates:

- Baseline: 12 correct, 11 completed, 7 body, 12 check, 7 reacq, 0 fallback, 0 errors, 0 invalid, mean 52.82 s, 113,202 input / 18,789 output tokens.
- No-WM: 12 correct, 11 completed, 7 body, 12 check, 8 reacq, 0 fallback, 0 errors, 0 invalid, mean 47.19 s, 93,156 input / 19,523 output tokens.
- Input tokens -20,046 (-17.7%); output +734 (+3.9%); mean total/case 10,999 -> 9,390 (-14.6%).

## Per-case decisions

| Case | Seed | Cause | Check | Baseline | No-WM | Base C/P | No-WM C/P | Reacq B/N |
|---|---|---:|---|---|---|---|---|---:|
| free_01 | 424 | true_drift | yes | REALIGN | REALIGN | 1/0 | 1/0 | 0/0 |
| free_02 | 424 | wrong_click | yes | REPICK | REPICK | 1/1 | 1/1 | 1/1 |
| free_03 | 426 | true_drift | yes | REALIGN | REALIGN | 1/1 | 1/1 | 0/0 |
| free_04 | 426 | wrong_click | yes | REPICK | REPICK | 1/1 | 1/1 | 1/1 |
| free_05 | 431 | true_drift | yes | REALIGN | REALIGN | 1/1 | 1/1 | 0/0 |
| free_06 | 431 | wrong_click | yes | REPICK | REPICK | 1/1 | 1/1 | 0/1 |
| free_07 | 436 | true_drift | yes | REALIGN | REALIGN | 1/1 | 1/1 | 0/0 |
| free_08 | 436 | wrong_click | yes | REPICK | REPICK | 1/1 | 1/1 | 1/1 |
| free_09 | 437 | true_drift | no | REALIGN | REALIGN | 1/1 | 1/1 | 1/1 |
| free_10 | 437 | wrong_click | no | REPICK | REPICK | 1/1 | 1/1 | 1/1 |
| free_11 | 453 | true_drift | no | REALIGN | REALIGN | 1/1 | 1/1 | 1/1 |
| free_12 | 453 | wrong_click | no | REPICK | REPICK | 1/1 | 1/1 | 1/1 |

## Tool calls

| Tool | Baseline | No-WM |
|---|---:|---:|
| get_belief_state | 12 | 12 |
| get_telemetry | 12 | 12 |
| query_world_model | 12 | 0 |
| get_history | 12 | 12 |
| check_registration | 12 | 12 |
| request_reacquisition | 7 | 8 |
| fallback_recovery | 0 | 0 |
| apply_recovery | 12 | 12 |
| final_result | 12 | 12 |

## Did WM observation matter?

Not for decision correctness on this panel. Every action/completion outcome matched. Baseline queried WM in all 12 runs and cited it explicitly in 3 final reasons (free_01, free_05, free_06). In free_01/05 the registration offset was unambiguous (34.6 mm / 28.7 mm vs 6 mm), so WM was corroborative; removal changed nothing. free_06: check +2.74 mm (in tolerance); baseline cited "WM flagged no drift/bad suggestion" and went to REPICK; no-WM requested an extra reacquisition (-0.95 mm), then REPICK; same action/outcome, one extra evidence acquisition. free_09/10/11/12 (437/453, check unavailable): both called check, saw unavailable, used the reacquisition offset; WM not needed. The fallback's WM-informed rule action is wrong for the two wrong-click cases, but fallback was never called.

Interpretation: registration check + reacquisition carried every decision; explicit WM observation was redundant here, costing one input-heavy call per case and buying nothing in accuracy. Caveats: n=12 selected cases, one run/case (free_06 excepted), stochastic decoding, latency confounded by shared endpoint, only explicit WM outputs removed (drift-correlated telemetry/grounding residual remain), and the retained fallback still embeds a WM-derived action for unavailable-check scenes. A scene where reacquisition is unavailable/low quality is where WM could become decision-relevant; this panel contains none.

## Artifacts

- `/tmp/webar_agent_ablations/no_wm/agent_no_wm.py`
- `/tmp/webar_agent_ablations/no_wm/agent_no_wm_original_copy.py`
- `/tmp/webar_agent_ablations/no_wm/episodes.jsonl` (12 rows)
- `/tmp/webar_agent_ablations/no_wm/summary.json`
- `/tmp/webar_agent_ablations/no_wm/smoke_episodes.jsonl`
- `/tmp/webar_agent_ablations/no_wm/run.log`
- `/tmp/webar_agent_ablations/no_wm/compare_no_wm.py`
- Baseline: `/tmp/webar_agent_spike/free12_clean.jsonl`, `/tmp/webar_agent_spike/free_agent_12.py`
