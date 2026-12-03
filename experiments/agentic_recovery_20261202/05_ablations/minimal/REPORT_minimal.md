# Minimal-tools ablation (12 scenes)

Completed 2026-12-02. Same 12 cases, model, key, one worker. Kept 4 tools:
`get_recovery_context` (bottleneck/residual/spoken feedback/allowed actions only,
no WM/decision evidence), `check_registration`, `request_reacquisition`,
`apply_recovery`. Removed `get_telemetry`, `query_world_model`, `get_history`,
`fallback_recovery`. The `.md` report write was blocked in the subagent; this is
the saved report.

## Headline

| Strategy | First action correct | Placement completed | Body-zone |
|---|---:|---:|---:|
| Full free agent (8 tools) | 12/12 | 11/12 | 7/12 |
| Minimal tools (4 tools) | 11/12 | 10/12 | 6/12 |
| Delta | -1 | -1 | -1 |

424 true_drift is the sole placement failure in both (correct REALIGN,
prescribed-action physical failure). The only decision mismatch is free_04
(426 wrong_click). Two targeted reruns both chose REPICK correctly, so the
canonical -1 did not replicate and is single-run decoding variance, not a stable
tool-removal effect.

## Counts and cost

| Metric | Baseline | Minimal | Delta |
|---|---:|---:|---:|
| check_registration | 12 | 12 | 0 |
| request_reacquisition | 7 | 7 | 0 |
| apply_recovery | 12 | 12 | 0 |
| fallback_recovery | 0 | 0 (absent) | 0 |
| errors / invalid | 0 / 0 | 0 / 0 | 0 / 0 |
| Mean latency | 52.82 s | 46.02 s | -6.80 s (-12.9%) |
| Input tokens | 113,202 | 65,350 | -47,852 (-42.3%) |
| Output tokens | 18,789 | 16,264 | -2,525 (-13.4%) |
| Total tokens | 131,991 | 81,614 | -50,377 (-38.2%) |
| Requests | 54 | 48 | -6 (-11.1%) |

Latency was measured on a shared endpoint with other ablations running; only the
token/request reductions are clean effects.

## Per-case differences

- **free_04 (426 wrong_click) — only decision mismatch.** Check available at
  4.236 mm, inside tolerance. Canonical minimal chose REALIGN without
  reacquiring; baseline reacquired (0.2 mm) and chose REPICK. Two repeats both
  chose REPICK with no reacq and were correct.
- **free_06 (431 wrong_click).** Minimal reacquired once (spread 7.358 mm) where
  baseline did not; same REPICK action/outcome.
- All other 10 cases: same action and placement/body as baseline, including the
  unavailable-check cases (437, 453), where minimal always reacquired once.

## Limitations

- n=12 selected scenes, one canonical run/case; stochastic decoding; the lone
  mismatch did not replicate 2/2.
- Replay + simulated reacquisition (prerecorded clear-marker acquisition); all
  outcomes are prerecorded continuations.
- Latency confounded by shared endpoint.
- Explicit tool removal only; grounding residual and spoken feedback still carry
  drift-correlated signal.
- Inherited inconsistency: `allowed_actions` omits REPICK although the tool
  accepts it; prompt notes near-tolerance noise.

## Artifacts

- `/tmp/webar_agent_ablations/minimal/agent_minimal.py`
- `/tmp/webar_agent_ablations/minimal/episodes.jsonl` (12 rows, 0 errors, 0 invalid)
- `/tmp/webar_agent_ablations/minimal/summary.json`
- `/tmp/webar_agent_ablations/minimal/run.log`
- `/tmp/webar_agent_ablations/minimal/comparison.txt`
- `/tmp/webar_agent_ablations/minimal/compare_minimal.py`
- `/tmp/webar_agent_ablations/minimal/baseline_reference.json`
- `/tmp/webar_agent_ablations/minimal/repeats/free_04_r1.jsonl`, `free_04_r2.jsonl`
- Baseline: `/tmp/webar_agent_spike/free12_clean.jsonl`, `/tmp/webar_agent_spike/free_agent_12.py`
