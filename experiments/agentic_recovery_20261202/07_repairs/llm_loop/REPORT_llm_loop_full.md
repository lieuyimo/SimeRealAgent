# LLM-in-the-loop repair prototype (424 TD / 463 TD)

Date: 2026-12-02. One live 12-attempt REALIGN episode per seed per run on
`webar4070`; Qwen3.8-27B (`qwen38`); no repository source changes. Prototype,
one run per condition, no statistical claim. The LLM only diagnoses and chooses
one tool; deterministic code applies fixed bands.

## Result: PASS on both seeds

| seed | run | completed | body | first success | attempts used | successes | failed stages | chosen tools |
|---|---|---|---|---|---|---|---|---|
| 424 | baseline | False | False | — | 12 | 0/12 | grasp 2, insert 10 | — |
| 424 | deterministic A | True | True | 6 | 6 | 5/12 | grasp 2, insert 5 | — |
| 424 | LLM loop | True | True | 6 | 6 | 5/12 | grasp 2, insert 5 | repair_insert x5 |
| 463 | baseline | False | False | — | 12 | 0/12 | grasp 2, insert 9, transport 1 | — |
| 463 | deterministic A | True | False | 10 | 10 | 3/12 | grasp 2, insert 7 | — |
| 463 | LLM loop | True | False | 10 | 10 | 3/12 | grasp 2, insert 7 | repair_insert x6, repair_transport x1 |

## Did the LLM choose the same repair as deterministic A?

- **424: yes.** All five applied decisions were `repair_insert`, with exactly the
  deterministic A bands (`insert_speed [0.02,0.12]`,
  `release_height [0.002,0.010]`). Four responses parsed normally and chose
  `repair_insert`; the fifth hit `max_tokens=512`, the JSON was unterminated, and
  the client fell back to the deterministic `repair_insert`. The resulting trace
  has 0 parameter/stage/cue differences from deterministic A.
- **463: mostly yes, one meaningful difference.** Six of seven decisions chose
  `repair_insert` with deterministic bands. At trial 9 the LLM chose
  `repair_transport` because the observations contained
  `TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=152.67N,trans_slip=8.839mm,trans_herr=7.519mm`.
  Deterministic A would have chosen `repair_insert` for that insert-stage
  failure. The transport repair raised `pre_place_height` lower bound to 0.185;
  later trials sampled ~1.1 mm higher with tiny telemetry differences, but
  completion at trial 10 and body-zone false are unchanged.
- The LLM never chose `repair_lift`, `repair_grasp`, `restore_best`, or `stop`;
  it never chose different insert bands.

## LLM calls, tokens, latency, fallbacks

| seed | decisions | prompt tokens | completion tokens | mean latency | total LLM latency | fallbacks | episode wall |
|---|---|---|---|---|---|---|---|
| 424 | 5 | 8,280 | 1,091 | 6.24 s | ~31.2 s | 1 | 116.99 s |
| 463 | 7 | 11,761 | 1,082 | 6.10 s | ~42.7 s | 0 | 134.53 s |

- 424 fallback: one response hit `max_tokens=512` (`finish_reason=length`),
  JSON unterminated; client fell back to deterministic `repair_insert`. Logged
  as JSON truncation, not API outage; applied tool unchanged.
- 463: no API errors, invalid JSON, invalid tool names, or fallbacks.
- Per-decision latency 424: 3.75, 4.40, 4.03, 5.87, 13.15 s. 463: 5.60, 6.68,
  6.25, 6.19, 5.74, 5.80, 6.46 s.

## Oracle-free LLM input

The payload contained only observed state: trial_index, attempts_remaining,
failed_stage, physical_cues, selected telemetry, failed_params,
best_known_success_params, realign_anchor_mm, active_bounds, available_tools,
previous_tools. No `regime`, `oracle`, `oracle_action`, `decision_evidence`,
`wm_drift`, or stratum key/value. `assert_no_oracle_leak` passed for every
payload; audit of all 12 decision states found no `true_drift`/`wrong_click`/
`false_alarm` strings. The top-level artifact records `regime: true_drift` for
provenance only; it was not sent to the model. Prompt/schema hashes identical
across both runs (`7deb56fe...`, `c93fce22...`). Remote key read from
`/home/yimo/.config/webar-bbo/qwen38.key`; contents never printed/stored.

## Caveats

- One live episode per seed per condition; no statistical claim.
- 424 trace equality is partly because the fallback applied the same insert
  tool; however, all four parsed 424 responses also chose `repair_insert`, so
  the same-choice conclusion is not fallback-only.
- 463 difference is one decision. The transport-slip diagnosis is defensible
  from the cues but did not improve/hurt the primary outcome in this run.
- Body-zone completion remains false for 463, exactly as deterministic A; the
  LLM did not repair body compliance.
- LLM choices are logged as decisions, not ground truth; deterministic code
  always applies fixed bands.
- 424 artifact's `llm_loop_script_sha256` predates the final output-path/state-
  hash-guard patch; 463 uses the final script. Prompt/schema/tool menu/episode
  logic identical; patch only changed output-path resolution and hash logging.

## Artifacts

- `/tmp/webar_repair/llm_loop/llm_repair_424.json`
- `/tmp/webar_repair/llm_loop/llm_repair_463.json`
- `/tmp/webar_repair/llm_loop/raw/llm_repair_424.outcome.json`
- `/tmp/webar_repair/llm_loop/raw/llm_repair_463.outcome.json`
- `/tmp/webar_repair/llm_loop/manifest.json`
- `/tmp/webar_repair/llm_loop/summary_llm_loop.json`
- `/tmp/webar_repair/llm_loop/REPORT_llm_loop.md`
- `/tmp/webar_repair/llm_loop/llm_repair_action.py`, `compare_llm.py`
- Reference: `/tmp/webar_repair/baseline_424.json`, `repair_424.json`,
  `baseline_463.json`, `repair_463.json`
