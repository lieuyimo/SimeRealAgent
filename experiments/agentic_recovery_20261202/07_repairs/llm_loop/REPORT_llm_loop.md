# LLM-in-the-loop repair prototype: live Qwen tool selection

Generated 2026-12-02T00:21:13Z.

Prototype: one live 12-attempt REALIGN episode per seed per run, remote webar4070. No statistical claim. Baseline and deterministic A reuse the already-executed artifacts.

## Run summary

| seed | run | completed | body | first success | attempts used | successes | failed stages | tools / notes |
|---|---|---|---|---|---|---|---|---|
| 424 | baseline | False | False | None | 12 | 0/12 | {'grasp': 2, 'insert': 10} |  |
| 424 | deterministic_A | True | True | 6 | 6 | 5/12 | {'grasp': 2, 'insert': 5} |  |
| 424 | llm | True | True | 6 | 6 | 5/12 | {'grasp': 2, 'insert': 5} | repair_insert -> repair_insert -> repair_insert -> repair_insert -> repair_insert (fallbacks 1) |
| 463 | baseline | False | False | None | 12 | 0/12 | {'grasp': 2, 'insert': 9, 'transport': 1} |  |
| 463 | deterministic_A | True | False | 10 | 10 | 3/12 | {'grasp': 2, 'insert': 7} |  |
| 463 | llm | True | False | 10 | 10 | 3/12 | {'grasp': 2, 'insert': 7} | repair_insert -> repair_insert -> repair_insert -> repair_insert -> repair_insert -> repair_insert -> repair_transport |

## Seed 424 LLM decisions

| trial | failed stage | deterministic A | LLM tool | match | fallback | latency ms | prompt/completion tokens | rationale |
|---|---|---|---|---|---|---|---|---|
| 3 | insert | repair_insert | repair_insert | True | False | 3752.4 | 1573/120 | The failure occurred in the insert stage with a drop/bounce velocity of 0.322 m/s, which is high. The telemetry shows significant slip (103 mm) and sag during i |
| 4 | insert | repair_insert | repair_insert | True | False | 4401.5 | 1587/164 | The failure occurred in the insert stage with high final tilt (88.9 deg) and significant slip (65.9 mm), indicating the tube was not properly seated or released |
| 5 | insert | repair_insert | repair_insert | True | False | 4026.84 | 1612/147 | The failure occurred in the insert stage with a significant drop/bounce (0.309 m/s) and high slip (102.9 mm), indicating the tube was not seated properly or was |
| 7 | insert | repair_insert | repair_insert | True | False | 5870.6 | 1751/148 | The failure occurred in the insert stage with a significant drop/bounce velocity (0.376 m/s) and high tangential forces (36.957 N) indicating a seating or relea |
| 9 | insert | repair_insert | repair_insert | True | True | 13153.89 | 1757/512 | deterministic policy A fallback: JSONDecodeError(finish_reason=length): Unterminated string starting at: line 1 column 80 (char 79) |

- Insert failures: 5; repair_insert chosen: 5; decisions matching deterministic A: 5/5.
- LLM calls=5, prompt_tokens=8280, completion_tokens=1091, client_fallbacks=1, api_errors=1, invalid/fallback decisions=1.

## Seed 463 LLM decisions

| trial | failed stage | deterministic A | LLM tool | match | fallback | latency ms | prompt/completion tokens | rationale |
|---|---|---|---|---|---|---|---|---|
| 3 | insert | repair_insert | repair_insert | True | False | 5601.14 | 1616/118 | The failure occurred in the insert stage with significant slip (47.1 mm) and tilt (16.3 deg), indicating the tube was not seated correctly or was released too h |
| 4 | insert | repair_insert | repair_insert | True | False | 6684.71 | 1637/183 | The failure occurred in the insert stage with significant slip (112.9 mm) and z-sag (97.2 mm), indicating the tube was not properly seated or was dropped during |
| 5 | insert | repair_insert | repair_insert | True | False | 6247.05 | 1666/160 | The failure occurred in the insert stage with a significant drop/bounce (0.433 m/s) and high slip (108 mm), indicating the tube was not seated properly or relea |
| 6 | insert | repair_insert | repair_insert | True | False | 6194.52 | 1685/162 | The failure occurred in the insert stage with a significant drop/bounce (0.548 m/s) and high slip (106.561 mm), indicating the tube was not properly seated or r |
| 7 | insert | repair_insert | repair_insert | True | False | 5735.51 | 1700/131 | The failure occurred in the insert stage with a high drop velocity (0.725 m/s) and significant slip (105.994 mm), indicating the tube was not properly seated or |
| 8 | insert | repair_insert | repair_insert | True | False | 5800.62 | 1724/149 | The failure occurred in the insert stage with a significant drop/bounce (0.528 m/s) and high slip (105 mm), indicating the tube was not seated properly or was r |
| 9 | insert | repair_insert | repair_transport | False | False | 6463.64 | 1733/179 | The failed stage is 'insert', but the physical cues explicitly report 'TRANSPORT_SHEAR_SLIP_BEFORE_INSERT' with significant shear (152.67 N) and slip (8.839 mm) |

- Insert failures: 7; repair_insert chosen: 6; decisions matching deterministic A: 6/7.
- LLM calls=7, prompt_tokens=11761, completion_tokens=1082, client_fallbacks=0, api_errors=0, invalid/fallback decisions=0.

