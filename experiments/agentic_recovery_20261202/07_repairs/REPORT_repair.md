# Prototype repair: live MuJoCo baseline vs stage-conditional bounds

Generated 2026-12-01T23:57:56Z.

All rows are **live MuJoCo 3.3.0** 12-attempt REALIGN episodes. The repair changes only post-recovery 7-D search bounds; the selected action (REALIGN), the decision hook, and the 12-attempt budget are unchanged. This is a **prototype**, not a sweep.

## Runs

| file | host | seed | policy | completed | body-zone | first success | success trials | failed stages | repair events |
|---|---|---|---|---|---|---|---|---|---|
| baseline_424.json | remote_webar4070 | 424 | baseline | False | False | None | 0/12 | {'grasp': 2, 'insert': 10} | 0 |
| repair_424.json | remote_webar4070 | 424 | repair_a_stage | True | True | 6 | 5/12 | {'grasp': 2, 'insert': 5} | 5 |
| baseline_463.json | remote_webar4070 | 463 | baseline | False | False | None | 0/12 | {'grasp': 2, 'insert': 9, 'transport': 1} | 0 |
| repair_463.json | remote_webar4070 | 463 | repair_a_stage | True | False | 10 | 3/12 | {'grasp': 2, 'insert': 7} | 7 |
| local_baseline_424.json | local | 424 | baseline | True | False | 4 | 6/12 | {'grasp': 2, 'insert': 4} | 0 |
| local_baseline_463.json | local | 463 | baseline | False | False | None | 0/12 | {'grasp': 2, 'insert': 9, 'transport': 1} | 0 |

## Per-seed comparison

### seed 424 on local

- available: ['baseline']

### seed 463 on local

- available: ['baseline']

### seed 424 on remote_webar4070

- baseline: completed=False, body=False, first_success=None, stages={'grasp': 2, 'insert': 10}
- repair (repair_a_stage): completed=True, body=True, first_success=6, stages={'grasp': 2, 'insert': 5}, repairs=5
- verdict: REPAIRED

### seed 463 on remote_webar4070

- baseline: completed=False, body=False, first_success=None, stages={'grasp': 2, 'insert': 9, 'transport': 1}
- repair (repair_a_stage): completed=True, body=False, first_success=10, stages={'grasp': 2, 'insert': 7}, repairs=7
- verdict: REPAIRED

