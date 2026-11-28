# Frozen-Policy Recovery Action Selection on Unseen AutoBio Layouts

- **Unseen layouts (`env_seeds`)**: `[300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311]` (`L = 12` layouts x `3` fault regimes = `36` paired episodes per arm).
- **Zero-overlap verification**: `{'stage_ii_physics_rollouts': [], 'stage_ii_vision_samples': [], 'stage_iii_suites_1_to_3': [], 'pool_24': []}`.
- **Physics engine**: MuJoCo `3.3.0`, budget `B = 12` rollouts, recovery query budget `H = 1`.
- **LLM model (`full_policy`)**: `qwen38` (frozen `SpokenConflictVerifier` from `src/webar_bbo/stage_iii_agent.py`, zero tuning on unseen seeds).
- **Total executed rollouts**: `1728` across `144` episodes.

## 1. Overall Diagnostic & Execution Summary

| Arm | 1st-Action Acc (`correct/reached`) | False Realigns (Non-Drift) | Completion `B=12` | Body-Compliant `B=12` | 1st Succ (capped) | Trial Succ Rate | LLM Calls (FB) | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 12/36 (33.3%) | 24 (24/24, 100.0%) | 28/36 (77.8%) | 13/36 (36.1%) | 5.75 (7.36) | 153/432 (35.4%) | 0 (0) | 3350.46 |
| `fixed_repick` | 12/36 (33.3%) | 0 (0/24, 0.0%) | 22/36 (61.1%) | 7/36 (19.4%) | 5.86 (8.64) | 96/432 (22.2%) | 0 (0) | 2536.21 |
| `simple_rule` | 23/36 (63.9%) | 12 (12/24, 50.0%) | 30/36 (83.3%) | 17/36 (47.2%) | 5.0 (6.33) | 158/432 (36.6%) | 0 (0) | 2932.75 |
| `full_policy` | 30/36 (83.3%) | 5 (5/24, 20.8%) | 30/36 (83.3%) | 20/36 (55.6%) | 4.9 (6.25) | 167/432 (38.7%) | 36 (0) | 3247.36 |

## 2. Per-Regime Breakdown

### Regime `true_drift` (Oracle first recovery action: `REALIGN`)

| Arm | Reached | 1st-Action Acc | Action Hist (`REALIGN/REPICK/REFINE/NONE`) | False Realigns | Completion `B=12` | Body-Compliant `B=12` | Mean 1st Succ (cap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 12/12 | 12/12 (100.0%) | `12/0/0/0` | 0 (drift) | 12/12 (100.0%) | 9/12 (75.0%) | 4.42 (4.42) |
| `fixed_repick` | 12/12 | 0/12 (0.0%) | `0/12/0/0` | 0 (drift) | 2/12 (16.7%) | 0/12 (0.0%) | 6.0 (11.83) |
| `simple_rule` | 12/12 | 11/12 (91.7%) | `11/1/0/0` | 0 (drift) | 11/12 (91.7%) | 9/12 (75.0%) | 4.09 (4.83) |
| `full_policy` | 12/12 | 11/12 (91.7%) | `11/1/0/0` | 0 (drift) | 11/12 (91.7%) | 8/12 (66.7%) | 4.55 (5.25) |

### Regime `wrong_click` (Oracle first recovery action: `REPICK`)

| Arm | Reached | 1st-Action Acc | Action Hist (`REALIGN/REPICK/REFINE/NONE`) | False Realigns | Completion `B=12` | Body-Compliant `B=12` | Mean 1st Succ (cap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 12/12 | 0/12 (0.0%) | `12/0/0/0` | 12 (100.0%) | 9/12 (75.0%) | 2/12 (16.7%) | 5.89 (7.67) |
| `fixed_repick` | 12/12 | 12/12 (100.0%) | `0/12/0/0` | 0 (0.0%) | 12/12 (100.0%) | 6/12 (50.0%) | 4.17 (4.17) |
| `simple_rule` | 12/12 | 12/12 (100.0%) | `0/12/0/0` | 0 (0.0%) | 12/12 (100.0%) | 6/12 (50.0%) | 4.17 (4.17) |
| `full_policy` | 12/12 | 12/12 (100.0%) | `0/12/0/0` | 0 (0.0%) | 12/12 (100.0%) | 12/12 (100.0%) | 3.67 (3.67) |

### Regime `false_alarm` (Oracle first recovery action: `PHYSICAL_REFINE`)

| Arm | Reached | 1st-Action Acc | Action Hist (`REALIGN/REPICK/REFINE/NONE`) | False Realigns | Completion `B=12` | Body-Compliant `B=12` | Mean 1st Succ (cap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 12/12 | 0/12 (0.0%) | `12/0/0/0` | 12 (100.0%) | 7/12 (58.3%) | 2/12 (16.7%) | 7.86 (10.0) |
| `fixed_repick` | 12/12 | 0/12 (0.0%) | `0/12/0/0` | 0 (0.0%) | 8/12 (66.7%) | 1/12 (8.3%) | 8.38 (9.92) |
| `simple_rule` | 12/12 | 0/12 (0.0%) | `12/0/0/0` | 12 (100.0%) | 7/12 (58.3%) | 2/12 (16.7%) | 7.86 (10.0) |
| `full_policy` | 12/12 | 7/12 (58.3%) | `5/0/7/0` | 5 (41.7%) | 7/12 (58.3%) | 0/12 (0.0%) | 7.57 (9.83) |

## 3. Exact Paired Statistical Tests

| Metric | Treatment vs. Comparator | Pairs | Gains / Losses | Net | Exact McNemar `p` | Exact `2^L` Layout Perm `p` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `first_recovery_action_acc` | `full_policy` vs `fixed_realign` | 36 | +19 / -1 | +18 | `4.005e-05` | `0.00097656` |
| `false_realign_episode` | `full_policy` vs `fixed_realign` | 24 | +19 / -0 | +19 | `3.81e-06` | `0.00048828` |
| `completion_rate_12` | `full_policy` vs `fixed_realign` | 36 | +3 / -1 | +2 | `0.625` | `0.625` |
| `body_compliant_rate_12` | `full_policy` vs `fixed_realign` | 36 | +10 / -3 | +7 | `0.0922852` | `0.015625` |
| `first_recovery_action_acc` | `full_policy` vs `fixed_repick` | 36 | +18 / -0 | +18 | `7.63e-06` | `0.00097656` |
| `false_realign_episode` | `full_policy` vs `fixed_repick` | 24 | +0 / -5 | -5 | `0.0625` | `0.0625` |
| `completion_rate_12` | `full_policy` vs `fixed_repick` | 36 | +9 / -1 | +8 | `0.0214844` | `0.0214844` |
| `body_compliant_rate_12` | `full_policy` vs `fixed_repick` | 36 | +14 / -1 | +13 | `0.00097656` | `0.00195312` |
| `first_recovery_action_acc` | `full_policy` vs `simple_rule` | 36 | +8 / -1 | +7 | `0.0390625` | `0.0390625` |
| `false_realign_episode` | `full_policy` vs `simple_rule` | 24 | +7 / -0 | +7 | `0.015625` | `0.015625` |
| `completion_rate_12` | `full_policy` vs `simple_rule` | 36 | +1 / -1 | +0 | `1` | `1` |
| `body_compliant_rate_12` | `full_policy` vs `simple_rule` | 36 | +6 / -3 | +3 | `0.507812` | `0.375` |
| `first_recovery_action_acc` | `simple_rule` vs `fixed_realign` | 36 | +12 / -1 | +11 | `0.00341797` | `0.00097656` |
| `false_realign_episode` | `simple_rule` vs `fixed_realign` | 24 | +12 / -0 | +12 | `0.00048828` | `0.00048828` |
| `completion_rate_12` | `simple_rule` vs `fixed_realign` | 36 | +3 / -1 | +2 | `0.625` | `0.625` |
| `body_compliant_rate_12` | `simple_rule` vs `fixed_realign` | 36 | +5 / -1 | +4 | `0.21875` | `0.21875` |
| `first_recovery_action_acc` | `simple_rule` vs `fixed_repick` | 36 | +11 / -0 | +11 | `0.00097656` | `0.00097656` |
| `false_realign_episode` | `simple_rule` vs `fixed_repick` | 24 | +0 / -12 | -12 | `0.00048828` | `0.00048828` |
| `completion_rate_12` | `simple_rule` vs `fixed_repick` | 36 | +9 / -1 | +8 | `0.0214844` | `0.0078125` |
| `body_compliant_rate_12` | `simple_rule` vs `fixed_repick` | 36 | +11 / -1 | +10 | `0.00634766` | `0.00390625` |

