# Recovery Action Selection v2: Overlapping-Residual & Shared-Utterance Benchmark

- **Unseen layouts (`env_seeds`)**: `[300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311]` (`L = 12` layouts x `3` fault regimes = `36` paired episodes per arm).
- **Zero-overlap verification**: `{'stage_ii_physics_rollouts': [], 'stage_ii_vision_samples': [], 'stage_iii_suites_1_to_3': [], 'pool_24': []}`.
- **Post-recovery mechanics**: `equalized_canonical` (matched search updates across all 5 arms; raw LLM shaping logged separately).
- **Physics engine**: MuJoCo `3.3.0`, budget `B = 12` rollouts, recovery query budget `H = 1`.
- **LLM model (`full_policy`)**: `qwen38` (frozen `SpokenConflictVerifier` from `src/webar_bbo/stage_iii_agent.py`, zero tuning on unseen seeds).
- **Total executed rollouts**: `2160` across `180` episodes.

## 1. Programmatic Anti-Shortcut Verification (`single_cue_ceilings`)

| Cue Predictor | Evaluated Ceiling | Canonical 36-Ep Ceiling | Strictly Uniform Verified |
| :--- | :---: | :---: | :---: |
| `residual_only` | `12/36` (33.3%) | `12/36 (33.3%)` | `True` |
| `utterance_only` | `12/36` (33.3%) | `12/36 (33.3%)` | `True` |
| `residual_and_utterance_joint` | `12/36` (33.3%) | `12/36 (33.3%)` | `True` |

- **Conditional distribution `P(regime | residual_mm)`**: `{'1.6': {'true_drift': 0.333333, 'wrong_click': 0.333333, 'false_alarm': 0.333333}, '4.2': {'true_drift': 0.333333, 'wrong_click': 0.333333, 'false_alarm': 0.333333}}` (max abs deviation from uniform = `0.0`).
- **Even-seed shared utterance (`1.6 mm`)**: "The transfer failed. Check whether the camera registration drifted or whether the grasp or transfer parameters need adjustment."
- **Odd-seed shared utterance (`4.2 mm`)**: "The overlay looks slightly off and the transfer failed; verify whether recalibration is needed or whether we should adjust grasp or clearance parameters instead."

## 2. Overall Diagnostic & Execution Summary (All `36` Episodes/Arm)

| Arm | 1st-Action Acc (`correct/reached`) | False Realigns (Non-Drift) | Completion `B=12` | Body-Compliant `B=12` | 1st Succ (capped) | Trial Succ Rate | LLM Calls (FB) | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 12/36 (33.3%) | 24 (24/24, 100.0%) | 26/36 (72.2%) | 13/36 (36.1%) | 5.5 (7.58) | 144/432 (33.3%) | 0 (0) | 3062.64 |
| `fixed_repick` | 12/36 (33.3%) | 0 (0/24, 0.0%) | 22/36 (61.1%) | 7/36 (19.4%) | 5.86 (8.64) | 96/432 (22.2%) | 0 (0) | 2373.03 |
| `simple_rule` | 27/36 (75.0%) | 6 (6/24, 25.0%) | 31/36 (86.1%) | 17/36 (47.2%) | 4.87 (6.0) | 160/432 (37.0%) | 0 (0) | 2938.98 |
| `stage_gated_rule` | 31/36 (86.1%) | 2 (2/24, 8.3%) | 31/36 (86.1%) | 16/36 (44.4%) | 5.13 (6.22) | 157/432 (36.3%) | 0 (0) | 2927.52 |
| `full_policy` | 22/36 (61.1%) | 13 (13/24, 54.2%) | 28/36 (77.8%) | 13/36 (36.1%) | 5.5 (7.17) | 154/432 (35.6%) | 36 (0) | 3149.87 |

## 3. `barrier_reached` Uncontaminated Subset (`31` Episodes/Arm)

- **`false_alarm` pre-recovery breakdown**: `barrier_reached = 7/12` (`seeds = [300, 303, 305, 306, 307, 310, 311]`), `pre_grasp_approach_z_err_high = 5/12` (`seeds = [301, 302, 304, 308, 309]`), `other_pre_grasp = 0` (`arm_invariant = True`).

| Arm | 1st-Action Acc (`correct/reached`) | False Realigns (Non-Drift) | Completion `B=12` | Body-Compliant `B=12` | 1st Succ (capped) | Trial Succ Rate | LLM Calls (FB) | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 12/31 (38.7%) | 19 (19/19, 100.0%) | 26/31 (83.9%) | 13/31 (41.9%) | 5.5 (6.71) | 144/372 (38.7%) | 0 (0) | 2845.84 |
| `fixed_repick` | 12/31 (38.7%) | 0 (0/19, 0.0%) | 21/31 (67.7%) | 7/31 (22.6%) | 5.62 (8.0) | 94/372 (25.3%) | 0 (0) | 2151.78 |
| `simple_rule` | 27/31 (87.1%) | 4 (4/19, 21.1%) | 30/31 (96.8%) | 17/31 (54.8%) | 4.67 (4.94) | 158/372 (42.5%) | 0 (0) | 2719.05 |
| `stage_gated_rule` | 31/31 (100.0%) | 0 (0/19, 0.0%) | 30/31 (96.8%) | 16/31 (51.6%) | 4.93 (5.19) | 155/372 (41.7%) | 0 (0) | 2708.64 |
| `full_policy` | 22/31 (71.0%) | 8 (8/19, 42.1%) | 28/31 (90.3%) | 13/31 (41.9%) | 5.5 (6.23) | 154/372 (41.4%) | 31 (0) | 2923.4 |

### `false_alarm` Split: `barrier_reached` vs. Pre-Grasp `APPROACH_Z_ERR_HIGH`

| Subset | Arm | 1st-Action Acc | Action Hist (`REALIGN/REPICK/REFINE/NONE`) | False Realigns | Completion `B=12` | Body-Compliant `B=12` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `barrier_reached` | `fixed_realign` | 0/7 (0.0%) | `7/0/0/0` | 7 (100.0%) | 5/7 (71.4%) | 2/7 (28.6%) |
| `barrier_reached` | `fixed_repick` | 0/7 (0.0%) | `0/7/0/0` | 0 (0.0%) | 7/7 (100.0%) | 1/7 (14.3%) |
| `barrier_reached` | `simple_rule` | 3/7 (42.9%) | `4/0/3/0` | 4 (57.1%) | 6/7 (85.7%) | 2/7 (28.6%) |
| `barrier_reached` | `stage_gated_rule` | 7/7 (100.0%) | `0/0/7/0` | 0 (0.0%) | 6/7 (85.7%) | 1/7 (14.3%) |
| `barrier_reached` | `full_policy` | 7/7 (100.0%) | `0/0/7/0` | 0 (0.0%) | 6/7 (85.7%) | 1/7 (14.3%) |
| `pre_grasp_contaminated` | `fixed_realign` | 0/5 (0.0%) | `5/0/0/0` | 5 (100.0%) | 0/5 (0.0%) | 0/5 (0.0%) |
| `pre_grasp_contaminated` | `fixed_repick` | 0/5 (0.0%) | `0/5/0/0` | 0 (0.0%) | 1/5 (20.0%) | 0/5 (0.0%) |
| `pre_grasp_contaminated` | `simple_rule` | 0/5 (0.0%) | `2/3/0/0` | 2 (40.0%) | 1/5 (20.0%) | 0/5 (0.0%) |
| `pre_grasp_contaminated` | `stage_gated_rule` | 0/5 (0.0%) | `2/3/0/0` | 2 (40.0%) | 1/5 (20.0%) | 0/5 (0.0%) |
| `pre_grasp_contaminated` | `full_policy` | 0/5 (0.0%) | `5/0/0/0` | 5 (100.0%) | 0/5 (0.0%) | 0/5 (0.0%) |

## 4. Per-Regime Breakdown

### Regime `true_drift` (Oracle first recovery action: `REALIGN`)

| Arm | Reached | 1st-Action Acc | Action Hist (`REALIGN/REPICK/REFINE/NONE`) | False Realigns | Completion `B=12` | Body-Compliant `B=12` | Mean 1st Succ (cap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 12/12 | 12/12 (100.0%) | `12/0/0/0` | 0 (drift) | 12/12 (100.0%) | 9/12 (75.0%) | 4.42 (4.42) |
| `fixed_repick` | 12/12 | 0/12 (0.0%) | `0/12/0/0` | 0 (drift) | 2/12 (16.7%) | 0/12 (0.0%) | 6.0 (11.83) |
| `simple_rule` | 12/12 | 12/12 (100.0%) | `12/0/0/0` | 0 (drift) | 12/12 (100.0%) | 9/12 (75.0%) | 4.42 (4.42) |
| `stage_gated_rule` | 12/12 | 12/12 (100.0%) | `12/0/0/0` | 0 (drift) | 12/12 (100.0%) | 9/12 (75.0%) | 4.42 (4.42) |
| `full_policy` | 12/12 | 12/12 (100.0%) | `12/0/0/0` | 0 (drift) | 12/12 (100.0%) | 9/12 (75.0%) | 4.42 (4.42) |

### Regime `wrong_click` (Oracle first recovery action: `REPICK`)

| Arm | Reached | 1st-Action Acc | Action Hist (`REALIGN/REPICK/REFINE/NONE`) | False Realigns | Completion `B=12` | Body-Compliant `B=12` | Mean 1st Succ (cap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 12/12 | 0/12 (0.0%) | `12/0/0/0` | 12 (100.0%) | 9/12 (75.0%) | 2/12 (16.7%) | 5.89 (7.67) |
| `fixed_repick` | 12/12 | 12/12 (100.0%) | `0/12/0/0` | 0 (0.0%) | 12/12 (100.0%) | 6/12 (50.0%) | 4.17 (4.17) |
| `simple_rule` | 12/12 | 12/12 (100.0%) | `0/12/0/0` | 0 (0.0%) | 12/12 (100.0%) | 6/12 (50.0%) | 4.17 (4.17) |
| `stage_gated_rule` | 12/12 | 12/12 (100.0%) | `0/12/0/0` | 0 (0.0%) | 12/12 (100.0%) | 6/12 (50.0%) | 4.17 (4.17) |
| `full_policy` | 12/12 | 3/12 (25.0%) | `8/3/1/0` | 8 (66.7%) | 10/12 (83.3%) | 3/12 (25.0%) | 5.6 (6.83) |

### Regime `false_alarm` (Oracle first recovery action: `PHYSICAL_REFINE`)

| Arm | Reached | 1st-Action Acc | Action Hist (`REALIGN/REPICK/REFINE/NONE`) | False Realigns | Completion `B=12` | Body-Compliant `B=12` | Mean 1st Succ (cap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 12/12 | 0/12 (0.0%) | `12/0/0/0` | 12 (100.0%) | 5/12 (41.7%) | 2/12 (16.7%) | 7.4 (10.67) |
| `fixed_repick` | 12/12 | 0/12 (0.0%) | `0/12/0/0` | 0 (0.0%) | 8/12 (66.7%) | 1/12 (8.3%) | 8.38 (9.92) |
| `simple_rule` | 12/12 | 3/12 (25.0%) | `6/3/3/0` | 6 (50.0%) | 7/12 (58.3%) | 2/12 (16.7%) | 6.86 (9.42) |
| `stage_gated_rule` | 12/12 | 7/12 (58.3%) | `2/3/7/0` | 2 (16.7%) | 7/12 (58.3%) | 1/12 (8.3%) | 8.0 (10.08) |
| `full_policy` | 12/12 | 7/12 (58.3%) | `5/0/7/0` | 5 (41.7%) | 6/12 (50.0%) | 1/12 (8.3%) | 7.5 (10.25) |

## 5. Breakdown by Overlapping Residual & Shared-Utterance Condition

### Condition `even_1p6mm`

| Arm | 1st-Action Acc (`correct/reached`) | False Realigns (Non-Drift) | Completion `B=12` | Body-Compliant `B=12` | 1st Succ (capped) | Trial Succ Rate | LLM Calls (FB) | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 6/18 (33.3%) | 12 (12/12, 100.0%) | 13/18 (72.2%) | 5/18 (27.8%) | 4.85 (7.11) | 78/216 (36.1%) | 0 (0) | 1471.37 |
| `fixed_repick` | 6/18 (33.3%) | 0 (0/12, 0.0%) | 12/18 (66.7%) | 5/18 (27.8%) | 5.75 (8.17) | 58/216 (26.9%) | 0 (0) | 1181.29 |
| `simple_rule` | 15/18 (83.3%) | 0 (0/12, 0.0%) | 16/18 (88.9%) | 8/18 (44.4%) | 4.12 (5.11) | 94/216 (43.5%) | 0 (0) | 1436.49 |
| `stage_gated_rule` | 15/18 (83.3%) | 0 (0/12, 0.0%) | 16/18 (88.9%) | 8/18 (44.4%) | 4.12 (5.11) | 94/216 (43.5%) | 0 (0) | 1433.85 |
| `full_policy` | 12/18 (66.7%) | 6 (6/12, 50.0%) | 15/18 (83.3%) | 6/18 (33.3%) | 4.4 (5.83) | 91/216 (42.1%) | 18 (0) | 1543.95 |

### Condition `odd_4p2mm`

| Arm | 1st-Action Acc (`correct/reached`) | False Realigns (Non-Drift) | Completion `B=12` | Body-Compliant `B=12` | 1st Succ (capped) | Trial Succ Rate | LLM Calls (FB) | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 6/18 (33.3%) | 12 (12/12, 100.0%) | 13/18 (72.2%) | 8/18 (44.4%) | 6.15 (8.06) | 66/216 (30.6%) | 0 (0) | 1591.27 |
| `fixed_repick` | 6/18 (33.3%) | 0 (0/12, 0.0%) | 10/18 (55.6%) | 2/18 (11.1%) | 6.0 (9.11) | 38/216 (17.6%) | 0 (0) | 1191.74 |
| `simple_rule` | 12/18 (66.7%) | 6 (6/12, 50.0%) | 15/18 (83.3%) | 9/18 (50.0%) | 5.67 (6.89) | 66/216 (30.6%) | 0 (0) | 1502.49 |
| `stage_gated_rule` | 16/18 (88.9%) | 2 (2/12, 16.7%) | 15/18 (83.3%) | 8/18 (44.4%) | 6.2 (7.33) | 63/216 (29.2%) | 0 (0) | 1493.67 |
| `full_policy` | 10/18 (55.6%) | 7 (7/12, 58.3%) | 13/18 (72.2%) | 7/18 (38.9%) | 6.77 (8.5) | 63/216 (29.2%) | 18 (0) | 1605.92 |

## 6. Exact Paired Statistical Tests (Overall)

| Metric | Treatment vs. Comparator | Pairs | Gains / Losses | Net | Exact McNemar `p` | Exact `2^L` Layout Perm `p` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `first_recovery_action_acc` | `full_policy` vs `fixed_realign` | 36 | +10 / -0 | +10 | `0.00195312` | `0.015625` |
| `false_realign_episode` | `full_policy` vs `fixed_realign` | 24 | +11 / -0 | +11 | `0.00097656` | `0.015625` |
| `completion_rate_12` | `full_policy` vs `fixed_realign` | 36 | +2 / -0 | +2 | `0.5` | `1` |
| `body_compliant_rate_12` | `full_policy` vs `fixed_realign` | 36 | +2 / -2 | +0 | `1` | `1` |
| `first_recovery_action_acc` | `full_policy` vs `fixed_repick` | 36 | +19 / -9 | +10 | `0.0871586` | `0.015625` |
| `false_realign_episode` | `full_policy` vs `fixed_repick` | 24 | +0 / -13 | -13 | `0.00024414` | `0.0078125` |
| `completion_rate_12` | `full_policy` vs `fixed_repick` | 36 | +10 / -4 | +6 | `0.179565` | `0.03125` |
| `body_compliant_rate_12` | `full_policy` vs `fixed_repick` | 36 | +11 / -5 | +6 | `0.210114` | `0.109375` |
| `first_recovery_action_acc` | `full_policy` vs `simple_rule` | 36 | +4 / -9 | -5 | `0.266846` | `0.0625` |
| `false_realign_episode` | `full_policy` vs `simple_rule` | 24 | +4 / -11 | -7 | `0.118469` | `0.125` |
| `completion_rate_12` | `full_policy` vs `simple_rule` | 36 | +0 / -3 | -3 | `0.25` | `0.25` |
| `body_compliant_rate_12` | `full_policy` vs `simple_rule` | 36 | +2 / -6 | -4 | `0.289062` | `0.3125` |
| `first_recovery_action_acc` | `full_policy` vs `stage_gated_rule` | 36 | +0 / -9 | -9 | `0.00390625` | `0.00390625` |
| `false_realign_episode` | `full_policy` vs `stage_gated_rule` | 24 | +0 / -11 | -11 | `0.00097656` | `0.0078125` |
| `completion_rate_12` | `full_policy` vs `stage_gated_rule` | 36 | +0 / -3 | -3 | `0.25` | `0.25` |
| `body_compliant_rate_12` | `full_policy` vs `stage_gated_rule` | 36 | +1 / -4 | -3 | `0.375` | `0.375` |
| `first_recovery_action_acc` | `stage_gated_rule` vs `fixed_realign` | 36 | +19 / -0 | +19 | `3.81e-06` | `0.00048828` |
| `false_realign_episode` | `stage_gated_rule` vs `fixed_realign` | 24 | +22 / -0 | +22 | `4.8e-07` | `0.00048828` |
| `completion_rate_12` | `stage_gated_rule` vs `fixed_realign` | 36 | +5 / -0 | +5 | `0.0625` | `0.125` |
| `body_compliant_rate_12` | `stage_gated_rule` vs `fixed_realign` | 36 | +6 / -3 | +3 | `0.507812` | `0.53125` |
| `first_recovery_action_acc` | `stage_gated_rule` vs `fixed_repick` | 36 | +19 / -0 | +19 | `3.81e-06` | `0.00048828` |
| `false_realign_episode` | `stage_gated_rule` vs `fixed_repick` | 24 | +0 / -2 | -2 | `0.5` | `0.5` |
| `completion_rate_12` | `stage_gated_rule` vs `fixed_repick` | 36 | +10 / -1 | +9 | `0.0117188` | `0.00390625` |
| `body_compliant_rate_12` | `stage_gated_rule` vs `fixed_repick` | 36 | +10 / -1 | +9 | `0.0117188` | `0.0078125` |
| `first_recovery_action_acc` | `stage_gated_rule` vs `simple_rule` | 36 | +4 / -0 | +4 | `0.125` | `0.125` |
| `false_realign_episode` | `stage_gated_rule` vs `simple_rule` | 24 | +4 / -0 | +4 | `0.125` | `0.125` |
| `completion_rate_12` | `stage_gated_rule` vs `simple_rule` | 36 | +0 / -0 | +0 | `1` | `1` |
| `body_compliant_rate_12` | `stage_gated_rule` vs `simple_rule` | 36 | +1 / -2 | -1 | `1` | `1` |
| `first_recovery_action_acc` | `simple_rule` vs `fixed_realign` | 36 | +15 / -0 | +15 | `6.104e-05` | `0.00048828` |
| `false_realign_episode` | `simple_rule` vs `fixed_realign` | 24 | +18 / -0 | +18 | `7.63e-06` | `0.00048828` |
| `completion_rate_12` | `simple_rule` vs `fixed_realign` | 36 | +5 / -0 | +5 | `0.0625` | `0.125` |
| `body_compliant_rate_12` | `simple_rule` vs `fixed_realign` | 36 | +5 / -1 | +4 | `0.21875` | `0.21875` |
| `first_recovery_action_acc` | `simple_rule` vs `fixed_repick` | 36 | +15 / -0 | +15 | `6.104e-05` | `0.00048828` |
| `false_realign_episode` | `simple_rule` vs `fixed_repick` | 24 | +0 / -6 | -6 | `0.03125` | `0.03125` |
| `completion_rate_12` | `simple_rule` vs `fixed_repick` | 36 | +10 / -1 | +9 | `0.0117188` | `0.00390625` |
| `body_compliant_rate_12` | `simple_rule` vs `fixed_repick` | 36 | +11 / -1 | +10 | `0.00634766` | `0.0078125` |

## 7. Exact Paired Statistical Tests (`barrier_reached` Subset)

| Metric | Treatment vs. Comparator | Pairs | Gains / Losses | Net | Exact McNemar `p` | Exact `2^L` Layout Perm `p` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `first_recovery_action_acc` | `full_policy` vs `fixed_realign` | 31 | +10 / -0 | +10 | `0.00195312` | `0.015625` |
| `false_realign_episode` | `full_policy` vs `fixed_realign` | 19 | +11 / -0 | +11 | `0.00097656` | `0.015625` |
| `completion_rate_12` | `full_policy` vs `fixed_realign` | 31 | +2 / -0 | +2 | `0.5` | `1` |
| `body_compliant_rate_12` | `full_policy` vs `fixed_realign` | 31 | +2 / -2 | +0 | `1` | `1` |
| `first_recovery_action_acc` | `full_policy` vs `fixed_repick` | 31 | +19 / -9 | +10 | `0.0871586` | `0.015625` |
| `false_realign_episode` | `full_policy` vs `fixed_repick` | 19 | +0 / -8 | -8 | `0.0078125` | `0.0078125` |
| `completion_rate_12` | `full_policy` vs `fixed_repick` | 31 | +10 / -3 | +7 | `0.0922852` | `0.015625` |
| `body_compliant_rate_12` | `full_policy` vs `fixed_repick` | 31 | +11 / -5 | +6 | `0.210114` | `0.109375` |
| `first_recovery_action_acc` | `full_policy` vs `simple_rule` | 31 | +4 / -9 | -5 | `0.266846` | `0.0625` |
| `false_realign_episode` | `full_policy` vs `simple_rule` | 19 | +4 / -8 | -4 | `0.387695` | `0.21875` |
| `completion_rate_12` | `full_policy` vs `simple_rule` | 31 | +0 / -2 | -2 | `0.5` | `0.5` |
| `body_compliant_rate_12` | `full_policy` vs `simple_rule` | 31 | +2 / -6 | -4 | `0.289062` | `0.3125` |
| `first_recovery_action_acc` | `full_policy` vs `stage_gated_rule` | 31 | +0 / -9 | -9 | `0.00390625` | `0.00390625` |
| `false_realign_episode` | `full_policy` vs `stage_gated_rule` | 19 | +0 / -8 | -8 | `0.0078125` | `0.0078125` |
| `completion_rate_12` | `full_policy` vs `stage_gated_rule` | 31 | +0 / -2 | -2 | `0.5` | `0.5` |
| `body_compliant_rate_12` | `full_policy` vs `stage_gated_rule` | 31 | +1 / -4 | -3 | `0.375` | `0.375` |
| `first_recovery_action_acc` | `stage_gated_rule` vs `fixed_realign` | 31 | +19 / -0 | +19 | `3.81e-06` | `0.00048828` |
| `false_realign_episode` | `stage_gated_rule` vs `fixed_realign` | 19 | +19 / -0 | +19 | `3.81e-06` | `0.00048828` |
| `completion_rate_12` | `stage_gated_rule` vs `fixed_realign` | 31 | +4 / -0 | +4 | `0.125` | `0.25` |
| `body_compliant_rate_12` | `stage_gated_rule` vs `fixed_realign` | 31 | +6 / -3 | +3 | `0.507812` | `0.53125` |
| `first_recovery_action_acc` | `stage_gated_rule` vs `fixed_repick` | 31 | +19 / -0 | +19 | `3.81e-06` | `0.00048828` |
| `false_realign_episode` | `stage_gated_rule` vs `fixed_repick` | 19 | +0 / -0 | +0 | `1` | `1` |
| `completion_rate_12` | `stage_gated_rule` vs `fixed_repick` | 31 | +10 / -1 | +9 | `0.0117188` | `0.00390625` |
| `body_compliant_rate_12` | `stage_gated_rule` vs `fixed_repick` | 31 | +10 / -1 | +9 | `0.0117188` | `0.0078125` |
| `first_recovery_action_acc` | `stage_gated_rule` vs `simple_rule` | 31 | +4 / -0 | +4 | `0.125` | `0.125` |
| `false_realign_episode` | `stage_gated_rule` vs `simple_rule` | 19 | +4 / -0 | +4 | `0.125` | `0.125` |
| `completion_rate_12` | `stage_gated_rule` vs `simple_rule` | 31 | +0 / -0 | +0 | `1` | `1` |
| `body_compliant_rate_12` | `stage_gated_rule` vs `simple_rule` | 31 | +1 / -2 | -1 | `1` | `1` |
| `first_recovery_action_acc` | `simple_rule` vs `fixed_realign` | 31 | +15 / -0 | +15 | `6.104e-05` | `0.00048828` |
| `false_realign_episode` | `simple_rule` vs `fixed_realign` | 19 | +15 / -0 | +15 | `6.104e-05` | `0.00048828` |
| `completion_rate_12` | `simple_rule` vs `fixed_realign` | 31 | +4 / -0 | +4 | `0.125` | `0.25` |
| `body_compliant_rate_12` | `simple_rule` vs `fixed_realign` | 31 | +5 / -1 | +4 | `0.21875` | `0.21875` |
| `first_recovery_action_acc` | `simple_rule` vs `fixed_repick` | 31 | +15 / -0 | +15 | `6.104e-05` | `0.00048828` |
| `false_realign_episode` | `simple_rule` vs `fixed_repick` | 19 | +0 / -4 | -4 | `0.125` | `0.125` |
| `completion_rate_12` | `simple_rule` vs `fixed_repick` | 31 | +10 / -1 | +9 | `0.0117188` | `0.00390625` |
| `body_compliant_rate_12` | `simple_rule` vs `fixed_repick` | 31 | +11 / -1 | +10 | `0.00634766` | `0.0078125` |

