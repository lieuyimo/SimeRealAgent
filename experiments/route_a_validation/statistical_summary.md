# Route A Statistical Summary (Non-Parametric Tests & 95% Bootstrap CIs)

## 1. Cluttered-Wet 7D (10 Seeds)

- **FULL_noisy vs B1_cold**: 10/10 (100.0%) vs. 0/10 (0.0%) (Fisher p=1.1e-05, MWU pen-obj p=6.4e-05, Wilcoxon p=0.001953, queries MWU p=0.014607)
- **FULL_noisy vs B4_noisy**: 10/10 (100.0%) vs. 4/10 (40.0%) (Fisher p=0.010836, MWU pen-obj p=0.023826, Wilcoxon p=0.009766, queries MWU p=0.000651)
- **FULL_noisy vs B2_noisy**: 10/10 (100.0%) vs. 10/10 (100.0%) (Fisher p=1.0, MWU pen-obj p=0.73373, Wilcoxon p=0.769531, queries MWU p=0.014607)
- **FULL_misleading vs B2_misleading**: 9/10 (90.0%) vs. 0/10 (0.0%) (Fisher p=0.000119, MWU pen-obj p=0.000231, Wilcoxon p=0.003906, queries MWU p=4.6e-05)
- **FULL_misleading vs -PriorRevision**: 9/10 (90.0%) vs. 5/10 (50.0%) (Fisher p=0.140867, MWU pen-obj p=0.026309, Wilcoxon p=0.019531, queries MWU p=0.203925)
- **FULL_misleading vs -StageCredit**: 9/10 (90.0%) vs. 6/10 (60.0%) (Fisher p=0.303406, MWU pen-obj p=0.341048, Wilcoxon p=0.275391, queries MWU p=0.025157)

## 2. Selective Transfer H=0 (10 Seeds)

- **SELECTIVE_SCOPE vs TRANSFER_COLD_START**: 9/10 (90.0%) vs. 1/10 (10.0%) (Fisher p=0.001093, Wilcoxon p=0.007812)
- **SELECTIVE_SCOPE vs TRANSFER_NAIVE_STATIC**: 9/10 (90.0%) vs. 0/10 (0.0%) (Fisher p=0.000119, Wilcoxon p=0.003906)
- **SELECTIVE_SCOPE vs TRANSFER_NAIVE_WITH_REV**: 9/10 (90.0%) vs. 3/10 (30.0%) (Fisher p=0.019767, Wilcoxon p=0.054688)

## 3. Overlapping E_ground Residuals (0% / 10% / 20% / 30% FP/FN)

- **overlap_0pct: DUAL vs FIXED**: 18/20 (90.0%) vs. 13/20 (65.0%) (Fisher p=0.127386, Wilcoxon p=0.025062, queries MWU p=0.502987)
- **overlap_0pct: DUAL vs STATIC**: 18/20 (90.0%) vs. 7/20 (35.0%) (Fisher p=0.000772, Wilcoxon p=0.001507, queries MWU p=3e-06)
- **overlap_10pct: DUAL vs FIXED**: 17/20 (85.0%) vs. 13/20 (65.0%) (Fisher p=0.273343, Wilcoxon p=0.138641, queries MWU p=0.502987)
- **overlap_10pct: DUAL vs STATIC**: 17/20 (85.0%) vs. 7/20 (35.0%) (Fisher p=0.003056, Wilcoxon p=0.002358, queries MWU p=3e-06)
- **overlap_20pct: DUAL vs FIXED**: 18/20 (90.0%) vs. 13/20 (65.0%) (Fisher p=0.127386, Wilcoxon p=0.028402, queries MWU p=0.653936)
- **overlap_20pct: DUAL vs STATIC**: 18/20 (90.0%) vs. 7/20 (35.0%) (Fisher p=0.000772, Wilcoxon p=0.001868, queries MWU p=2e-06)
- **overlap_30pct: DUAL vs FIXED**: 18/20 (90.0%) vs. 13/20 (65.0%) (Fisher p=0.127386, Wilcoxon p=0.028402, queries MWU p=0.502987)
- **overlap_30pct: DUAL vs STATIC**: 18/20 (90.0%) vs. 7/20 (35.0%) (Fisher p=0.000772, Wilcoxon p=0.001868, queries MWU p=3e-06)

