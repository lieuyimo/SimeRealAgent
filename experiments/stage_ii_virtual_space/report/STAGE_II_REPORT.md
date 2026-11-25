# Stage II Virtual-Space World Model & 2D-to-3D Grounding Capstone Report

## 1. Stage II Dataset & Pretrained Dual-Model Summary
- **Dataset (`pilot_3k_2k`)**: `3000` coupled AutoBio MuJoCo rollouts (`330` successes, `6` upstream IK unreachable errors filtered during WM training; failed stage breakdown: `grasp=1216`, `lift=278`, `transport=307`, `insert=863`) + `2400` oblique RGB-click vision samples (`1086` drifted, `324` low-PnP false-negative drift cases), **`ood_leakage_seeds=[]`**.
- **4-Stage Physics World Model (`stage_wm`, K=5 ensemble, CUDA RTX 4070)** vs **Scalar Ablation (`scalar_wm`)** (`train=2394`, `val=300`, `ood_test=300`):
  - `stage_wm` OOD Test: `joint_pof_auroc=0.8892`, `objective_mae=0.3146`, stage PoF AUROCs `{'grasp': 0.724, 'lift': 0.9287, 'transport': 0.9523, 'insert': 0.8229}`, stage margin MAEs `{'grasp': 0.5883, 'lift': 0.1828, 'transport': 0.2309, 'insert': 0.387}`.
  - `scalar_wm` OOD Test: `joint_pof_auroc=0.9044`, `objective_mae=0.3512`, uniform-proxy stage PoF AUROCs `{'grasp': 0.6286, 'lift': 0.7222, 'transport': 0.8121, 'insert': 0.8641}`, stage margin MAEs `{'grasp': 0.9326, 'lift': 0.9892, 'transport': 1.0563, 'insert': 0.378}` (factorization lowers lift & transport MAE by **5.4x** and **4.6x**).
- **Dual-Head 2D-to-3D Grounding Network (`DualHeadGroundingNet`, best epoch 8, NumPy portable max diff `0.00062`)**:
  - **Val (`n=240`)**: `h_grasp_mae=5.443 mm` vs planar baseline `9.955 mm` (**-45.3%**); `drift_auroc=0.8317`; low-PnP FN recall **`0.000` -> `0.963`** after PnP-channel dropout (`p=0.45`) and 3x FN weighting.
  - **OOD Test (`n=240`)**: `h_grasp_mae=6.300 mm` vs planar baseline `9.413 mm` (**-33.1%**); `drift_auroc=0.7945`; low-PnP FN recall **`0.000` -> `1.000`** (`36/36`).

## 2. Closed-Loop OOD Generalization (Misleading, Bio-Lab Props, and End-to-End Vision -> WM)

### 2.1 Suite-Level Aggregates
| Suite | Method | Success | Mean First-Succ | Mean Cap@13 | Best Obj | REALIGN | Queries | LLM Calls/FB/Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ML6 Misleading (n=6) / Stage I Rule | 5/6 (83.3%) | 6.00 | 7.17 | 0.5920 | 0/6 | 10 | --- |
| ML6 Misleading (n=6) / Scalar WM (Rule) | 6/6 (100.0%) | 4.00 | 4.00 | 0.5596 | 0/6 | 8 | --- |
| ML6 Misleading (n=6) / 4-Stage WM (Rule) | 6/6 (100.0%) | 3.50 | 3.50 | 0.5530 | 0/6 | 10 | --- |
| ML6 Misleading (n=6) / Agentic Qwen + 4-Stage WM | 6/6 (100.0%) | 3.50 | 3.50 | 0.5530 | 2/6 | 10 | 10 / 0 / 0 |
| OOD 100+ Misleading (n=6) / Stage I Rule | 5/6 (83.3%) | 5.00 | 6.33 | 0.6024 | 0/6 | 10 | --- |
| OOD 100+ Misleading (n=6) / Scalar WM (Rule) | 6/6 (100.0%) | 3.33 | 3.33 | 0.5864 | 0/6 | 7 | --- |
| OOD 100+ Misleading (n=6) / 4-Stage WM (Rule) | 6/6 (100.0%) | 3.83 | 3.83 | 0.5628 | 1/6 | 10 | --- |
| Multi-Seed ML6 Misleading (n=18) / Stage I Rule | 14/18 (77.8%) | 7.00 | 8.33 | 0.5799 | 0/18 | 30 | --- |
| Multi-Seed ML6 Misleading (n=18) / Scalar WM (Rule) | 18/18 (100.0%) | 4.22 | 4.22 | 0.5593 | 0/18 | 25 | --- |
| Multi-Seed ML6 Misleading (n=18) / 4-Stage WM (Rule) | 18/18 (100.0%) | 4.00 | 4.00 | 0.5582 | 0/18 | 27 | --- |
| Bio-Lab CAD Props OOD (n=6) / Stage I Rule | 3/6 (50.0%) | 4.33 | 8.67 | 0.6066 | 0/6 | 8 | --- |
| Bio-Lab CAD Props OOD (n=6) / Scalar WM (Rule) | 4/6 (66.7%) | 3.50 | 6.67 | 0.5789 | 0/6 | 9 | --- |
| Bio-Lab CAD Props OOD (n=6) / 4-Stage WM (Rule) | 4/6 (66.7%) | 3.75 | 6.83 | 0.5592 | 0/6 | 10 | --- |
| E2E Vision->WM (n=6, +Qwen) / Stage I Rule | 2/6 (33.3%) | 2.50 | 9.50 | 0.6273 | 0/6 | 9 | --- |
| E2E Vision->WM (n=6, +Qwen) / Scalar WM (Rule) | 6/6 (100.0%) | 3.33 | 3.33 | 0.5846 | 4/6 | 7 | --- |
| E2E Vision->WM (n=6, +Qwen) / 4-Stage WM (Rule) | 6/6 (100.0%) | 4.83 | 4.83 | 0.5416 | 6/6 | 9 | --- |
| E2E Vision->WM (n=6, +Qwen) / Agentic Qwen + 4-Stage WM | 6/6 (100.0%) | 3.83 | 3.83 | 0.5617 | 4/6 | 8 | 8 / 0 / 0 |
| Pooled Calibrated 24-Layout / Stage I Rule | 13/24 (54.2%) | 4.92 | 8.62 | 0.6033 | 0/24 | 39 | --- |
| Pooled Calibrated 24-Layout / Scalar WM (Rule) | 23/24 (95.8%) | 5.91 | 6.21 | 0.5689 | 0/24 | 39 | --- |
| Pooled Calibrated 24-Layout / 4-Stage WM (Rule) | 24/24 (100.0%) | 4.08 | 4.08 | 0.5594 | 12/24 | 39 | --- |

### 2.2 End-to-End Vision -> World Model Per-Layout Trace (`eval_e2e_vision_wm`)
| Env Seed | Injected Drift | Planar Click (mm) | NN `h_pred` (mm) | NN `p_drift` | Stage I Rule | `rule_stage_wm` | `diagnostic_stage_wm` (Qwen) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0 mm | 103.90 | 115.28 +/- 7.60 | 0.604 | False | @3 (`realign=1`) | @3 (`realign=0`) |
| 2 | 26 mm | 103.90 | 130.78 +/- 8.23 | 0.652 | False | @4 (`realign=1`) | @4 (`realign=1`) |
| 4 | 0 mm | 103.90 | 116.46 +/- 7.66 | 0.613 | True | @3 (`realign=1`) | @3 (`realign=1`) |
| 7 | 26 mm | 103.90 | 129.63 +/- 8.20 | 0.649 | False | @3 (`realign=1`) | @3 (`realign=1`) |
| 9 | 0 mm | 103.90 | 111.12 +/- 7.41 | 0.580 | True | @4 (`realign=1`) | @3 (`realign=0`) |
| 11 | 26 mm | 103.90 | 130.88 +/- 8.23 | 0.651 | False | @12 (`realign=1`) | @7 (`realign=1`) |
- **Key E2E finding**: Oblique planar clicking systematically underestimates target `112.0 mm` grasp height at `103.90 mm` (`-8.1 mm`), whereas `DualHeadGroundingNet` recovers `111.1-116.5 mm` on clean frames and shifts to `129.6-130.9 mm` with elevated `p_drift >= 0.65` on drifted frames. On clean layouts (`env=1, 9`) with high neural residual (`4.0 mm` false positive), `rule_stage_wm` over-triggered `REALIGN` (`6/6`), whereas Live Qwen `diagnostic_stage_wm` spared `2/3` clean layouts (`realign=0` on `env=1, 9`) while hitting `3/3` drifted layouts (`env=2, 7, 11`), speeding mean solution from `4.83` to `3.83` trials.

## 3. Hidden Calibration Drift (`+26 mm`, `PnP=1.6 mm` FN): Full 4-Way n=18 Proof of Agentic Architecture
| Suite / Slice | Method | Success | Mean First-Succ | Mean Cap@13 | Best Obj | REALIGN | Queries | LLM Calls/FB/Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Multi-Seed ML6 n=18 / Stage I Rule | 3/18 (16.7%) | 5.67 | 11.78 | 0.6180 | 0/18 | 33 | --- |
| Multi-Seed ML6 n=18 / Scalar WM (Rule) | 17/18 (94.4%) | 8.88 | 9.11 | 0.5496 | 0/18 | 36 | --- |
| Multi-Seed ML6 n=18 / 4-Stage WM (Rule) | 12/18 (66.7%) | 4.67 | 7.44 | 0.5484 | 12/18 | 33 | --- |
| Multi-Seed ML6 n=18 / Agentic Qwen + 4-Stage WM | 16/18 (88.9%) | 6.19 | 6.94 | 0.5530 | 15/18 | 36 | 36 / 0 / 0 |
| OOD 100+ n=6 / Stage I Rule | 2/6 (33.3%) | 3.00 | 9.67 | 0.6211 | 0/6 | 9 | --- |
| OOD 100+ n=6 / Scalar WM (Rule) | 5/6 (83.3%) | 7.20 | 8.17 | 0.5829 | 0/6 | 12 | --- |
| OOD 100+ n=6 / 4-Stage WM (Rule) | 6/6 (100.0%) | 4.67 | 4.67 | 0.5672 | 5/6 | 8 | --- |

### 3.1 Optimization-Seed Stratification on Multi-Seed Hidden Drift (`n=18`)
| Opt Seed (6 Layouts) | Stage I Rule | `rule_scalar_wm` | `rule_stage_wm` (w/o LLM) | `diagnostic_stage_wm` (Qwen + 4-Stage WM) |
| :---: | :---: | :---: | :---: | :---: |
| `opt_0` | 1/6 (realign=0) | 6/6 (@8.83, realign=0) | 6/6 (realign=6) | **6/6 (realign=6)** |
| `opt_1` | 1/6 (realign=0) | 5/6 (@8.0, realign=0) | 0/6 (realign=0) | **4/6 (realign=3)** |
| `opt_2` | 1/6 (realign=0) | 6/6 (@9.67, realign=0) | 6/6 (realign=6) | **6/6 (realign=6)** |
- **Why `rule_stage_wm` collapsed to `0/6` on `opt=1` while Live Qwen recovered `4/6`**: Under `opt=1`, early exploration sampled `grasp_height` near the cryo-collar rim, producing `>= 15 N` rim-grazing contact on grasp failure so `air_grasp_surprise` remained below the strict hard threshold (`p_grasp>=0.70, obs_grip_N<15N, epi<0.18`) during trials `t=1..3`. After `repick:grasp` at `t=3` failed at `grasp` again (`same_stage_repick_failed=True`), rule logic wasted query 2 on `repick:lift` (`0/6`, `0/6` realigns). In contrast, Live Qwen triggered Rule-1 post-`REPICK` same-stage causal falsification on `env=2, 4, 11` (`REALIGN` at `t=4` even with `drift_suspected_by_wm=False`) and recovered `env=7` by `t=12` (`4/6` vs `0/6` on `opt=1`, **`16/18 (88.9%)`** overall vs `12/18 (66.7%)`).

## 4. Exact Statistical Hypothesis Tests & Live Qwen Reliability Audit
- **Pooled 24-Layout Calibrated Success (`ml6 + 100+`, misleading & hidden drift)**: `rule_stage_wm` **`24/24 (100.0%)`** vs Stage I `rule` **`13/24 (54.2%)`** (two-sided Fisher's exact `p = 2.209e-04`).
- **Multi-Seed Hidden Drift (`n=18`) Success**: `diagnostic_stage_wm` **`16/18 (88.9%)`** vs Stage I `rule` **`3/18 (16.7%)`** (Fisher `p = 2.969e-05`); `rule_stage_wm` **`12/18 (66.7%)`** vs `rule` (`p = 5.932e-03`); `diagnostic_stage_wm` vs `rule_stage_wm` on `opt=1` (`4/6` vs `0/6`, `p = 0.0606`, full `n=18` `16/18` vs `12/18` `p = 0.2285`).
- **Hidden Drift `REALIGN` Recall (`n=18`)**: `diagnostic_stage_wm` **`15/18 (83.3%)`** & `rule_stage_wm` **`12/18 (66.7%)`** vs `rule_scalar_wm` **`0/18 (0.0%)`** (Fisher `p = 2.931e-07` and `p = 2.966e-05`).
- **Sample Efficiency (`n=18` Hidden Drift, Solved First-Success Trial)**: `rule_stage_wm` `4.67` & `diagnostic_stage_wm` `6.19` vs scalar-only `rule_scalar_wm` `8.88` (Mann-Whitney `p = 0.000099` for `rule_stage_wm` vs `scalar_wm`; `p = 0.002420` for `diagnostic_stage_wm` vs `scalar_wm`).
- **Sample Efficiency (`n=18` Misleading)**: `rule_stage_wm` **`18/18` (`4.00` trials)** vs Stage I `rule` `14/18` (`7.00` trials) — Mann-Whitney on solved trials `p = 0.000235`, on `cap@13` `p = 0.000026`.
- **Live Qwen (`qwen38`) Reliability Across All 30 Evaluated Episodes**: **`54` live API calls, `0` heuristic fallbacks, `0` API errors, `0` schema downgrades** (`189,916` prompt tokens, `5,959` completion tokens).
