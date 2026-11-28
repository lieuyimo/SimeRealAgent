# Physical Tabletop Calibration Analysis Summary (Section 5)

- **Generated (UTC)**: `2026-11-28T14:33:27Z`
- **Camera calibration**: `camcal_800x600_432b8d88911f` (`800x600`, `fovy_deg_equiv = 45.1571°`, chessboard RMS `0.3386 px` across 15 views)
- **Acquisition success rate**: `139 / (139 + 0) = 100.0%` (0 failed attempts; 5 pre-collection smoke rows excluded)
- **Primary balanced design (`N = 120`)**: 2 sessions (`s1`, `s2`) × 3 elevation bands (`low`, `mid`, `high`) × 2 distances (`near`, `far`) × 2 offsets (`0 mm`, `+9 mm`) × 5 target rings (`70, 82, 95, 107, 115 mm`), retaining the last (corrected) click per `(view_tag, h_true_mm)` cell (19 superseded Session 1 retakes logged explicitly below).
- **Bootstrap settings**: `n_boot = 10,000`, fixed seed `20261128`, single-layout margin scale `2.5 mm` (Table S6), low-PnP threshold `<= 2.0 px`.

## 1. Headline Results (Matches `tab:calibration_results`)

| Dataset | Estimator | N | Bias (mm) | MAE [95% CI] (mm) | RMSE (mm) | Median | P95 | Max | >2.5 mm | Low-PnP (≤2 px) >2.5 mm | Low-Holdout (≤2 px) >2.5 mm |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Primary (N=120) | Planar raycast | 120 | -4.20 | 4.28 [3.66, 4.90] | 5.48 | 3.59 | 10.47 | 14.46 | 73/120 | 73/120 | 51/61 |
| Primary (N=120) | Cylinder-aware | 120 | +3.07 | 3.23 [2.90, 3.57] | 3.74 | 2.50 | 6.50 | 9.92 | 60/120 | 60/120 | 40/61 |
| Primary (N=120) | **Paired diff `d_c`** | 120 | --- | **+1.05 [+0.51, +1.59]** | --- | +0.45 | --- | --- | cyl>66, pl>54, tie=0 | W=2454.5, p=0.0021 | t=+3.80, p=0.0002 |
| Sensitivity (N=139) | Planar raycast | 139 | -4.24 | 4.38 [3.83, 4.94] | 5.54 | 3.68 | 10.48 | 17.30 | 92/139 | 92/139 | 70/80 |
| Sensitivity (N=139) | Cylinder-aware | 139 | +3.16 | 3.40 [3.06, 3.75] | 3.99 | 2.65 | 6.73 | 13.93 | 75/139 | 75/139 | 55/80 |
| Sensitivity (N=139) | **Paired diff `d_c`** | 139 | --- | **+0.98 [+0.47, +1.48]** | --- | +0.40 | --- | --- | cyl>78, pl>61, tie=0 | W=3356.0, p=0.0015 | t=+3.75, p=0.0003 |

## 1b. Camera-Station Cluster Analysis (`d_c` aggregated per `(session, elevation_band, distance_band)`)

- **Primary balanced**: `n = 12` stations × [10] clicks; mean `d_station = +1.05 mm` (station bootstrap 95% CI [-0.19, +2.47], median +0.92, SD 2.46); exact two-sided sign-flip `p = 0.1714` (702/4096 flips); station t = +1.47 (p = 0.1686); station Wilcoxon p = 0.2036; cylinder better at 7/12 stations.
- **s1**: 6 stations, mean `d_station = +0.07 mm`, cylinder better at 3/6 (exact sign-flip p = 0.9375).
- **s2**: 6 stations, mean `d_station = +2.02 mm`, cylinder better at 4/6 (exact sign-flip p = 0.1562).
- **Raw sensitivity (`N = 139`)**: 12 stations ([10, 13, 15, 21] clicks), mean `d_station = +1.11 mm`, exact sign-flip `p = 0.1260`.
- **`online_browser_pinhole`**: mean `d_station = +1.05 mm` [-0.19, +2.47], exact sign-flip `p = 0.1714`, cyl better 7/12 (session means: s1 +0.07, s2 +2.02).
- **`opencv_calibrated_K_0dist`**: mean `d_station = +0.56 mm` [-0.57, +1.85], exact sign-flip `p = 0.4116`, cyl better 6/12 (session means: s1 -0.34, s2 +1.45).
- **`opencv_2param_refit`**: mean `d_station = -0.79 mm` [-1.62, +0.20], exact sign-flip `p = 0.1304`, cyl better 3/12 (session means: s1 -1.63, s2 +0.04).
- **`opencv_2param_truncated`**: mean `d_station = +0.00 mm` [-0.87, +1.04], exact sign-flip `p = 0.9937`, cyl better 4/12 (session means: s1 -0.95, s2 +0.96).
- **`opencv_5param_full`**: mean `d_station = -0.99 mm` [-1.81, +0.06], exact sign-flip `p = 0.0771`, cyl better 3/12 (session means: s1 -1.83, s2 -0.14).
- **Interpretation**: the click-level Wilcoxon/t tests treat 120 clicks as independent; the 10 clicks per camera station share one camera placement, so the station-level test is the conservative inference unit.

| Station | Clicks | Mean elev (°) | Mean dist (cm) | Planar MAE | Cyl MAE | Mean `d_c` (mm) |
|---|---:|---:|---:|---:|---:|---:|
| `s1_high_far` | 10 | 48.9 | 53.7 | 7.45 | 5.18 | +2.28 |
| `s1_high_near` | 10 | 46.9 | 35.2 | 3.99 | 5.74 | -1.75 |
| `s1_low_far` | 10 | 26.5 | 53.8 | 3.31 | 3.03 | +0.29 |
| `s1_low_near` | 10 | 27.5 | 30.5 | 0.63 | 2.43 | -1.80 |
| `s1_mid_far` | 10 | 31.9 | 55.7 | 4.13 | 1.94 | +2.18 |
| `s1_mid_near` | 10 | 30.6 | 34.4 | 1.56 | 2.35 | -0.79 |
| `s2_high_far` | 10 | 53.8 | 55.7 | 9.38 | 6.11 | +3.26 |
| `s2_high_near` | 10 | 53.5 | 37.8 | 9.87 | 3.81 | +6.06 |
| `s2_low_far` | 10 | 22.9 | 61.0 | 1.05 | 2.55 | -1.50 |
| `s2_low_near` | 10 | 22.6 | 33.9 | 0.73 | 1.18 | -0.45 |
| `s2_mid_far` | 10 | 34.8 | 55.8 | 5.12 | 1.91 | +3.21 |
| `s2_mid_near` | 10 | 37.8 | 38.2 | 4.12 | 2.57 | +1.55 |

## 2. Stratified Breakdown — Primary Balanced (`N = 120`)

| Stratum | n | Planar Bias | Planar MAE [95% CI] | Cyl Bias | Cyl MAE [95% CI] | Paired `d_c` [95% CI] | Wilcoxon `p` | Paired `t` (`p`) | Cyl / Pl wins |
|---|---:|---:|---|---:|---|---|---:|---|---:|
| Nominal 0 mm | 60 | -4.44 | 4.56 [3.66, 5.48] | +2.85 | 2.85 [2.46, 3.26] | +1.71 [+0.85, +2.61] | 0.0010 | +3.73 (0.0004) | 36 / 24 |
| Shifted +9 mm | 60 | -3.97 | 4.00 [3.21, 4.82] | +3.29 | 3.62 [3.11, 4.15] | +0.38 [-0.16, +0.94] | 0.3294 | +1.34 (0.1854) | 30 / 30 |
| Elev Low (<29°) | 40 | -1.21 | 1.43 [0.92, 2.22] | +1.80 | 2.30 [1.93, 2.78] | -0.87 [-1.27, -0.41] | 5.45e-05 | -3.87 (0.0004) | 5 / 35 |
| Elev Mid (29–43°) | 40 | -3.73 | 3.73 [3.23, 4.20] | +2.19 | 2.19 [1.98, 2.42] | +1.54 [+0.92, +2.14] | 0.0001 | +4.93 (1.57e-05) | 30 / 10 |
| Elev High (>43°) | 40 | -7.67 | 7.67 [6.78, 8.54] | +5.21 | 5.21 [4.71, 5.67] | +2.46 [+1.25, +3.72] | 0.0007 | +3.92 (0.0003) | 31 / 9 |
| Distance Near | 60 | -3.34 | 3.48 [2.64, 4.39] | +3.01 | 3.01 [2.59, 3.46] | +0.47 [-0.36, +1.40] | 0.5986 | +1.04 (0.3019) | 23 / 37 |
| Distance Far | 60 | -5.07 | 5.07 [4.26, 5.90] | +3.12 | 3.45 [2.96, 3.96] | +1.62 [+1.03, +2.19] | 8.58e-06 | +5.40 (1.23e-06) | 43 / 17 |
| Session 1 | 60 | -3.41 | 3.51 [2.82, 4.23] | +3.11 | 3.44 [2.99, 3.92] | +0.07 [-0.49, +0.64] | 0.8540 | +0.23 (0.8174) | 26 / 34 |
| Session 2 | 60 | -5.00 | 5.04 [4.08, 6.02] | +3.02 | 3.02 [2.55, 3.51] | +2.02 [+1.21, +2.88] | 2.85e-05 | +4.65 (1.91e-05) | 40 / 20 |
| Ring 70 mm | 24 | -5.17 | 5.17 [3.80, 6.68] | +3.14 | 3.14 [2.41, 3.91] | +2.03 [+0.69, +3.55] | 0.0138 | +2.73 (0.0120) | 16 / 8 |
| Ring 82 mm | 24 | -4.34 | 4.34 [3.07, 5.72] | +3.44 | 3.44 [2.75, 4.18] | +0.90 [-0.16, +2.18] | 0.2182 | +1.49 (0.1499) | 13 / 11 |
| Ring 95 mm | 24 | -4.10 | 4.11 [2.83, 5.46] | +3.13 | 3.13 [2.45, 3.86] | +0.98 [-0.13, +2.23] | 0.2076 | +1.60 (0.1233) | 12 / 12 |
| Ring 107 mm | 24 | -4.17 | 4.29 [2.89, 5.79] | +2.54 | 3.36 [2.58, 4.25] | +0.93 [-0.08, +2.00] | 0.1355 | +1.70 (0.1017) | 13 / 11 |
| Ring 115 mm | 24 | -3.24 | 3.47 [2.36, 4.66] | +3.09 | 3.09 [2.37, 3.87] | +0.39 [-0.63, +1.51] | 0.8115 | +0.70 (0.4920) | 12 / 12 |
| **Nominal 0 mm & Elev ≥30°** | 40 | -6.21 | 6.21 [5.19, 7.27] | +3.22 | 3.22 [2.69, 3.78] | +3.00 [+1.92, +4.15] | 1.41e-06 | +5.25 (5.76e-06) | 32 / 8 |

## 3. Six-Term OLS Fixed-Effects Model on `d_c = |e_planar| - |e_cylinder|`

### Primary Balanced (N = 120): `d_c ~ intercept + elev_deg + dist_cm + offset_9mm + h_true_mm + session_2`  (`R^2 = 0.4340`, `adj R^2 = 0.4092`, `F(5, 114) = 17.48`, `p = 8.06e-13`)

| Term | Coef | SE | `t` | `p` |
|---|---:|---:|---:|---:|
| `intercept` | -3.3646 | 1.6824 | -2.000 | 0.0479 |
| `elev_deg` | +0.1291 | 0.0192 | +6.707 | 8.03e-10 |
| `dist_cm` | +0.0493 | 0.0199 | +2.477 | 0.0147 |
| `offset_9mm` | -1.3309 | 0.4234 | -3.143 | 0.0021 |
| `h_true_mm` | -0.0281 | 0.0130 | -2.163 | 0.0326 |
| `session_2` | +1.5180 | 0.4301 | +3.529 | 0.0006 |

### Raw Sensitivity (N = 139): `d_c ~ intercept + elev_deg + dist_cm + offset_9mm + h_true_mm + session_2`  (`R^2 = 0.3540`, `adj R^2 = 0.3297`, `F(5, 133) = 14.57`, `p = 2.22e-11`)

| Term | Coef | SE | `t` | `p` |
|---|---:|---:|---:|---:|
| `intercept` | -3.5459 | 1.7375 | -2.041 | 0.0432 |
| `elev_deg` | +0.1208 | 0.0198 | +6.089 | 1.14e-08 |
| `dist_cm` | +0.0556 | 0.0204 | +2.732 | 0.0072 |
| `offset_9mm` | -1.2000 | 0.4287 | -2.799 | 0.0059 |
| `h_true_mm` | -0.0278 | 0.0130 | -2.136 | 0.0345 |
| `session_2` | +1.6262 | 0.4375 | +3.717 | 0.0003 |

## 4. RQ2: PnP & Held-Out Marker RMS vs. Height Error

### Primary Balanced (N = 120)
- **All-marker PnP RMS**: mean `0.859 px`, median `0.858 px`, max `1.133 px`, `<= 2.0 px`: `120/120` (100.0%). Among `<= 2.0 px`: `60/120` cylinder and `73/120` planar exceed `2.5 mm`.
- **Held-out Marker 3 RMS**: mean `3.765 px`, median `1.912 px`, p95 `13.395 px`, max `25.095 px`, `<= 2.0 px`: `61/120` (50.8%). Among `<= 2.0 px`: **`40/61` cylinder (65.6%)** and **`51/61` planar (83.6%)** exceed `2.5 mm`.
- **Spearman correlations**: `holdout_rms` vs `|e_cyl|`: `r = -0.4603` (`p = 1.23e-07`); `holdout_rms` vs `|e_planar|`: `r = -0.5179` (`p = 1.37e-09`); `pnp_rms` vs `|e_cyl|`: `r = -0.4537` (`p = 1.95e-07`).

### Raw Sensitivity (N = 139)
- **All-marker PnP RMS**: mean `0.852 px`, median `0.850 px`, max `1.133 px`, `<= 2.0 px`: `139/139` (100.0%). Among `<= 2.0 px`: `75/139` cylinder and `92/139` planar exceed `2.5 mm`.
- **Held-out Marker 3 RMS**: mean `3.476 px`, median `1.846 px`, p95 `13.388 px`, max `25.095 px`, `<= 2.0 px`: `80/139` (57.6%). Among `<= 2.0 px`: **`55/80` cylinder (68.8%)** and **`70/80` planar (87.5%)** exceed `2.5 mm`.
- **Spearman correlations**: `holdout_rms` vs `|e_cyl|`: `r = -0.4328` (`p = 1.04e-07`); `holdout_rms` vs `|e_planar|`: `r = -0.4699` (`p = 5.33e-09`); `pnp_rms` vs `|e_cyl|`: `r = -0.5021` (`p = 3.02e-10`).

## 5. Superseded Session 1 Retake Audit Log (19 Rows Excluded from Balanced `N = 120`)

Counts by cell: `s1_high_near_off0` (6), `s1_high_near_off9y` (5), `s1_low_far_off0` (3), `s1_mid_far_off0` (5).

| Raw Idx | Timestamp | `view_tag` | `h_true` | Superseded Planar / Cyl (mm) | Retained Planar / Cyl (mm) | Superseded `capture_id` |
|---:|---|---|---:|---|---|---|
| 20 | `2026-11-28T08:12:45.046Z` | `s1_high_near_off0` | 70 | 64.86 / 76.07 | 63.14 / 74.43 | `34b514bf` |
| 21 | `2026-11-28T08:12:54.470Z` | `s1_high_near_off0` | 82 | 77.14 / 87.64 | 76.10 / 86.68 | `44c8c9ff` |
| 22 | `2026-11-28T08:12:59.104Z` | `s1_high_near_off0` | 95 | 90.49 / 100.21 | 90.43 / 100.15 | `94827de8` |
| 23 | `2026-11-28T08:13:06.803Z` | `s1_high_near_off0` | 107 | 101.98 / 111.01 | 103.13 / 112.06 | `dd1c7429` |
| 24 | `2026-11-28T08:13:12.101Z` | `s1_high_near_off0` | 115 | 111.19 / 119.70 | 112.70 / 121.07 | `fd84df14` |
| 25 | `2026-11-28T08:13:39.267Z` | `s1_high_near_off0` | 70 | 62.92 / 74.22 | 63.14 / 74.43 | `014a4501` |
| 31 | `2026-11-28T08:14:57.013Z` | `s1_high_near_off9y` | 70 | 62.69 / 73.99 | 65.99 / 77.07 | `664615c3` |
| 32 | `2026-11-28T08:15:01.633Z` | `s1_high_near_off9y` | 82 | 76.54 / 87.06 | 78.58 / 88.94 | `bab1fbe2` |
| 33 | `2026-11-28T08:15:18.009Z` | `s1_high_near_off9y` | 70 | 65.72 / 76.85 | 65.99 / 77.07 | `c2887785` |
| 34 | `2026-11-28T08:15:27.606Z` | `s1_high_near_off9y` | 95 | 77.70 / 88.11 | 91.80 / 101.39 | `1efd2992` |
| 38 | `2026-11-28T08:15:54.001Z` | `s1_high_near_off9y` | 107 | 112.55 / 120.93 | 103.79 / 112.69 | `6fe55aa2` |
| 41 | `2026-11-28T08:45:22.994Z` | `s1_low_far_off0` | 70 | 66.32 / 71.37 | 66.32 / 71.36 | `bc34bc90` |
| 42 | `2026-11-28T08:45:39.151Z` | `s1_low_far_off0` | 82 | 79.11 / 83.76 | 79.78 / 84.43 | `59b654c2` |
| 43 | `2026-11-28T08:45:43.219Z` | `s1_low_far_off0` | 95 | 92.43 / 96.72 | 93.09 / 97.39 | `5023a84d` |
| 54 | `2026-11-28T08:47:43.356Z` | `s1_mid_far_off0` | 70 | 66.62 / 73.35 | 64.10 / 70.89 | `aa441ed6` |
| 55 | `2026-11-28T08:47:52.312Z` | `s1_mid_far_off0` | 82 | 78.92 / 85.30 | 77.13 / 83.55 | `b4ed925a` |
| 56 | `2026-11-28T08:48:00.003Z` | `s1_mid_far_off0` | 95 | 91.66 / 97.65 | 90.61 / 96.61 | `b917e161` |
| 57 | `2026-11-28T08:48:08.447Z` | `s1_mid_far_off0` | 107 | 104.01 / 109.65 | 103.00 / 108.64 | `995076e9` |
| 58 | `2026-11-28T08:48:14.474Z` | `s1_mid_far_off0` | 115 | 111.54 / 116.91 | 111.42 / 116.82 | `f35bf8a8` |

## 6. Appendix / Sensitivity Check: Online Browser Pinhole vs. Offline OpenCV Undistortion (`N = 120`)

- **Online raycast replay check**: max absolute discrepancy vs. logged browser values is `0.0052 mm` (planar) and `0.0053 mm` (cylinder).

| Pipeline Variant (`N = 120`) | Planar Bias / MAE / RMSE (mm) | Cylinder Bias / MAE / RMSE (mm) | Paired `d_c` (mm) | Wilcoxon `p` | PnP / Holdout Mean (px) | Holdout ≤2 px >2.5 mm (Cyl / Pl) |
|---|---|---|---|---:|---|---|
| `online_browser_pinhole` | -4.20 / 4.28 / 5.48 | +3.07 / 3.23 / 3.74 | +1.05 | 0.0021 | 0.86 / 3.77 | 40/61 / 51/61 |
| `opencv_calibrated_K_0dist` | -3.98 / 4.06 / 5.25 | +3.34 / 3.50 / 4.00 | +0.56 | 0.2040 | 0.86 / 1.87 | 54/80 / 61/80 |
| `opencv_2param_refit` | -3.30 / 3.47 / 4.65 | +4.11 / 4.26 / 4.71 | -0.79 | 0.0002 | 0.83 / 1.63 | 85/98 / 56/98 |
| `opencv_2param_truncated` | -3.72 / 3.82 / 4.98 | +3.66 / 3.82 / 4.28 | +0.00 | 0.2961 | 0.85 / 1.82 | 73/86 / 59/86 |
| `opencv_5param_full` | -3.20 / 3.39 / 4.58 | +4.22 / 4.37 / 4.82 | -0.99 | 2.45e-05 | 0.83 / 1.56 | 92/104 / 55/104 |

> **Interpretation note**: Switching from centered browser pinhole (cy=300.0, 0-dist) to calibrated principal point (cy=305.29) and radial undistortion (k1=+0.295 pincushion) shifts both estimators upward by ~+0.8 to +1.15 mm. Because the physical phantom exhibits a ~+3 mm residual positive bias in cylinder-aware estimates (vs. -4.2 mm negative parallax bias in planar), this upward shift partially cancels planar's negative bias while adding to cylinder's positive residual, highlighting that principal-point/distortion handling and datum alignment should be reported explicitly in Threats to Validity. Crucially, RQ2 (low holdout RMS coexisting with >2.5 mm height error) holds even more strongly under OpenCV undistortion because OpenCV eliminates the 3-marker far-view holdout outliers.

