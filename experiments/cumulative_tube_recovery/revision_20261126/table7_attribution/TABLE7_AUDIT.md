# Table 7 Attribution Ablation & Body-Zone Compliance Audit

- **Matched unseen layouts**: `24` (`env_seeds`: `200..223`; orig12=12, new12=12)
- **Arms analyzed**: `8` (`stage_i_gp`, `stage_i_planar_pool512`, `stage_i_cylinder_no_wm`, `stage_i_ii_cylinder_wm`, `stage_i_ii_vision_wm`, `stage_i_ii_cylinder_wm_handcrafted`, `stage_i_ii_iii_compiled_no_impact`, `stage_i_ii_iii_full`)
- **Protocol**: `budget=12`, `human_budget=0`, body-zone compliance defined as `trial.success == True` and `telemetry.scalars.grasp_height_zone == "body_zone"` (`grasp_height < 107.25 mm`, below the AutoBio 50 mL screw-cap lower lip).
- **Sources**: existing=`/home/yimo/Proj/VR-webAR/experiments/cumulative_tube_recovery/revision_20261126/pool_24/episodes.jsonl`, new=`/home/yimo/Proj/VR-webAR/experiments/cumulative_tube_recovery/revision_20261126/table7_attribution/episodes_new_arms.jsonl`

## 1. Main Table — Placement Success & Body-Zone Compliant Placement Success

| Arm | Candidates | Placement Solved | Orig12 / New12 | Trial Succ. | First Trial (mean / med) | **Body-Zone Solved** | **Body Orig12 / New12** | **Body Trial Succ.** | Body Share of Succ. | LLM Calls | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Planar click + search (`stage_i_gp`) | 48/84 | 0/24 (0.0%) | 0/12 / 0/12 | 0/288 (0.0%) | 13.00 / 13.0 | **0/24** (0.0%) | 0/12 / 0/12 | **0/288** (0.0%) | — | 0 | 35.5 |
| Planar + 512 pool (`stage_i_planar_pool512`) | 512/512 | 0/24 (0.0%) | 0/12 / 0/12 | 0/288 (0.0%) | 13.00 / 13.0 | **0/24** (0.0%) | 0/12 / 0/12 | **0/288** (0.0%) | — | 0 | 36.6 |
| Cylinder + 512 pool (no WM) (`stage_i_cylinder_no_wm`) | 512/512 | 2/24 (8.3%) | 0/12 / 2/12 | 3/288 (1.0%) | 12.79 / 13.0 | **0/24** (0.0%) | 0/12 / 0/12 | **0/288** (0.0%) | 0.0% | 0 | 54.8 |
| Cylinder + WM (`stage_i_ii_cylinder_wm`) | 512/512 | 11/24 (45.8%) | 7/12 / 4/12 | 43/288 (14.9%) | 9.71 / 13.0 | **3/24** (12.5%) | 2/12 / 1/12 | **9/288** (3.1%) | 20.9% | 0 | 68.6 |
| RGB + geometry + WM (`stage_i_ii_vision_wm`) | 512/512 | 13/24 (54.2%) | 7/12 / 6/12 | 43/288 (14.9%) | 9.38 / 11.5 | **4/24** (16.7%) | 2/12 / 2/12 | **5/288** (1.7%) | 11.6% | 0 | 68.8 |
| Cylinder + WM + Hand-crafted (`stage_i_ii_cylinder_wm_handcrafted`) | 512/512 | 22/24 (91.7%) | 11/12 / 11/12 | 110/288 (38.2%) | 4.29 / 3.0 | **11/24** (45.8%) | 5/12 / 6/12 | **30/288** (10.4%) | 27.3% | 0 | 101.0 |
| Compiled, no Impact (`stage_i_ii_iii_compiled_no_impact`) | 512/512 | 21/24 (87.5%) | 10/12 / 11/12 | 112/288 (38.9%) | 4.62 / 3.0 | **13/24** (54.2%) | 6/12 / 7/12 | **45/288** (15.6%) | 40.2% | 24 | 82.0 |
| Compiled + Impact (`stage_i_ii_iii_full`) | 512/512 | 23/24 (95.8%) | 12/12 / 11/12 | 128/288 (44.4%) | 3.71 / 3.0 | **15/24** (62.5%) | 9/12 / 6/12 | **60/288** (20.8%) | 46.9% | 49 | 108.2 |

## 2. Grasp Height Zone & Realized Contact Mode Audit (Reviewer #4)

### 2a. Successful Trials Breakdown (`trial.success == True`)

| Arm | Succ. Trials | `body_zone` | `cap_zone` | `cap_top_envelope` | Contact `body` | Contact `mixed` | Contact `cap` | Zone×Mode Detail |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Planar click + search | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| Planar + 512 pool | 0 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| Cylinder + 512 pool (no WM) | 3 | 0 | 3 | 0 | 0 | 0 | 3 | cap_zone:cap=3 |
| Cylinder + WM | 43 | 9 | 21 | 13 | 0 | 9 | 34 | body_zone:mixed=9, cap_top_envelope:cap=13, cap_zone:cap=21 |
| RGB + geometry + WM | 43 | 5 | 25 | 13 | 0 | 8 | 35 | body_zone:mixed=5, cap_top_envelope:cap=13, cap_zone:cap=22, cap_zone:mixed=3 |
| Cylinder + WM + Hand-crafted | 110 | 30 | 73 | 7 | 0 | 32 | 78 | body_zone:cap=1, body_zone:mixed=29, cap_top_envelope:cap=7, cap_zone:cap=70, cap_zone:mixed=3 |
| Compiled, no Impact | 112 | 45 | 59 | 8 | 0 | 46 | 66 | body_zone:cap=4, body_zone:mixed=41, cap_top_envelope:cap=8, cap_zone:cap=54, cap_zone:mixed=5 |
| Compiled + Impact | 128 | 60 | 66 | 2 | 0 | 67 | 61 | body_zone:cap=2, body_zone:mixed=58, cap_top_envelope:cap=2, cap_zone:cap=57, cap_zone:mixed=9 |

### 2b. All Executed Trials Breakdown (`288` trials/arm at N=24)

| Arm | Telemetry | `body_zone` | `cap_zone` | `cap_top_envelope` | Contact `body` | Contact `mixed` | Contact `cap` | Contact `none` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Planar click + search | 288/288 | 208 | 40 | 40 | 0 | 20 | 89 | 179 |
| Planar + 512 pool | 288/288 | 236 | 36 | 16 | 0 | 66 | 77 | 145 |
| Cylinder + 512 pool (no WM) | 288/288 | 61 | 217 | 10 | 0 | 21 | 149 | 118 |
| Cylinder + WM | 288/288 | 101 | 139 | 48 | 0 | 83 | 156 | 49 |
| RGB + geometry + WM | 288/288 | 92 | 152 | 44 | 0 | 80 | 160 | 48 |
| Cylinder + WM + Hand-crafted | 288/288 | 68 | 207 | 13 | 0 | 62 | 189 | 37 |
| Compiled, no Impact | 288/288 | 99 | 168 | 21 | 0 | 86 | 168 | 34 |
| Compiled + Impact | 288/288 | 101 | 182 | 5 | 0 | 105 | 160 | 23 |

## 3. Paired Exact Attribution Contrasts — Standard Placement Success

| Contrast | Comparator -> Treatment | Solved (C -> T) | Gains/Losses | Exact McNemar p | Trial Rate Diff [95% CI] (pp) | Exact 2^k DP p | Attr. Holm p | First-Trial Diff (DP p) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pool_control` | Planar click + search → Planar + 512 pool | 0 → 0 | 0/0 | 1.0000 | +0.0 [+0.0, +0.0] | 1.0000 (k=0) | — | +0.00 (1.0000) |
| `pure_grounding_no_wm` | Planar + 512 pool → Cylinder + 512 pool (no WM) | 0 → 2 | 2/0 | 0.5000 | +1.0 [+0.0, +2.8] | 0.5000 (k=2) | 1.0000 | -0.21 (0.5000) |
| `pure_wm_cylinder` | Cylinder + 512 pool (no WM) → Cylinder + WM | 2 → 11 | 10/1 | 0.0117 | +13.9 [+6.9, +21.5] | 0.0015 (k=12) | 0.0059 | -3.08 (0.0015) |
| `grounding_under_wm` | Cylinder + WM → RGB + geometry + WM | 11 → 13 | 4/2 | 0.6875 | -0.0 [-9.4, +8.3] | 1.0000 (k=13) | — | -0.33 (0.7598) |
| `handcrafted_constraints_no_llm` | Cylinder + WM → Cylinder + WM + Hand-crafted | 11 → 22 | 11/0 | 0.000977 | +23.3 [+13.2, +33.3] | 0.00036 (k=21) | 0.0018 | -5.42 (0.000126) |
| `llm_vs_handcrafted` | Cylinder + WM + Hand-crafted → Compiled, no Impact | 22 → 21 | 1/2 | 1.0000 | +0.7 [-8.3, +10.4] | 0.9447 (k=20) | 1.0000 | +0.33 (0.7446) |
| `semlang_vs_rgb_wm` | RGB + geometry + WM → Compiled, no Impact | 13 → 21 | 9/1 | 0.0215 | +24.0 [+14.6, +33.3] | 0.000143 (k=21) | — | -4.75 (0.000122) |
| `impact_increment` | Compiled, no Impact → Compiled + Impact | 21 → 23 | 3/1 | 0.6250 | +5.6 [-1.7, +13.5] | 0.2227 (k=10) | 0.6680 | -0.92 (0.3047) |
| `full_vs_rgb_wm` | RGB + geometry + WM → Compiled + Impact | 13 → 23 | 10/0 | 0.0020 | +29.5 [+20.1, +38.9] | 1.05e-05 (k=21) | — | -5.67 (1.72e-05) |
| `rgb_wm_vs_planar512` | Planar + 512 pool → RGB + geometry + WM | 0 → 13 | 13/0 | 0.000244 | +14.9 [+8.3, +21.9] | 0.000244 (k=13) | — | -3.62 (0.000244) |
| `rgb_wm_vs_planar_legacy` | Planar click + search → RGB + geometry + WM | 0 → 13 | 13/0 | 0.000244 | +14.9 [+8.3, +21.9] | 0.000244 (k=13) | — | -3.62 (0.000244) |
| `full_vs_handcrafted` | Cylinder + WM + Hand-crafted → Compiled + Impact | 22 → 23 | 2/1 | 1.0000 | +6.2 [-2.4, +15.3] | 0.2115 (k=21) | — | -0.58 (0.5448) |

## 4. Paired Exact Attribution Contrasts — Body-Zone Compliant Placement Success

| Contrast | Comparator -> Treatment | Solved (C -> T) | Gains/Losses | Exact McNemar p | Trial Rate Diff [95% CI] (pp) | Exact 2^k DP p | Attr. Holm p | First-Trial Diff (DP p) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pool_control` | Planar click + search → Planar + 512 pool | 0 → 0 | 0/0 | 1.0000 | +0.0 [+0.0, +0.0] | 1.0000 (k=0) | — | +0.00 (1.0000) |
| `pure_grounding_no_wm` | Planar + 512 pool → Cylinder + 512 pool (no WM) | 0 → 0 | 0/0 | 1.0000 | +0.0 [+0.0, +0.0] | 1.0000 (k=0) | 1.0000 | +0.00 (1.0000) |
| `pure_wm_cylinder` | Cylinder + 512 pool (no WM) → Cylinder + WM | 0 → 3 | 3/0 | 0.2500 | +3.1 [+0.0, +8.0] | 0.2500 (k=3) | 0.6562 | -1.00 (0.2500) |
| `grounding_under_wm` | Cylinder + WM → RGB + geometry + WM | 3 → 4 | 3/2 | 1.0000 | -1.4 [-6.6, +2.4] | 0.8125 (k=5) | — | -0.25 (0.8125) |
| `handcrafted_constraints_no_llm` | Cylinder + WM → Cylinder + WM + Hand-crafted | 3 → 11 | 9/1 | 0.0215 | +7.3 [-0.7, +16.0] | 0.1187 (k=12) | 0.5367 | -2.25 (0.0425) |
| `llm_vs_handcrafted` | Cylinder + WM + Hand-crafted → Compiled, no Impact | 11 → 13 | 5/3 | 0.7266 | +5.2 [-0.0, +10.8] | 0.1073 (k=16) | 0.5367 | -1.67 (0.1503) |
| `semlang_vs_rgb_wm` | RGB + geometry + WM → Compiled, no Impact | 4 → 13 | 9/0 | 0.0039 | +13.9 [+6.6, +21.5] | 0.000977 (k=11) | — | -3.67 (0.000977) |
| `impact_increment` | Compiled, no Impact → Compiled + Impact | 13 → 15 | 3/1 | 0.6250 | +5.2 [-1.0, +12.8] | 0.2188 (k=7) | 0.6562 | -0.42 (0.5703) |
| `full_vs_rgb_wm` | RGB + geometry + WM → Compiled + Impact | 4 → 15 | 11/0 | 0.000977 | +19.1 [+10.8, +27.8] | 0.000366 (k=14) | — | -4.08 (0.000732) |
| `rgb_wm_vs_planar512` | Planar + 512 pool → RGB + geometry + WM | 0 → 4 | 4/0 | 0.1250 | +1.7 [+0.3, +3.5] | 0.1250 (k=4) | — | -1.25 (0.1250) |
| `rgb_wm_vs_planar_legacy` | Planar click + search → RGB + geometry + WM | 0 → 4 | 4/0 | 0.1250 | +1.7 [+0.3, +3.5] | 0.1250 (k=4) | — | -1.25 (0.1250) |
| `full_vs_handcrafted` | Cylinder + WM + Hand-crafted → Compiled + Impact | 11 → 15 | 6/2 | 0.2891 | +10.4 [+3.5, +18.1] | 0.0125 (k=16) | — | -2.08 (0.0769) |
