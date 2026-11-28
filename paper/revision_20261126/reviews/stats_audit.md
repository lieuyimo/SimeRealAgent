# Statistical audit of the revised WebAR manuscript

**Auditor scope.** Read-only audit of the revised main text (`/tmp/webar_revision/main_revised.tex`, `sections/rev_*.tex`), the supplement tables (`floats/*.tex`, `sections/sec_10..13.tex`), and the archived logs in the repository. Light recomputation used Python 3.12 + NumPy/SciPy from `third_party/.venv_autobio`. No repository files were modified.

**Bottom line.** Every number listed in items 1–5 of the audit request reproduces from the archived logs or from deterministic recomputation; I found **no numeric mismatch** in those items. (The five-arm trial-level p-values in item 2 are Monte Carlo estimates and differ slightly from exact enumeration; see F3.) I did find **two comparator-label/attribution defects** (one substantive), a **call-denominator precision issue** (F12), and several traceability/definitional issues that should be fixed before resubmission. The paper correctly labels the five-arm trial-level analysis as **post hoc/exploratory**, and it describes the 24–30-layout rerun as the pre-registered analysis; I found no instance of the post-hoc analysis being presented as pre-registered.

---

## 1. Findings, ranked

### F1 (substantive). Stage II n=18 sentence calls the 4-stage WM "the rule"; the Stage I rule is 3/18, not 12/18

**Claim.** `sections/rev_06_simulation.tex:41`: "The multi-seed hidden-drift suite ($n=18$ over six layouts) yields 16/18 for the language-assisted policy and 12/18 for the rule (layout sign-flip $p=0.125$)."

**Recomputation** from `experiments/stage_ii_virtual_space/eval_diag_ml6_hidden_drift/stage_ii_eval_summary.json` + `eval_diag_ml6_hidden_drift_opt12/stage_ii_eval_summary.json` (6 layouts × 3 optimization seeds), using `scripts/analyze_stage_iii_pairs.compare`:

| comparison | successes | both / agent-only / baseline-only / neither | condition McNemar | layout sign-flip |
|---|---:|---|---:|---:|
| diagnostic Qwen vs **4-stage WM (rule scheduling)** | 16/18 vs **12/18** | 12 / 4 / 0 / 2 | 0.125 | **0.125** |
| diagnostic Qwen vs **Stage I rule** | 16/18 vs **3/18** | 3 / 13 / 0 / 2 | 0.000244 | 0.03125 |

The source table labels the 12/18 method **"4-Stage WM (Rule)"** (`floats/tab_stage_ii_master.tex:16`) and the 3/18 method **"Stage I Rule"** (`floats/tab_stage_ii_master.tex:14`). The main text says only "the rule", which in the immediately preceding sentences denotes the **Stage I rule** (10/12 and 3/12). The reported 12/18 and p=0.125 are internally consistent only with the **rule-based 4-stage WM**. If the intended comparison was against the Stage I rule, both the count (3/18) and the layout p (0.03125) are different; the paired condition-level McNemar is 0.000244, and the unpaired Fisher p stored in `stage_ii_stats.json:983-989` is 2.969e-05. These are three different tests, so the p should be labeled with its test and comparator.

**Recommendation.** Write "12/18 for the rule-based 4-stage WM (layout sign-flip p=0.125)" and, if space permits, add the stronger Stage I-rule contrast: 16/18 vs 3/18, layout sign-flip p=0.03125, condition McNemar p=0.000244. Do not call the 4-stage WM "the rule" after having used "the Stage I rule" for a different arm.

---

### F2 (minor). Stage III p=0.0703 is attached to two comparisons but belongs only to the static-WM contrast

**Claim.** `sections/rev_06_simulation.tex:75`: "The Impact agent solved 17/18 versus 11/18 for the static world-model comparator and 3/18 for the Stage I rule (exact McNemar $p=0.0703$)."

The exact paired McNemar values are:
- Qwen Impact 17/18 vs static 4-stage WM 11/18: 7 agent-only, 1 baseline-only → **p = 0.0703125**. (`experiments/stage_iii_agentic/report/stage_iii_paired_stats.json:77-81`; table `floats/tab_stage_iii_master.tex:19`.)
- Qwen Impact 17/18 vs Stage I rule 3/18: 14 agent-only, 0 baseline-only → **p = 0.0001220703125**. (`stage_iii_paired_stats.json:92-98`; table `floats/tab_stage_iii_master.tex:18`.)

The table gives both p values correctly; the running text can be misread as applying 0.0703 to both. Put the p immediately after the 11/18 comparator or add "(0.000122 versus the Stage I rule)".

---

### F3 (minor, reproducibility). Five-arm trial-level p values are Monte Carlo, not exact; exact enumeration gives slightly different values

The archived JSON reproduces with **identical parsed results** when I rerun `analysis/reanalyze_cumulative.py --seed 20261126 --n-perm 20000` and compare the loaded JSON objects (dict equality; I did not compare raw file bytes). However, the test is a random sign-flip permutation over 12 layouts, and the exact null distribution has only \(2^{12}=4096\) sign assignments, so exact enumeration is both feasible and preferable. Exact two-sided p values (same statistic, mean of layout-level trial-rate differences) are:

| contrast | main text | archived Monte Carlo | exact enumeration |
|---|---:|---:|---:|
| Compilation (Compiled vs RGB+WM) | 0.027 | 0.0267 | **0.02734** |
| Full package vs RGB+WM | 0.0059 | 0.00585 | **0.00537** |
| Impact (Compiled+Impact vs Compiled) | 0.218 | 0.21755 | **0.21875** |
| Planar vs RGB+WM | 0.017 | 0.0168 | **0.015625** |

The conclusions are unchanged, but the reported p=0.0059 is the Monte Carlo estimate, not the exact paired sign-flip p=0.0054; the planar contrast's exact p is 0.0156, not 0.017. Recommend either (a) reporting exact enumeration or (b) labeling the numbers "Monte Carlo, 20,000 sign flips, seed 20261126." The cluster-bootstrap CIs ([7.6,40.3], [16.7,47.2], [−1.4,19.4], [5.6,23.6]) reproduce with the archived seed.

**Multiplicity note.** The paper calls the trial-level analysis exploratory/post hoc, so this is not a misrepresentation. But the four p values are unadjusted. Under a Holm correction over the three planned contrasts (compilation, Impact, full package), using the exact p values, only the full-package contrast survives at 0.05: full 0.00537 < 0.0167; compilation 0.02734 > 0.025; Impact 0.21875 > 0.05. The sentence "the compilation and package conclusions do not depend on the underpowered binary endpoint" (`rev_06:28`) is therefore stronger for the full package than for compilation. The planned protocol (`SIM_HARDENING_4070.md` §4) does specify Holm; the current text should either state that the current p values are unadjusted or limit the robustness claim.

---

### F4 (minor, definitional). The 5.413 mm Stage II MAE is the system estimate `h_sys_mm` (cylinder + injected drift), not the pure cylinder field `h_cylinder_mm` (0.741 mm)

`experiments/stage_ii_virtual_space/report/stage_ii_stats.json:129-130` stores the network MAE 6.300 and planar baseline 9.413, but **not** 5.413. The 5.413 value is computed in `scripts/analyze_v3_review_evidence.py:83-95`:

```python
"cylinder_input_mae_mm": mean(abs(row["h_sys_mm"] - row["h_true_mm"]) for _, row in rows)
```

Recomputed over the 240 OOD rows of `experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/vision_samples.jsonl`:
- planar `h_planar_mm`: **9.412854**
- system estimate `h_sys_mm` (the field that includes the injected drift): **5.413279**
- pure `h_cylinder_mm`: **0.740829**

The main text's clause "The direct estimate uses known simulator tube geometry and includes the injected drift" (`rev_06:39`) matches `h_sys_mm`, so the number is correct under the paper's definition. But calling it the "direct cylinder estimate" invites the reader to reproduce with `h_cylinder_mm` and obtain 0.741. Recommend "direct system estimate (cylinder geometry plus the injected residual)" and naming the `h_sys_mm` field in the supplement.

---

### F5 (traceability). Stage II layout sign-flip p=0.00391 and n=18 p=0.125 are not saved in `stage_ii_stats.json`

`stage_ii_stats.json` stores a **condition-level Fisher** p = 0.000221 for the pooled 24/24 vs 13/24 comparison (`stage_ii_stats.json:1037-1042`) and a Fisher p = 0.228476 for diagnostic vs rule-based 4-stage WM (`:1001-1006`). The manuscript instead reports the **layout-level sign-flip** p = 0.00391 (pooled, 12 layouts) and 0.125 (n=18, 6 layouts). Those values are correct but are produced on the fly by `scripts/analyze_v3_review_evidence.py:37-73` + `scripts/analyze_stage_iii_pairs.py:20-44`; no saved JSON in the revision package contains them. I recomputed:
- pooled 24 conditions, 12 layouts: net differences per layout `{1:2, 2:1, 4:0, 7:1, 9:1, 11:1, 101:1, 102:2, 103:1, 104:0, 105:1, 106:0}`; 9 nonzero layouts, all positive → **2/2^9 = 0.00390625**.
- n=18: net differences `{1:0, 2:1, 4:1, 7:1, 9:0, 11:1}`; 4 nonzero, all positive → **2/2^4 = 0.125**.

To make the paper's Stage II claims independently checkable, save the output of `analyze_v3_review_evidence.py` (or add the layout-level sign-flip result to `stage_ii_stats.json`) and distinguish it explicitly from the Fisher p value already in that file.

---

### F6 (traceability). Candidate counts 48/84 and 512/512 are code configuration, not logged values

The five-arm table and supplement switch table report `48/84` for the planar arm and `512/512` for the WM arms (`rev_06:17-21`; `floats/tab_cumulative_switches.tex:10-14`). These are not fields in `episodes.jsonl` or `summary.json`. They trace deterministically to the runner source:
- `src/webar_bbo/wm_optimizer.py:194-230` — planar warm-up `sample_candidates(48, ...)`; later search `sample_candidates(84, ...)` at `:393-396` when `wm is None`.
- `src/webar_bbo/wm_optimizer.py:393-396` — WM arms `512` candidates.
- `src/webar_bbo/stage_iii_agent.py:1679` — Stage III arms `512 if wm is not None else 84`.

The numbers match the implementation, but the paper's claim "candidate counts are shown before screening" cannot be verified from the ledger. Either add a per-trial candidate-count field to the ledger or state that the values are the runner configuration.

---

### F7 (claim context, not a numeric error). Thermal-cycler main text compares only to the slower constrained-BO baseline

**Claim.** `rev_06:80`: "the full coordinator solves 6/6 and ties constrained BO; the benefit is earlier first success (4.0 versus 5.5 trials) at one query per episode."

Source `experiments/external_autobio_lid/autobio_lid_bbo_table.md:13-18` (misleading regime): full `6/6`, 4.00 trials, 1.00 query; B1 standard constrained BO `6/6`, 5.50, 0.00; **B4 scheduled interactive BO `6/6`, 3.50, 2.00**. The full coordinator is therefore *not* the earliest-first-success method; B4 is. The supplementary text (`sections/sec_12.tex:31`) reports all three, so the paper is transparent in the supplement. Recommend saying "earlier than standard constrained BO (4.0 vs 5.5); scheduled interactive BO is faster (3.5) at two queries" or dropping the unqualified "benefit."

---

### F8 (wording). The contribution list still calls the operator study "preregistered" while the study section says "will be preregistered" and the OSF identifier is PENDING

`rev_01_intro.tex:23` describes "a preregistered operator study and physical calibration protocol." The current study text is more careful: `rev_04_study.tex:3` says "a within-subject protocol that will be preregistered before data collection," and `rev_04_study.tex:38` still carries `\pending{OSF registration identifier and final power curve}`. Align the intro contribution to the future tense (or add the registration date/ID once available). This is unrelated to the five-arm trial-level analysis, which is correctly labeled post hoc.

---

### F9 (context). The structured world model's joint AUROC (0.8892) is lower than the scalar WM's (0.9044), and the text reports only the former

`stage_ii_stats.json:53` gives `stage_wm.ood_test.joint_pof_auroc = 0.8892`; `stage_ii_stats.json:91` gives `scalar_wm.ood_test.joint_pof_auroc = 0.9044`. The main text's sentence (`rev_06:39`) does not compare to the scalar, and this is not a numeric error. But if the sentence is intended to support the structured model, the omitted comparator is unfavorable on this metric; the structured model's documented advantage is on stage-margin MAE (lift 0.1828 vs 0.9892; transport 0.2309 vs 1.0563), which the revised main text currently omits. Consider adding the margin comparison or explicitly limiting the AUROC statement to a descriptive result.

---

### F10 (traceability). The Stage II per-regime 12-condition counts are sums of two 6-condition suites

The 12/12, 12/12, 10/12 (misleading) and 12/12, 11/12, 3/12 (hidden drift) values do not appear as such in `stage_ii_stats.json`; they are the sums of `eval_ood_v2` + `eval_ood_100plus_v2` and `eval_hidden_drift_ml6` + `eval_hidden_drift_100plus`. I verified:
- `eval_ood_v2`: rule 5/6, scalar 6/6, 4-stage 6/6.
- `eval_ood_100plus_v2`: rule 5/6, scalar 6/6, 4-stage 6/6.
- `eval_hidden_drift_ml6`: rule 1/6, scalar 6/6, 4-stage 6/6.
- `eval_hidden_drift_100plus`: rule 2/6, scalar 5/6, 4-stage 6/6.
Sums: misleading 10/12, 12/12, 12/12; hidden 3/12, 11/12, 12/12; pooled 13/24, 23/24, 24/24 (`stage_ii_stats.json:596,610,624`). Correct. The paper should make clear that the 12-condition rows are aggregations of two suites; otherwise a reader comparing to the per-suite JSON sees 5/6 or 1/6 and may think the paper is inconsistent.

---

### F11 (minor). The Stage III pooled "matched world-model track" is a composite of three different baselines

The pooled 30/54 in `stage_iii_paired_stats.json:111-127` is not one method: it is `nolang_wm` (click+WM) in SemLang, `rule_stage_wm` in Conflict, and `rule_stage_wm_h0` (static 4-stage WM) in Impact. The layout-level p=0.03125 therefore tests a composite contrast. The table row label "Matched Rule / Static WM" and the suite rows make this visible, but the caption should state "pooled across the three suite-specific matched baselines" to avoid implying a single comparator. The same applies to the "Secondary Ablations" row (regex+WM, naive spoken Qwen, Stage I rule).

---

### F12 (minor). The Stage III "85/85 calls" denominator is the full agent only; the literal-Qwen ablation contributes 30 more calls with one fallback

**Claim.** `sections/rev_06_simulation.tex:77`: "All 85/85 logged Stage III calls returned usable responses without fallback or schema downgrade."

The 85 calls are exactly the full agent's suite totals: 18 (SemLang) + 31 (Conflict) + 36 (Impact) (`stage_iii_stats.json:1107-1110`), and the full-agent totals do show 0 fallbacks, 0 API errors and 0 downgrades. However, the Stage III **literal-Qwen comparator** (`naive_spoken_llm` in Suite 2) logged an additional **30 calls with 1 fallback and 1 API error** (`stage_iii_stats.json:267-269`; reliability audit `:1115-1118`). Across all Stage III arms the totals are therefore 115 calls with one fallback and one API error, not 85/85 with zero fallbacks. The main text's "all logged Stage III calls" is too broad. Recommend "all 85 calls from the full Stage III agent" or "all 85/85 full-agent calls; the separate literal-Qwen ablation logged 30 calls with one fallback." (The unused `sections/sec_07.tex:148` has the more precise "in the main Stage III suites" wording, but it is not part of the compiled supplement.)

---

## 2. Verification of the requested items

### Item 1 — Five-arm numbers: all match

Source: `experiments/cumulative_tube_recovery/editor_matched/summary.json`, `episodes.jsonl`, `README.md:12-20`; table `sections/rev_06_simulation.tex:17-21`.

| arm | solved | trial succ. | first-success (cap 13) | time (s) | recomputed from episodes |
|---|---:|---:|---:|---:|---|
| Planar click + search | 0/12 | 0/144 | 13.00 | 40.4 | 0, 13.0, 40.355 |
| Cylinder + WM | 7/12 | 24/144 | 9.08 | 77.6 | 7, 9.0833, 77.585 |
| RGB + geometry + WM | 7/12 | 20/144 | 9.50 | 76.0 | 7, 9.5, 75.9633 |
| Compiled, no Impact | 10/12 | 54/144 | 5.75 | 102.4 | 10, 5.75, 102.3966 |
| Compiled + Impact | 12/12 | 66/144 | 4.08 | 137.6 | 12, 4.0833, 137.5591 |

Paired exact McNemar values from `summary.json:99-141`: cylinder vs RGB 1 gain/1 loss **p=1.0**; RGB vs compiled 4/1 **p=0.375**; compiled vs full 2/0 **p=0.50**; full vs RGB 5/0 **p=0.0625**. All match.

Notes:
- The table's 102.4 and 137.6 are **not** `summary.json.mean_episode_wall_sec` (those are 84.328 and 119.491). They are `mean(wall_sec) + mean(semlang_compile elapsed_ms)/1000`, computed at `scripts/analyze_v3_review_evidence.py:101-118`; the compile charge is 18.068 s per layout, giving 102.3966 and 137.5591. The table caption and supplement state this, but a reader tracing only `summary.json` will see a 17–18 s difference. Add the formula or a footnote.
- 720 trials and zero runtime errors verified (`sum(len(trials)) = 720`, all `runtime_error_count = 0`).
- 12 compiler + 16 Impact calls: `llm_stats.per_decision` schema counts are exactly 12 `semlang_compile` + 16 `impact_world_model_rescue`; fallbacks/errors/downgrades all zero. Four layouts (201, 203, 209, 210) have no Impact call; the pre-Impact matched trial count is 64 (16 pre-impact trials on 8 Impact layouts + 48 trials on 4 no-Impact layouts), verified by `scripts/analyze_v3_review_evidence.analyze_matched_rerun`.
- Layout 202 first success shifts 3→9; layout 206 narrative (103.9/112.0/111.4 mm, pred 0.4 N, obs 9.5 N, trust 0.85→0.15, bound 195 mm, proposal 195.4 mm, control first success trial 6) all match `episodes.jsonl:4` (202) and `episodes.jsonl:6` (206).

### Item 2 — Trial-level reanalysis: effect sizes and CIs match; p values are Monte Carlo (F3)

Source: `/tmp/webar_revision/analysis/cumulative_reanalysis.json`, lines 90-209; rerun identical.

| contrast (positive = treatment − comparator) | mean diff | 95% cluster-bootstrap CI | archived p | exact p |
|---|---:|---|---:|---:|
| Compilation (Compiled − RGB+WM) | +0.236111 (+23.6 pp) | [0.07639, 0.40278] = [7.6, 40.3] | 0.0267 (text 0.027) | 0.02734 |
| Full package (Full − RGB+WM) | +0.319444 (+31.9 pp) | [0.16667, 0.47222] = [16.7, 47.2] | 0.00585 (text 0.0059) | 0.00537 |
| Impact (Full − Compiled) | +0.083333 (+8.3 pp) | [−0.01389, 0.19444] = [−1.4, 19.4] | 0.21755 (text 0.218) | 0.21875 |
| RGB+WM − planar | +0.138889 (+13.9 pp) | [0.05556, 0.23611] = [5.6, 23.6] | 0.0168 (text 0.017) | 0.015625 |

All signs are treatment minus comparator, as coded in `reanalyze_cumulative.py`: the +13.9-point contrast is **RGB+WM minus planar**, which is the direction the main text calls "planar-to-RGB." The analysis unit is the layout (12 clusters); the trial success counts are summed within layout, and the permutation is a layout-level sign-flip. That is the correct unit for this design. The paper explicitly calls the analysis post hoc (`rev_06:28`), and `rev_07:5` says the current tables report effect sizes/paired counts rather than confirmatory p values. No preregistration misrepresentation found. See F3 for the exact-vs-Monte-Carlo and Holm notes.

### Item 3 — Stage II: all requested numbers match

| claim | source | recomputed / verdict |
|---|---|---|
| 24/24 vs 13/24 | `stage_ii_stats.json:596,624` (`pooled_24_calibrated`) | match |
| layout sign-flip p=0.00391 | recomputed from four eval summaries via `scripts/analyze_v3_review_evidence.py:37-73` and `scripts/analyze_stage_iii_pairs.py:20-44` | exact 0.00390625; match |
| MAE 9.413 / 5.413 / 6.300 | planar 9.412854 (`stage_ii_stats.json:130`); system `h_sys_mm` 5.413279 (`scripts/analyze_v3_review_evidence.py:95`, `vision_samples.jsonl` OOD); network 6.300 (`stage_ii_stats.json:129`) | match, with F4 definitional caveat |
| 36/36 low-PnP drift observations, 12 layouts × 3 | `stage_ii_stats.json:132-133` (`low_pnp_fn_total=36`, `low_pnp_fn_recall=1.0`); raw `vision_samples.jsonl` has 36 `is_low_residual_fn`, all drifted, across 12 seeds, 3 each | match |
| 12/12, 12/12, 10/12 (misleading) | `eval_ood_v2` + `eval_ood_100plus_v2` | match (F10) |
| 12/12, 11/12, 3/12 (hidden drift) | `eval_hidden_drift_ml6` + `eval_hidden_drift_100plus` | match (F10) |
| 24/24, 23/24, 13/24 pooled | `pooled_24_calibrated` | match |
| 16/18 vs 12/18, p=0.125 | diagnostic vs **rule-based 4-stage WM** | numbers match this comparator; label wrong (F1) |

Also verified: AUROC 0.8892 over 300 OOD rollouts (`stage_ii_stats.json:53`, `:30`); the 300 OOD count is 300; the 240 OOD clicks are from 40 layouts (`vision_samples.jsonl` OOD split, 40 unique `env_seed`); the five-member model is the K=5 ensemble (`experiments/stage_ii_virtual_space/report/STAGE_II_REPORT.md:5`).

### Item 4 — Stage III: all requested numbers match

| claim | source | recomputed / verdict |
|---|---|---|
| 52/54 vs 30/54 | `stage_iii_stats.json:700,719`; `stage_iii_paired_stats.json:111-127` | match |
| layout sign-flip p=0.03125 | `stage_iii_paired_stats.json:126`; exact enumeration 2/2^6 | match |
| suites 18/18, 17/18, 17/18 | `stage_iii_stats.json:45,276,507` | match |
| Impact 17/18 vs 11/18, p=0.0703 | `stage_iii_paired_stats.json:77-81` | match; p attribution caveat (F2) |
| Suite 2C 1/5, 4/6, 5/6 | `suite2_spoken_conflict/stage_iii_eval_summary.json` per-slot `llm_decisions`; `scripts/analyze_v3_review_evidence.py:184-206` | match: feedback 5/6, first-feedback override 1/5, realigned 4/6, success 5/6 |
| 85/85 full-agent calls, no fallback/downgrade | `stage_iii_stats.json:1107-1110` | match for the full agent: 18+31+36=85, 0 fallbacks, 0 API errors, 0 downgrades; the literal-Qwen ablation adds 30 calls with 1 fallback/1 error (F12) |

Also verified: both-solved 29, agent-only 23, baseline-only 1, neither 1; net gains `(5,1,4,4,3,5)` for seeds `(1,2,4,7,9,11)` (`stage_iii_paired_stats.json:111-126`); per-suite condition-level A/B and McNemar values in `floats/tab_stage_iii_master.tex:10-24` exactly match the recomputation (13/0→0.000244; 9/0→0.00391; 7/0→0.0156; 14/0→0.000122; 7/1→0.0703; 34/0→1.16e−10; 23/1→2.98e−6). First-success and capped-trial means in the table also recompute from the per-slot logs (e.g., regex 8.6000/11.7778; click+WM 6.4444/9.7222; conflict Qwen 5.1176/5.5556; Impact Qwen 4.8824/5.3333; pooled 4.77/5.07).

The Stage III per-suite p values are condition-level and assume independent pairs; the paper says so. The pooled layout-level sign-flip is the appropriate sensitivity analysis. The six-layout limitation is acknowledged.

**Supplement Table S4 (extension).** `floats/tab_stage_iii_extension.tex:9-10` reports SemLang Qwen 6/6, primary click+WM 3/6, secondary regex 1/6, SmolLM3 3/6; Impact Qwen 5/6, primary static WM 2/6, secondary Stage I rule 1/6. I verified these from `output/roadmap-20261125/suite1_new_layouts_b12/paired_extension.json`, `suite3_new_layouts_b12/paired_extension.json`, and `suite1_smollm3_b12/paired_models.json` (the new-held-out cohorts of six layouts each). Match.

### Item 5 — Panda / thermal / GRU: all match; one selective-comparison caveat

| claim | source | verdict |
|---|---|---|
| Panda full 8/10 misleading, 7/10 noisy; static 0/10 misleading; B4 10/10 both, 2.00 queries; full 1.20 misleading | `experiments/external_robosuite/robosuite_bbo_summary.json:176-194`; table `robosuite_bbo_table.md:12-18` | match |
| Panda paired p=0.0078 (8 full-only, 0 static-only) | `robosuite_bbo_summary.json:253-259` | match (0.0078125) |
| Removing stage credit 8/10 and 9/10 vs full 7/10 and 8/10 | `robosuite_bbo_table.md:10,16` vs `:12,18` | match |
| Thermal full 6/6, 4.0 trials, 1 query; constrained BO 6/6, 5.5 | `experiments/external_autobio_lid/autobio_lid_bbo_table.md:13-18` | match; scheduled B4 is 3.5 trials (F7) |
| Thermal full vs static-prior BO: 6/6 vs 4/6, p=0.50 (2 full-only, 0 static-only) | `autobio_lid_bbo_summary.json` paired misleading B2: `full_only=2`, `comparator_only=0`, `mcnemar_exact_two_sided=0.5` | match |
| 864 rollouts / 72 episodes / 0 errors | `autobio_lid_bbo_summary.json` (`completed_jobs=72`, `total_rollouts=864`, `runtime_error_count=0`) | match |
| GRU 13/32 vs static 14/32; empty 14/32; shuffled 14/32; Brier 0.0773 vs 0.0904 | `output/roadmap-20261125/temporal_closed_loop/summary.json:54,92,95,133,153,191,194,232` | match |
| 2,304 simulations / 0 errors | six rows × 384 `budgeted_rollouts`, `runtime_errors=0` | match |
| Fixed-trace Brier 0.1743→0.1242 | `output/roadmap-20261125/temporal_train/report.json` (`features_static.archived.stage_brier_after_first=0.174311`; `features_gru.archived=0.124239`) | match |

Important provenance note: the full Panda and thermal BBO numbers are **not** in `output/roadmap-20261125/robosuite_round_reference.json` or `thermal_cycler_reference.json`. Those files contain a 6-seed 5/6 reference trajectory and a single reference run, respectively. The 10-seed/6-seed comparison logs are in `experiments/external_robosuite/` and `experiments/external_autobio_lid/`. Cite those paths in the data-availability statement or supplement.

### Other supplement tables checked

- **S2 controlled recovery** (`floats/tab_controlled_recovery.tex:8-14`): static 4/12, fixed order 7/12, dual evidence 11/12; mean queries 0.00/1.42/1.25. Source `experiments/remote_webar4070_v2/paired_recovery_3method_summary.json` (`by_method_overall`: 4/12, 7/12, 11/12; queries 0.00, 1.42, 1.25). Match.
- **S5 contact audit** (`floats/tab_cap_body_audit.tex:10-14`): historical stage-I-v2 83 body / 201 cap / 180 cap-top successes (`cap_body_audit_summary.json:36-38`); Pilot A 5/6 vs 6/6, winning pad body 5/5 and 6/6 with zero cap hits, cap-pad trials 8/72 and 4/72 (`:899-923`). Match.
- **S14 archived three-arm** (`sections/sec_11.tex:13-15`): 0/12, 7/12, 11/12; first 13.00, 9.50, 5.33; calls 0/0/35; fallbacks 0/0/9; episode times 40.7, 79.3, 167.2; mean including compile 201.4; 7 cap-only and 4 mixed first-success contacts. Source `experiments/cumulative_tube_recovery/summary.json` and `episodes.jsonl`; recomputed and match. The "nine fallbacks among 35 calls" is also consistent with the archived `llm_stats` (2 compiler + 7 Impact fallbacks).
- **S3 Stage II master** (`floats/tab_stage_ii_master.tex:10-25`): every success/first-success/realign/query entry matches `stage_ii_stats.json` (multi-seed, Bio-Lab, E2E suites).
- **S4 Stage III extension**: match (see Item 4).
- **S15/S16**: match (see Item 5).

The remaining supplement tables (S6–S13 in `sections/sec_10.tex`, the AutoBio 7D/overlap80/multilayout6 tables) are not cited by the main text. I did not rederive every row; the main-text claims that depend on them are the Panda/thermal/GRU rows in S15/S16, which I did verify.

---

## 3. Non-empirical protocol numbers (study and calibration)

These are design/power claims, not results, but they contain quantitative assertions:

- **Operator study design.** `rev_04_study.tex:15` specifies a 2×3 within-subject design with three scored vignettes per cell: \(2 \times 3 \times 3 = 18\) scored rounds per participant, preceded by two unscored practice rounds. Arithmetic correct.
- **Power.** `rev_04_study.tex:38` says participant random-intercept SD 0.6, vignette SD 0.4, 24 participants, three vignettes per cell, pooled power above 0.99 at 1.0 log-odds (reported 0.996, 95% Monte Carlo interval 0.992–1.0), and Holm-adjusted per-scenario power 0.62–0.76 at 1.0 and 0.86–0.95 at 1.3. `analysis/power_sim.py:40-41` uses those SDs and three vignettes per scenario; `analysis/power_results.json` for n=24 gives pooled 0.996 with MC interval [0.9921, 0.9999], and Holm-adjusted per-scenario 0.616/0.660/0.758 at 1.0 and 0.864/0.876/0.947 at 1.3. These match the stated ranges. The per-scenario contrasts are explicitly secondary and Holm-corrected; the pooled contrast is primary. **Caveat:** the simulation's scenario×vignette random effect is shared across C1 and C2 (`power_sim.py:41` has no condition dimension), whereas the current protocol uses disjoint vignette instances per condition (`rev_04_study.tex:15`). The power numbers are therefore an approximation to the planned design, not an exact simulation of it; describe them accordingly or update the simulation to use condition-specific vignette draws.
- **Calibration design.** `rev_05_calibration.tex:15` specifies 12 elevation–distance–offset cells × five target heights × two sessions = 120 measured clicks (equivalently \(3 \times 2 \times 2 \times 5 \times 2 = 120\)). Arithmetic correct. The 90 s trial limit and 60–75 min session are protocol choices, not results.
- **No results.** The study and calibration result sections are PENDING (`rev_04:50-51`, `rev_05:24-25`), so no empirical claims are being made there.

---

## 4. Preregistration check

**Result: pass.** I searched all revised sections, floats, the supplement, and the response letter for `pre-regist*`, `pre-specif*`, `primary endpoint`, `confirmatory`, and `post hoc`.

- `rev_06:28` explicitly states: "The trial-level analysis is post hoc on the archived 12 layouts"; "the current numbers remain exploratory"; and "The revision protocol on the 4070 workstation pre-registers trial-level success over 24–30 layouts."
- `rev_07:5` states: "The revision protocol therefore adds 24–30 fresh layouts and a trial-level primary endpoint; the current tables report effect sizes and paired counts rather than treating every p value as confirmatory."
- The abstract (`main_revised.tex:40,46`) reports only the binary 12/12 vs 10/12 p=0.50 and does not present the trial-level result as preregistered.
- `SIM_HARDENING_4070.md` §4 and `RESPONSE_TO_REVIEW.md` §"Confirmatory design" consistently describe the **rerun** as pre-registered and the **current 12-layout results** as exploratory.

No violation. The only adjacent wording issue is F8 (the intro contribution still calls the operator study "preregistered" while the study section now says it "will be preregistered" and the OSF ID is pending), which is unrelated to the five-arm trial-level analysis.

---

## 5. Analysis-unit assessment

| comparison | unit used | assessment |
|---|---|---|
| Five-arm binary | 12 layouts, exact McNemar | Correct; 12 layouts is underpowered, acknowledged. |
| Five-arm trial-level | layout-level trial-success-rate differences; layout as cluster; sign-flip/bootstrap | Correct unit; 12 clusters, exact enumeration feasible. Trial-level success is not treated as independent. |
| Stage II pooled 24 | layout-level net binary differences; 12 layouts × 2 perturbations; two-sided sign-flip | Correct unit. The condition-level Fisher p=0.000221 in `stage_ii_stats.json` would be anti-conservative; the paper uses the layout p, which is appropriate. |
| Stage II n=18 | layout-level sign-flip over 6 layouts; condition-level McNemar also reported | Correct unit, but the 12/18 label is wrong (F1). |
| Stage III per-suite | condition-level exact McNemar, explicitly exploratory and independent-pairs assumed | Transparent; potentially anti-conservative because each layout contributes three scenarios. |
| Stage III pooled | layout-level net differences, all 2^6 sign flips | Correct unit; six layouts acknowledged as low-resolution. |
| Panda/thermal | paired exact McNemar at seed level | Correct; small n (10/6) acknowledged in supplement. |
| Temporal | per-layout success, paired McNemar p=1.0 | Correct; the Brier comparison is on each policy's own selected trials, and the text says so. |

No wrong-unit error found in the main-text claims.

---

## 6. Exact source map (for the editorial checks)

**Five-arm.**
- `experiments/cumulative_tube_recovery/editor_matched/summary.json:32-97` (arms), `:99-141` (paired).
- `experiments/cumulative_tube_recovery/editor_matched/episodes.jsonl` (12 lines; line 4 = seed 202, line 6 = seed 206, line 7 = seed 205, line 11 = seed 211).
- `experiments/cumulative_tube_recovery/editor_matched/README.md:12-20`.
- Times including compile: `scripts/analyze_v3_review_evidence.py:101-118`.
- Trial-level reanalysis: `/tmp/webar_revision/analysis/cumulative_reanalysis.json:90-209`; `/tmp/webar_revision/analysis/reanalyze_cumulative.py:61-75,120-151`.

**Stage II.**
- `experiments/stage_ii_virtual_space/report/stage_ii_stats.json:30` (OOD count 300), `:53` (AUROC 0.8892), `:91` (scalar AUROC 0.9044), `:121-133` (vision metrics), `:424,452,466` (n=18 rule/stage/diagnostic), `:596,610,624` (pooled 24), `:964` (54 calls), `:1001-1006` (n=18 Fisher), `:1037-1042` (pooled Fisher).
- System-MAE computation (`h_sys_mm`): `scripts/analyze_v3_review_evidence.py:83-95`.
- Per-regime per-slot logs: `experiments/stage_ii_virtual_space/{eval_ood_v2,eval_ood_100plus_v2,eval_hidden_drift_ml6,eval_hidden_drift_100plus}/stage_ii_eval_summary.json`.
- n=18 logs: `experiments/stage_ii_virtual_space/{eval_diag_ml6_hidden_drift,eval_diag_ml6_hidden_drift_opt12}/stage_ii_eval_summary.json`.
- MAE and 36/36: `experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/vision_samples.jsonl`; `scripts/analyze_v3_review_evidence.py:83-95`.

**Stage III.**
- `experiments/stage_iii_agentic/report/stage_iii_stats.json:45,276,507,700,719,738,1107-1110`; `floats/tab_stage_iii_master.tex:10-24`.
- Paired: `experiments/stage_iii_agentic/report/stage_iii_paired_stats.json:77-126`.
- 2C actions: `experiments/stage_iii_agentic/suite2_spoken_conflict/stage_iii_eval_summary.json` per-slot `qwen_verified_wm.llm_decisions`; `scripts/analyze_v3_review_evidence.py:184-206`.
- Extension table S4: `output/roadmap-20261125/suite1_new_layouts_b12/paired_extension.json`, `suite3_new_layouts_b12/paired_extension.json`, `suite1_smollm3_b12/paired_models.json`.

**Panda / thermal / temporal.**
- `experiments/external_robosuite/robosuite_bbo_summary.json:150-194,253-259`; `robosuite_bbo_table.md:7-18`.
- `experiments/external_autobio_lid/autobio_lid_bbo_summary.json` (`completed_jobs=72`, `total_rollouts=864`, `runtime_error_count=0`, per-run rows); `autobio_lid_bbo_table.md:7-18`.
- `output/roadmap-20261125/temporal_closed_loop/summary.json:54,92,95,133,153,191,194,232,235,273,276,314`.
- `output/roadmap-20261125/temporal_train/report.json` (features_static/features_gru archived `stage_brier_after_first`).

**Contact audit.**
- `experiments/cap_body_audit/cap_body_audit_summary.json:36-38` (83/201/180), `:899-923` (Pilot A 5/6 vs 6/6, body 5/5 and 6/6, cap-pad 8/72 and 4/72); `floats/tab_cap_body_audit.tex:10-14`.

---

## 7. Reproduction commands (light, read-only)

```bash
# Five-arm trial-level reanalysis: reproduced identical parsed JSON
third_party/.venv_autobio/bin/python analysis/reanalyze_cumulative.py \
  --episodes experiments/cumulative_tube_recovery/editor_matched/episodes.jsonl \
  --out /tmp/reanalysis_check.json

# Stage II per-regime counts, sign-flip p, and cumulative costs
cd scripts && ../third_party/.venv_autobio/bin/python \
  -c "from analyze_v3_review_evidence import analyze; import json; print(json.dumps(analyze(), indent=2))"

# Stage III paired stats
cd scripts && ../third_party/.venv_autobio/bin/python analyze_stage_iii_pairs.py
```

Exact sign-flip enumeration was performed with `itertools.product([-1, 1], repeat=12)` over the 12 `trial_rate_diffs_by_layout` values in `cumulative_reanalysis.json` (see F3 table).

---

## 8. Summary table of requested claims

| requested check | result |
|---|---|
| 0/7/7/10/12 | match |
| 0/144, 24/144, 20/144, 54/144, 66/144 | match |
| first-success 13.00/9.08/9.50/5.75/4.08 | match |
| times 40.4/77.6/76.0/102.4/137.6 | match; 102.4/137.6 include 18.07 s compile |
| p=1.0/0.375/0.50/0.0625 | match |
| +23.6 pp [7.6,40.3] p=0.027 | match effect/CI; p is MC 0.0267 (exact 0.02734) |
| +31.9 [16.7,47.2] p=0.0059 | match effect/CI; p is MC 0.00585 (exact 0.00537) |
| +8.3 [−1.4,19.4] p=0.218 | match effect/CI; p is MC 0.21755 (exact 0.21875) |
| +13.9 [5.6,23.6] p=0.017 | match effect/CI; p is MC 0.0168 (exact 0.015625) |
| Stage II 24/24 vs 13/24, p=0.00391 | match |
| Stage II MAE 9.413/5.413/6.300 | match; 5.413 is `h_sys_mm`, pure cylinder is 0.741 |
| Stage II 36/36 | match |
| Stage III 52/54 vs 30/54, p=0.03125 | match |
| Stage III suites 18/18, 17/18, 17/18 | match |
| Stage III Impact 17/18 vs 11/18, p=0.0703 | match; p applies only to static comparator |
| Stage III 2C 1/5, 4/6, 5/6 | match |
| Stage III 85/85 calls | match for the full agent; 30 ablation calls with 1 fallback are outside the 85/85 denominator (F12) |
| Panda 8/10 vs 0/10, p=0.0078; 10/10; 1.2 queries | match |
| Thermal 6/6, 4.0 vs 5.5, one query | match vs constrained BO; B4 is 3.5 (F7) |
| GRU 13/32 vs 14/32; 14/32 empty/shuffled; Brier 0.0773 vs 0.0904 | match |
| trial-level analysis not presented as pre-registered | pass (explicitly post hoc) |

**Net assessment.** The numerical backbone of the revision is sound. The one item that must be corrected before submission is F1 (the "12/18 for the rule" sentence); F2, F3 and F12 should be corrected for precision/attribution; F4–F6, F10 and F11 are definitional/traceability improvements; F7–F9 are framing/context notes.
