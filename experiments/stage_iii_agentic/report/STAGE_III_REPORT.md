# Stage III Apple-Aligned Agentic Upgrade Report

The manuscript uses the later [paired analysis](stage_iii_paired_stats.json). It records 23 agent-only and one baseline-only success across 54 matched conditions. All six layouts had a positive net gain against the primary comparator (layout-level sign-flip sensitivity analysis, `p=0.03125`). For Impact against the static world model, the exact condition-level McNemar result is `p=0.0703` (seven agent-only successes and one baseline-only success). The unpaired tests below are retained as part of the original report.

## 1. Pooled Across-All-Suites Proof (n = 54 Matched AutoBio MuJoCo Episodes per Track)
- **Full Stage III Agentic Qwen (`SemLang + 50Hz/WM Verification + Impact-Aware WM`)**: **`52/54 (96.3%)`**, mean capped round **`5.07`**.
- **Matched Non-LLM Rule + 4-Stage WM Baseline (`nolang_wm + rule_stage_wm + rule_stage_wm_h0`)**: **`30/54 (55.6%)`**, mean capped round **`8.91`** (two-sided Fisher `p = 6.078e-07`, Mann-Whitney `cap@13` `p = 1.010e-05`).
- **Secondary Ablations (`regex_wm + naive_spoken_llm + rule_h0`)**: **`18/54 (33.3%)`**, mean capped round **`10.74`** (Fisher `p = 1.336e-12`).
- **Live Qwen (`qwen38`) Reliability Across All 54 Agentic Episodes**: **`85/85` calls succeeded with `0` fallbacks, `0` API errors, `0` schema downgrades** (`201,950` prompt tokens, `40,041` completion tokens).

## 2. Suite-by-Suite Results & Exact Statistical Tests
| Suite | Method | Success | Mean First-Succ | Mean Cap@13 | Fisher `p` vs Qwen | Mann-Whitney `cap@13` `p` | LLM Calls/FB/Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Suite 1: SemLang (n=18, H=0) | `regex_wm` | 5/18 (27.8%) | 8.60 | 11.78 | `7.416e-06` | `1.454e-06` | --- |
| Suite 1: SemLang (n=18, H=0) | `nolang_wm` | 9/18 (50.0%) | 6.44 | 9.72 | `1.033e-03` | `3.220e-04` | --- |
| Suite 1: SemLang (n=18, H=0) | **`qwen_semlang_wm`** | **18/18 (100.0%)** | **4.33** | **4.33** | --- | --- | 18 / 0 / 0 |
| Suite 2: Spoken Verify (n=18, H=2) | `rule_stage_wm` | 10/18 (55.6%) | 5.90 | 9.06 | `1.777e-02` | `2.052e-02` | --- |
| Suite 2: Spoken Verify (n=18, H=2) | `naive_spoken_llm` | 10/18 (55.6%) | 5.20 | 8.67 | `1.777e-02` | `5.542e-02` | 30 / 1 / 1 |
| Suite 2: Spoken Verify (n=18, H=2) | **`qwen_verified_wm`** | **17/18 (94.4%)** | **5.12** | **5.56** | --- | --- | 31 / 0 / 0 |
| Suite 3: OOD Physics Impact (n=18, H=0) | `rule_h0` | 3/18 (16.7%) | 5.67 | 11.78 | `4.062e-06` | `1.379e-05` | --- |
| Suite 3: OOD Physics Impact (n=18, H=0) | `rule_stage_wm_h0` | 11/18 (61.1%) | 4.73 | 7.94 | `4.075e-02` | `1.207e-01` | --- |
| Suite 3: OOD Physics Impact (n=18, H=0) | **`qwen_impact_wm`** | **17/18 (94.4%)** | 4.88 | **5.33** | --- | --- | 36 / 0 / 0 |
