# Independent Zero-Trust Red-Team Audit Report — v5 Major Revision Package

- **Audit Date**: 2026-11-28
- **Auditor Role**: Independent Red-Team Auditor (Springer *Virtual Reality* Associate Editor + Senior Robotics/HCI Reviewer)
- **Audited Commit**: `5658b1d` (`feat(v5): close Major Revision — live Qwen recovery benchmark, 8-arm Table 7, HRI Scheme A, and v5 PDFs`)
- **Primary Targets**:
  - `output/pdf/webar_bbo_v5_advisor_review.pdf` (38 pp., 9 Tables, 6 Figures)
  - `output/pdf/webar_bbo_v5_supplement.pdf` (28 pp., 22 Tables, 10 Figures)
  - `output/pdf/ADVISOR_REVIEW_BRIEF_v5_20261128.md`
  - Raw JSONL ledgers (`pool_24`, `table7_attribution`, `revision_20261128_unseen12`, `camera_oblique_real`)
  - Evaluation & HRI study code (`eval_recovery_action_selection.py`, `eval_table7_attribution.py`, `paper/revision_20261126/study/`)

---

## Executive Verdict: **HOLD FOR P0 FIXES**

| Severity | Count | Summary |
| :--- | :---: | :--- |
| **P0 (Critical — Must Fix Before Sending)** | **3** | (1) `false_alarm` regime contamination (5/12 seeds failed at `grasp` with `22–87 mm` approach Z-error, never reaching the barrier) + factually incorrect Discussion diagnosis; (2) Undisclosed post-`REPICK` mechanics asymmetry driving the touted `12/12` vs `6/12` `wrong_click` body-zone win (and spurious-realign widening driving `false_alarm` `0/12` vs `2/12`); (3) Server-to-browser payload leakage of `scenario`, `vignette_id`, and variant-encoded `stimulus_url` in `hri_study.py:public_round()`. |
| **P1 (Important — Should Fix)** | **6** | (1) Colliding bar percentage labels in `Fig. 6` (contradicting Brief's visual-QA claim); (2) Wrong figure number (`Fig. 3` instead of `Fig. 4`) twice in `ADVISOR_REVIEW_BRIEF_v5_20261128.md`; (3) Orphaned unreferenced `Fig. 2` floating in Sec. 2.1; (4) A 1-line stage-gated deterministic rule (`0 LLM`) ties `full_policy` (`30/36`, `5/24` false realigns) on Table 9; (5) Pre-Scheme-A training video (`hri_operator_training_zh.mp4`) lacks a caveat in guide/brief; (6) Label/whisker collision in `Fig. 4(b)` + stale `1280×800` viewport spec in Sec. 4.3 (`1360×840` in code). |
| **P2 (Minor / Observation)** | **6** | Empty `[PENDING: ]` colon rendering & float ordering on Table 5; Table 7 caption ("12-contrast") vs Table S21 row count (11/9) & `-0.0` signed zeros; mid-round browser F5 reload resets in-memory `initialChoice`; small screenshot font in `Fig. 3` + ~405-word Abstract; `Author Names Pending` on Supplement p. 1; three untracked workspace items in `git status`. |

**What Passed with 100% Ground-Truth Integrity (No Re-Computation Defects Found)**:
- **Every single quantitative number** across Table 6, Table 7, Table 9, Fig. 4, Fig. 6, Table S18–S22, Layout 206 walkthrough, generic-prompt ablation, and HRI Table 4 / Monte Carlo power was independently recomputed from raw JSONL / JSON ground truth and **matched 100.0% to reported precision**.
- **Zero unresolved LaTeX / BibTeX errors** (`0 ??`, `0 [?]`, `0 DO NOT SUBMIT`, `0 "stability cliff"`, `0 "decision threshold"`, `0` stale `6-arm` / `0 camera trials` / `12 layouts` claims; `0 [PENDING]` in Sections 5–8 and Supplement body).
- **100% SHA-256 verification** across all 6 `SHA256SUMS` manifests (1,056 files total) and **zero edits** to frozen directories (`paper/latex/`, `experiments/pilot_1130/`, `experiments/remote_webar4070_v2/`, `third_party/AutoBio/`).
- **Table 7 new attribution arms** (`stage_i_cylinder_no_wm`, `stage_i_ii_cylinder_wm_handcrafted`) verified fair, zero-leakage, and non-strawman.
- **HRI `initial_choice` / `initial_decision_time_s`** verified immutable across subsequent button toggles, ZH/EN live language switches, and in-app status refreshes (`25/25` unit tests pass).

---

## P0 Findings (Critical — Must Fix Before Sending)

### P0-1. `false_alarm` Regime Contamination (5/12 Seeds Never Reached the Barrier) & Factually Incorrect Diagnosis in Discussion
- **Locations**:
  - `paper/revision_20261126/tools/eval_recovery_action_selection.py` (lines 193–210, 278–308)
  - `experiments/recovery_action_selection/revision_20261128_unseen12/episodes.jsonl`
  - `paper/revision_20261126/sections/rev_06_simulation.tex` (lines 99, 130; Main PDF pp. 30–31)
  - `paper/revision_20261126/sections/rev_07_discussion.tex` (line 5; Main PDF p. 33)
- **Reproduced Evidence**:
  - The benchmark defines `false_alarm` as *"0 mm registration drift, valid initial barrel grasp, raised 192 mm central shield causing transport `BARRIER_COLLISION` plus noisy 4.2 mm false drift alarm"* with hardcoded oracle `PHYSICAL_REFINE` across all 12 unseen layouts (`300..311`).
  - Independent inspection of all 12 `false_alarm` pre-recovery rollouts (`t=1, 2`, identical across all 4 arms) reveals a **clean binary split**:
    - **7/12 seeds (`300, 303, 305, 306, 307, 310, 311`)** achieved a valid initial grasp (`grip_N = 88.9–131.2 N`, `SOLID_GRASP_AND_LIFT`) and failed downstream at `transport` (`BARRIER_COLLISION: 25.7–113.3 N`). On these **7/7** layouts, `full_policy` achieved **`7/7 (100.0%)` `PHYSICAL_REFINE`** and **`7/7 (100.0%)` completion**.
    - **5/12 seeds (`301, 302, 304, 308, 309`)** **failed at `grasp` on BOTH `t=1` and `t=2`** with `obs_grip_N = 0.0 N`, `realized_contact_mode = 'none'`, and **`APPROACH_Z_ERR_HIGH`** (`28.7/29.5 mm` on `301`, `26.5/28.3 mm` on `302`, `87.3/85.2 mm` on `304`, `21.6/24.5 mm` on `308`, `70.5/76.8 mm` on `309`). None of these 5 seeds ever grasped the tube or touched the 192 mm barrier!
  - Faced with `0.0 N` air-grasp + `21.6–87.3 mm` approach Z-error + `4.2 mm` fiducial spike + an operator demanding recalibration, `full_policy` rationally chose `REALIGN` on all `5/5` contaminated seeds—and `full_policy`, `simple_rule`, and `fixed_realign` all scored **`0/5` completion** on those exact 5 seeds (even `fixed_repick` solved only `1/5`, seed 304 at trial 11).
- **Why It Is Critical**:
  1. Labeling `oracle_action = PHYSICAL_REFINE` on 5 layouts whose initial grasp itself failed with `22–87 mm` approach Z-error violates the regime's stated premise (*"valid initial barrel grasp... causing transport `BARRIER_COLLISION`"*).
  2. `rev_07_discussion.tex:5` (Main PDF p. 33) states *"underscoring that noisy residual spikes under tall-barrier contact still pose a non-trivial boundary for frozen zero-shot conflict verification"*—which is **factually false**: under actual tall-barrier contact (`7/7`), zero-shot conflict verification succeeded `100%`; all `5/5` errors were pre-grasp approach-error failures that mimicked air-grasp drift in telemetry.
- **Required Fix**: Explicitly audit and disclose this `7/7` barrier-reached vs `5/5` pre-grasp `APPROACH_Z_ERR_HIGH` split in Sec. 6.3, Table 9 footnote, Table S22, and Sec. 7 (removing the false "under tall-barrier contact" attribution), or diagnose and fix the initial `112 mm` approach-Z collision on seeds `301/302/304/308/309` if 12/12 valid-grasp false alarms are desired.

### P0-2. Undisclosed Post-`REPICK` Mechanics Asymmetry Driving the `12/12` vs `6/12` `wrong_click` Body-Zone Result (and Spurious-Realign Widening on `false_alarm`)
- **Locations**:
  - `paper/revision_20261126/tools/eval_recovery_action_selection.py` (lines 183–187, 332–343, 407–453, 699–710, 728)
  - `paper/revision_20261126/main_revised.tex` (line 43; Main PDF p. 2)
  - `paper/revision_20261126/sections/rev_06_simulation.tex` (lines 123, 129–130; Main PDF pp. 30–31)
  - `paper/revision_20261126/sections/rev_07_discussion.tex` (line 5; Main PDF p. 33)
  - `paper/revision_20261126/sections/rev_08_conclusion.tex` (line 4; Main PDF p. 35)
- **Reproduced Evidence**:
  - On `wrong_click`, all three arms `fixed_repick`, `simple_rule`, and `full_policy` start from bit-identical `t=1, 2` rollouts (`0` mismatches) and ALL THREE choose the identical first recovery action **`REPICK` `12/12 (100%)`**.
  - Despite identical discrete action selection, the manuscript repeatedly highlights `full_policy`'s **`12/12 (100.0%)`** body-zone compliance vs **`6/12 (50.0%)`** for `simple_rule` and `fixed_repick` (Abstract, Fig. 6(b) green callout, Sec. 6.3, Sec. 7, Sec. 8) without explaining the cause.
  - Reading `eval_recovery_action_selection.py` and raw `episodes.jsonl` reveals that **`full_policy` does NOT execute the same `REPICK` update as `simple_rule` / `fixed_repick`**:
    - `wrong_click` provides `spoken_feedback` containing explicit numeric bounds: *"...please re-pick `grasp_height` higher onto the tube barrel around 100 to 116 mm..."* (lines 184–186).
    - `fixed_repick` and `simple_rule` ignore `spoken_feedback` on `REPICK` and hardcode `bound_adjustments=[grasp_height: (0.098, 0.120), grip_width: (0.012, 0.022)]` with `wm_stage_trust_updates={}` (`grasp` trust remains `1.0`).
    - `full_policy` (`SpokenConflictVerifier`) extracts `grasp_height: [0.100, 0.116]` (7/12 seeds: `301, 303, 306, 308, 309, 310, 311`) or `[0.095, 0.120]` (5/12 seeds: `300, 302, 304, 305, 307`) AND lowers `wm_stage_trust["grasp"] = 0.85` on all 12/12 seeds. Lines 702–709 apply these overrides via `_compose_effective_bounds` on top of `_make_repick_barrel_hint()`, directly suppressing the WM's `cap_zone` (`108–120 mm`) preference and doubling body-zone success (`12/12` vs `6/12`, `83/144` vs `61/144` trial successes).
  - **Symmetric finding on `false_alarm` (`0/12` vs `2/12` body-zone)**: `fixed_realign` and `simple_rule` obtained `2/12` body-zone (seeds `300, 307`, winning at `105.1 mm` and `105.0 mm`) **solely** because `_relax_grasp_hints_after_realign()` (line 339) widened `hint_grasp_point` downward from `[104, 120] mm` to `[98, 122] mm` after an *erroneous* `REALIGN`, whereas `full_policy`'s `7/7` correct `PHYSICAL_REFINE` actions rightly preserved the initial valid `112 mm` (`[104, 120] mm`, mostly `cap_zone`) click and solved all `7/7` in `cap_zone` (`111.0–119.2 mm`).
- **Why It Is Critical**: Presenting `12/12` vs `6/12` inside a "recovery-action selection" table/figure without disclosing that `full_policy` parses spoken `[100, 116] mm` bounds and discounts grasp trust (`0.85`) while `simple_rule`/`fixed_repick` execute a fixed `[98, 120] mm` macro conflates *action selection* with *post-selection bound/trust shaping*—an immediate target for a hostile reviewer.
- **Required Fix**: Explicitly explain both post-action mechanisms in Sec. 6.3 and Table S22, and qualify the `12/12` `wrong_click` mention in Abstract, Fig. 6(b), Discussion, and Conclusion as reflecting combined `REPICK` + spoken-bound/trust refinement rather than a discrete-action difference.

### P0-3. HRI Study `public_round()` Leaks `scenario`, `vignette_id`, and Variant-Encoded `stimulus_url` Over the Wire
- **Locations**:
  - `paper/revision_20261126/study/hri_study.py` (lines 360–398, specifically lines 375–377 and 396)
  - `paper/revision_20261126/sections/rev_04_study.tex` (line 18; Main PDF p. 15)
- **Reproduced Evidence**:
  - `hri_study.py:372-377` constructs the client-facing `/api/status` and `/api/start` payload with:
    ```python
    "scenario": spec["scenario"],       # "S1" | "S2" | "S3"
    "vignette_id": spec["vignette_id"], # "S1_v1" (parity encodes delta_concordance!)
    "stimulus_url": stimulus_url,       # "/stimuli/S1_v1.png"
    ```
  - While `public_round()` correctly strips `correct_action`, `oracle`, `true_height_mm`, `drift_mm`, and `delta_concordance`—and `app.js:sanitizeStatus()` drops `scenario` and `vignette_id` before DOM rendering—the raw HTTP JSON response **still exposes `scenario` and `vignette_id`**, AND `<img id="stimulus-img" src="/stimuli/S1_v1.png">` **enters the live DOM**. Because `v0/v2/v4` are concordant and `v1/v3/v5` are conflicting (`hri_study.py:58-59`), any technically literate participant checking the image URL or Network tab sees both the scenario ID and `delta_concordance` parity.
  - Note also that `test_hri_study.py:223-257, 586-590` only asserts `delta_concordance` and `correct_action` are absent, never testing that `scenario` and `vignette_id` are stripped from `public_round()`.
- **Required Fix**: Remove `"scenario"` and `"vignette_id"` from `public_round()` entirely, map stimulus files to opaque non-semantic filenames/routes (e.g., `/stimuli/<sha8>.png` or `/api/stimulus?participant=...&round=...`), and add an explicit unit test asserting neither `scenario`, `vignette_id`, `delta_concordance`, nor `S1/S2/S3` tokens appear anywhere in client payloads or DOM attributes.

---

## P1 Findings (Important — Should Fix)

### P1-1. Bar Percentage Label Collisions in `Fig. 6` (Contradicts Advisor Brief QA Claim)
- **Locations**: `paper/revision_20261126/figures/fig_recovery_action_selection.pdf`, `paper/revision_20261126/tools/plot_recovery_action_selection.py`, Main PDF p. 30, `output/pdf/ADVISOR_REVIEW_BRIEF_v5_20261128.md` (line 27)
- **Visual Inspection Evidence** (rendered `main_p-30.png` at 140 DPI):
  - **Panel (a) `True Drift`**: `91.7%` and `91.7%` physically overlap (`91.7%91.7%`).
  - **Panel (a) `Wrong Click`**: `100%`, `100%`, and `100%` collide into a single run-together string (`100%100%100%`).
  - **Panel (a) `Overall`**: `33.3%` and `33.3%` touch/overlap (`33.3%33.3%`).
  - **Panel (b) `Task Completion`**: `83.3%` and `83.3%` collide (`83.3%83.3%`), and the green callout box `20/36 overall (12/12 wrong_click)` draws an awkward leader line across the `Task Completion` / `p = 0.002` region.
- **Impact**: Directly contradicts `ADVISOR_REVIEW_BRIEF_v5_20261128.md:27` (*"视觉 QA 无遮挡重叠"*).
- **Recommended Fix**: Slightly reduce bar-value font size (e.g., 6.5–7 pt), widen group spacing or use integer/single-decimal compact formatting / vertical staggering for equal-height bars, reposition the Panel (b) annotation directly over the `Body-Zone Compl.` dark-teal bar, regenerate the PDF, and re-verify visually.

### P1-2. Wrong Figure Number (`Fig. 3` Instead of `Fig. 4`) in `ADVISOR_REVIEW_BRIEF_v5_20261128.md`
- **Location**: `output/pdf/ADVISOR_REVIEW_BRIEF_v5_20261128.md` (line 15, two occurrences)
- **Evidence**: Line 15 states `"主稿 Table 6 与 Fig. 3 并排呈现..."` and `"主稿 Abstract、Sec. 5 Table 6 & Fig. 3、Sec. 7–8"`. In `webar_bbo_v5_advisor_review.pdf`, inserting the new intro contrast figure (`Fig. 1`, p. 3) shifted the Belief View screenshot to **`Fig. 3`** (p. 14) and the physical calibration figure to **`Fig. 4`** (p. 22). (The compiled LaTeX PDF itself resolves `\ref{fig:physical_calibration}` to `Fig. 4` correctly.)
- **Recommended Fix**: Update both occurrences on line 15 of `ADVISOR_REVIEW_BRIEF_v5_20261128.md` from `Fig. 3` to `Fig. 4`.

### P1-3. Orphaned / Unreferenced `Fig. 2` (`fig:webar_bbo_loop`) Floating Inside Related Work
- **Locations**: `paper/revision_20261126/sections/rev_01_intro.tex` (lines 38–42), Main PDF p. 6
- **Evidence**: Full-text search across `main_revised.tex` and all `rev_01..rev_08.tex` confirms `fig:webar_bbo_loop` (`Fig. 2`, *"Spatial guidance and recovery in the simulated task"*) is **never referenced** in main text prose (`0` occurrences of `Figure 2` / `Fig. 2` outside its own caption), causing it to float detached into Section 2.1 (Related Work, p. 6).
- **Recommended Fix**: Cite `Figure~\ref{fig:webar_bbo_loop}` explicitly in Section 1.3 (overview of the three-layer loop) or move the float into Section 3.1 where `sec_03.tex` originally referenced it.

### P1-4. Hostile-Reviewer Vulnerability: A 1-Line Stage-Gated Deterministic Rule (`0 LLM`) Ties `full_policy` Exactly on Table 9
- **Locations**: `paper/revision_20261126/tools/eval_recovery_action_selection.py` (lines 421–465), `src/webar_bbo/stage_iii_agent.py` (line 1583), `rev_06_simulation.tex` (line 128), `rev_07_discussion.tex` (line 5)
- **Reproduced Evidence**:
  - `simple_rule` faithfully uses the frozen Stage II/III rule `(high_res and not wm_bad) or wm_drift`, which triggers `REALIGN` whenever `residual_mm > 2.5` **without checking whether failure occurred at `grasp`**.
  - Evaluating a trivial 1-line stage-gated rule `(high_res and bottleneck == "grasp" and not wm_bad) or wm_drift` on the exact same 36 unseen episodes in `episodes.jsonl` yields:
    - **1st-Action Accuracy**: **`30/36 (83.3%)`** (`true_drift` `11/12`, `wrong_click` `12/12`, `false_alarm` `7/12`)
    - **False Realigns**: **`5/24 (20.8%)`**
    - **Exact tie with live `Qwen3-8B` `full_policy` at `0` LLM calls!**
- **Impact**: A senior robotics reviewer will immediately notice that `simple_rule` is blind to downstream failure stage on `false_alarm` (`0/12`) and ask whether an LLM is needed for discrete action selection at all.
- **Recommended Fix**: Proactively acknowledge in Sec. 6.3 / Sec. 7 that `simple_rule` is the unmodified frozen Stage II/III threshold baseline, that adding stage-gating (`bottleneck == grasp`) closes the discrete-action gap on fixed telemetry schemas (`30/36`, `5/24` false realigns with 0 LLM calls), and that `full_policy`'s distinct value is open-language conflict interpretation and spoken bound/trust extraction rather than outperforming stage-gated heuristics on fixed flags.

### P1-5. Pre-Scheme-A Operator Training Video (`hri_operator_training_zh.mp4`) Lacks Caveat
- **Locations**: `output/video/hri_operator_training_zh.mp4` (`mtime 2026-11-28 17:52`), `paper/revision_20261126/study/OPERATOR_TRAINING_GUIDE_ZH.md` (lines 4, 63–71), `output/pdf/ADVISOR_REVIEW_BRIEF_v5_20261128.md`
- **Evidence**: `hri_operator_training_zh.mp4` was recorded at `17:52`, **31 minutes before** Scheme A (`hri_study.py` `18:23`) added conflicting-`Δ` variants (`v1/v3/v5`), the `deltaCaution` warning line in C2, and separated first-click/final-submit telemetry. Neither `OPERATOR_TRAINING_GUIDE_ZH.md` nor `ADVISOR_REVIEW_BRIEF_v5_20261128.md` alerts experimenters or the advisor that the recorded demo predates Scheme A.
- **Recommended Fix**: Either re-record `hri_operator_training_zh.mp4` against the Scheme A UI or add an explicit prominent caveat box in `OPERATOR_TRAINING_GUIDE_ZH.md` (Section 5) and `ADVISOR_REVIEW_BRIEF_v5_20261128.md`.

### P1-6. Label/Whisker Overlap in `Fig. 4(b)` & Stale `1280×800` Viewport Spec in Section 4.3
- **Locations**:
  - `paper/revision_20261126/figures/fig_physical_calibration.pdf` (Main PDF p. 22, rendered `main_p-22.png`)
  - `paper/revision_20261126/sections/rev_04_study.tex` (line 68; Main PDF p. 17) vs `paper/revision_20261126/study/web/app.js` (lines 34–35) and `styles.css` (lines 2, 130–131)
- **Evidence**:
  1. In `Fig. 4(b)` (`main_p-22.png`), the `7.67` label directly overlaps the vertical upper CI error bar on `High >43°`, `1.43` crowds the orange bar/CI next to `2.30`, and in `Fig. 4(c)` the `Low-PnP / High-Error danger zone:` box touches an orange circle near `(1.0, 14)`.
  2. `rev_04_study.tex:68` states *"a fixed 1280×800 browser viewport"*, whereas the actual frontend stage is **`1360×840`** (`app.js:34-35`: `STAGE_W = 1360; STAGE_H = 840;`, `styles.css:130-131`: `width: 1360px; height: 840px;`; meanwhile `styles.css:2` comment says `1360 x 820`, `web/README.md` says `1280 × 800`, and `OPERATOR_TRAINING_GUIDE_ZH.md:26` recommends `≥ 1440×900`).
- **Recommended Fix**: Offset numeric bar labels above the upper CI cap in `analyze_camera_calibration.py` (`make_publication_figure`), and harmonize Section 4.3, `styles.css` header comment, and `web/README.md` to **`1360×840`**.

---

## P2 Findings (Minor / Observations)

1. **P2-1. Table 5 `[PENDING: ]` Trailing Colon & Float Order (`rev_04_study.tex:79-99`, Main PDF p. 19)**: Calling `\pending{}` with an empty argument prints `[PENDING: ]` across all 18 cells, and Table 5 floats *above* Section 4.6 whose prose says *"The table below fixes the reporting format."* Use `\pending{TBD}` (or optional-arg macro) and add `[!htbp]` or adjust wording to `"Table~\ref{tab:study_results}"`.
2. **P2-2. Table 7 Caption ("12-contrast") vs Table S21 Printed Rows (11 / 9) & Signed `-0.0` (`rev_06_simulation.tex:19`, `supplement_revised.tex:224,240,255`, Supp PDF p. 25)**: Table 7 caption states *"Complete 12-contrast exact tests appear in Supplementary Table S21"*, whereas Table S21 prints 11 distinct rows in Panel A (merging identical `Planar 48/84` and `Planar 512` contrasts in prose) and 9 non-degenerate rows in Panel B. Also replace two `-0.0` signed zeros (`-0.0 [-9.4, +8.3]`, `+5.2 [-0.0, +10.8]`) with `0.0`.
3. **P2-3. Mid-Round Browser Hard Reload (F5) Edge Case (`paper/revision_20261126/study/web/app.js:606,1338-1346`)**: `initialChoice` and `initialChoiceTimeS` remain cleanly locked across subsequent clicks, live ZH/EN switches, and in-app "Refresh status", but reside only in JS RAM. A participant performing a hard browser reload mid-round before pressing Submit would reset `initialChoice = null`. Consider persisting `{round, initialChoice, initialChoiceTimeS, choiceHistory}` in `sessionStorage` keyed by `(participant, round)`.
4. **P2-4. `Fig. 3` Print Readability (Main PDF p. 14) & Abstract Length (Main PDF pp. 1–2)**: Embedded UI text inside `Fig. 3(a)`/`3(b)` is very small at A4 print width, and the Abstract is ~405 words spanning pages 1–2 (Springer *Virtual Reality* submission guidelines typically prefer 150–250 words; tighten before final journal upload).
5. **P2-5. Supplement Title Block Author Placeholder (`supplement_revised.tex:40-41`, Supp PDF p. 1)**: `ADVISOR_REVIEW_BRIEF_v5_20261128.md` states the supplement has `0 [PENDING]`, which is accurate for red `[PENDING: ...]` tags, though `Author Names Pending` / `Affiliations to be completed` still appear in the Supplement author header.
6. **P2-6. Untracked Working-Tree Items**: `git status --short` shows 3 untracked items (`.playwright-mcp/`, `codex-session-01a20faa-b8dd-76d3-a466-2da906fb0053.md`, `paper/revision_20261126/study/selftest_logs/`). Keep them excluded from submission packs and commits.

---

## Detailed Verification Matrices (All 5 Independent Checks)

### Check 1: Compiled PDF Text, `[PENDING]` Inventory & Cross-References

| Check Item | `webar_bbo_v5_advisor_review.pdf` (38 pp.) | `webar_bbo_v5_supplement.pdf` (28 pp.) | Status |
| :--- | :---: | :---: | :---: |
| Unresolved `??` / `[?]` | `0` / `0` | `0` / `0` | PASS |
| `DO NOT SUBMIT` | `0` | `0` | PASS |
| `"stability cliff"` / `"decision threshold"` | `0` / `0` | `0` / `0` | PASS |
| Stale `0 camera trials` / `six-arm` / `6-arm` / `six matched` | `0` | `0` | PASS |
| `12 layouts` occurrences (all context-checked) | `9` (all legit: unseen12 / fresh12 / Stage II) | `3` (all legit: archival / Stage II / unseen12) | PASS |
| Bracketed `[PENDING]` in Sections 5–8 / Supplement | `0` in Sec. 5–8 | `0` | PASS |
| Cross-references resolved & semantically matched | All `Table 1–9`, `Fig. 1,3–6`, `Table S1–S22`, `Sec. 1–8, S9, S13–S14` valid; **`Fig. 2` unreferenced** | All `Table S1–S22`, `Fig. S1–S10`, `Sec. S1–S15`, plus `Table 7/9`, `Fig. 6`, `Sec. 5` valid | **P1-3** (Fig. 2) + **P1-2** (Brief Fig. 3) |
| Visual inspection (20 rendered pages via `pdftoppm`) | **Collisions in Fig. 6 (p. 30)**; minor whisker clash in Fig. 4(b) (p. 22); Table 5 float order (p. 19) | Clean (pp. 23–27 verified; Table S21/S22 compact but legible) | **P1-1**, **P1-6**, **P2-1** |

**Exact `[PENDING]` Inventory (`webar_bbo_v5_advisor_review.pdf`)**:
1. **p. 1** (Title block): `Author Names Pending` / `Affiliations, funding, ethics approval, and CRediT roles to be completed at submission`
2. **p. 2** (Abstract): `[PENDING: operator study N and results]` (plus Advisor Review Box describing bracketed `PENDING` tags)
3. **p. 17** (Sec. 4.3): `[PENDING: OSF registration identifier and final power curve]`
4. **p. 19** (Sec. 4.6 & Table 5): `[PENDING: Replace this subsection with the collected data. The table below fixes the reporting format.]` + 18 × `[PENDING: ]` table cells
5. **p. 35** (Statements and Declarations): `[PENDING: grant numbers]`, `[PENDING: author disclosures]`, `[PENDING: approval number and date]`, `[PENDING: annotator role and institutional determination]`
6. **p. 36** (Statements and Declarations): `[PENDING: CRediT statement]`

---

### Check 2: Raw JSONL Ground-Truth Numerical Re-Verification

#### 2A. Table 7 & Table S21 (`pool_24/episodes.jsonl` + `table7_attribution/episodes_new_arms.jsonl`)
- **Verified**: 24 matched layouts (`env_seeds 200..223`), **0 overlap** with `pilot_3k_2k` (`physics_rollouts.jsonl` & `vision_samples.jsonl`), **2,304 rollouts, 0 runtime errors**.

| Arm | Placed (/24) | Orig / New | Trial Succ (/288) | 1st Trial (mean / med) | Body-Zone (/24) | Body Trials (/288) | LLM (FB/Err) | Wall (s) | PDF Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage_i_gp` | 0/24 | 0/12, 0/12 | 0/288 (0.0%) | 13.00 / 13.0 | 0/24 | 0/288 (0.0%) | 0 (0/0) | 35.5 | **EXACT** |
| `stage_i_planar_pool512` | 0/24 | 0/12, 0/12 | 0/288 (0.0%) | 13.00 / 13.0 | 0/24 | 0/288 (0.0%) | 0 (0/0) | 36.6 | **EXACT** |
| `stage_i_cylinder_no_wm` | 2/24 | 0/12, 2/12 | 3/288 (1.0%) | 12.79 / 13.0 | 0/24 | 0/288 (0.0%) | 0 (0/0) | 54.8 | **EXACT** |
| `stage_i_ii_cylinder_wm` | 11/24 | 7/12, 4/12 | 43/288 (14.9%) | 9.71 / 13.0 | 3/24 | 9/288 (3.1%) | 0 (0/0) | 68.6 | **EXACT** |
| `stage_i_ii_vision_wm` | 13/24 | 7/12, 6/12 | 43/288 (14.9%) | 9.38 / 11.5 | 4/24 | 5/288 (1.7%) | 0 (0/0) | 68.8 | **EXACT** |
| `stage_i_ii_cylinder_wm_handcrafted` | 22/24 | 11/12, 11/12 | 110/288 (38.2%) | 4.29 / 3.0 | 11/24 | 30/288 (10.4%) | 0 (0/0) | 101.0 | **EXACT** |
| `stage_i_ii_iii_compiled_no_impact` | 21/24 | 10/12, 11/12 | 112/288 (38.9%) | 4.62 / 3.0 | 13/24 | 45/288 (15.6%) | 24 (0/0) | 82.0 | **EXACT** |
| `stage_i_ii_iii_full` | 23/24 | 12/12, 11/12 | 128/288 (44.4%) | 3.71 / 3.0 | 15/24 | 60/288 (20.8%) | 49 (0/0) | 108.2 | **EXACT** |

- **All exact McNemar $p$, $2^k$ DP sign-flip $p$, and Holm $p$ values in Table S21 (Panels A & B)** matched 100%: e.g., `pure_wm_cylinder` (`2->11`, `+10/-1`, McNemar `0.0117`, `+13.9 pp`, DP `0.00146`, Holm `0.0059`), `handcrafted_no_llm` (`11->22`, `+11/-0`, McNemar `0.000977`, `+23.3 pp`, DP `0.000360`, Holm `0.0018`), `llm_vs_handcrafted` (`22->21`, `+1/-2`, McNemar `1.000`, DP `0.9447`, Holm `1.0000`), `semlang_vs_rgb_wm` body-zone (`4->13`, `+9/-0`, McNemar `0.0039`, DP `0.000977`), `impact_increment` (`21->23`, `+3/-1`, McNemar `0.625`, DP `0.2227`, Holm `0.6680`), `full_vs_handcrafted` body-zone (`11->15`, `+10.4 pp`, DP `0.0125`).
- **Realized contact modes, Layout 206 walkthrough, Fresh12 trial rates (`45.1%` vs `41.0%`), and Generic-prompt ablation (`7/12` vs `11/12`, 2 FB / 2 API err, 4 fails without FB)**: **100% EXACT MATCH**.

#### 2B. Table 9, Fig. 6 & Table S22 (`experiments/recovery_action_selection/revision_20261128_unseen12/episodes.jsonl`)
- **Verified**: 144 episodes, 1,728 rollouts, 0 runtime errors; seeds `300..311` have **0 overlap** with `pilot_3k_2k`, legacy Stage III seeds (`1,2,4,7,9,11`), and `pool_24` (`200..223`); **0 pre-recovery `t=1,2` mismatches** across all 36×3 arm pairs.

| Arm | 1st-Action Acc (/36) | False Realigns (/24) | Comp B=12 (/36) | Body-Zone B=12 (/36) | Trial Succ (/432) | 1st Succ (Capped) | LLM Calls (FB/Err/DG) | Tokens (P / C) | Wall (s) | PDF Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_realign` | 12/36 (33.3%) | 24/24 (100.0%) | 28/36 (77.8%) | 13/36 (36.1%) | 153 (35.4%) | 5.75 (7.36) | 0 (0/0/0) | 0 / 0 | 3350.5 | **EXACT** |
| `fixed_repick` | 12/36 (33.3%) | 0/24 (0.0%) | 22/36 (61.1%) | 7/36 (19.4%) | 96 (22.2%) | 5.86 (8.64) | 0 (0/0/0) | 0 / 0 | 2536.2 | **EXACT** |
| `simple_rule` | 23/36 (63.9%) | 12/24 (50.0%) | 30/36 (83.3%) | 17/36 (47.2%) | 158 (36.6%) | 5.00 (6.33) | 0 (0/0/0) | 0 / 0 | 2932.8 | **EXACT** |
| `full_policy` | 30/36 (83.3%) | 5/24 (20.8%) | 30/36 (83.3%) | 20/36 (55.6%) | 167 (38.7%) | 4.90 (6.25) | 36 (0/0/0) | 85,417 / 9,566 | 3247.4 | **EXACT** |

- **All per-regime counts, per-regime tokens (`28,612/2,761`, `26,577/3,795`, `30,228/3,010`), and all 20 exact McNemar & $2^{12}$ layout-clustered permutation $p$ values in Table S22**: **100% EXACT MATCH**.

#### 2C. Table 6, Fig. 4 & Table S18–S20 (`camera_oblique_trials.jsonl` + `camera_intrinsics.json`)
- **Verified**: 139 raw clicks (`0` failed), 120 balanced clicks, 19 superseded Session 1 retakes (`s1_high_near_off0: 6`, `s1_high_near_off9y: 5`, `s1_low_far_off0: 3`, `s1_mid_far_off0: 5`), chessboard RMS `0.3386 px`.

| Pipeline / Slice | Planar (Bias / MAE / RMSE / P95) | Cylinder (Bias / MAE / RMSE / P95) | Click $d_c$ / Wilcoxon $p$ | 12-Station Mean / Sign-Flip $p$ (s1 / s2) | Low-HO $\le 2\text{ px}$ $>2.5\text{ mm}$ (Cyl / Pl) | Spearman HO vs $|e_{\text{cyl}}|$ | PDF Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Browser Balanced ($N=120$) | $-4.20$ / 4.28 / 5.48 / 10.47 | $+3.07$ / 3.23 / 3.74 / 6.50 | $+1.05$ / `0.00208` | $+1.05$ / `0.1714` ($+0.07$ / $+2.02$) | 40/61 / 51/61 | $r=-0.460$ ($1.23\times 10^{-7}$) | **EXACT** |
| OpenCV 5-param ($N=120$) | $-3.20$ / 3.39 / 4.58 / 9.46 | $+4.22$ / 4.37 / 4.82 / 8.21 | $-0.99$ / `2.45e-5` | $-0.99$ / `0.0771` ($-1.83$ / $-0.14$) | 92/104 / 55/104 | $r=-0.480$ ($2.99\times 10^{-8}$) | **EXACT** |
| Browser Nom 0mm ($n=60$) | $-4.44$ / 4.56 / 5.83 / 11.63 | $+2.85$ / 2.85 / 3.26 / 6.34 | $+1.71$ / `0.00096` | $+1.71$ / `0.0850` ($+0.69$ / $+2.74$) | 15/30 / 25/30 | $r=-0.296$ (`0.0215`) | **EXACT** |
| Browser Nom 0mm $\ge 30^\circ$ ($n=40$) | $-6.21$ / 6.21 / 7.05 / 11.96 | $+3.22$ / 3.22 / 3.68 / 6.50 | $+3.00$ / `1.41e-6` | $+3.00$ / `0.0312` ($+1.34$ / $+4.65$) | 15/25 / 24/25 | $r=-0.494$ (`0.0012`) | **EXACT** |
| Browser Raw ($N=139$) | $-4.24$ / 4.38 / 5.54 / 10.48 | $+3.16$ / 3.40 / 3.99 / 6.73 | $+0.98$ / `0.00151` | $+1.11$ / `0.1260` ($+0.20$ / $+2.02$) | 55/80 / 70/80 | $r=-0.433$ ($1.04\times 10^{-7}$) | **EXACT** |

- **Table S18 (6-term OLS on $N=120$ & $N=139$) and Table S20 Panel A (all 12 individual stations)**: **100% EXACT MATCH** to 4 decimal places.

---

### Check 3: Methodological & Experimental Fairness Summary
- **`eval_recovery_action_selection.py`**:
  - Pre-recovery rollouts (`t=1, 2`), initial hints, unseen layouts, and `B=12` budget are **strictly matched** across all 4 arms (`0` pre-recovery mismatches; all 144 episodes hit first recovery at `t=3`).
  - **CRITICAL FINDINGS**: P0-1 (`false_alarm` 5/12 pre-grasp `APPROACH_Z_ERR_HIGH` contamination + misattributed Discussion claim), P0-2 (`wrong_click` post-`REPICK` spoken-bound + `grasp` trust `0.85` asymmetry and `false_alarm` spurious-realign bound widening), and P1-4 (1-line stage-gated deterministic rule ties `full_policy` at `30/36`, `5/24` false realigns with 0 LLM calls).
- **`eval_table7_attribution.py`**:
  - `stage_i_cylinder_no_wm` uses exact `default_weak_click_hints(cylinder_height)`, `wm=None`, `512` candidate pool (`384 in_box + 128 global`), same `seed=10000+seed` — **FAIR & ZERO LEAKAGE**.
  - `stage_i_ii_cylinder_wm_handcrafted` uses `HandCraftedConstraintCompiler` reading ONLY `UTTERANCE`, cylinder click height, and nominal `0.164 m` barrier height (never hidden OOD `0.192 m` / `7.5×` / `0.105`) with identical modal initial trust (`0.90/0.90/0.85/0.95`) — **FAIR, STRONG, NON-STRAWMAN COMPARATOR**.

---

### Check 4: HRI Study Code & Table 4 Consistency Summary
- **`initial_choice` & `initial_decision_time_s` lock**: **PASS** (`app.js:2359-2383`, `hri_study.py:742-846`, `analyze_study.py:138-178`). Verified immune to subsequent button toggles, live ZH/EN switches (`setLanguage` preserves `app.decision`), and in-app status refreshes (`25/25` unit tests pass). Note P2-3 on hard page reload.
- **`public_round` anti-leakage**: **FAIL (P0-3)** — strips `oracle` and `delta_concordance`, but still exposes `"scenario"`, `"vignette_id"`, and variant-encoded `"stimulus_url": "/stimuli/S1_v1.png"` to the browser.
- **Section 4 & Table 4 vs `hri_study.py` & `power_results_12round.json`**: **100% VERBATIM MATCH** on all PoF, $\sigma$, band, concordant/conflicting $\Delta$, C1 feedback, C2 notes, and Monte Carlo power figures; **FAIL (P1-6)** on stale `1280×800` viewport text (`1360×840` in code).
- **Training video (`hri_operator_training_zh.mp4`)**: **FAIL (P1-5)** — predates Scheme A without a caveat in `OPERATOR_TRAINING_GUIDE_ZH.md` or `ADVISOR_REVIEW_BRIEF_v5_20261128.md`.

---

### Check 5: Repository, Checksums & Frozen-File Integrity
- **All 6 `SHA256SUMS` manifests**: **PASS (`100% OK`)**
  - `experiments/route_a_validation/camera_oblique_real/SHA256SUMS`: 23/23 OK
  - `experiments/cumulative_tube_recovery/revision_20261126/SHA256SUMS`: 9/9 OK
  - `experiments/cumulative_tube_recovery/revision_20261126/table7_attribution/SHA256SUMS`: 4/4 OK
  - `experiments/recovery_action_selection/revision_20261128_unseen12/SHA256SUMS`: 3/3 OK
  - `paper/revision_20261126/SHA256SUMS`: 214/214 OK
  - `experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/SHA256SUMS`: 803/803 OK
- **Frozen-file check (`git diff e8dafcc..HEAD --name-only`)**: **PASS** — **0 modifications** in `paper/latex/`, `experiments/pilot_1130/`, `experiments/remote_webar4070_v2/`, or `third_party/AutoBio/`.

---

## Prioritized Action List Before Advisor Handoff

1. **[P0-1]** Revise Sec. 6.3, Table 9 footnote, Table S22, and Sec. 7 to disclose the exact `false_alarm` split (`7/7` valid-grasp barrier-contact episodes solved `100%` by `full_policy` vs `5/5` pre-grasp `APPROACH_Z_ERR_HIGH` episodes mimicking air-grasp drift) and remove the inaccurate "under tall-barrier contact" diagnosis.
2. **[P0-2]** Disclose in Sec. 6.3, Table S22, and qualified mentions (Abstract/Fig. 6/Sec. 7–8) that `full_policy`'s `12/12` vs `6/12` `wrong_click` body-zone gain comes from spoken-bound extraction (`[100, 116] mm`) + `grasp` WM trust discounting (`0.85`) rather than a different discrete action, and note that `simple_rule`/`fixed_realign`'s `2/12` `false_alarm` body-zone comes from `_relax_grasp_hints_after_realign()` widening bounds after a spurious `REALIGN`.
3. **[P0-3]** Strip `"scenario"` and `"vignette_id"` from `hri_study.py:public_round()`, serve opaque non-semantic stimulus URLs, and add a strict server-payload anti-leakage test before IRB recruitment.
4. **[P1-1 & P1-6]** Fix colliding bar labels in `Fig. 6` (`plot_recovery_action_selection.py`) and whisker-colliding `7.67`/`1.43` labels in `Fig. 4(b)` (`analyze_camera_calibration.py`), then recompile v5 PDFs and re-verify visually.
5. **[P1-2, P1-3, P1-4, P1-5, P1-6]** Fix `Fig. 3 -> Fig. 4` in `ADVISOR_REVIEW_BRIEF_v5_20261128.md:15`; add prose citation for orphaned `Fig. 2`; acknowledge the 1-line stage-gated rule tie (`30/36`) in Sec. 6.3/7; add a Scheme A caveat for `hri_operator_training_zh.mp4` in `OPERATOR_TRAINING_GUIDE_ZH.md` and Brief (or re-record); update `1280×800 -> 1360×840` in Sec. 4.3; refresh `SHA256SUMS` after edits.


---

## Round 2 Independent Re-Audit Verdict (`380c38e`)

- **Re-Audit Date**: 2026-11-28
- **Audited Commit**: `380c38e` (`feat(audit): add automated v5 verification loop (audit_v5_package.py) and verify zero P0/P1 regressions`, building on `b433729`)
- **Final Verdict**: **`PASS (0 P0)`** — **Ready for Advisor Handoff**
- **Residual Counts**: **`P0: 0, P1: 1, P2: 4`**

### 1. Automated Gate & Visual QA (`audit_v5_package.py --strict --run-tests --render-qa /tmp/v5_r2_qa`)
- **Automated Gate**: **PASS (`0 P0`, `0 P1`)** across all six gates (`A`–`F`): `webar_bbo_v5_advisor_review.pdf` (`40 pp.`, `9` Tables, `6` Figures; `0 ??`, `0 [?]`, `0 [PENDING]` in Sec. 5–8), `webar_bbo_v5_supplement.pdf` (`28 pp.`, `22` Tables `S1–S22`, `10` Figures `S1–S10`; `0 [PENDING]`), `100%` JSONL-to-PDF parity, `6/6` `SHA256SUMS` manifests (`1,056` files OK), `0` edits to frozen directories (`git diff e8dafcc..HEAD --name-only`), core tests `66/66` OK (`5` dependency-gated skipped in stdlib env), HRI tests `25/25` OK.
- **Visual Inspection of All 5 Rendered QA Pages**:
  - `table5_p19.png`: **PASS** — Table 5 sits directly below Sec. 4.6 with `18 × [PENDING: TBD]` (zero empty `[PENDING: ]` colons).
  - `fig4_p23.png`: **PASS** — Panel (b) numeric labels (`1.43`–`7.67`) all sit cleanly above upper 95% CI caps; Panel (c) danger-zone box clears all scatter points.
  - `table7_p26.png`: **PASS** — Full-width legible 8-arm table; caption accurately cites `11` placement and `9` body-zone contrasts in Table S21 (`0` `-0.0` signed zeros in Table S21).
  - `table9_p30.png`: **PASS** — Full-width legible 4-arm table (moving `†`/`‡` footnotes into `\parbox{\textwidth}` eliminated micro-shrinking).
  - `fig6_p31.png`: **PASS** — Wide dual-panel vector layout with zero bar-label collisions (`91.7`/`91.7`, `100`/`100`/`100`, `33.3`/`33.3`, `83.3`/`83.3` cleanly separated) and clean upper-right callout box with no crossing leader line.

### 2. Closure Verification of Round 1 P0 & P1 Findings
- **P0-1 (`false_alarm` `7/7` vs. `5/5` split)**: **CLOSED**. `0` occurrences of `"tall-barrier contact"` remain in either PDF. The exact `7/7` barrier-contact (`300, 303, 305, 306, 307, 310, 311`; `7/7 PHYSICAL_REFINE` & completion) vs. `5/5` pre-grasp `0.0 N` air-grasp (`301, 302, 304, 308, 309`; `21.6–87.3 mm APPROACH_Z_ERR_HIGH`) split is accurately reported in Abstract (p. 2), Sec. 6.3 + Table 9 footnote `‡` (pp. 30, 32), Sec. 7 (pp. 34–35), Sec. 8 (p. 36), Table S22 (p. 26), and Brief.
- **P0-2 (Post-`REPICK` & spurious-`REALIGN` mechanics)**: **CLOSED**. Combined `REPICK` + spoken `[100, 116] mm` (`7/12`; `[95, 120] mm` on `5/12`) + `grasp` trust `0.85` (vs. fixed `[98, 120] mm` at `trust=1.0`) and `_relax_grasp_hints_after_realign()` widening (`[104, 120] → [98, 122] mm` on seeds `300, 307`) are transparently disclosed across Abstract (p. 2), Fig. 6 callout/caption (p. 31), Sec. 6.3 (p. 32), Sec. 7 (p. 34), Sec. 8 (p. 36), Table S22 (p. 26), and Brief.
- **P0-3 (HRI wire/DOM anti-leakage & F5 persistence)**: **CLOSED** (with 1 non-blocking pre-recruitment server hardening P1 below). Live loopback HTTP walk across all `14` rounds + `4` block ratings confirms `0` leaked `scenario`, `vignette_id`, `delta_concordance`, `oracle`, `correct_action`, `S1–S3`, `v0–v5`, or `/stimuli/` strings in `/api/status`, `/api/start`, `/api/choose`, `/api/rate`, `app.js`, or `index.html`; `14/14` `/api/stimulus/<12-hex>.png` return `200 image/png`; `/stimuli/S1_v1.png`, `/stimuli/P1.png`, `/stimuli/`, `/stimuli`, `HEAD /stimuli/S1_v1.png`, and `/api/stimulus/S1_v1.png` return `404`; `app.js` `sessionStorage` helpers (`saveInitialDecision` / `loadInitialDecision` / `clearInitialDecision` / `clearAllInitialDecisions`) cleanly persist locked first-click state across mid-round F5 reloads.
- **Round 1 P1-1 through P1-6 & P2-1 through P2-3**: **ALL CLOSED** (`Fig. 6` & `Fig. 4` polished; Brief `Fig. 3 → Fig. 4`; `Fig. 2` cited in Sec. 1.3 p. 4 and `Table 3` cited in Sec. 4.2 p. 14; 1-line stage-gated heuristic tie `30/36` acknowledged in Sec. 6.3/7/8/S22/Brief; `hri_operator_training_zh.mp4` pre-Scheme-A caveat added in `OPERATOR_TRAINING_GUIDE_ZH.md` Sec. 5 & Brief; `1360×840` viewport harmonized across Sec. 4.3, `app.js`, `styles.css`, `web/README.md`, and Brief).

### 3. New / Residual Non-Blocking Findings (`P1: 1, P2: 4`)
- **P1-1 (New — Pre-Recruitment Server Hardening; Non-Blocking for Advisor Review)**: In `paper/revision_20261126/study/server.py:83-85`, `Handler._handle_get_or_head()` checks raw `self.path.split("?", 1)[0]` before `SimpleHTTPRequestHandler.translate_path()` decodes percent-encoding and normalizes dot segments. Live loopback testing verified that crafted paths `GET /%73timuli/S1_v1.png`, `GET /%73timuli/manifest.json`, `GET /./stimuli/S1_v1.png`, and `GET /stimuli%2fS1_v1.png` return **`HTTP 200`**. Passive wire/DOM traffic leaks nothing (`0` leaks), so this does not block advisor review of the v5 PDFs, but before IRB recruitment begins, normalize with `posixpath.normpath(urllib.parse.unquote(path))` before checking `/stimuli` (and add encoded/dot-segment 404 regression cases in `test_hri_study.py`).
- **P2-1 (New — Minor Brief Drift)**: `ADVISOR_REVIEW_BRIEF_v5_20261128.md:17` cites `核心 65/65 OK` from before `380c38e` added `tests/test_audit_v5_package.py`; core suite now runs **`66`** tests (`66` OK, `5` dependency-gated skipped in stdlib env; `25/25` HRI tests OK).
- **P2-2 (Residual R1 P2-4)**: Abstract is ~435 words following P0-1/P0-2 disclosures (trim to journal target length before final Springer *Virtual Reality* submission once Sec. 4 data are inserted), and `Fig. 3` embedded UI text remains small at A4 print width.
- **P2-3 (Residual R1 P2-5)**: Supplement p. 1 retains `Author Names Pending` / `Affiliations to be completed` (expected pending final metadata completion).
- **P2-4 (Residual R1 P2-6)**: Keep untracked local workspace items (`.playwright-mcp/`, `codex-session-*.md`, `paper/revision_20261126/study/selftest_logs/`) excluded from submission archives.
