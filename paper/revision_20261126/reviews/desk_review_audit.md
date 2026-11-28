# Desk Review Compliance Audit — `/tmp/webar_revision`

**Auditor role:** adversarial journal editor, read-only for the repository and the revision sources.
**Date:** 2026-11-26.
**Inputs:** `/tmp/webar_revision/DESK_REVIEW.md`, `README.md`, `RESPONSE_TO_REVIEW.md`, `MANUSCRIPT_RESTRUCTURE.md`, `main_revised.tex`, `sections/rev_*.tex`, `supplement_revised.tex`, `HRI_PROTOCOL.md`, `CAMERA_PROTOCOL.md`, `SIM_HARDENING_4070.md`, `main_revised.pdf`, `supplement_revised.pdf`, `analysis/`, `study/`, `patches/`.
**Constraints:** no repository modification; no heavy experiments. Lightweight checks only (pdfinfo, pdftotext, grep, Python syntax checks, 7 unit tests, `git apply --check`).

---

## A. Verification summary (independent checks)

### A.1 PDF pages and main-body boundary
- `pdfinfo main_revised.pdf` → **23 pages**.
- `pdftotext` → main body (title through Statements) ends on **page 20**; **References begin on page 21** and run to page 23. Thus main text ≈ **20 pages** (the declarations end on page 20); references ≈ **3 pages**.
- `pdfinfo supplement_revised.pdf` → **18 pages**.
- Total revision package = **23 + 18 = 41 pages**, not 23. The original was 46 total (desk review) / 46 pages (`pdfinfo output/pdf/webar_bbo_v3.pdf`).

### A.2 Table and figure counts
- Main PDF captions: **Table 1–Table 7** (7 tables) and **Fig. 1–Fig. 3** (3 figures). Unique captions only; prose references such as “Table 2 lists” are excluded. Confirmed by caption extraction and source environments (`sections/rev_*.tex`).
- Supplement PDF: **Table S1–S17** (17 tables; S17 is the nomenclature) and **Fig. S1–S10** (10 figures). Confirmed by caption extraction.
- Totals: **24 tables** (7 main + 17 supplement) and **13 figures** (3 main + 10 supplement). The original had 21 tables and 13 figures (desk review; original table count 21 from `pdftotext`). The number of tables therefore **increased by 3**; the number of figures is unchanged. The revision moved material, it did not reduce the total.
- Supplement section headings are **S1–S8**, followed by four unnumbered `\section` headings (“Supplementary analysis…”, “Supplementary world-model…”, “Supplementary optimizer…”, “Supplementary temporal…”) and a nomenclature. “S1–S17” in `RESPONSE_TO_REVIEW.md:24` is table numbering, not section numbering; the supplement does not have 17 numbered sections.

### A.3 Identifier leakage in the main PDF
Searched the pdftotext extraction of `main_revised.pdf` for:
`qwen38`, `Qwen38`, `web/webar_pilot`, `scripts/`, `experiments/`, `overlap80`, `multilayout6`, `pilot_3k`, `wet_nocryo`, `GRASP_OK_BUT`, `.html`, `.py`, `.jsonl`.
- **All counts 0 in the main text.** The main text uses “Qwen3-8B” (`sections/rev_03_system.tex:122`; PDF p. 9), “Web Studio”, “Viser Studio”, and “Online Resource 1”. The main text is clean on this item.
- The supplement is not clean: `Qwen38`/`qwen38` appears 4 times in the supplement PDF text (notably S10 Diagnostic v2 text and Table S12 rows, and the S17 nomenclature); `overlap80` and `multilayout6` appear in supplement prose/captions (S10–S13). The S17 nomenclature maps some identifiers (`qwen38`, `pilot_3k_2k`, `overlap80`, `multilayout6`, `wet_nocryo`, `cluttered_wet`, `GRASP_OK_BUT…`, checkpoints), but not all (`camera_oblique`, `autobio_camera_bench`, suite names) and the supplement body still uses them.

### A.4 PENDING placeholders
- **35 lines containing `PENDING`** in the main PDF, on pages **1, 2, 11, 12, 13, 14, 16, 20, 21**.
- Visible examples: abstract study/calibration placeholders (p. 1); red “DRAFT FOR REVISION … Do not submit” notice (p. 2); OSF identifier (p. 11); operator-study results and Table 4 cells (pp. 12–13); calibration Table 5 cells (p. 14); matched-candidate/generic-prompt results (p. 16); funding/competing interests/ethics/CRediT (pp. 20–21).
- `main_revised.tex:33–34` has “Author Names Pending” and “Affiliations, funding, ethics approval, and CRediT roles to be completed”; `main_revised.tex:54–57` is the red draft notice; `main_revised.tex:76–83` are the PENDING declarations.
- `supplement_revised.tex:29–30` also has “Author Names Pending” / “Affiliations to be completed” (not red PENDING, but still placeholder).
- **Conclusion: PENDING placeholders are visibly present; the main PDF is not submission-ready and says so.**

### A.5 Build quality
- `main_revised.log`: 4 overfull hboxes (3.0, 3.0, 6.7, 11.1 pt); no underfull hboxes; 0 warnings.
- `supplement_revised.log`: 0 overfull hboxes; 11 underfull hboxes; 19 warnings. The desk-review column-width concern is largely fixed in the supplement; the main Table 7 still uses `\resizebox` and the 11.1 pt overfull remains.
- PDF metadata: `pdfinfo` reports **empty Title, Subject, Keywords, Author** for both PDFs. This is a production/metadata gap independent of the PENDING author names.

### A.6 Code/artefact checks
- `study/test_hri_study.py`: **7/7 tests pass** (`python3 -m unittest -v test_hri_study`).
- `patches/stage_iii_agent.py.diff` and `patches/eval_cumulative_tube_recovery.py.diff`: both `git apply --check` exit **0** against the current working tree (the repo has uncommitted modifications; this is not an explicit HEAD checkout); both patched full files compile (syntax check). The pool-control patch is internally consistent (`planar_height` is defined at `patches/eval_cumulative_tube_recovery.py:71` and used at lines 111–114).
- `analysis/cumulative_reanalysis.json` matches the main-text numbers:
  - Compilation vs RGB+WM: +0.2361 = **+23.6 pp**, CI [0.0764, 0.4028] → [7.6, 40.3], permutation p = 0.0267 → **0.027**.
  - Full vs RGB+WM: +0.3194 → **+31.9 pp**, CI [0.1667, 0.4722] → [16.7, 47.2], p = 0.00585 → **0.0059**.
  - Impact vs compiled: +0.0833 → **+8.3 pp**, CI [−0.0139, 0.1944] → [−1.4, 19.4], p = 0.21755 → **0.218**.
  - Planar vs RGB: +0.1389 → **+13.9 pp**, CI [0.0556, 0.2361] → [5.6, 23.6], p = 0.0168 → **0.017**.
- `analysis/power_results.json` matches the paper's N=24 power claim: at effect 1.0, pooled 0.9975 (>0.99), per-scenario 0.6975–0.8175 (0.70–0.82); at effect 1.3, per-scenario 0.895–0.96 (above 0.89). 400 reps per cell.
- `analysis/study_analysis_selftest.json` reports **`glmm_available: false`** and `glmm_note: "statsmodels not installed; permutation analysis is the reported sensitivity check."` The analysis code only tests whether `statsmodels.formula.api` is importable; it never fits a GLMM (see §B.2).
- `camera_oblique`: 0 executed trials. `sections/sec_10.tex:3` / Supplement S10 (PDF p. 8) explicitly says “Physical desktop webcam ruler measurements (camera_oblique) currently hold 0 executed trials.” The repository has the capture page, `calibration_sheet_a4.svg`, `scripts/serve_webar_pilot.py`, and `scripts/analyze_camera_oblique.py`, but no `camera_oblique_trials.jsonl`.

---

## B. Requirement-by-requirement compliance matrix

Legend: **MET** = requirement satisfied; **PARTIAL** = substantive work exists but a required part is missing; **UNMET** = requirement not satisfied; **BLOCKED** = cannot be completed within the current package (external author/IRB/data dependency).

### B.1 Journal fit / evidence chain

**Requirement (desk review §1):** A *Virtual Reality* paper must have real human evidence (user study or at least operator data) and physical camera calibration; the prior submission had 0 participants, 0 physical calibration runs, one annotator / 10 RoboCOIN frames / 4 stereo pairs, and only smoke-tested belief-view feedback.

**What the revision actually does:**
- Adds an operator-study *protocol* and a physical-calibration *protocol* (`sections/rev_04_study.tex:1–73`; `sections/rev_05_calibration.tex:1–43`; `HRI_PROTOCOL.md`; `CAMERA_PROTOCOL.md`).
- Main text keeps PENDING study/calibration results (main PDF pp. 1, 10–14) and explicitly limits the claim: “Until those data are collected, the paper supports a simulation-and-prototype claim only” (`sections/rev_07_discussion.tex:7`; PDF p. 19).
- The title still claims “A WebAR Belief-View System” (`main_revised.tex:31`), and the keywords include “Human-in-the-loop Bayesian optimization” (`main_revised.tex:50`), although no live WebAR or human study was run.
- The red draft notice says “Do not submit this file before those placeholders are replaced” (`main_revised.tex:54–57`).

**Status: UNMET.** Blocking condition: IRB/data.
The core desk-review concern is not resolved. The revision has moved from “no plan” to “protocol + placeholders”, but the evidence chain still has 0 participants and 0 physical calibration trials. As submitted, the paper is still a simulation-and-prototype manuscript with two protocol sections.

**Remaining gap:**
- N=24 operator study (or any real participants) with IRB approval and OSF registration.
- 120 physical calibration clicks (or the 60-click minimum) with independent ruler/caliper truth.
- Real 3D cylinder registration on a physical tabletop; more than one annotator / more than 10 RoboCOIN frames / more than 4 stereo pairs if the offline real-image evidence is retained.
- A decision on Route A vs Route B. Route B (drop WebAR/HITL claims, retitle as agentic black-box skill recovery, target RA-L/RAS/Autonomous Robots) is described in the desk review but is not adopted anywhere in the package.

**Does RESPONSE_TO_REVIEW overclaim?** **Yes, severely.**
- `RESPONSE_TO_REVIEW.md:7`: “adds a **preregistered** operator study” — no preregistration exists; the OSF identifier is `PENDING` (`sections/rev_04_study.tex:36,50`; main PDF pp. 11–12).
- `RESPONSE_TO_REVIEW.md:7`: “adds a physical tabletop calibration” — only a protocol; 0 trials (`sections/sec_10.tex:3` / Supplement S10, PDF p. 8; `CAMERA_PROTOCOL.md`).
- `RESPONSE_TO_REVIEW.md:13`: “The revision adds two **empirical** sections” — they are protocol/placeholder sections, not empirical.
- `RESPONSE_TO_REVIEW.md:18`: “The paper **now tests** the two claims that the simulation cannot support” — it specifies tests; it does not test them. The manuscript itself says the opposite (`sections/rev_07_discussion.tex:7`).
- In-manuscript: `sections/rev_01_intro.tex:16` says “Section 4 **reports** an operator study … Section 5 **reports** a physical tabletop calibration”, and `sections/rev_01_intro.tex:23` calls it “a **preregistered** operator study”. Both are present-tense/factual overclaims relative to the PENDING status. The abstract’s “Live tabletop calibration and operator effects are **reported separately**” (`main_revised.tex:40`) is also misleading; they are not reported.

---

### B.2 User study (operator study)

**Requirement (desk review Route A §1):** N=16–24 controlled user study; video+failure vs Belief View + REALIGN/REPICK counterfactuals; true-drift, misleading-click, false-alarm scenarios; decision accuracy, recovery time, NASA-TLX, trust calibration.

**What the revision actually does:**
- `sections/rev_04_study.tex:16–33`: 2×3 within-subject design; C1 failure panel vs C2 belief view; S1 true drift (REALIGN), S2 misleading click (REPICK), S3 false alarm (CONTINUE); 3 vignettes/cell, 18 rounds/participant; Table 3.
- `sections/rev_04_study.tex:36`: N=24, 18–45, power analysis; `analysis/power_results.json` supports the claimed power (verified).
- `sections/rev_04_study.tex:41`: 60–75 min, consent, training, 90 s limit, NASA-TLX six items, Jian 12-item trust scale, interview.
- `sections/rev_04_study.tex:44–50`: planned logistic GLMM with participant/vignette random intercepts, planned contrasts, Holm correction, 95% CI; secondary LMMs.
- `HRI_PROTOCOL.md:1–166`: protocol, harness changes, UI changes, ethics, acceptance checklist.
- `study/hri_study.py`: standalone state machine implementing assignment/scene/first-choice logging/ratings.
- `study/test_hri_study.py`: 7/7 tests pass.
- `analysis/analyze_study.py`: descriptive accuracy, participant-level sign-flip, bootstrap CI, by-scenario.
- `analysis/study_analysis_selftest.json`: synthetic 24-participant, 432-record log (not real data; `README.md:40` says “合成日志（非真实数据）”).
- Main text results are PENDING: `sections/rev_04_study.tex:52–70`; Table 4 empty cells; PDF pp. 12–13.

**Status: PARTIAL.**
Design, protocol, power simulation, and a reference backend exist; the evidence and full harness do not.

**Remaining gap (substantive):**
1. **No participants / no IRB / no OSF registration.** The study is not preregistered; OSF is `PENDING` (`sections/rev_04_study.tex:36,50`).
2. **The primary analysis is not implemented as claimed.** `analysis/analyze_study.py:133–138` only checks whether `statsmodels.formula.api` imports; it never fits a logistic GLMM, never computes odds ratios, and never Holm-corrects the by-scenario contrasts. The paper and response say “logistic GLMM … Holm correction” (`sections/rev_04_study.tex:44–50`; `RESPONSE_TO_REVIEW.md:15`), but the package’s analysis script cannot produce that analysis. `analysis/study_analysis_selftest.json` has `glmm_available: false`.
3. **The browser harness/UI is not implemented.** `HRI_PROTOCOL.md:103–149` lists required changes to `src/webar_bbo/hri_rehearsal.py` and `web/webar_pilot/hri_rehearsal.js`; the revision package contains no patch for either. `study/hri_study.py` is a pure-Python reference implementation, not a browser endpoint. The response’s “harness changes … are in the revision package” (`RESPONSE_TO_REVIEW.md:15`) is not accurate.
4. **The backend omits fields the paper says it logs.** `sections/rev_04_study.tex:38` says the server logs “final simulation outcome”; `study/hri_study.py` has no `final_success` field. It also does not enforce the 90 s limit (`latency_sec` is client-supplied), does not log the Jian scale/interview, and ignores `request_id` for idempotency (duplicate choice is rejected only because a prior choice exists). The protocol’s log schema (`HRI_PROTOCOL.md:130–136`) includes `final_success`, but the backend does not.
5. **The design claimed in the paper is not the design implemented.** `sections/rev_04_study.tex:15` says “Condition order is counterbalanced with a Latin square; scenario order is randomized within each condition.” `study/hri_study.py:38–53` uses only two condition orders (parity) and one of three fixed scenario orders, the same order in both conditions; it does not randomize scenario order within condition. The test `test_condition_order_alternates` checks only the first condition. This is a methodological mismatch, not just a missing noun.
6. **The `scene()` function is a parameter stub, not the controlled rendered scene the paper describes.** `sections/rev_04_study.tex:15` says the same rendered scene/viewpoint/backend are used; `study/hri_study.py:56–71` returns scene parameters and feedback strings, and does not run MuJoCo or render a scene.
7. **The per-scenario power is modest** (0.70–0.82 at 1.0 log-odds for N=24); the pooled primary is well powered, but the claimed scenario-level contrasts are not. The paper reports this honestly; the response does not flag it.
8. **The study’s generalization is desktop-rendered, not WebAR.** `sections/rev_04_study.tex:38,73` says the apparatus is a desktop display and the threats section acknowledges it; the paper still uses the WebAR framing. This is a journal-fit issue, not a protocol bug.

**Does RESPONSE_TO_REVIEW overclaim?** **Yes.**
- `RESPONSE_TO_REVIEW.md:15`: “The analysis is a logistic GLMM with participant and vignette random intercepts, planned contrasts, Holm correction, and effect sizes with 95% CI.” False for the package’s `analysis/analyze_study.py` (only descriptive/sign-flip/bootstrap; `glmm_available: false`).
- `RESPONSE_TO_REVIEW.md:15`: “The protocol, harness changes, power simulation, and analysis script are in the revision package.” The protocol/power/partial analysis are; the harness/UI changes are not; the analysis is not the stated primary analysis.
- `RESPONSE_TO_REVIEW.md:71` (#1): “Protocol ready; data pending.” The protocol is ready; the harness/UI/analysis are not fully ready. Data collection is blocked by more than IRB.
- In-manuscript: `sections/rev_04_study.tex:38` (final simulation outcome), `:15` (Latin square/randomized scenario order), `:50` (“the study is registered before data collection”), and `sections/rev_01_intro.tex:23` (“preregistered operator study”) are unsupported or not implemented.
- The in-manuscript claim is at least transparent about PENDING; the response’s present-tense “adds” is not.

---

### B.3 Physical calibration

**Requirement (desk review §1/Route A §2):** Execute a physical desktop camera calibration: ArUco + real tube + independent ruler; planar raycast vs cylinder-aware error under pitch; close the motivation → simulation → reality loop.

**What the revision actually does:**
- `sections/rev_05_calibration.tex:1–43`: apparatus (webcam, A4 ArUco, 50 mL tube, rack, printed mm scale, caliper), independent truth, capture-page record, design (3 elevations × 2 distances × 2 offsets × 5 heights × 2 sessions = 120 clicks + 12 interface trials), metrics (bias, MAE, RMSE, median absolute error, 95% CI, stratified; paired mixed model; PnP-error regression; low-PnP tail), TOST only if margin met.
- `CAMERA_PROTOCOL.md:1–102`: capture steps, isolation, analysis, acceptance checklist.
- The repo contains the capture page (`web/webar_pilot/index.html`, `app.js`), the A4 sheet (`web/webar_pilot/calibration_sheet_a4.svg`), `scripts/serve_webar_pilot.py` (records `h_true_mm`, `h_cylinder_mm`, `h_planar_mm`, `h_sys_mm`, `pnp_reproj_err_px`, pose, markers, holdout marker), and `scripts/analyze_camera_oblique.py`.
- `sections/sec_10.tex:3` / Supplement S10 (PDF p. 8): “Physical desktop webcam ruler measurements (camera_oblique) currently hold **0 executed trials**.”
- Main results are PENDING: `sections/rev_05_calibration.tex:25–40`; Table 5 empty cells; PDF p. 14.

**Status: PARTIAL.**
The capture pipeline and protocol exist; the measurement data do not, and the packaged analysis script does not implement the planned analysis.

**Remaining gap:**
1. **0 physical trials.** The desk review’s core “executed 0 times” concern is unchanged; only the protocol/tooling is new.
2. **The analysis script does not implement the paper’s analysis.** `scripts/analyze_camera_oblique.py` computes mean signed error, mean/median absolute error, std, p95, max, count over 2.5 mm, correlation, false negatives/positives, and per-`view_tag` summaries. It does **not** compute RMSE, 95% confidence intervals, stratification by elevation/distance/offset (only free-text `view_tag`), the paired planar-vs-cylinder difference, or the linear mixed model promised in `sections/rev_05_calibration.tex:19–23`. It analyzes the selected `h_sys_mm`/`delta_click_mm`, not both `h_planar_mm` and `h_cylinder_mm`, even though the capture record contains both. The paper’s “same pixel click is fed to both estimators” (`sections/rev_05_calibration.tex:16`) is true at capture but not at analysis.
3. **Metadata for stratification is thin.** The camera_oblique record stores `view_tag` and optional `elev_deg`, but not explicit distance, board offset, or session identifiers (`scripts/serve_webar_pilot.py:486–620`). The protocol says to record layout/elevation; distance/offset/session are not first-class fields, so the planned stratified analysis may require manual parsing of notes/tags.
4. **Calibration ethics/consent is not addressed.** The Statements mention the operator study and RoboCOIN annotator, but not the calibration study with a human operator (the paper says “The operator is an author” in `sections/rev_05_calibration.tex:43`; that may be acceptable, but it should be stated).
5. **No 12 interface recovery trials.** The protocol includes them; the data are absent.

**Does RESPONSE_TO_REVIEW overclaim?** **Yes.**
- `RESPONSE_TO_REVIEW.md:7`: “adds a physical tabletop calibration” — no data.
- `RESPONSE_TO_REVIEW.md:18`: “The paper now tests … whether the monocular pipeline supplies a usable metric height” — no data.
- `RESPONSE_TO_REVIEW.md:16`: the design/metrics list is accurate as a plan, but “Status: PENDING on-site collection” does not disclose that the packaged analysis script does not implement the promised RMSE/CI/stratified mixed-model analysis.
- `README.md:10`: “协议/采集管线就绪” is fair for capture; it is not clear that the analysis pipeline is only partial. `RESPONSE_TO_REVIEW.md:72` (#2) “Protocol ready; data pending” is similarly optimistic.

---

### B.4 Structure / page count

**Requirement (desk review §2/Route A §3):** Reduce from 30 pages main / 46 total, 21 tables, 13 figures; remove the three-stage R&D-log structure; make the single contribution identifiable; target 18–22 pages.

**What the revision actually does:**
- Main PDF: **23 pages** total; **20 pages** before References; **7 tables**, **3 figures**.
- Supplement: **18 pages**; **17 tables**, **10 figures**.
- Reorganized top-level sections: Introduction, Related Work, System, Operator Study, Physical Calibration, Simulation Evaluation, Discussion, Conclusion (`sections/rev_01_intro.tex` … `rev_08_conclusion.tex`). The stage chronology is no longer the top-level organization; the Stage I/II/III labels survive inside the System/Simulation Evaluation.
- Moves overlap80, archived, GRU, external-task, per-suite diagnostics to the supplement (`MANUSCRIPT_RESTRUCTURE.md:43–76`).
- Main line is stated as five steps in `RESPONSE_TO_REVIEW.md:24–30`.

**Status: PARTIAL.**
The main body is within the 18–22-page target (20 pages), and the main table/figure count is genuinely 7/3. But the total package is **41 pages** (23 + 18), not 23; the total table count is **24**, not 21; the total figure count is **13**, unchanged. The “single contribution” remains multiple (four contributions in `sections/rev_01_intro.tex:18–24`; a system + user study + calibration + simulation evaluation). The supplement grew rather than shrank.

**Remaining gap:**
- If the 18–22-page target is for the **main text**, it is met (20 pages); if it is for the **manuscript total**, 23 is 1 page over. The honest comparison is 30→20 main body and 46→41 total, not 46→23.
- The total table/figure burden is not reduced (21→24 tables; 13→13 figures). The revision relocated tables; it added study-design, study-results, calibration-results, and nomenclature tables.
- The “single contribution” is clearer than before, but the paper still reads as a system paper with a protocol appendix; four contributions remain.
- The supplement section numbering is not “S1–S17”; S1–S17 are tables.

**Does RESPONSE_TO_REVIEW overclaim?** **Yes, on the headline number.**
- `RESPONSE_TO_REVIEW.md:7`: “reduces the manuscript from **46 to 23 pages**” — this compares the original **total** (46, including appendices) with the new **main PDF only** (23), ignoring the new 18-page supplement. The true total is **41 pages**. The main-body reduction is 30→20, which is real and good; the total reduction is 46→41 (5 pages), not 46→23.
- `RESPONSE_TO_REVIEW.md:24`: “Supplementary Information (18 pages, **S1–S17**)” — 18 pages is true; S1–S17 are tables, not sections. Minor but misleading.
- `RESPONSE_TO_REVIEW.md:73` (#3): “23 pages; 7 tables, 3 figures in main; rest supplementary — **Done**.” The main count is true; “rest supplementary” hides that the supplement has 17 tables/10 figures and the total tables rose to 24. The status “Done” is too strong for the total structure requirement.
- `RESPONSE_TO_REVIEW.md:24–30` “The former Stage I/II/III chronology is no longer the organizing principle” — partly true (top-level changed), but Stage I/II/III remain as the system’s internal architecture and evaluation labels. “Single argument” is an aspiration, not fully achieved.
- `MANUSCRIPT_RESTRUCTURE.md:11` is more honest: it acknowledges the 23 total, 20 body, 18 supplement, and that the 22-page target is slightly exceeded by references. The response’s “46 to 23” does not carry that caveat.

---

### B.5 Statistics / power

**Requirement (desk review §3):** The 5-arm 12-layout experiment is underpowered (p=1.0, p=0.375, p=0.50; time 76.0→137.6 s); expand to 24–30 layouts, use trial-level analysis, pre-register the primary endpoint, and correct for multiple comparisons.

**What the revision actually does:**
- Keeps the 12-layout binary results but labels them exploratory and underpowered (`sections/rev_06_simulation.tex:26`; main PDF p. 16).
- Adds a trial-level reanalysis of the same ledger: 144 trials/arm, layout as cluster, paired layout permutation, cluster bootstrap (`sections/rev_06_simulation.tex:28`; `analysis/cumulative_reanalysis.json`).
- Reports +23.6 pp [7.6, 40.3] p=0.027 (compilation), +31.9 pp [16.7, 47.2] p=0.0059 (full package), +8.3 pp [−1.4, 19.4] p=0.218 (Impact). These match the JSON (verified).
- Adds a 24–30-layout pre-registered primary endpoint and Holm-corrected planned contrasts in the 4070 runbook (`SIM_HARDENING_4070.md:187–209`).
- Adds a user-study power simulation (N=24; pooled >0.99; per-scenario 0.70–0.82 at 1.0; >0.89 at 1.3), matching `analysis/power_results.json`.
- The Discussion states the binary tests are underpowered and the trial-level analysis is post hoc (`sections/rev_07_discussion.tex:5`; main PDF p. 19).

**Status: PARTIAL.**
The trial-level reanalysis is a genuine improvement and the numbers are reproducible. The confirmatory 24–30-layout run, equal-pool arm, and generic-prompt ablation are all still pending; the current trial-level p-values remain post hoc on 12 layouts.

**Remaining gap:**
1. **No 24–30-layout run.** The main evidence is still 12 layouts. The trial-level analysis increases the number of observations but not the number of independent layouts; the layout-level permutation has only 12 clusters.
2. **No actual pre-registration.** The OSF registration does not exist; the 4070 runbook is a plan, not a registration (`SIM_HARDENING_4070.md:187–209`; `sections/rev_04_study.tex:36,50`). “Pre-registers” is future tense at best.
3. **No equal-pool arm / no generic-prompt arm.** Both patches exist and apply; neither has been run. The current main table still has the 48/84 vs 512/512 candidate-pool confound and the archived specific Impact prompt (`sections/rev_06_simulation.tex:6,28`; `sections/rev_07_discussion.tex:3`).
4. **No Holm correction in the current trial-level analysis.** The reanalysis JSON reports raw paired permutation p-values; the runbook says the future rerun will Holm-correct three planned contrasts. The current text reports p=0.027, 0.0059, 0.218 without a multiplicity correction. The response’s “Holm-corrected planned contrasts” (`RESPONSE_TO_REVIEW.md:43`) refers to the future rerun, not the current analysis.
5. **The Impact increment remains uncertain** (+8.3 pp, CI includes 0, p=0.218); the response says so, which is honest. The main text still presents 12/12 vs 10/12 and p=0.50 as the headline, with the trial-level uncertainty below.
6. **The user-study power claim is fine for the pooled primary**, but the per-scenario power is 0.70–0.82 at the stated 1.0 effect; scenario-level conclusions will be weak. The response does not mention this.

**Does RESPONSE_TO_REVIEW overclaim?** **Mildly.**
- `RESPONSE_TO_REVIEW.md:43`: “The rerun **pre-registers** trial-level success on 24–30 layouts and Holm-corrected planned contrasts.” There is no registration; there is a runbook. The current analysis is not Holm-corrected.
- `RESPONSE_TO_REVIEW.md:40`: the trial-level numbers are accurate, and the response says the binary p=0.50 is not presented as positive. But the bullet does not repeat that the trial-level analysis is post hoc on the same 12 layouts; the manuscript does (`sections/rev_06_simulation.tex:28`; `sections/rev_07_discussion.tex:5`). The response is more confident than the manuscript.
- `RESPONSE_TO_REVIEW.md:7`: “reruns needed to **remove the remaining confounds**” — the equal-pool arm removes only the candidate-pool confound; the grounding-vs-ranking confound remains (see §B.6).

---

### B.6 Candidate-pool confound

**Requirement (desk review §3):** The planar arm uses 48/84 candidates while the world-model arms use 512/512; this confounds grounding, ranking, and pool size. Equalize the candidate pools.

**What the revision actually does:**
- Reports candidate counts for every arm in Table 6 (`sections/rev_06_simulation.tex:10–24`; main PDF p. 15).
- States explicitly that the planar-to-world-model contrast “combines grounding, world-model ranking, and candidate-pool size” (`sections/rev_06_simulation.tex:6`; `sections/rev_07_discussion.tex:3`).
- Specifies a pool-control planar arm with 512 candidates (`SIM_HARDENING_4070.md:13–103`; `patches/stage_iii_agent.py.diff`; `patches/eval_cumulative_tube_recovery.py.diff`).
- The patches apply cleanly to the current working tree (repo has uncommitted modifications; not an explicit HEAD checkout) and compile (verified).

**Status: PARTIAL.**
Disclosed and instrumented; not executed.

**Remaining gap:**
1. **No matched-pool run.** The response and README say PENDING 4070.
2. **The pool-control arm matches only the pool size, not the ranking.** `patches/eval_cumulative_tube_recovery.py:110–114` runs the planar arm with `wm=None` and `proposal_pool=512`; it still has no world-model ranking. A comparison of planar-512 (no WM) vs cylinder+WM-512 still confounds grounding and ranking. To isolate grounding, one needs a planar+WM arm (or a cylinder-without-WM arm) at 512; the patch does not add one. The runbook itself says “平面臂仍然没有世界模型排序。这正好隔离候选池这一项” (`SIM_HARDENING_4070.md:58`), i.e., it isolates pool size, not the full package.
3. **No run with the equal-pool arm reported in the manuscript.** The main Table 6 remains the 48/84 vs 512/512 comparison.

**Does RESPONSE_TO_REVIEW overclaim?** **Mildly.**
- `RESPONSE_TO_REVIEW.md:41`: “A matched-candidate arm (planar, 512 candidates) is specified … Status: PENDING 4070 run.” Accurate as a plan; “matched-candidate” means matched count, not matched ranking, and the response does not spell that out.
- `RESPONSE_TO_REVIEW.md:7`: “reruns needed to remove the remaining confounds” — only the pool confound is addressed by this arm; the grounding/ranking confound remains.
- The main text is honest that the contrast combines grounding, ranking, and pool size (`sections/rev_06_simulation.tex:6`); the response should not imply a complete resolution.

---

### B.7 Prompt leakage

**Requirement (desk review §3):** The Impact prompt contains task-specific recovery heuristics (divider-clearance examples). Remove them and show the effect.

**What the revision actually does:**
- Main text states the archived Impact prompt contained task-specific clearance examples (`sections/rev_06_simulation.tex:28`; `sections/rev_07_discussion.tex:3`; main PDF pp. 16, 19).
- Specifies a generic prompt without task-specific numeric intervals (`SIM_HARDENING_4070.md:105–172`; `patches/stage_iii_agent.py.diff`: new `IMPACT_RESCUE_SYSTEM_PROMPT_GENERIC`, `prompt_variant`, `--impact-prompt` in the eval script).
- The patches apply cleanly and compile (verified).
- The generic prompt still contains generic constraints (“each interval ≥12% of global span”, “anchor demonstrated values”), but no divider/clearance examples.

**Status: PARTIAL.**
Disclosed and patched; the specific-vs-generic ablation is not run. The current results still use the specific/archived prompt.

**Remaining gap:**
1. **No generic-prompt run.** The main 12/12 and 10/12 results are from the specific-prompt run; the response says PENDING.
2. **The archived prompt’s heuristics may still affect the current Impact result.** The main text says the relative contributions of model inference, search-region revision, trust adjustment, and hard-coded heuristics remain unresolved (`sections/rev_07_discussion.tex:3`). That is honest, but it means the Impact claim is not leakage-free.
3. **No current table separates specific vs generic**; only the plan.

**Does RESPONSE_TO_REVIEW overclaim?** **No material overclaim.** `RESPONSE_TO_REVIEW.md:42` is honest: text states the archived leakage; generic prompt specified; comparison PENDING. The main text also discloses it. This item is well handled at the text/patch level; only the run is missing.

---

### B.8 Diagnostic v2 same-benchmark

**Requirement (desk review §3):** Diagnostic v2 was revised after inspecting v1 failures on overlap80 and then re-tested on the same benchmark. Move the main evidence to fresh layouts; report overlap80 as descriptive/same-benchmark.

**What the revision actually does:**
- Main text acknowledges the issue: “Diagnostic v2 was revised after inspecting its failures on the overlapping-residual suite, so the pooled 80-condition gain is a descriptive same-benchmark comparison, not a held-out estimate” (`sections/rev_07_discussion.tex:5`; main PDF p. 19).
- Supplement Table S12 is titled “Eighty-Condition Overlapping-Residual Benchmark (overlap80 …; **Descriptive Same-Benchmark Comparison After v1 Revision**)” (`supplement_revised.pdf` p. 8; `sections/sec_10.tex:179–190`).
- The 80-condition table is in the supplement, not the main text; the main text’s Stage III table uses six-layout suites (18 conditions per suite) and the six-layout pooled result (`sections/rev_06_simulation.tex:43–77`).
- The six extension layouts (101,105,106,107,108,109) are in supplement Table S4 (`sections/sec_07.tex:179–186`), not in the main text.
- The 4070 runbook says main evidence should be on layouts not used for v1→v2 tuning (`multilayout6`: 1,4,11,2,7,9; extension: 101,105,106,107,108,109) and overlap80 stays descriptive (`SIM_HARDENING_4070.md:219–223`).

**Table-identity check (the response conflates two tables).** The six-layout **Diagnostic v2 transfer comparison** is `multilayout6` (seeds 1,4,11,2,7,9), reported in Supplement S10 / Table S13 (`sections/sec_10.tex:222–226`; `floats/tab_multilayout6_v2.tex`). The **six extension layouts** (101,105,106,107,108,109) are a different supplementary comparison: the Stage III SemLang/Impact extension, Table S4 (`sections/sec_07.tex:179–186`; `floats/tab_stage_iii_extension.tex`). The response’s “six-layout transfer suite and six extension layouts” joins two different supplementary tables and implies both are main evidence. Neither is in the main text.

**Status: PARTIAL.**
The text-level fix is real: the 80-condition gain is no longer presented as held-out main evidence, and the table title says descriptive. But the claimed “main evidence moved to fresh layouts” is overstated: the six-layout transfer suite is the existing `multilayout6` Diagnostic v2 comparison (same six held-out seeds), not a new run; the six extension layouts are supplementary, not main. No fresh confirmatory run has been performed.

**Remaining gap:**
1. **No new fresh-layout run.** The main Stage III suites are the existing six-layout suites; the extension table is supplementary. The optional new layouts 230–235 in the runbook are not run.
2. **The response’s “six-layout transfer suite and six extension layouts” as main evidence is inaccurate.** The extension layouts are in Supplement S7 / Table S4; the main text never mentions them. The main text’s Stage III table uses six layouts (seeds 1,2,4,7,9,11) and the pooled sign-flip p=0.03125. The “fresh” status of those six layouts relative to v1→v2 tuning is asserted in the runbook but not demonstrated in the manuscript; they are held out from Stage II training, not necessarily from the diagnostic design process.
3. **The response’s #7 status is internally inconsistent:** “Text done; fresh run pending” vs §3 “main evidence is moved to fresh layouts.” If it is moved, no fresh run is pending; if a fresh run is pending, the main evidence is not yet fresh.
4. **The supplement still reports the 77/80 Diagnostic v2 result in prose** (`sections/sec_10.tex:179–222` / Supplement S10, PDF pp. 8, 11), but the table title and main text correctly label it descriptive. This is acceptable if the supplement is the Online Resource; the main text is clean.

**Does RESPONSE_TO_REVIEW overclaim?** **Yes.**
- `RESPONSE_TO_REVIEW.md:44`: “The main evidence is moved to fresh layouts (the six-layout transfer suite and **six extension layouts**); overlap80 is retained as a descriptive same-benchmark comparison.” The extension layouts are supplementary, not main; the six-layout suite is not a new run. The descriptive overlap80 claim is true.
- `RESPONSE_TO_REVIEW.md:77` (#7): “Main evidence on fresh layouts; overlap80 descriptive — Text done; fresh run pending.” The phrase “fresh run pending” contradicts “main evidence on fresh layouts” and is more honest than §3; the response should use this version consistently.

---

### B.9 Archived residual-GP bug

**Requirement (desk review §4):** The archived residual GP kept old trust targets; the run mixes code fix and LLM-service variation; remove Table 19 from the main evidence.

**What the revision actually does:**
- Removes the archived three-arm table from the main text; the main text no longer reports it as evidence.
- Places it in Supplement S11 as `tab:cumulative_tube_archived` (`sections/sec_11.tex:1–30`; `supplement_revised.pdf` p. 11; Table S14).
- Adds a note: “The earlier run used the same layouts and checkpoint hashes. Its Impact implementation retained historical residual targets after a change in trust. … The full arm logged nine fallbacks among 35 calls, including two compiler and seven Impact calls. Mean time including compilation was 201.4 seconds. The ledger records seven cap-only and four mixed first-success contacts in the full arm.” (`sections/sec_11.tex:3`; `supplement_revised.pdf` p. 11).
- The main comparison uses the corrected five-arm rerun (`sections/rev_06_simulation.tex:10–24`; `RESPONSE_TO_REVIEW.md:45`).

**Status: MET.**
Minor gap: the table is out of the main evidence chain and the residual-target bug is noted. The service variation is partly visible through the nine fallbacks/35 calls and 201.4 s, but the note does not explicitly say “the run mixes code fix and LLM-service variation.” The original discussion (`paper/latex_v3/main.tex:612`) explicitly said model responses/fallback rates differed across runs; the revision’s supplement note only implies it through the fallback counts.

**Remaining gap:**
- Add one sentence to the supplement note: the archived run also mixes service/model-response variation (nine fallbacks/35 calls, service differences), so the four-success delta is not a clean code-fix estimate. The main text does not need to discuss the archived table, but the supplement should close the desk-review concern explicitly.

**Does RESPONSE_TO_REVIEW overclaim?** **No major overclaim.** `RESPONSE_TO_REVIEW.md:45` says the table is moved and the note says it “retained residual targets under the collection-time trust”; that is true. The response does not claim the service variation is explicitly discussed. `RESPONSE_TO_REVIEW.md:78` (#8) “Done” is acceptable for the removal requirement, with the minor disclosure gap above.

---

### B.10 Suite 2C (false-alarm / conflict verifier)

**Requirement (desk review §4):** Report the actual Suite 2C behavior: first feedback physical refinement 1/5; 4/6 eventually realigned; 5/6 final success; do not claim contact telemetry always overrides a false alarm.

**What the revision actually does:**
- Main text: “In the false-alarm condition, five of six layouts reached feedback; the verifier chose a physical refinement at first feedback in **1/5** and performed a realignment at some point in **4/6**. One layout succeeded before feedback. Five of six layouts ultimately succeeded. This is weaker than a claim that contact telemetry always overrides a false alarm; the revised text reports the layout-level counts and treats the behavior as partial.” (`sections/rev_06_simulation.tex:75`; main PDF p. 18).
- The same counts exist in the original (`paper/latex_v3/main.tex:513`); the revision adds the explicit caveat and removes any stronger claim.
- Supplement Figure S10/Stage III suite 2 and the main Table 7 report the 17/18 vs 10/18 comparison (`sections/rev_06_simulation.tex:59–65`).

**Status: MET.**
The counts are correct and the claim is weakened. The only nuance is that “five of six layouts reached feedback” and “1/5” use different denominators; the text explains the denominator (one layout succeeded before feedback). That is methodologically appropriate.

**Remaining gap:** None material. The figure/table could add the exact denominator labels, but the text is clear.

**Does RESPONSE_TO_REVIEW overclaim?** **No.** `RESPONSE_TO_REVIEW.md:53` accurately reports 1/5, 4/6, 5/6 and the weakened claim.

---

### B.11 Contact mode (body-only vs placement success)

**Requirement (desk review §4):** The main benchmark is not body-only; the 112 mm click lies in the cap envelope; report a separate body-only audit with cap/body/mixed modes; do not describe the main result as a body-only grasp result.

**What the revision actually does:**
- Main text: “The integrated benchmark permits any grasp contact mode. An audit of historical runs found that unconstrained optimization often entered the cap band: in Stage I v2, successes split into 83 body-zone, 201 cap-zone, and 180 cap-top-envelope grasps; the 112 mm scripted click lies in the cap envelope even when the utterance describes a barrel click. A separate constrained body-only audit on six held-out layouts verifies that the Stage II world model reaches 6/6 compliant successes in the strict wet-no-collar setting versus 5/6 for the Stage I rule, with all winning trials at zero cap-pad hits. Supplementary Table S5 reports the contact modes and violations. The main comparison is therefore a placement-success benchmark, not a body-only grasp benchmark.” (`sections/rev_06_simulation.tex:84`; main PDF p. 18).
- Supplement Table S5 (`supplement_revised.tex:55`; `floats/tab_cap_body_audit.tex`) reports Pilot A (`wet_nocryo`, body) Stage I 5/6 vs 4-Stage WM 6/6, and Pilot B (`cluttered_wet`, mixed) Stage I 4/6 vs 4-Stage WM 6/6, with cap-pad trial and violation counts (`supplement_revised.pdf` p. 5).
- The main text reports the cap/body/cap-top historical split; the table reports body/mixed.

**Status: MET.**
The main result is correctly scoped as placement success, the cap envelope is disclosed, and the body-only audit is reported.

**Remaining gap:** Minor wording: `RESPONSE_TO_REVIEW.md:54` says “cap/body/mixed modes”; Table S5 has body and mixed rows, while the cap-zone counts are in the main text (83/201/180), not a “cap mode” row. This is not a substantive overclaim.

**Does RESPONSE_TO_REVIEW overclaim?** **No material overclaim.** The response accurately describes the reframing; the “cap/body/mixed” phrase is slightly loose.

---

### B.12 Table 1

**Requirement (desk review §5):** Table 1 is illegible / missing its body on page 5. Remove the `resizebox`-crushed positioning table.

**What the revision actually does:**
- Main Table 1 is now the seven-dimensional parameter table (`sections/rev_03_system.tex:30–47`; main PDF p. 7). It is a normal `tabularx` with a body of seven rows; no `resizebox` and no crushed text.
- The original positioning table is moved to Supplement Table S1 (`floats/tab_related_positioning.tex`; `supplement_revised.tex:33–34`; `supplement_revised.pdf` p. 1). It still uses `\resizebox{\textwidth}{!}`, but it is supplementary and has a body.
- The Related Work prose points to `Supplementary Table S1` (`sections/rev_02_related.tex:18`; main PDF p. 5).

**Status: MET.**
The main Table 1 is legible and has a body; the crushed positioning table is out of the main text.

**Remaining gap:** The supplement S1 still uses a full-width `resizebox`; it is supplementary and acceptable, but if legibility is a concern, it could be split. The main text is fixed.

**Does RESPONSE_TO_REVIEW overclaim?** **No.** `RESPONSE_TO_REVIEW.md:60` accurately describes the fix.

---

### B.13 References

**Requirement (desk review §5):** Add venue/DOI/arXiv for several recent entries; complete the Snegirev et al. author list.

**What the revision actually does:**
- Adds `jian2000trust` and `hart1988nasa` (`references_revised.bib:307–328`).
- Adds arXiv notes to **10 `@misc` entries** and **1 `@inproceedings` entry** (`references_revised.bib`; the 11th note is `szot2024grounding`, an `@inproceedings`, not `@misc`). The PDF renders arXiv identifiers for these entries (e.g., main PDF pp. 21–23).
- Many recent entries now show venue (ICLR, ICML, CASE, CoRL, NeurIPS) and/or arXiv.
- The PDF still has a visible **“???”** in the Hart 1988 reference: “North-Holland, ??? (1988)” (main PDF p. 21; `references_revised.bib` `hart1988nasa`, lines 318–328). The `hart1988nasa` entry has `publisher = {North-Holland}` but no `address`; the bibliography style renders the missing address as “???”.
- The Snegirev entry is still `author = {Snegirev, Igor and others}` (`references_revised.bib:65`), rendering “Snegirev, I., et al.” (`references_revised.bib:65`; main PDF p. 22). This is exactly the desk-review complaint and is **not fixed**.
- Some recent entries still lack DOI/URL (e.g., Hvarfner ICLR 2022, Liu ICLR 2024, Ren CoRL 2023, Yang ICLR 2024, Mayr CASE 2022, Butterworth CASE 2023), though they now have venue names. The desk review asked for venue/DOI/arXiv; venue is present for these.

**Status: PARTIAL.**
The arXiv-note addition and the Jian/NASA-TLX additions are real improvements. The Snegirev author list is still incomplete; the Hart 1988 “???” artifact is visible; the response’s count is off by one category.

**Remaining gap:**
- Complete the Snegirev et al. author list (all authors, not “and others”).
- Fix the Hart 1988 entry so the PDF does not print “???” (add `address`, or adjust the entry/style).
- Correct the claim: 10 `@misc` entries carry arXiv notes, plus one `@inproceedings`; not “eleven `@misc`”.
- Decide whether the remaining venue-only entries need DOI/arXiv; at minimum, the Snegirev item was explicitly flagged and remains.

**Does RESPONSE_TO_REVIEW overclaim?** **Yes.**
- `RESPONSE_TO_REVIEW.md:61`: “**Eleven `@misc` entries** now carry `note = {arXiv:...}`” — false as stated (10 misc + 1 inproceedings). “The PDF renders the identifiers” is true for those entries.
- `RESPONSE_TO_REVIEW.md:84` (#14): “References incomplete — arXiv notes + trust/TLX entries — **Done**.” Not done: Snegirev is still incomplete; the “???” artifact remains.

---

### B.14 `qwen38` naming

**Requirement (desk review §5):** `qwen38` is inconsistent; use a consistent model name.

**What the revision actually does:**
- Main text: “Qwen3-8B” once (`sections/rev_03_system.tex:122`; main PDF p. 7); the Stage III table uses conceptual labels “Qwen SemLang”, “Literal Qwen”, “Qwen Verification”, “Qwen Impact-Aware WM” (`sections/rev_06_simulation.tex:55–69`; main PDF p. 17). No `qwen38` and no `Qwen38` in the main PDF (verified: 0).
- Supplement S17 nomenclature maps `qwen38` → “Qwen3-8B language model” (`supplement_revised.tex:73`; `supplement_revised.pdf` p. 17).
- Supplement S10/Table S12 still use **“Qwen38”** in prose and table rows ("Unguarded Qwen38", "Guardrailed Qwen38") (`sections/sec_10.tex:179,190`; supplement PDF pp. 8, 17). This is not the log tag `qwen38`; it is a third spelling, and it is not mapped in S17.

**Status: PARTIAL.**
The main text is clean and consistent; the supplement still has `Qwen38`/`qwen38` variants. The desk-review’s main-text concern is resolved; the supplement-level consistency is not.

**Remaining gap:**
- Replace “Qwen38” with “Qwen3-8B” (or explicitly define it as the log tag) in S10/Table S12; ensure S17 maps every variant.
- The main text’s “Qwen SemLang” etc. are conceptual labels; that is acceptable.

**Does RESPONSE_TO_REVIEW overclaim?** **Mildly.**
- `RESPONSE_TO_REVIEW.md:62`: “The main text uses Qwen3-8B; the log tag `qwen38` is mapped in the Supplementary nomenclature (S17).” True for the main text and the log tag. But it does not disclose that the supplement body still uses “Qwen38” in S10/Table S12.
- `RESPONSE_TO_REVIEW.md:85` (#15): “**Done**.” Overclaim for the supplement.

---

### B.15 Code paths / experiment identifiers

**Requirement (desk review §5):** Remove code paths/identifiers from prose (`web/webar_pilot/index.html`, `scripts/launch_viser_studio.py`, `experiments/...`, `pilot_3k_2k`, `overlap80`, `multilayout6`, `wet_nocryo`, `GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW`); keep conceptual names.

**What the revision actually does:**
- Main text: **no** file paths or experiment tags. Verified counts 0 for `web/webar_pilot`, `scripts/`, `experiments/`, `overlap80`, `multilayout6`, `wet_nocryo`, `GRASP_OK_BUT`, `pilot_3k`, `.html`, `.py`, `.jsonl`. The main text uses “Web Studio”, “Viser Studio”, “Stage I/II/III”, “the six-layout transfer suite”, etc.
- Supplement S17 nomenclature lists `qwen38`, `pilot_3k_2k`, `overlap80`, `multilayout6`, `wet_nocryo`, `cluttered_wet`, `GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW`, `REALIGN/REPICK/CONTINUE`, `stage_wm_portable.json`, `vision_grounding_portable.npz` (`supplement_revised.tex:62–84`; `supplement_revised.pdf` p. 17).
- Supplement S10–S13 still use `overlap80`/`multilayout6` in prose/captions and “camera oblique”/`autobio_camera_bench` concepts; not every identifier is replaced by a conceptual name or listed in S17. The supplement is the Online Resource, so this is less severe than main-text leakage.

**Status: MET.**
Supplement caveat: the desk-review requirement was about prose in the main manuscript; that is fixed. The response’s claim that the identifiers are “collected in the Supplementary nomenclature” is not fully true: some remain in supplement prose, and some (e.g., `camera_oblique`, `autobio_camera_bench`) are not in S17.

**Remaining gap:**
- If the supplement is meant to be a nomenclature-only home for identifiers, replace the remaining prose/caption tags with conceptual names or add them to S17. The main text requires no further change.
- The supplement still contains `Qwen38`, `overlap80`, `multilayout6`; these are defensible in the Online Resource but should be consistent with the nomenclature.

**Does RESPONSE_TO_REVIEW overclaim?** **Mildly.**
- `RESPONSE_TO_REVIEW.md:63`: “No file paths or experiment tags remain in the main text; they are collected in the Supplementary nomenclature.” The first clause is true; the second is not fully true (supplement prose still uses tags; not all are in S17).
- `RESPONSE_TO_REVIEW.md:86` (#16): “**Done**.” Accurate for the main text; not for the supplement.

---

### B.16 Metadata / ethics / CRediT

**Requirement (desk review §5):** Add author list, affiliations, funding, competing interests, CRediT, data/code links, and ethics/annotator/IRB information.

**What the revision actually does:**
- Marks all as PENDING: `main_revised.tex:33–34` (author/affiliation), `:76–83` (funding, competing interests, ethics approval, data/code availability, CRediT); main PDF pp. 20–21.
- The ethics statement covers the simulation/interface checks (scripted), the operator study (requires IRB; PENDING approval number/date), and the RoboCOIN replay (PENDING annotator role/institutional determination) (`main_revised.tex:79`; main PDF pp. 20–21).
- Data/code availability says “Online Resource 1 contains …” but no repository URL/DOI is given (`main_revised.tex:80–81`).
- PDF metadata is empty (Title/Author/Subject/Keywords) for both PDFs; the supplement author is “Author Names Pending” (`supplement_revised.tex:29–30`).
- The calibration study’s ethics/consent is not mentioned; the paper says “The operator is an author” in the threats (`sections/rev_05_calibration.tex:43`), but no ethics statement.

**Status: BLOCKED.**
The manuscript correctly marks the fields as PENDING and the response says they are author/IRB-supplied. The package cannot supply them. The PDF metadata and the calibration ethics are additional gaps.

**Remaining gap:**
- Author list, affiliations, funding, competing interests, CRediT.
- IRB/ethics approval number/date for the operator study; institutional determination for the RoboCOIN annotator; ethics/consent for the physical calibration (even if the operator is an author, state it).
- A real data/code link/DOI for Online Resource 1 (currently a placeholder phrase).
- Set the PDF metadata (pdftitle/pdfauthor) at build time; currently blank.
- The supplement’s “Author Names Pending” must be replaced.

**Does RESPONSE_TO_REVIEW overclaim?** **No major overclaim; it is honest.**
- `RESPONSE_TO_REVIEW.md:65` says the metadata remain author-supplied and PENDING; true.
- `RESPONSE_TO_REVIEW.md:88` (#18) says “Blocked on authors/IRB”; true.
- The only omissions are the calibration ethics/consent and the fact that “Online Resource 1” is not an actual link. These are gaps, not overclaims.

---

### B.17 PENDING placeholders (verification item)

**Question:** Are PENDING placeholders visible in the compiled PDFs?

**Answer:** **Yes, prominently, in the main PDF.** 35 `PENDING` lines on pages 1, 2, 11, 12, 13, 14, 16, 20, 21; the abstract, the study/calibration results tables, the matched-candidate/generic-prompt text, and all statements are marked. The red “DRAFT FOR REVISION … Do not submit” notice is on page 2. The supplement has “Author Names Pending” and “Affiliations to be completed” but no red PENDING. The README/response say not to submit; the manuscript itself is not submission-ready.

---

## C. RESPONSE_TO_REVIEW overclaims and misstatements (consolidated)

### C.1 Critical overclaims (factual, material)
1. **“adds a preregistered operator study”** (`RESPONSE_TO_REVIEW.md:7`) — no registration; OSF is PENDING (`sections/rev_04_study.tex:36,50`; main PDF pp. 11–12).
2. **“adds a physical tabletop calibration”** (`RESPONSE_TO_REVIEW.md:7`) — protocol only; 0 physical trials (`sections/sec_10.tex:3` / Supplement S10, PDF p. 8).
3. **“The revision adds two empirical sections”** (`RESPONSE_TO_REVIEW.md:13`) — they are protocol/placeholder sections, not empirical.
4. **“The paper now tests the two claims that the simulation cannot support”** (`RESPONSE_TO_REVIEW.md:18`) — it specifies tests; no data. The manuscript itself says the opposite (`sections/rev_07_discussion.tex:7`).
5. **“reduces the manuscript from 46 to 23 pages”** (`RESPONSE_TO_REVIEW.md:7`) — 23 is the main PDF; the package is 23 + 18 = **41 pages**. The main-body reduction is 30→20; the total reduction is 46→41. The comparison is apples-to-oranges.
6. **“The analysis is a logistic GLMM with participant and vignette random intercepts, planned contrasts, Holm correction, and effect sizes with 95% CI”** (`RESPONSE_TO_REVIEW.md:15`) — `analysis/analyze_study.py` does not fit a GLMM, does not compute Holm-corrected contrasts, and does not report odds ratios. It runs descriptive accuracy, participant-level sign-flip, and bootstrap CIs. `analysis/study_analysis_selftest.json` has `glmm_available: false`.
7. **“The protocol, harness changes, power simulation, and analysis script are in the revision package”** (`RESPONSE_TO_REVIEW.md:15`) — the protocol, power simulation, and a partial analysis script are; the browser/UI harness changes are not (no patch to `web/webar_pilot/hri_rehearsal.js` or `src/webar_bbo/hri_rehearsal.py`), and the reference backend is not integrated.
8. **“The rerun pre-registers trial-level success on 24–30 layouts …”** (`RESPONSE_TO_REVIEW.md:43`) — there is a runbook (`SIM_HARDENING_4070.md:187–209`), not a registration; no OSF ID.
9. **“The main evidence is moved to fresh layouts (the six-layout transfer suite and six extension layouts)”** (`RESPONSE_TO_REVIEW.md:44`) — the response conflates two supplementary tables: the `multilayout6` Diagnostic v2 transfer comparison (Table S13, `sections/sec_10.tex:222–226`) and the Stage III SemLang/Impact extension on six additional layouts (Table S4, `sections/sec_07.tex:179–186`). Neither is main evidence; the six-layout transfer suite is the existing `multilayout6` Diagnostic v2 comparison (same six held-out seeds), not a new fresh run. The same response says “fresh run pending” (#7), contradicting “moved.”
10. **“Eleven `@misc` entries now carry `note = {arXiv:...}`”** (`RESPONSE_TO_REVIEW.md:61`) — 10 `@misc` entries plus 1 `@inproceedings`; the Snegirev author list is still “et al.” and the Hart 1988 entry renders “???”. The desk review explicitly flagged Snegirev; it is not fixed.
11. **“No file paths or experiment tags remain in the main text; they are collected in the Supplementary nomenclature”** (`RESPONSE_TO_REVIEW.md:63`) — the main text is clean; the supplement S10–S13 still uses `overlap80`/`multilayout6` and related tags, and not all are in S17.
12. **“The main text uses Qwen3-8B; the log tag `qwen38` is mapped in the Supplementary nomenclature”** (`RESPONSE_TO_REVIEW.md:62`) — true for the main text and the log tag; the supplement S10/Table S12 still uses “Qwen38”, an unmapped third spelling.

### C.2 Point-by-point status table errors
- **#3 (46 pages / 21 tables / 13 figures → “Done”)** — main 23/7/3 is true; total package 41/24/13, not a reduction in total tables/figures. The “Done” is too strong for the total structure requirement.
- **#7 (Diagnostic v2 “Text done; fresh run pending”)** — the text is done and overlap80 is descriptive; but §3’s “main evidence moved to fresh layouts” is inconsistent with “fresh run pending”, and the extension layouts are supplementary.
- **#8 (Archived residual bug “Done”)** — the table is moved and the residual-target note is there; the note does not explicitly mention the LLM-service variation, only fallbacks/time. Minor.
- **#14 (References “Done”)** — Snegirev remains “et al.”; Hart 1988 has “???”; the count is 10 misc + 1 inproceedings, not 11 misc. Overclaim.
- **#15 (qwen “Done”)** — main text clean; supplement still uses “Qwen38”. Overclaim.
- **#16 (Code paths “Done”)** — main text clean; supplement still uses tags and not all are in S17. Mostly done.
- **#1/#2 (Protocol ready; data pending)** — protocol ready; the harness/UI/analysis are not fully ready for #1; the analysis pipeline is partial for #2. The status is optimistic.

### C.3 In-manuscript overclaims (not just the response)
- `sections/rev_01_intro.tex:16`: “Section 4 **reports** an operator study … Section 5 **reports** a physical tabletop calibration.” They report protocols with PENDING results.
- `sections/rev_01_intro.tex:23`: “a **preregistered** operator study and physical calibration protocol.” No preregistration.
- `sections/rev_04_study.tex:15`: “Condition order is counterbalanced with a Latin square; scenario order is randomized within each condition.” The backend uses two condition orders and fixed scenario orders.
- `sections/rev_04_study.tex:38`: “The server logs … **final simulation outcome**.” The backend has no `final_success`.
- `sections/rev_04_study.tex:50`: “the **preregistered** analysis; the study is registered before data collection.” No registration.
- `main_revised.tex:40` (abstract): “Live tabletop calibration and operator effects are **reported separately**.” They are PENDING, not reported.
- `sections/rev_06_simulation.tex:28`: “The revision protocol on the 4070 workstation **pre-registers** trial-level success over 24–30 layouts.” It is a runbook, not a registration.
- The title/keywords still claim “WebAR” and “Human-in-the-loop Bayesian optimization” without a live WebAR/human study; the paper’s own Discussion limits the claim to simulation and prototype (`sections/rev_07_discussion.tex:7`).

---

## D. Top 10 gaps ranked by severity

1. **No human user study data (N=0).** The core journal-fit requirement is still a protocol; no participants, no IRB, no OSF, no results. The main PDF is a draft with PENDING. Severity: critical (the desk-reject reason remains).
2. **No physical tabletop calibration data (0 trials).** The second core journal-fit requirement is still a protocol; the 120 clicks/12 interface trials are not run; the existing real-image evidence remains one annotator/10 frames/4 stereo pairs. Severity: critical.
3. **The operator-study primary analysis is planned but unimplemented in the supplied script.** No logistic GLMM, no odds ratios, no Holm-corrected planned contrasts; `analysis/analyze_study.py` only checks whether statsmodels imports and then runs descriptive/sign-flip. The paper and response describe the GLMM as the analysis, but the package cannot run it. Severity: high.
4. **The operator-study harness/UI/design is not implemented.** No browser endpoints or JS patch; the reference backend lacks `final_success`, 90 s enforcement, Jian/interview logging, and request_id idempotency; the “Latin square” and “scenario order randomized within condition” are not implemented (two condition orders, fixed scenario orders). Severity: high.
5. **The main simulation evidence remains underpowered and confounded.** 12 layouts; no 24–30-layout run; no equal-pool run; no generic-prompt run; trial-level reanalysis is post hoc; Impact remains uncertain (+8.3 pp, CI includes 0); the equal-pool patch matches candidate count but not world-model ranking, so grounding/ranking remains confounded. Severity: high.
6. **The page/table/figure reduction is overstated.** 46→41 total (not 46→23); 21→24 tables (7 main + 17 supplement); 13 figures (3+10); the supplement is 18 pages. Main body 20 pages meets the 18–22 target, but the response’s headline comparison ignores the supplement and the point-by-point “Done” is too strong. Severity: high (editor-facing credibility).
7. **Submission metadata/ethics/PENDING block submission.** Author/affiliation/funding/COI/CRediT/IRB/data-code links are PENDING; the PDF metadata is blank; the calibration ethics/consent is not addressed; 35 PENDING lines are visible. The response acknowledges this, but it is a hard gate. Severity: high (submission gate; explicitly acknowledged).
8. **Diagnostic v2 “fresh layouts” is overstated.** The 80-condition overlap80 table is correctly moved to the supplement with a “descriptive same-benchmark” title, but the response conflates two different supplementary tables: the `multilayout6` Diagnostic v2 transfer comparison (Table S13) and the Stage III SemLang/Impact extension on six additional layouts (Table S4). Neither is main evidence; the six-layout suite is not a new run; “fresh run pending” contradicts “moved.” Severity: medium-high.
9. **The physical calibration analysis pipeline is incomplete.** `scripts/analyze_camera_oblique.py` lacks RMSE, 95% CI, elevation/distance/offset stratification, the paired planar-vs-cylinder estimator comparison, and the linear mixed model promised in the paper; it analyzes only the selected `h_sys_mm`. Severity: medium-high (the calibration could not be analyzed as written without new code).
10. **References are incomplete and the response overclaims them.** Snegirev et al. still “et al.”; Hart 1988 renders “???”; 10 misc + 1 inproceedings arXiv notes, not “eleven @misc”; some recent entries lack DOI/URL. The desk review explicitly flagged Snegirev. Severity: medium.

**Minor residual gaps (outside the top 10):**
- `qwen38`/`Qwen38` inconsistency persists in the supplement (S10/Table S12).
- Supplement S10–S13 still use `overlap80`/`multilayout6` in prose; not all identifiers are in S17.
- Archived residual-bug note does not explicitly say the run mixes LLM-service variation; it lists nine fallbacks/35 calls and 201.4 s but not the service variation.
- Main Table 7 still uses `\resizebox`; main log has four overfull hboxes (3.0–11.1 pt).
- The belief-view screenshot still has the software-WebGL warning; the response says re-shoot pending.
- The contact-mode response says “cap/body/mixed modes”; Table S5 has body/mixed rows, while cap counts are in the main text.
- The supplement’s “S1–S17” is table numbering, not section numbering.
- The main text still uses present tense for study/calibration (“reports”) despite PENDING results.

---

## E. What is genuinely fixed or improved (for balance)

- **Trial-level reanalysis** is real, reproducible, and correctly reported with CIs and permutation p-values; the main text labels the binary tests exploratory and the trial-level analysis post hoc (`sections/rev_06_simulation.tex:26–28`; `analysis/cumulative_reanalysis.json`).
- **Structure** is materially improved: main body 20 pages, 7 tables/3 figures, top-level problem → system → study → calibration → evaluation → discussion; the stage history and non-main ablations are in the supplement.
- **Suite 2C** counts and caveat are correct; **contact mode** is correctly reframed as placement success with a body-only audit; **Table 1** is legible; **archived Table 19** is out of the main evidence with a residual-bug note.
- **Main-text identifier cleanup** is complete: no `qwen38`, no file paths, no experiment tags; Qwen3-8B is used; the nomenclature is in S17.
- **Study backend tests pass 7/7**; the pool-control/generic-prompt patches apply cleanly and compile; the power simulation supports the N=24 claim; the calibration capture page and A4 ArUco sheet exist.
- **References** improved for 10 misc + 1 inproceedings entries with arXiv notes; Jian 2000 and NASA-TLX added.
- **Honest negative results** (GRU 13/32 vs 14/32; RGB 6.300 vs cylinder 5.413 mm; Impact p=0.218/0.50; round-nut stage-credit reversal) are retained and framed appropriately.

---

*End of audit. The revision is a well-structured protocol package, not a completed resubmission. The two core desk-review requirements (human study, physical calibration) remain unmet, and several response claims are stronger than the artefacts support.*
