# Response to the Editorial Desk Assessment (draft)

> 状态说明：这是一份**回复草稿**，用于重投时给编辑/审稿人看的逐条说明。带 `PENDING` 的条目要等用户研究与标定数据回填后再定稿；不要现在直接发送。

## Opening

We thank the Associate Editor for the detailed assessment. We agree that the previous version was a simulation-and-prototype draft, not a *Virtual Reality* submission. The revision makes four structural changes: (i) specifies a protocol for an operator study, to be preregistered, that measures the **first recovery decision**, not just task time; (ii) specifies a physical tabletop calibration against an independent ruler; (iii) reduces the main manuscript from 30 to about 20 pages and moves the stage-by-stage research log to a separate 19-page supplement; and (iv) reanalyzes the simulation ledger at the trial level and specifies the matched-candidate and generic-prompt reruns needed to remove the remaining confounds. The two human-facing studies are protocols until ethics approval and data collection; the manuscript marks their results as PENDING.

## 1. Journal fit: human study and physical calibration

**Reviewer.** The submission claims WebAR and human-in-the-loop but contains no human participants and no physical camera calibration.

**Response.** We agree. The revision specifies two empirical protocols; their results are pending.

- **Operator study (Sec. 4).** Within-subject, 2 interface conditions × 3 failure scenarios, 3 vignettes per cell, 18 scored rounds per participant after two unscored practice rounds, N=24. The primary outcome is first-choice accuracy among REALIGN / REPICK / CONTINUE. The conditions hold viewpoint, available actions, time limit, and simulation backend fixed; only the information panel changes. The three scenarios are true drift (correct REALIGN), misleading click (correct REPICK), and false alarm (correct CONTINUE). The primary analysis is a participant-level paired sign-flip permutation on pooled first-choice accuracy; per-scenario contrasts are Holm-corrected, and a logistic mixed-effects model with participant and vignette random intercepts is a secondary sensitivity analysis. The protocol, harness changes, power simulation, and analysis script are in the revision package. Status: `PENDING` data collection after ethics approval.
- **Physical calibration (Sec. 5).** A desktop camera, a printed A4 ArUco board, a 50 mL tube, a rack, and an independent millimeter scale. The true height is read from the scale/caliper, never from the simulator cylinder model. The same pixel click is fed to the planar-raycast and cylinder-aware estimators, so the comparison is paired. Design: 3 elevations × 2 distances × 2 board offsets × 5 heights × 2 sessions = 120 measured clicks, plus 12 interface recovery trials. We report bias, MAE, RMSE, 95% CI, the regression of height error on PnP reprojection error, and the low-PnP/high-error tail. Status: `PENDING` on-site collection.

**Why this answers the scope concern.** The revision specifies tests for the two claims that the simulation cannot support: whether the belief view improves the operator's recovery choice, and whether the monocular pipeline supplies a usable metric height. Until those data are in, the manuscript explicitly limits its claims to simulation and prototype behavior (Sec. 7).

## 2. Structure: from research log to a single argument

**Reviewer.** 30 pages of main text, 46 pages total, 21 tables, 13 figures; the reader cannot identify the single contribution.

**Response.** The revised main manuscript is 24 pages including references; the body is about 20 pages. Main text now contains 7 tables and 3 figures. The supplement is a separate 19-page document. The detailed stage history, per-suite diagnostics, external-task matrices, temporal ablation, and archival runs are in Supplementary Information (19 pages, S1–S17). The main line is:

1. one failed tube-transfer episode and the recovery decision;
2. a unified system that separates grounding and utility evidence;
3. a simulation evaluation that isolates the components;
4. an operator study that tests the first decision;
5. a physical calibration that tests the metric input.

The former Stage I/II/III chronology is no longer the organizing principle. The diagnostic v1→v2 narrative is compressed to one paragraph; the overlap80 matrix and the external-task tables are supplementary.

## 3. Statistics: power, confounds, and prompt leakage

**Reviewer.** The main five-arm result is underpowered; the planar baseline differs in candidate pool; the Impact prompt contains task-specific heuristics; Diagnostic v2 was revised on the same benchmark; the archived residual-GP run mixes code and service differences.

**Response.**

- **Unit of analysis.** The main evidence is now a 24-layout live confirmatory run (seeds 200–223; 6 arms; 1,728 rollouts; 0 fallbacks, 0 API errors): planar 0/24, cylinder 11/24, RGB 13/24, compiled 21/24, full 23/24. Full versus compiled is 3 gains/1 loss (exact McNemar p=0.625); full versus RGB is 10/0 (p=0.00195). At the trial level (288 trials per arm, 20,000 sign-flip draws, layout as cluster), the world-model gain over planar is +14.9 pp (95% CI [8.3, 21.9], p=0.0003), compilation over RGB is +24.0 pp (Holm p=0.0002), the full package over RGB is +29.5 pp (Holm p<0.0001), and the Impact increment over compiled is +5.6 pp (Holm p=0.22, still uncertain). The revision reports this explicitly rather than presenting the binary p=0.50/0.625 as a positive result.
- **Candidate pool.** The main table reports candidate counts for every arm (48/84 vs 512/512) and states that the planar-to-world-model contrast combines grounding, ranking, and pool size. A matched-candidate planar arm (512 generated, 64 scored by prior) solved 0/24 (0/288 trials), identical to the 84-candidate planar arm (exact p=1.0), so the 0/24-to-world-model difference is not explained by candidate-pool size. The 12-layout matched run also gave the same pattern (0/0/7/7/10/12). Status: reported.
- **Prompt leakage.** The text states that the Impact prompt contained task-specific clearance examples. We ran a generic prompt that removes the numeric examples on the same 12 layouts: the full arm solved 7/12 and the compiled-no-Impact arm 11/12 (specific prompt: 12/12 and 10/12). Four of the five generic full-arm failures had no fallback, so the drop is not explained by service errors. The ablation indicates that the task-specific examples contribute materially; we no longer attribute the recovery gain to unaided language-model reasoning. Status: reported.
- **Confirmatory design.** The 24-layout run uses the trial-level endpoint and Holm-corrected planned contrasts (compilation, Impact, full package) specified in the runbook; exact McNemar is secondary. The protocol is not yet registered on OSF; the manuscript labels the 24-layout trial-level analysis as exploratory, not preregistered.
- **Diagnostic v2.** The current main evidence remains the descriptive overlap80 comparison; a fresh-layout confirmatory run is specified but not yet executed. The table title and text label overlap80 as descriptive.
- **Archived residual bug.** The archived three-arm table is removed from the main evidence chain and placed in Supplementary Information with a note that it retained residual targets under the collection-time trust. The main comparison uses the corrected five-arm rerun.

## 4. Realism and implementation

**Reviewer.** Suite 2C is weaker than claimed; archived runs mix code fixes and service variation; contact mode is not body-only.

**Response.**

- **Suite 2C.** The revised text reports the layout-level counts: 1/5 physical refinement at first feedback, 4/6 ever realigned, 5/6 ultimately succeeded. It no longer claims that contact telemetry always overrides a false alarm.
- **Contact mode.** The main comparison is explicitly a placement-success benchmark. The 112 mm click lies in the cap envelope; a separate body-only audit is reported with cap/body/mixed modes. The text does not describe the main result as a body-only grasp result.
- **Stage II vision.** The RGB-plus-geometry network is positioned as a drift detector (36/36 low-PnP recall), not as a height estimator superior to the cylinder input; its MAE (6.300 mm) is reported alongside the cylinder estimate (5.413 mm).
- **Temporal and external results.** The GRU negative result (13/32 vs 14/32) is retained; the round-nut and thermal-cycler results are presented as Stage I optimizer portability with task-dependent mechanism utility, including the finding that removing stage credit improves the observed round-nut counts.

## 5. Presentation and compliance

- **Table 1.** The illegible `resizebox` positioning table was removed from the main text; the positioning discussion is now prose plus Supplementary Table S1.
- **References.** Eleven bibliography entries (ten `@misc` and one `@inproceedings`) now carry `note = {arXiv:...}`; the PDF renders the identifiers. `Jian et al. (2000)` and the NASA-TLX reference were added.
- **Model naming.** The main text uses “Qwen3-8B”; the log tag `qwen38` is mapped in the Supplementary nomenclature (S17).
- **Code identifiers.** No file paths or experiment tags remain in the main text; they are collected in the Supplementary nomenclature.
- **Figures.** Main text contains three figures; the per-suite diagnostic figures are supplementary. The belief-view screenshot should be re-captured under hardware WebGL before submission.
- **Metadata.** Author list, affiliations, funding, competing interests, ethics approval, CRediT, and data/code links remain author-supplied; the manuscript marks them `PENDING`. The operator study cannot start before ethics approval.

## 6. Point-by-point status

| # | Reviewer point | Revision | Status |
|---|---|---|---|
| 1 | No human study | Sec. 4 + HRI protocol + harness/analysis | Protocol ready; data pending |
| 2 | No physical calibration | Sec. 5 + camera protocol | Protocol ready; data pending |
| 3 | 46 pages / 21 tables / 13 figures | 24 pages; 7 tables, 3 figures in main; 19-page supplement | Done |
| 4 | Main result underpowered | 24-layout live confirmatory run + trial-level sign-flip | **Done: 23/24 vs 21/24; full vs RGB p=0.00195; Impact p=0.625** |
| 5 | Candidate-pool confound | Matched-candidate planar arm run | **Done: planar 512 0/24, exact p=1.0; confound ruled out** |
| 6 | Prompt heuristic leakage | Generic prompt run: full 7/12 vs 11/12 compiled; specific 12/12 vs 10/12 | **Done; task-specific examples contribute materially** |
| 7 | Diagnostic v2 same benchmark | Main evidence on fresh layouts; overlap80 descriptive | Text done; fresh run pending |
| 8 | Archived residual bug | Archived table moved to supplement with note | Done |
| 9 | Suite 2C overclaim | 1/5, 4/6, 5/6 reported; claim weakened | Done |
| 10 | Contact mode not body-only | Contact audit + explicit benchmark scope | Done |
| 11 | Stage II network overclaim | Reframed as drift detector; MAE reported | Done |
| 12 | Round-nut/GRU negative results | Retained and reframed | Done |
| 13 | Table 1 missing/illegible | Removed from main; Supplementary Table S1 | Done |
| 14 | References incomplete | arXiv notes + trust/TLX entries | Done |
| 15 | `qwen38` typo/inconsistency | Qwen3-8B in text; log tag in nomenclature | Done |
| 16 | Code paths in prose | Main text uses conceptual names; nomenclature S17 | Done |
| 17 | Figure density/legibility | Diagnostic figures moved to supplement; re-shoot belief view | Partly done |
| 18 | Metadata/ethics/CRediT | Marked PENDING | Blocked on authors/IRB |
