# Adversarial HRI review: 2 × 3 operator study

**Reviewer role:** HRI methodologist  
**Scope:** `/tmp/webar_revision/HRI_PROTOCOL.md`, `sections/rev_04_study.tex`, `study/hri_study.py`, `study/test_hri_study.py`, `analysis/analyze_study.py`, `analysis/power_sim.py`, `analysis/power_results.json`; existing harness in `/home/yimo/Proj/My/VR-webAR` read-only.  
**Date:** 2026-11-26  
**Verdict:** The design intention is sound, but the package is **not ready to run a session** and several manuscript/protocol claims are not supported by the implementation. There are four launch blockers: (1) no browser/server path for the 18-round study; (2) scenario ground truths are not validated and S1 is internally inconsistent; (3) the answer key and action recommendations leak through the status payload and UI artifacts; (4) the only belief-view engine in the repo, if reused, currently contradicts the scoring key on two of three scenarios. The inferential plan also mismatches the stated GLMM, and the analysis script cannot analyze trust/TLX from the actual logs.

## Ranked issues at a glance

| Rank | Severity | Issue | Where |
|---|---|---|---|
| 1 | P0 | No runnable 18-round study path; old 4-round rehearsal is still what the server/browser run | Finding 1 |
| 2 | P0 | Scenario ground truth not validated; S1's 112 mm click and S1/S2 feedback make the key ambiguous/leaky; S3's CONTINUE is undefined | Finding 2 |
| 3 | P0 | Answer key and action recommendation leak through `status()` and the reused belief panel | Finding 3 |
| 4 | P0 | If the repo's belief-view engine is reused, it recommends REPICK for S1 and S3, contradicting the scoring key (illustrative probe) | Finding 4 |
| 5 | P1 | Counterbalancing/randomization/vignette sampling do not match the protocol; same vignettes in both conditions, blocked order | Finding 5 |
| 6 | P1 | Power simulation is a paired sign-flip, not the stated GLMM/Holm design; effect size is very large; no participant × condition random slope | Finding 6 |
| 7 | P1 | Analysis never fits the GLMM; loader drops trust/TLX; no Holm, LMMs, reliance, exclusions; selftest bypasses the schema | Finding 7 |
| 8 | P1 | Backend state machine: no period validation, client-controlled latency, no timeout, no `final_success`, weak idempotence | Finding 8 |
| 9 | P2 | Operational/ethical prerequisites missing: browser integration, IRB, OSF, fixed N/stopping, practice, Jian, debrief, pilot | Finding 9 |
| 10 | P2 | Manuscript/protocol claims (Latin square, randomization, distinct vignettes, GLMM, time limit, final success) not supported by code | Finding 10 |

---

## What I verified (and what I did not)

| Check | Result |
|---|---|
| `python3 -m unittest -v test_hri_study` (isolated copy) | **7/7 pass**, 0.007 s |
| Synthetic selftest: 4 participants, 18 rounds, `StudySession` | **Pass**: 216 rows, 72 choices, 72 ratings; `status("P001")` = `complete`, round 18 |
| Duplicate `choose` after a choice | Ignored; row count unchanged (2 → 2) |
| Reuse a prior round's `request_id` / send a stale `period: 1` choice while round 2 is active | **Accepted and applied to round 2**; no period validation |
| Pre-choice `status()` payload | **Contains `correct_action`** and `scene.feedback` for the current round |
| Fresh `analyze_study.py --self-test` | **Failed at import**: no `numpy` in this environment (also no `scipy`, `statsmodels`, `pandas`); the archived `analysis/study_analysis_selftest.json` was produced when dependencies were present |
| Loader against a real backend log | `load()` keeps 72 choice rows; choice rows have **no `trust`, no `tlx`, no `final_success`**; those are on `ratings` rows. The shipped `study/selftest_logs/analysis.log` confirms `trust_mean: NaN` |
| Belief-view probe on the three study scenes (illustrative, see Finding 4) | `compute_belief_view` recommends **REPICK for S1, S2, and S3**; only S2 matches the scoring key |

I did not run the browser, a real participant session, or heavy power simulations. The 70–82 mm grasp band is from the existing rehearsal harness (`src/webar_bbo/hri_rehearsal.py:23`); the new study simulator is unspecified, so the S1/S2/S3 outcome checks below are an inconsistency analysis, not a proof of what an unimplemented simulator would do.

---

## Launch blockers (P0)

### 1. There is no runnable 18-round study path in the browser or server

**Evidence**

- `scripts/serve_webar_pilot.py` imports and routes only `HriRehearsal` (`:21, :1046, :1241, :1280-1281`). `study/hri_study.py`'s `StudySession` is referenced only by its own test and selftest; no server route constructs it. The docstring in `hri_study.py` says the browser "can call the same methods through the existing rehearsal endpoints", but the existing endpoint is a different class with a different schema.
- `web/webar_pilot/hri_rehearsal.js` still implements the old four-round orbit × belief rehearsal: `send("realign")`, `send("repick")`, `send("stop")`, label "Round X of 4"; it never sends `action="choose"`, has no `CONTINUE` action, no confidence slider, no 18-round preload/resume, and no per-round TLX/trust form matching the new schema.
- `web/webar_pilot/studio_3d.html` has three action buttons (Realign, Repick, End round), not the study's REALIGN / REPICK / CONTINUE. Its rehearsal ratings form does use 0–100 TLX, but it is wired to the old `HriRehearsal` flow: the old JS submits `ratings` (not the study backend's `tlx`), there is no choice event or confidence slider, and the form appears only after the old `finish` state. The separate quick TLX in `index.html` uses 1–21; it is not the study instrument.
- The existing `HriRehearsal` still has the `orbit` factor (`hri_rehearsal.py:28-48`) and the CSS toggles `show-belief`; the new backend has only `belief_on` and no `orbit`/`counterfactual_on` field.

**Impact:** The package cannot run the study it describes. The seven tests and synthetic selftest exercise a logging stub, not a participant-facing experiment. Any claim that the study is "implemented" or "runnable" is unsupported.

**Concrete fix:** Add a dedicated `/api/study/...` route that constructs `StudySession` for the study mode and cannot reach `HriRehearsal`; implement a dedicated 18-round UI with `choose`, confidence, ratings, resume, and a fixed viewport; remove the old rehearsal entry point from study sessions; add an end-to-end browser acceptance test (join → 18 rounds → log complete → analysis reads it). Make the route return a schema version and refuse requests from the old UI.

### 2. Scenario ground truth is not validated; S1 is internally inconsistent, and S3's CONTINUE is undefined

**Evidence**

- `study/hri_study.py:50-65` assigns a single `correct_action` from the scenario label (`CORRECT = {"S1": "REALIGN", "S2": "REPICK", "S3": "CONTINUE"}`), with no oracle that checks what each action would actually do.
- S1 is constructed as `drift_mm=26.0`, `pnp_px=1.6`, `click_mm=112.0`. The existing harness's success criterion is a 70–82 mm grasp band (`src/webar_bbo/hri_rehearsal.py:23`). Even after REALIGN removes the 26 mm drift, a 112 mm click remains outside the band; a REPICK would be a defensible first action. The paper's own table says S1 is "Registration offset; utility otherwise valid" (`rev_04_study.tex:28`), which contradicts 112 mm.
- S1's feedback string is `"Registration drift detected; realignment advised."`; S2's is `"Grasp height is outside the stable band."` Both name the cause or the action. If those are rendered in C1, C1 is not a "failure panel with failed stage and parameters"; it is a solution label.
- S3 is `drift_mm=0.0`, `click_mm=76.0`, feedback `"Drift detected; recalibration advised."`; the correct action is CONTINUE. But the round is presented as a failed transfer. If registration is accurate and the grasp is valid, what failed? The package does not define the failure mechanism or show that re-executing as-is (CONTINUE) succeeds/safe. "CONTINUE" could mean "ignore the warning and retry", which may be unsafe if the failure had another cause, or may be right if the failure was only a spurious warning. The protocol needs a frozen episode script and an outcome oracle.
- The protocol's acceptance checklist itself says the correct action must not be shown to participants (`HRI_PROTOCOL.md:162`); the feedback strings violate that.

**Impact:** The scoring key may be wrong, not just noisy. If S1 accepts REPICK and S3 is ambiguous, the primary outcome is not measuring "correct recovery" but agreement with an unvalidated label. The study could conclude the belief view is harmful when it is the label that is wrong.

**Concrete fix:** Freeze each vignette and run an independent oracle that evaluates **all three actions**, not just the nominal one, and records final success for each. Prefer vignettes where exactly one action succeeds; if multiple actions succeed, either score "any successful action" or exclude the vignette, and say which. Rebuild S1 so the click is in 70–82 mm and the only fault is the 26 mm drift; REALIGN must restore in-band placement. Rebuild S2 so registration is accurate and the fault is a parameter/grasp error that REPICK fixes; remove action-revealing text. Rebuild S3 so there is a plausible pre-execution false alarm (e.g., a valid grasp and a spurious drift flag) and a documented safe CONTINUE result; if CONTINUE cannot be shown safe, change the scenario. Neutralize the feedback in both conditions (e.g., "Stage 3 failed. Select a recovery action."), and pre-register the oracle code/hash. Pilot the three vignettes with 3–5 naive raters and report agreement; require high agreement and no "also reasonable" alternative before the main session.

### 3. The answer key and action recommendation leak to the participant

**Evidence**

- `StudySession.status()` returns `{**spec, "scene": scene(spec), ...}` (`hri_study.py:130-141`). `spec` includes `correct_action`; `scene` includes the feedback string. This is returned **before** the participant chooses, including on join and after `start`. A participant with devtools, or any UI bug that renders the status object, can read the answer.
- The `correct_action` is also written on `start`, `choice`, and `ratings` rows. Server-side logging is fine, but the field should not be in the client-facing pre-choice payload.
- If the existing belief panel is reused, `studio_3d.js:490-560` displays `rec = bv.recommended_action`, prints `${rec}: ${recommendation_reason}` in `beliefRecReason`, marks the recommended counterfactual with `isRec` / "★", and shows the raw `grounding_summary` drift and PnP values. That is an explicit action recommendation plus an oracle-like drift readout in C2, while C1 has neither.
- The C2 belief panel also shows OOD warnings; with the scene's `barrier_m=0.192`, `friction=0.105`, `mass_scale=7.5` (`hri_study.py:54-55`), it will flag barrier >185 mm, friction <0.12, and mass >6× on every round. This is not a neutral belief view.

**Impact:** C2 is not "C1 plus belief information"; it is C1 plus a recommendation, raw ground-truth-like drift, and OOD warnings. C1 is also not a defined failure panel. The manipulation is confounded, and H3 (appropriate reliance) is impossible to compute in C1 because there is no recommendation to accept or override.

**Concrete fix:** Remove `correct_action` from every client-facing status; keep it only in a server-only file or return it after the choice. Remove action-revealing text and the "★"/recommendation from both conditions. Define exactly what C1 displays (failed stage, current 7D parameters, replay) and hold the panel geometry/content frame identical; only the belief content should differ. If the study is about following a recommendation, log a `recommendation` and `recommendation_correct` for both conditions and randomly vary recommendation correctness; then "appropriate reliance" is well defined. If C2 must show raw drift, show the same raw drift/parameters in C1 or justify why C2 gets oracle information. Have two blind raters compare screenshots of C1 and C2 and confirm that only the intended belief content differs.

### 4. The only belief-view engine in the repo, if reused, contradicts the scoring key (illustrative)

**Evidence**

I ran `compute_belief_view(None, spec, SkillParams(...))` with the **study scene's** barrier (192 mm), friction (0.105), mass (7.5×), table height, and source position, mapping `click_mm` to `grasp_height` by hand. This is still **illustrative**, because it uses the repo's heuristic engine with default 7D values rather than an as-yet-unimplemented study simulator:

| Scene | Injected state | Engine recommendation | Study key |
|---|---|---|---|
| S1 (click 112, grasp 112) | drift 26, PnP 1.6 | **REPICK** (cur PoF 0.157, realign Δ +0.094, repick Δ +0.348) | REALIGN |
| S1 with click 76, grasp 76 | drift 26, PnP 1.6 | **REPICK** (cur PoF 0.25, realign Δ −0.071, repick Δ +0.254) | REALIGN |
| S2 (click 60) | drift 0, PnP 1.5 | **REPICK** (cur PoF 0.079, repick Δ +0.426) | REPICK |
| S3 (click 76) | drift 0, PnP 1.5 | **REPICK** (cur PoF 0.179, repick Δ +0.326) | CONTINUE |

The engine's own reason for every scene is "Stage bottleneck transport limits joint PoF"; with `barrier=192 mm` and `pre_place=190 mm`, transport dominates, and `REALIGN` only changes the grasp height. The scene parameters trigger all three OOD warnings on every round: `barrier_above_185mm_train_support`, `friction_below_0.12_train_support`, `mass_above_6x_train_support` (`belief_view.py:45-64`). There is no mapping anywhere in the package from `scene.click_mm` to `SkillParams.grasp_height` or from the study scene to the belief-view payload; I had to construct the mapping by hand for this probe.

**Impact:** If C2 displays the actual engine, it will advise REPICK on S1 and S3, so participants who follow the belief view are scored wrong. If C2 hides the recommendation, the counterfactual cards still rank REPICK highest and mark it with a star. Either way, the study is testing a belief view whose model of the task disagrees with the scoring key, not the belief view described in the paper.

**Concrete fix:** Build one scenario generator that emits both the render spec and the exact 7D skill parameters used by the belief view; synchronize `grasp_height` with the intended click. Keep every scene parameter within the model's documented support, or explicitly test OOD warnings as a factor. Add a pre-registered assertion test for each frozen vignette: the engine's `recommended_action` must equal the oracle's best action (and for a false alarm, `PROCEED`), and the realign/repick counterfactual deltas must have the intended sign. If the belief view is intentionally fallible, pre-specify its expected error rate and use the oracle, not the recommendation, as the scoring key; otherwise the study is a test of a broken advisor.

---

## Design and inference issues (P1)

### 5. Counterbalancing, randomization, vignette sampling, and order effects do not match the protocol

**Evidence**

- `assignment()` (`hri_study.py:29-47`) uses `cond_order = CONDITIONS if number % 2 == 0 else CONDITIONS[::-1]` and presents all nine C1 rounds before all nine C2 rounds. This is a blocked AB/BA design, not the "Latin square (ABBA/BAAB or 6 balanced sequences)" in `HRI_PROTOCOL.md:15`.
- Scenario order is `SCENARIO_ORDERS[number % 3]` — deterministic rotation, identical in both condition blocks, not "randomized within each condition" (`rev_04_study.tex:15`). Vignette order is fixed `v1, v2, v3`.
- The same `vignette_id` (e.g., `S1_v1`) is used in C1 and C2, with identical scene parameters and feedback. The protocol says different TUBE_XY positions and backgrounds "to avoid repeating the same image" (`HRI_PROTOCOL.md:30`); the paper says "using different vignettes in each cell" (`rev_04_study.tex:73`). Both are contradicted by the code: there are only three unique scene geometries per scenario and each is shown twice.
- `random` is imported in `hri_study.py` but never used. There is no assignment seed, no shuffle, and no preloaded order.
- The protocol's demand-characteristic mitigation is "withhold the correct action, randomize scenario order, never tell which condition is better" (`rev_04_study.tex:73`). The first is violated by Finding 3, the second by the deterministic order, and the third is not enough: a within-subject study with an obviously richer belief view invites hypothesis guessing. There is no cover story, suspicion check, or manipulation check.

**Impact:** AB/BA does balance which condition is first across evenly allocated participants, but within each participant condition is confounded with block position; item-specific carryover and anchoring are likely because the same scenes are repeated, and condition-specific carryover can still bias the contrast even with balanced order. The vignette random effect is estimated from three fixed items per scenario and cannot support generalization. A participant may recognize a scene in the second block and repeat the first-block response, attenuating the condition effect; fatigue and TLX response sets may inflate the second-block TLX. The claimed "vignette sampling" is not sampling at all.

**Concrete fix:** Pre-register a randomization seed and log every assignment. Counterbalance condition order at the block level (ABBA/BAAB or at least four sequences), not just AB/BA with 9-round blocks; or interleave conditions in smaller blocks with a washout. Shuffle scenario and vignette order within each block. Use distinct vignette instances in C1 and C2: a pool of at least six per scenario, sampled without replacement and counterbalanced across participants, or a Latin-square item assignment. Add a brief neutral filler between blocks. Log item identity and order. If reusing the same items is deliberate (for control), say so, pre-register it, and add item × condition to the model plus a recognition/anchoring check; do not claim different vignettes.

### 6. The power analysis is for a different test than the stated GLMM, and the effect size is optimistic

**Evidence**

- `power_sim.py:20-56` simulates participant-level accuracy (nine vignettes per condition), takes `diff = acc[:,1] - acc[:,0]`, and runs a sign-flip permutation test. It never fits the planned logistic GLMM and never implements Holm correction for the three per-scenario contrasts.
- The participant random intercept `u` and the vignette random effect `v` are each shared across conditions, so they cancel on the latent log-odds scale in the paired difference. They still affect the marginal probabilities and hence the binomial variance of the observed accuracy difference, so they are not irrelevant. But the simulation has no participant × condition random slope and no vignette × condition heterogeneity; it does not model the between-participant heterogeneity in the treatment effect that a real within-subject study will have. At N=24, the reported 0.9975 pooled power is the unadjusted sign-flip power under the simulated assumptions; it does not establish power for the GLMM or the Holm-adjusted contrasts.
- The per-scenario test uses only three vignettes per cell; each participant's accuracy is 0, 1/3, 2/3, or 1. The reported per-scenario power is at unadjusted α = .05; the protocol plans Holm correction across three contrasts, so the reported 0.70–0.82 at 1.0 log-odds overstates the planned procedure. The interaction term in the stated GLMM (`rev_04_study.tex:46`) is not powered at all.
- The effect is large: with the simulation's `base=-0.15` and scenario mean −0.15, the C1 marginal is about 0.43 (the shipped `study_analysis_selftest.json` reports C1 pooled accuracy 0.435); a 1.0 log-odds effect raises C2 to roughly 0.67, about 24 percentage points. The code comment says C1 is "about 0.55", which is wrong. A 24-point improvement from an information panel is not a modest assumption; it is not justified from the 3–5-person pilot because no real pilot data exist in the package (`output/roadmap-20261125/hri_*` contain only synthetic R000/R016 logs).
- `n_rep=400`; the per-scenario estimates have Monte Carlo SE about 0.023 (e.g., 0.6975 ± 0.045 at 95%), yet the manuscript reports "0.70–0.82" and "above 0.99" as if they were precise. No MC CI or seed is reported in the manuscript.
- The "N=30 fallback if recruitment goes well" is not a stopping rule. If the extension decision is informed by interim results, Type I error is inflated; the protocol says a stopping rule is preregistered (`HRI_PROTOCOL.md:41`) but does not state one.

**Impact:** N=24 may be adequate for a very large effect, but the manuscript's power claim does not support the stated GLMM, the Holm-corrected per-scenario contrasts, or a realistic moderate effect. The stated random-effect SDs create a false impression that the simulation models the planned multilevel structure.

**Concrete fix:** First decide the primary estimand: a pooled C2−C1 effect, a condition × scenario interaction with a pre-specified pattern, or an S3-specific contrast (where the belief view is necessary). Then implement and simulate the exact final analysis, including the counterbalanced allocation, repeated/missing vignettes, participant × condition random slopes, and the planned multiplicity correction. Use a logistic GLMM or a validated simulation-based power method. Run a sensitivity grid over effect sizes (0.3, 0.5, 0.8, 1.0 log-odds), baseline accuracy, and random-effect SDs; use at least 2,000 replications and report MC CIs. Report the minimum detectable effect and a power curve. If N=24 is powered only for 1.0 log-odds (~24 pp), state that explicitly and justify the effect from a pilot or the literature; otherwise increase N or reduce the number of confirmatory scenarios. Pre-register a fixed N or a formal group-sequential design with alpha spending, and state that any N=30 extension is data-blind.

### 7. The analysis script does not implement the protocol, and its loader drops the secondary outcomes

**Evidence**

- `analyze_study.py:124-138` only checks whether `statsmodels` imports and sets `glmm_available`; it **never fits the GLMM**. The docstring's claim that it "also fits the planned mixed-effects logistic model" is false.
- The protocol's main-analysis snippet (`HRI_PROTOCOL.md:72-81`) uses `smf.mixedlm`, which is a linear mixed model, not a logistic GLMM for a binary outcome; it also uses `vc_formula={"vignette": "0 + C(vignette)"}` though the logs store `vignette_id`, not `vignette`. `BinomialBayesMixedGLM` / `pymer4` are mentioned but not implemented.
- `load()` (`analyze_study.py:31-39`) keeps only rows with `choice_correct`. In the real backend, `trust` and `tlx` are written on `ratings` events, not choice events; `choice` rows have no `trust`/`tlx`/`final_success`. The shipped `study/selftest_logs/analysis.log` shows `trust_mean: NaN`. `final_success` is never logged at all because the backend ends the round at the first choice and does not run a simulation.
- The script has no Holm correction, no LMMs for latency/TLX/trust, no appropriate-reliance computation, no effect sizes/odds ratios beyond a raw difference, and no exclusion or missing-data rules. It intersects participants with both conditions but accepts any number of rounds per cell, so a participant with one round in C1 and nine in C2 is included with equal weight.
- `self_test()` (`analyze_study.py:97-121`) writes `trust` and `tlx` into **every** row and does not drive `StudySession`; it therefore cannot catch the loader/schema mismatch. The archived `analysis/study_analysis_selftest.json` reports trust values that a real backend log would not produce through `load()`.
- A fresh run in this environment fails at `import numpy`; `scipy` is imported but unused. The archived outputs cannot be reproduced here without installing dependencies.

**Impact:** H2 and H3 cannot be analyzed from the real log; the "main analysis" is not implemented; the selftest gives false confidence; the reported analysis plan and the code disagree. A real session would produce a primary accuracy analysis only, and even that would be a raw paired difference with no multiplicity control.

**Concrete fix:** Write one tidy loader that joins `start`, `choice`, and `ratings` events per round and validates participant, round, condition, scenario, vignette, and timestamps; compute `trust`, TLX, latency, confidence, and `final_success` on the joined record. Then:
- **Primary estimand:** specify an equal-weight pooled accuracy contrast from the trial-level logistic GLMM (`correct ~ condition + scenario + condition×scenario + (1|participant) + (1|vignette)` plus a participant × condition random slope if identifiable), not a participant-average difference. State the link and estimator.
- **Multiplicity:** treat the three scenario contrasts as one Holm-adjusted family; report the pooled contrast separately as the primary. Pre-specify which tests are confirmatory and which are exploratory.
- **TLX:** analyze raw TLX with a consistent performance-item direction (the UI already says 0 = perfect, 100 = failure); if H2 claims "no increase," pre-specify a noninferiority margin and test it, rather than interpreting a non-significant difference as equivalence. Use an LMM or paired Wilcoxon + bootstrap with effect sizes and CIs.
- **Appropriate reliance:** define it as two binary outcomes — accepting correct advice and rejecting incorrect advice — from logged `recommendation` and `choice` fields. Provide comparable advice in both arms or label H3 exploratory; do not claim calibration from a single trust rating.
- **Missing data:** define how timeouts, technical failures, missing ratings, and withdrawals enter each analysis (e.g., intention-to-treat with a sensitivity analysis, or a pre-specified complete-case rule); report every exclusion and a CONSORT-style flow.
- **Validation:** make the selftest run `StudySession` end-to-end, then assert that trust/TLX are non-null, that n_records equals 18 × participants, and that a known-effect fixture recovers the expected sign. Pin dependencies and add a `requirements`/lock file or a container.

---

## Backend robustness and state machine (P1)

### 8. Idempotence is accidental, the round is not validated, and latency is client-controlled

**Evidence**

- `request_id` is stored but never checked (`hri_study.py:84-128`). Idempotence currently comes from the state (`not chosen`, `not rated`), not from `request_id`. A stale `choose` with `period: 1` sent while round 2 is active was accepted and applied to round 2 in my probe. A delayed/retried request can therefore corrupt the next round.
- `advance()` ignores `period` entirely. The old harness validates `request["period"] == period`; the new backend regressed.
- `latency = float(req.get("latency_sec", now - started["timestamp"]))` trusts the client. A negative or `NaN` value is accepted; `NaN` then hits `json.dumps(..., allow_nan=False)` and raises, potentially a 500. H2 (latency) is not server-measured and can be manipulated by a client bug or a participant.
- The 90-second limit in the protocol is not implemented. There is no deadline, no timeout event, no `remaining_sec` in `status()`, and no way for the client to resume the timer after a refresh. The status returns no `start` timestamp.
- No practice rounds (protocol says two, unscored), no post-choice simulation, no `final_success`, no Jian 12-item trust scale, no interview/debrief endpoint, no demographics/AR-VR experience field.
- `assignment(None)` raises `TypeError` from `re.fullmatch`, not a clean `ValueError`; unknown actions silently return `status` rather than a 4xx. `random` is imported but unused.
- The per-process `Lock` does not protect against multiple server processes; `status()` can be called outside the lock; the JSONL append is not fsynced. `_rows` re-reads the whole file each call and has no recovery for a partial last line.

**Impact:** The happy path works (7/7 tests, 72 choices/72 ratings in the synthetic selftest), but the state machine is not safe for a real session: wrong-round attribution, corrupted latency, no timeout, no resume timer, no secondary measures, and no exact-once guarantee under retries.

**Concrete fix:** Require `round`/`period` on every non-status request and reject mismatches; compute latency from the server's `start` timestamp and reconcile any client value; enforce a unique `(participant, round, action, request_id)` record or a request-id replay cache; return a 4xx for invalid actions/participants; implement a server deadline and timeout event; persist and return `deadline`/`remaining_sec`; add practice rounds flagged `scored=false`; implement the post-choice simulation and `final_success`, or remove `final_success` from the protocol/manuscript; add the Jian scale and debrief endpoints; validate all fields; use a single writer or file lock; add tests for stale period, duplicate request IDs, negative latency, timeout, missing participant, and multi-process writes.

---

## Before a real session (P2)

### 9. Missing operational and ethical prerequisites

- **Browser integration and acceptance:** no 18-round UI, no server route, no study-specific scene renderer, no fixed-viewport enforcement, no `CONTINUE` button, no confidence slider, no study-specific 0–100 TLX/trust form wired to the new backend, no resume.
- **IRB/ethics:** the protocol describes consent, withdrawal, anonymity, and debrief, but the package contains no consent form, IRB submission, or approval number; the manuscript marks it `PENDING`.
- **Preregistration:** the OSF identifier is `PENDING`; the protocol says the vignette set, exclusion rules, model, and stopping rule will be registered, but the code/design mismatches above mean the current materials cannot be registered as-is.
- **Randomization and stopping:** no seed, no assignment log, no fixed stopping rule; the N=30 fallback is not a stopping rule.
- **Exclusions and missing data:** no exact rules or code for incomplete participants, implausibly fast choices, repeated button mashing, technical failures, or withdrawal.
- **Practice and training:** no unscored practice rounds; the first scored round is not protected from a training effect.
- **Manipulation/demand checks:** no check that participants noticed the belief panel, no suspicion check, no cover story; the within-subject design makes the hypothesis visible.
- **Debrief:** the protocol says S3's false alarm is explained at the end; no script or endpoint.
- **Pilot:** no 3–5 person pilot, no floor/ceiling data, no timing estimate for the 60–75 minute session; the only logs are synthetic.
- **Accessibility:** the belief view uses red/amber/green as a primary channel; the protocol excludes severe color-vision impairment, which limits generalizability. Add redundant encoding (labels, patterns, numeric values) and then include color-blind participants.
- **Data management:** no participant-code mapping procedure, no retention/deletion schedule, no backup plan, no separation of consent from session logs.
- **Experimenter protocol:** no script for consent, training, practice, questions, or debrief; no instruction to avoid confirming the hypothesis.

**Concrete fix:** Treat the study as "protocol draft" until Findings 1–8 are fixed. Then run a 3–5 person pilot with the final UI and analysis, time the session, check floor/ceiling, and revise. Register the final version (vignettes, oracle, randomization seed, exclusion rules, fixed N/stopping, analysis code hash) before data collection; obtain IRB approval; prepare consent/debrief scripts and a data-management plan.

### 10. Manuscript/protocol claims that the code does not support

These should be fixed in the text or the code before submission:

| Claim | Location | Code reality |
|---|---|---|
| Condition order is a Latin square | `rev_04_study.tex:15`; `HRI_PROTOCOL.md:15` | Parity AB/BA, 9-round blocks |
| Scenario order is randomized within condition | `rev_04_study.tex:15` | Deterministic `number % 3` rotation |
| Different vignettes in each cell / avoid repeated images | `rev_04_study.tex:73`; `HRI_PROTOCOL.md:30` | Same `vignette_id` and scene in C1 and C2 |
| Primary analysis is a logistic GLMM | `rev_04_study.tex:44-48`; `RESPONSE_TO_REVIEW.md:15` | Never fitted; protocol snippet uses linear `mixedlm` and a nonexistent `vignette` column |
| Planned contrasts are Holm-corrected | `rev_04_study.tex:48` | Not implemented in the analysis script |
| 90-second limit | `rev_04_study.tex:41`; `HRI_PROTOCOL.md:51` | No deadline/timeout |
| Two practice rounds | `rev_04_study.tex:41`; `HRI_PROTOCOL.md:47` | Not implemented |
| Jian 12-item trust scale and interview | `rev_04_study.tex:41`; `HRI_PROTOCOL.md:53` | Not implemented |
| Final recovery success is reported | `rev_04_study.tex:50`; log schema `HRI_PROTOCOL.md:131-135` | Round ends at first choice; no `final_success` |
| Viewpoint, actions, time limit, backend held fixed | `rev_04_study.tex:15`; `RESPONSE_TO_REVIEW.md:15` | Old harness varies `orbit` and `belief`; no study backend/viewport |
| Vignette sampling addressed by random effect | `rev_04_study.tex:73` | Three fixed items per scenario, shared across conditions |
| First press is logged before any simulation | `rev_04_study.tex:41` | Client-supplied latency; no server first-press timestamp |

**Impact:** Even if the study is honest about being pending, the Methods section currently overstates what the materials do. A methods reviewer will treat this as a credibility problem, and a preregistration built on these claims would be inconsistent with the code.

**Fix:** Align the text with the implementation after the implementation is fixed. Do not claim a Latin square, randomization, distinct vignettes, a GLMM, Holm, a time limit, practice, Jian, final success, or fixed viewpoint until they exist and are tested. Alternatively, fix the code to match the preregistered text. Prefer the latter where the design requires it (randomization, distinct vignettes, time limit, GLMM).

---

## Answers to the seven review questions

1. **Does the 2 × 3 design isolate the belief view?** Conceptually yes, operationally no. The new backend only toggles `belief_on`; there is no study UI, renderer, viewport control, action-set enforcement, or time limit. The existing harness still varies orbit and belief together, and the existing belief panel contains a recommendation and raw drift. Condition is confounded with block/time because the condition blocks are contiguous.
2. **Are the scenario ground truths valid and unambiguous?** Not yet. S1's 112 mm click makes REPICK defensible even after REALIGN; S1/S2 feedback names the cause/action; S3 has no defined failure mechanism or safe CONTINUE outcome. The correct action is a constant mapping from the scenario label, not an oracle result. There is leakage in `status()` (`correct_action`), in the feedback strings, and potentially in the belief panel (recommendation, star, raw drift).
3. **Counterbalancing, vignette sampling, order effects, learning, demand characteristics?** Inadequate. Parity AB/BA with 9-round blocks, deterministic scenario rotation, fixed vignette order, same vignettes in both conditions, no seed, no washout, no manipulation/suspicion check, transparent within-subject hypothesis.
4. **Power: defensible? Does it match N=24, 3 vignettes/cell, random effects?** No. The simulation is a participant-level sign-flip on pooled accuracy, not the GLMM with condition × scenario. The random intercepts cancel on the latent log-odds scale but still affect the marginal probabilities; there is no participant × condition random slope, no vignette × condition heterogeneity, and Holm is not applied. The effect is very large; 400 reps with no MC CIs; per-scenario power is uncorrected; the N=30 fallback is not a stopping rule. The numbers in `power_results.json` match the manuscript, but they are unadjusted sign-flip power under the simulated assumptions, not power for the stated GLMM/Holm analysis.
5. **Analysis: GLMM, appropriate reliance, TLX/trust, multiplicity, missing data?** Not analysis-ready. No GLMM is fitted; the protocol's `mixedlm` is a linear model and uses the wrong column; the loader drops trust/TLX; `final_success` is never logged; no Holm, no LMMs, no appropriate reliance, no exclusions/missing-data rules; the selftest bypasses the real schema.
6. **Backend: tests, selftest, idempotence, state machine, logging, analysis read?** Happy path passes: 7/7 tests, 4 synthetic participants, 72 choices, 72 ratings, complete at round 18. Idempotence is state-based, not request-ID-based; stale requests can land in the wrong round; latency is client-supplied; no timeout; `status()` leaks `correct_action`; the analysis loader reads choice rows only and cannot see trust/TLX; the server does not route `StudySession`.
7. **What is missing before a real session?** Browser integration, a study server route, fixed-viewport/action/time-limit enforcement, randomization/counterbalancing, practice, IRB/consent, OSF registration, fixed N/stopping rule, exclusion rules, Jian scale, debrief, manipulation/suspicion checks, pilot, data management, accessibility, and an end-to-end dry run.

---

## Recommended sequence before data collection

1. **Freeze the task and oracle.** Build a scenario generator that returns the render spec, the 7D skill parameters, and the oracle outcome for all three actions. Assert that each frozen vignette has a unique or clearly defined successful action set; assert that S1/S2/S3 are unambiguous with naive raters.
2. **Implement the study UI and server route.** A dedicated 18-round front end, fixed viewport, REALIGN/REPICK/CONTINUE, confidence, per-round TLX/trust, practice rounds, resume, timeout. Keep C1 and C2 panel geometry identical; remove the recommendation/star/raw drift unless it is the intended factor in both conditions.
3. **Implement the analysis.** One tidy loader, the actual primary model, Holm, LMMs, appropriate reliance, exclusions, and an end-to-end selftest from `StudySession` to `analyze()`.
4. **Re-run power using the final allocation and analysis.** Use a defensible effect size and sensitivity grid; report the MDE and MC CIs; choose a fixed N or a formal stopping rule.
5. **Fix the manuscript/protocol.** Remove or implement every claim in the table in Finding 10.
6. **Preregister, obtain IRB approval, pilot 3–5 participants, and run a full dry run.** Only then start the main session.

---

## Review limitations

- The study simulator is not specified; the 70–82 mm band comes from the existing repo harness, and the belief-view probe uses the existing repo engine, not a frozen study simulator. The S1 outcome mismatch should be re-checked once the study simulator exists, but the package currently has no oracle to check it.
- The belief-view probe used the study scene's barrier/friction/mass/table/source values and default non-grasp `SkillParams` (pre-place 190 mm, grip 16 mm, etc.), with a hand-built `click_mm` → `grasp_height` mapping; it is illustrative of an integration risk, not a definitive estimate of the study's C2 behavior. The robust finding is the absence of any mapping from `scene.click_mm` to the belief-view parameters and the fact that the scene's own parameters make transport, not drift, the dominant bottleneck.
- I ran the unit tests and synthetic selftest in an isolated copy and did not modify package source. The fresh analysis run was blocked by missing NumPy/SciPy/statsmodels; the archived analysis outputs are from a previous environment and cannot be reproduced here without installing dependencies.
- I did not run a browser session or a heavy power simulation; the review is a static and synthetic-code audit.
