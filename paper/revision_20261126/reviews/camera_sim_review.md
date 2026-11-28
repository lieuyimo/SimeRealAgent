# Review: Camera Calibration Protocol and 4070 Patches

Scope: `/tmp/webar_revision` revision package and `/home/yimo/Proj/My/VR-webAR` (repo treated as read-only).
Date: 2026-11-26. Base commit: `e8dafcc108da683067803d6711dd0c87033a8c19`.
No MuJoCo or LLM runs were performed. `py_compile` was the only execution on the patched files (see "Verification performed" for its bytecode side effect).

## Overall verdict

- **Camera protocol: not yet executable as written to produce the Sec. 5 table.** The live capture page does implement the core measurement idea correctly: one click frame, one PnP pose, both planar and cylinder estimates from that same pose, a manually entered ruler value, a marker-3 hold-out residual, and a separate failure log. But the analysis script cannot compute the two-estimator comparison, confidence intervals, stratified analysis, mixed model, or interface-trial analysis that Sec. 5 promises; several design factors and provenance fields are not recorded; and the page uses FOV-derived intrinsics with no distortion model. The manuscript's Sec. 5 results are honestly marked `PENDING`, so this is a protocol/tooling gap rather than a completed-data overclaim.
- **4070 patches: syntactically valid and mostly correctly wired, with one critical semantic flaw.** `proposal_pool` is on the right function, `prompt_variant` is on the right class and used by `propose`, the evaluator passes both flags, and `py_compile` passes. However, the planar pool-control arm generates 512 candidates but the candidate ranker truncates to the first 64, which are all from the Latin-hypercube (global) half whenever local centers exist; the local half is discarded. That is not the intended "same 512 candidates, ranked only by the prior" control and can make the control worse than the 84-candidate baseline. The evaluator's `summary.json` also omits the planned planar-vs-pool paired comparison.

---

# A. Camera calibration protocol

## A.0 What is actually implemented (verified)

| Protocol element | Status | Evidence |
|---|---|---|
| Same-frame click and pose | **Yes, at acquisition.** `handleCanvasClick` takes `getImageData` of the displayed frame, detects ArUco markers on that snapshot, and solves PnP on it. | `web/webar_pilot/app.js:569-629` |
| Both estimators on the same pixel/pose | **Yes, at acquisition.** `projectClickToTubeHeight` returns `cylinderMm` and `planarAxisMm` from the same pose and click; both are stored. | `web/webar_pilot/aruco_pnp.js:771-803`, `web/webar_pilot/app.js:630-635` |
| Manual independent ruler value | **Yes, with caveats.** The server requires `h_true_mm` for a successful record and rejects non-live submissions. The operator can see the system estimate before typing the truth, and there is no blind target lookup or second entry. | `scripts/serve_webar_pilot.py:493-494, 530-537`; `web/webar_pilot/app.js:804-820`; `web/webar_pilot/index.html:153-154` |
| Hold-out marker residual | **Yes, computed and stored.** Marker 3 is held out and refit from the remaining markers. | `web/webar_pilot/aruco_pnp.js:757-769`; `web/webar_pilot/app.js:625`; `scripts/serve_webar_pilot.py:601-608` |
| Separate failure log | **Yes.** `no_markers`, `pose_unavailable`, and `no_tube_intersection` are written to `camera_oblique_failed_attempts.jsonl`. | `scripts/serve_webar_pilot.py:48, 496-505, 538-539, 614-626`; `web/webar_pilot/app.js:616, 644-648` |
| Both-estimator analysis | **No.** The analyzer only reads the selected `h_sys_mm` via `delta_click_mm`. | `scripts/analyze_camera_oblique.py:27-62` |
| 120-click design fields | **No.** Elevation tag exists, but distance, offset, session, layout, target height, tube geometry, and print scale are not structured fields. | `scripts/serve_webar_pilot.py:520-529`; `web/webar_pilot/index.html:139-160` |
| 12 interface trials | **No.** The Route A live path has no 12-trial REALIGN/REPICK block, no ground-truth action, and no outcome export. | `web/webar_pilot/app.js:643-654, 780-821`; `scripts/serve_webar_pilot.py:520-537` |
| Calibrated intrinsics and distortion | **No.** `K` is derived from a user-entered FOV; no distortion coefficients are accepted or stored; the chessboard on the calibration sheet is unused by the page. | `web/webar_pilot/aruco_pnp.js:607-610`; `web/webar_pilot/app.js:34, 984-989`; `scripts/serve_webar_pilot.py:591-599` |

## A.1 Ranked issues

### Rank 1 (Critical): The analyzer cannot produce the Sec. 5 table or model

**Evidence.**
- `scripts/analyze_camera_oblique.py:27-62` computes `abs_err` and `signed_err` only from `delta_click_mm`, which the server defines as `h_sys_mm - h_true_mm` (`scripts/serve_webar_pilot.py:533-537`). `h_sys_mm` is whichever estimator the operator selected in `projection_mode` (`web/webar_pilot/app.js:818-820`). The analyzer never reads `planar_mm` or `cylinder_mm`, both of which are stored (`scripts/serve_webar_pilot.py:562-563`).
- The report has `mean_signed_delta_mm`, `mean_abs_delta_mm`, median, std, p95, max, tail counts, and correlations. It has no RMSE, no 95% CI, no paired estimator difference, no LMM, no per-estimator rows, and no arm/target/session stratification. `per_view_tag` is the only grouping (`scripts/analyze_camera_oblique.py:111-119`).
- The tests encode the old one-estimator schema: `tests/test_webar_bbo.py:1712-1725` writes only `view_tag`, `pnp_reproj_err_px`, `h_true_mm`, `h_sys_mm`, `delta_click_mm`.
- The manuscript promises exactly what is missing: two estimator rows with bias/MAE/RMSE/low-PnP tails (`sections/rev_05_calibration.tex:28-40`), a paired linear mixed model (`:19-23`), and stratified analysis by elevation/distance/offset (`:19`).
- The environment cannot currently fit an LMM either: the auto-bio venv has numpy/scipy but no `statsmodels` or `pandas`.

**Impact.** Sec. 5.5 and `tab:calibration_results` cannot be filled from the current output. The current script would report only one estimator, and a mixed `projection_mode` file would silently combine planar and cylinder errors.

**Exact fix.**
1. Normalize field names. The live server writes `cylinder_mm`/`planar_mm` (`scripts/serve_webar_pilot.py:562-563`), while the synthetic/sim path writes `h_cylinder_mm`/`h_planar_mm` (`src/webar_bbo/virtual_space.py:843-849`). Standardize successful live records to `h_planar_mm` and `h_cylinder_mm` (or accept both in the analyzer).
2. In `scripts/analyze_camera_oblique.py`, compute per-estimator errors against the same `h_true_mm`:
   ```python
   ESTIMATORS = {"planar": "h_planar_mm", "cylinder": "h_cylinder_mm"}
   for name, key in ESTIMATORS.items():
       e = np.asarray([float(r["h_true_mm"]) - float(r[key]) for r in rows])
       # bias, MAE, RMSE, median |e|, and a cluster bootstrap 95% CI
   d = np.abs(planar_err) - np.abs(cylinder_err)   # paired, per click
   ```
3. Add a paired-difference summary (`mean`, median, 95% cluster bootstrap CI) and the LMM described in A.7. Add `statsmodels` (or `pymer4`) to the analysis environment, or change the manuscript's primary analysis to a paired cluster bootstrap and say so.
4. Analyze `holdout_marker.rms_px`, not the in-sample `pnp_reproj_err_px`, as the RQ2 PnP covariate (A.6).
5. Add the 12 interface-trial analysis (A.5) and explicit per-condition attempted denominators (A.8).

### Rank 2 (Critical): The design factors and provenance needed for the model are not recorded

**Evidence.**
- The Route A server entry contains only `timestamp`, `source_backend`, `view_tag`, `pnp_reproj_err_px`, `marker_id_count`, `elev_deg`, `projection_mode`, `notes`, and the click/pose fields (`scripts/serve_webar_pilot.py:520-529`). There is no `layout_id`, `session_id`, `distance_cm`, `offset_mm`, `target_height_mm`, `target_id`, `tube_radius_mm`, `tube_top_mm`, `board_scale`, `calibration_id`, or `operator_id`.
- The only angle-like design field is `view_tag`, whose UI options are `oblique_15deg`, `oblique_30deg`, `oblique_45deg` (`web/webar_pilot/index.html:141-146`), not the protocol's 20/35/50 (`CAMERA_PROTOCOL.md:26`, `sections/rev_05_calibration.tex:16`). A custom value can be typed, but it is free text.
- `elev_deg` is computed from the PnP pose (`web/webar_pilot/aruco_pnp.js:734-742`), i.e. from the system estimate, not from an independent protractor/measurement. Using it as the elevation factor is not independent.
- `notes` is free text; the protocol's instruction to record a new layout number in the notes (`paper/stage_ii_revision_plan.md:42`) does not create analyzable data. The LMM's session and target-height terms (`sections/rev_05_calibration.tex:21-22`) have no corresponding fields.

**Impact.** The specified stratified analysis and LMM cannot be fit; the design audit (3 angles × 2 distances × 2 offsets × 5 heights × 2 sessions) cannot be verified; a mixed or mislabeled session/layout is undetectable.

**Exact fix.**
1. Add a session/layout registration record and per-click structured fields: `session_id`, `layout_id`, `nominal_elev_deg`, `distance_cm`, `offset_vector_mm` (direction and magnitude), `target_id`, `intended_target_mm`, `tube_radius_mm`, `tube_top_mm`, `board_scale`, `calibration_id`, `operator_id`, `is_live_webcam`.
2. Add UI inputs for the nominal design condition and a target lookup, not free-text notes. Validate `view_tag`/`nominal_elev_deg` against `{20, 35, 50}` or update the protocol to the actually used angles.
3. Use the independently measured/nominal elevation and distance in the analysis; keep `pose.elev_deg` as a diagnostic only.
4. Make the analysis fail when required cells/sessions are missing, and print the achieved design matrix (`3 × 2 × 2 × 5 × 2`) before reporting estimates.

### Rank 3 (High): FOV-derived intrinsics and no distortion model contradict the protocol and bias metric heights

**Evidence.**
- `makeIntrinsics` sets `fx = fy = (height/2)/tan(fovy/2)` and the principal point to the image center (`web/webar_pilot/aruco_pnp.js:607-610`). `solvePlanarPnP` uses this K directly (`:613-706`), with no undistortion. The UI only exposes a FOV field (`web/webar_pilot/index.html:157-159`; `web/webar_pilot/app.js:984-989`).
- The protocol requires OpenCV calibration with saved `K` and distortion coefficients at the capture resolution (`CAMERA_PROTOCOL.md:17`), and the manuscript says the camera is calibrated (`sections/rev_05_calibration.tex:13`). The server accepts `pose.K` but no distortion (`scripts/serve_webar_pilot.py:591-599`). The calibration sheet's 8×6 chessboard (`web/webar_pilot/calibration_sheet_a4.svg`) is never consumed by the capture page.
- The live canvas is resized to width 840 regardless of source (`web/webar_pilot/app.js:502-522`), so the intrinsic matrix must correspond to the processed resolution; the page has no concept of a calibration at that resolution.

**Impact.** A wrong FOV scales every height estimate; lens distortion produces spatially varying PnP errors; a "calibrated camera" claim is not supported by the code. This can itself create low-PnP/high-height-error cases that are not the intended tube-offset phenomenon.

**Exact fix.**
1. Add a versioned calibration file/record at the processed resolution:
   ```json
   {"calibration_id":"cam0_840x630_2026-11-26",
    "width":840,"height":630,
    "fx":..., "fy":..., "cx":..., "cy":...,
    "dist":[k1,k2,p1,p2,k3]}
   ```
2. Undistort detected corners (or solve PnP with the distortion model) before estimating the pose; store the calibration ID/hash and distortion vector in every record.
3. Require a calibration ID for a successful physical measurement; keep the FOV field only as a demo fallback.
4. Add a calibration check in the server: `pose.K` and `frame_size_px` must match the registered calibration; otherwise reject.
5. Document the exact resolution used for calibration and for capture, and scale K only through the calibrated resolution.

### Rank 4 (High): Truth and geometry can silently come from the simulator/system, and the 125 mm target is above the tube

**Evidence.**
- The route A server does correctly require a payload `h_true_mm` (`scripts/serve_webar_pilot.py:533-537`) and the UI reads a manual field (`web/webar_pilot/app.js:804-820`). That part is good. However:
  - The operator sees `outEstHeight` before entering truth (`web/webar_pilot/app.js:150-164`), and there is no blind target lookup or second confirmation. The protocol says "manual input and second confirmation" (`CAMERA_PROTOCOL.md:98`), but the UI has only one field.
  - The server does not store `is_live_webcam` in the record (it only validates the payload; `scripts/serve_webar_pilot.py:493-494, 520-529`), and the analyzer does not check provenance. A synthetic row can be analyzed as physical.
  - The Studio annotation path uses the simulated cylinder height as truth (`web/webar_pilot/studio_3d.js:794`: `h_true_mm: Number(hCylMm...)`) and defaults `h_cylinder_mm`, `h_planar_mm`, and `h_sys_mm` to `h_true_mm` when omitted (`scripts/serve_webar_pilot.py:681-683`). If Studio/test rows are ever pointed at the analyzer, the simulator becomes truth and the error is silently zero.
  - The target height set includes 125 mm (`CAMERA_PROTOCOL.md:29`, `sections/rev_05_calibration.tex:16`), but the repo's own 50 mL tube anchors are `cap_height_mm = 119.65` and `vanilla_grasp_height_mm = 114.65` (`scripts/serve_webar_pilot.py:65-66`; `web/webar_pilot/app.js:6-7`). Unless the rack raises the tube or a different tube is used, 125 mm is above the tube body. The page does not enforce a maximum: `projectClickToTubeHeight` intersects an infinite cylinder and only checks `sCyl > 0` (`web/webar_pilot/aruco_pnp.js:771-803`), so a click above the tube can be recorded as a valid "hit."
  - Tube radius is hardcoded to 14.0 mm (`web/webar_pilot/app.js:5, 612`; `web/webar_pilot/aruco_pnp.js:771`) and marker edges are fixed at 24 mm (`web/webar_pilot/aruco_pnp.js:27`). The protocol says to measure the tube and print scale; no scale factor or measured radius is recorded.
  - The 2.5 mm "cliff" is simulation-derived and is plotted as a physical reference line (`scripts/analyze_camera_oblique.py:173`). It is a useful reference, but not a physical tolerance.

**Impact.** A physically impossible 125 mm click can enter the paired analysis; a print-scale error or tube-radius mismatch biases both estimators; operator anchoring can bias `h_true`; Studio/test rows can silently supply simulator truth. These are exactly the failure modes the independent reference is meant to exclude.

**Exact fix.**
1. Pre-register a target table keyed by target ID:
   ```json
   {"target_id":"H70","caliper_mm":70.04,"uncertainty_mm":0.03,
    "datum":"table_plane","tube_top_mm":119.0,"tube_radius_mm":14.6}
   ```
   The operator selects `target_id`; the server looks up `h_true_mm` rather than accepting a typed value after seeing the estimate. If a typed value is unavoidable, require two independent entries and store both.
2. Add `h_true_source`, `h_true_uncertainty_mm`, `target_id`, `datum`, and `is_live_webcam` to every record. Define and document the height datum (board plane vs table vs tube base/rack) and use the same datum for ruler and estimator.
3. Enforce height bounds on both the client and server: reject if `h_sys_mm` or `h_true_mm` is outside `[0, measured_tube_top_mm]` or if the click is outside the projected tube silhouette. Pass the measured tube radius/top into `projectClickToTubeHeight`; do not hardcode 14.0/119.65.
4. Replace 125 mm with a measured value within the tube body (e.g., 110–115 mm) or use a documented taller tube and update `PHYSICAL_ANCHORS` and the manuscript. Do not claim a 125 mm tube-body click on a 119.65 mm cap.
5. Apply a measured board scale (`measured_marker_edge_mm / 24.0`) to the world corners and store it. Reject if the printed 100 mm verification bar differs beyond a prespecified tolerance.
6. Add a provenance guard to the analyzer:
   ```python
   if r.get("source_backend") != "camera_oblique" or r.get("is_live_webcam") is not True:
       raise ValueError("Non-physical row in camera_oblique analysis")
   ```
   Keep Studio/demo/test rows in separate directories and never default estimator values to `h_true_mm`. In `record_studio3d_annotation`, use explicit `h_cylinder_mm`/`h_planar_mm` or mark the row `source_mode="studio_synthetic"`.
7. Label 2.5 mm as "simulation-derived reference" in the figure and text; report sensitivity to a prespecified physical tolerance.

### Rank 5 (High): The 12 REALIGN/REPICK interface trials are not implemented, and the live REALIGN control does not affect the live estimator

**Evidence.**
- The protocol and manuscript claim 12 interface trials (6 drift, 6 utility error), a choice, and a subsequent outcome (`CAMERA_PROTOCOL.md:30`, `sections/rev_05_calibration.tex:16`, `:9`). The Route A capture page has no such block, no ground-truth action, and no outcome fields. `state.sessionTrials` is the synthetic demo UI, not Route A (`web/webar_pilot/app.js:41, 684-695`); `driftPreset` and `actionSelect` are synthetic controls (`web/webar_pilot/index.html:72-127`).
- The live click path returns before the synthetic/UI path (`web/webar_pilot/app.js:643-654`), so the 2-point realign calibration (`web/webar_pilot/app.js:577-592`) and `getDriftOffsetMm`/`computeBothProjections` (`:69-112`) do not affect `projectClickToTubeHeight` on the live measurement. The "REALIGN" action is therefore inert for the physical estimator.
- The analysis has no interface-trial section (`scripts/analyze_camera_oblique.py:87-106`).

**Impact.** RQ3 and the manuscript's "interface block reports first-choice accuracy and final recovery success" (`sections/rev_05_calibration.tex:23`) cannot be delivered. If the 12 trials are actually archived simulator playback, calling them a physical calibration interface block is an overclaim.

**Exact fix.**
1. Either remove RQ3 and the 12-trial block from Sec. 5 and cite the Sec. 4 operator study, or implement a separate 12-trial harness with structured fields: `condition ∈ {drift, utility_error}`, ground-truth action, `choice`, `confidence`, `latency`, `simulated_outcome`, `final_success`, `realign_applied`, `repick_applied`.
2. Wire REALIGN into the live estimator: after the 2-point 0/100 mm calibration, route subsequent live clicks through the calibrated scale or use REALIGN to update the pose/registration; currently the live path ignores it.
3. Export and analyze the 12 trials separately; report a 2×2 confusion matrix with exact CIs, not only overall accuracy. Keep simulator outcomes labeled as simulator outcomes.
4. Do not claim physical validation of recovery decisions from simulated outcomes; state that it is a rehearsal.

### Rank 6 (High): The hold-out residual is stored but not used; single-marker captures are accepted as measurements

**Evidence.**
- Marker 3 hold-out is implemented (`web/webar_pilot/aruco_pnp.js:757-769`) and stored (`scripts/serve_webar_pilot.py:601-608`), but the analyzer uses only the in-sample `pnp_reproj_err_px` for the correlation and false-negative tail (`scripts/analyze_camera_oblique.py:121-126, 136-149`). The held-out residual is reduced to a median (`:31, 44-45`).
- `solvePlanarPnP` accepts as few as one marker (`web/webar_pilot/aruco_pnp.js:613-617`); `holdoutMarkerResidual` returns `None` unless marker 3 plus at least two others are visible (`:757-760`). The server accepts successful records with one marker and no hold-out; the prior QA fixture used `marker_id_count: 1`, and the server test accepts a record with no `capture_id`, no markers, and no pose (`tests/test_webar_bbo.py:1634-1662`).
- A one-marker homography can fit its four corners almost exactly and produce a very low reprojection error with an unreliable pose. That directly contaminates RQ2's "low PnP but large error" inference.

**Impact.** RQ2 may be measuring in-sample overfitting and single-marker pose degeneracy, not the intended geometry.

**Exact fix.**
1. Require at least three markers (two fitted + marker 3 hold-out) for a successful measured capture, and preferably all four. If marker 3 is occluded, use a prespecified rotating hold-out or mark the row `holdout_available=false` and exclude it from RQ2.
2. Use `holdout_marker.rms_px` as the primary PnP covariate; report the in-sample `pnp_reproj_err_px` only as a diagnostic. Recompute both server-side from stored corners/K and reject inconsistencies.
3. Update the server tests to reject one-marker and metadata-free "successful" records.

### Rank 7 (High): The analysis model is mis-specified for the paired design, and 60 clicks cannot support the stated model

**Evidence.**
- The manuscript says "paired difference ... analyzed with a linear mixed model" but the formula is `|e_ijk| = β0 + β1 estimator + β2 elevation + β3 distance + β4 offset + u_target + v_session` (`sections/rev_05_calibration.tex:19-23`). There is no click random effect, so the two estimator observations from the same click are treated as independent; the model is not a paired analysis. `distance` and `offset` even share the index `k`.
- `u_target` is a random intercept for five fixed target heights; `v_session` is a random intercept for two sessions. With five and two levels, these variance components are poorly identified. The design has only 12 cells; the model omits cell/layout clustering.
- The 60-click fallback is one session (`CAMERA_PROTOCOL.md:32`), so it cannot estimate `v_session`; the per-cell sample size falls from 10 to 5.
- There is no power analysis for the camera study (the revision's power simulation is for the 2×3 HRI study only: `analysis/power_sim.py`, `analysis/power_results.json`). A simple paired sensitivity calculation with a per-click difference SD of 5–10 mm gives approximately detectable mean differences of 2.6–5.1 mm at N=60 and 1.8–3.6 mm at N=120 (two-sided α=0.05, 80% power, before clustering). The design may be adequate for a sim-like 5 mm effect but not for the 2.5 mm threshold or for stratified effects, especially at N=60.

**Impact.** The primary comparison is not actually paired in the stated model; the 60 fallback is underpowered and cannot estimate the session term; two sessions contain little information about between-session variance.

**Exact fix.**
1. Make the primary outcome the per-click paired difference:
   \[
   d_c = |e_{c,\text{planar}}| - |e_{c,\text{cylinder}}|.
   \]
   Fit `d_c` with fixed `elevation`, `distance`, `offset`, and target-height terms, a fixed session term (two levels) or session random effect only if justified, and a cluster bootstrap by click/cell. Alternatively keep the long form with a click random intercept:
   \[
   |e_{c,k}| = \beta_0+\beta_1 k+\beta_2\text{elev}_c+\beta_3\text{dist}_c+\beta_4\text{offset}_c+\beta_5 h_c+b_c+u_s+\varepsilon,
   \]
   with \(b_c\) the click random intercept and target height fixed.
2. Prespecify estimator×elevation/offset interactions or stratified paired tests if the estimator advantage is expected to vary; do not report only a constant main effect.
3. Add a power analysis for a smallest effect of interest (e.g., 2.5 mm), using a pilot/sim paired SD and the 12-cell clustering. Treat 60 clicks as one descriptive pass; treat 120 clicks as two passes through the same design. Do not call 60 confirmatory.
4. Prespecify the 95% CI method (cluster bootstrap at click/cell; Wald/ Kenward-Roger for the LMM) and the sign convention for bias.
5. Fix the manuscript's arithmetic/wording: 12 cells × 2 sessions × 5 heights = 120. The sentence "Each cell contributes five clicks, giving 3×2×2×5×2=120" is wrong unless "cell" means cell-session; say "each cell-session contributes five clicks."

### Rank 8 (Medium/High): Failure logging exists, but the analyzer can silently drop failures and does not report the attempted denominator

**Evidence.**
- The server writes failures separately (`scripts/serve_webar_pilot.py:614-626`) and the capture page exports them (`web/webar_pilot/app.js:854-868`). That is good.
- The analyzer's `--failed-attempts` is optional; if the default file is missing, it uses an empty list silently (`scripts/analyze_camera_oblique.py:72-80`). It reports `measured` and `recorded_failures` by view tag (`:94-100`) but no explicit `attempted = measured + failures`, no detection success rate, and no failure denominator by design condition (because conditions are not recorded).
- Only saved failures are logged. A detection failure before a click/save, or a retry that is abandoned, is not in the ledger. There is no attempt-level retry record or estimator-specific failure (e.g., planar valid, cylinder miss).
- The "low-PnP tail" threshold (`--reproj-thresh-px`, default 2.0 px) is not prespecified in the protocol (`CAMERA_PROTOCOL.md:65`), and the 2.5 mm tail threshold is simulation-derived.

**Impact.** The failure denominator is ambiguous; detection success and retry behavior cannot be reported; the tail count depends on an arbitrary cutoff.

**Exact fix.**
1. Make the failure file required (or require an explicit `--allow-missing-failures`), and always report `attempted = measured + recorded_failures` plus `detection_success = measured / attempted` per condition/session.
2. Add an attempt ledger for every click: `attempt_id`, success/failure, reason, retry_of, planar_valid, cylinder_valid, marker_count, holdout_available. Store abandoned retries; do not only log the final save.
3. Prespecify the low-PnP cutoff (e.g., hold-out RMS ≤ 2.0 px) and the tail denominator; report sensitivity to the cutoff. Label the 2.5 mm threshold as simulation-derived.

### Rank 9 (Medium): The server accepts incomplete "measurements" and trusts the client's pose/estimates

**Evidence.**
- A successful record requires only `pnp_reproj_err_px`, `h_true_mm`, and `h_sys_mm` when no failure is declared (`scripts/serve_webar_pilot.py:530-537`). `capture_id`/`click_px`/markers/pose are optional (`:552, 565`). If `capture_id` is absent and no failure is declared, the marker/pose block is skipped entirely; a record with only `view_tag`, `h_true`, `h_sys`, and a PnP error is accepted.
- The server checks that `h_sys_mm` matches the selected `planar_mm`/`cylinder_mm` (`:609-612`), but it does not recompute either estimate from the stored markers, click, and K. It trusts the client pose and geometry.
- The server test at `tests/test_webar_bbo.py:1634-1662` deliberately posts such a minimal successful record and expects it to be stored.

**Impact.** The protocol's "same-frame, one record with pose and both estimates" is not enforced by the API; a client bug or manual API call can create a record that cannot be audited or recomputed.

**Exact fix.**
1. For a successful measurement, require `capture_id`, `click_px`, `frame_size_px`, `source_size_px`, `fovy_deg`/calibration_id, at least three markers, `pose`, `pnp_reproj_err_px`, `holdout_marker`, `h_true_mm`, `h_cylinder_mm`, `h_planar_mm`, and the design/provenance fields.
2. Recompute planar and cylinder heights server-side from the stored click, pose, and measured tube geometry; compare with the client values and reject mismatches beyond a small tolerance.
3. Store `is_live_webcam` and script/schema version in the record; update the test to assert rejection of the minimal payload and acceptance only of the complete one.
4. Freeze/store a frame hash or encrypted thumbnail per capture so the same-frame claim can be rechecked offline; the current record stores corners/pose but not the pixels.

### Rank 10 (Medium): The simulation-to-physical comparison is not matched, and the offset logic is described incorrectly

**Evidence.**
- The protocol says the simulation side has 240 projections and to compare "same angle/height" (`CAMERA_PROTOCOL.md:79-81`), but the simulated AutoBio views are 29.87° and 26.95° (`paper/latex_v3/main.tex:353`; `PHYSICAL_ANCHORS`), while the physical design uses 20/35/50. Simulated heights are 65–115 mm; physical target heights are 70–125 mm. Resolutions also differ (1280×960 / 224×224 vs the webcam process frame).
- The +9 mm board-to-tube offset does not reduce marker reprojection error; the PnP residual is computed from the board markers, which remain well fit. The offset creates a *low-PnP/high-height-error control* by biasing the assumed tube position, not by lowering PnP. The protocol's phrase "故意诱发低 PnP" (`CAMERA_PROTOCOL.md:28`) is misleading. The offset direction is unspecified, which matters: a lateral offset changes the ray-cylinder intersection strongly; a depth offset may change it little.
- TOST equivalence at ±2 mm (`CAMERA_PROTOCOL.md:79-81`; `sections/rev_05_calibration.tex:23`) has no power/precision justification; "only if the margin is met" is unclear (equivalence is concluded from the CI, not from the margin being "met").
- The `paper/latex_v3/main.tex` simulation table reports planar 7.69 mm and cylinder 2.55 mm, but the physical protocol's target heights/angles/resolution do not match those conditions.

**Impact.** A TOST or "same angle/height" claim would not be apples-to-apples; the offset manipulation is scientifically valid but its interpretation in the protocol is wrong.

**Exact fix.**
1. Either align the physical conditions to the simulation (e.g., include 26.95°/29.87°, 65–115 mm) or state explicitly that the comparison is descriptive and across different conditions. Do not run TOST unless the endpoints, angles, heights, and resolution are matched and a margin/power analysis is prespecified.
2. Reword the offset condition as a positive control: "the offset biases the assumed tube position while leaving marker PnP fit unchanged, producing low-PnP/high-height-error cases." Prespecify the offset direction and magnitude and record the actual vector.
3. State the sign convention and the 2.5 mm threshold's provenance (simulation-derived reference, not a physical tolerance).

### Rank 11 (Low/Medium): The protocol's analysis command uses the wrong Python environment

**Evidence.** `CAMERA_PROTOCOL.md:55` says `python scripts/analyze_camera_oblique.py ...`. In this environment the system Python 3.15 has no numpy/scipy/matplotlib; the auto-bio venv does. The script imports numpy/scipy/matplotlib (`scripts/analyze_camera_oblique.py:16-17, 151-153`). The tests run it with `third_party/.venv_autobio/bin/python` (`tests/test_webar_bbo.py:1727-1735`).

**Exact fix.** Change the protocol command to:
```bash
third_party/.venv_autobio/bin/python scripts/analyze_camera_oblique.py \
  --input <capture-dir>/camera_oblique_trials.jsonl \
  --failed-attempts <capture-dir>/camera_oblique_failed_attempts.jsonl
```
and add `statsmodels`/`pandas` (or the chosen LMM package) to that environment if the LMM stays in the protocol. Also change `CAMERA_PROTOCOL.md:98` from "页面已在保存时重算姿态" to "点击时对冻结帧计算姿态"; the code computes on click (`web/webar_pilot/app.js:609-611`), and the save path simply reuses `state.routeAClick`.

---

## A.2 Sec. 5 claim-by-claim deliverability

| Sec. 5 claim | Deliverable now? | Main gap / fix |
|---|---|---|
| `h_true` from independent ruler/caliper, never simulator/system | **Partial** | Manual field exists, but estimate is visible first, no blind target lookup, no second confirmation; Studio exports cylinder-derived truth and defaults estimates to truth. Fix A.4. |
| PnP recomputed from click frame; one record with click, resolution, FOV, corners, pose, both estimates, ruler | **Partial** | Acquisition is correct (`app.js:609-629`), but server accepts records without pose/markers, and "recompute on save" wording is wrong. Fix A.9/A.11. |
| Failed acquisitions separate log | **Partial** | File exists, but analyzer can silently ignore it; no attempt ledger. Fix A.8. |
| Hold-out marker residual reported | **Partial** | Computed/stored, but analyzer uses in-sample PnP. Fix A.6. |
| Two sessions × 120 clicks; 60 minimum | **Partial** | 120 is arithmetically possible, but 125 mm exceeds the canonical cap; no session/layout/distance/offset fields; no power analysis. Fix A.2/A.4/A.7. |
| Two estimators paired on same pixels | **Capture yes, analysis no** | Both stored; analyzer only reads selected `h_sys`. Fix A.1. |
| Bias/MAE/RMSE/median/95% CI per estimator | **No** | No RMSE/CI/per-estimator rows. Fix A.1. |
| Stratified by elevation/distance/offset | **No** | No structured fields; view tags are 15/30/45. Fix A.2. |
| LMM with target/session random effects | **No** | No LMM dependency; model mis-specified. Fix A.7. |
| Low-PnP tail fraction | **Partial** | Only selected estimator, in-sample PnP, arbitrary cutoff. Fix A.1/A.6/A.8. |
| 12 interface trials, first-choice accuracy, final success | **No** | No harness/fields/analysis; live REALIGN does not affect the estimator. Fix A.5. |
| Simulation-to-physical TOST | **No** | Conditions not matched; no power/margin analysis. Fix A.10. |

---

# B. 4070 equal-pool and generic-prompt patches

## B.0 Verification performed

- `python3 -m py_compile /tmp/webar_revision/patches/stage_iii_agent.py /tmp/webar_revision/patches/eval_cumulative_tube_recovery.py` -> OK (system Python 3.15).
- `third_party/.venv_autobio/bin/python -m py_compile ...` -> OK (Python 3.12, matching the 4070 venv).
- AST parse -> OK.
- `diff -u` of each patched full file against the repo original shows exactly the intended hunks; the full files are consistent with the `.diff` files.
- `git apply --check` for both diffs against the current working tree -> OK.
- `git apply --check` against a clean `HEAD` snapshot: the stage_iii diff applies; the evaluator diff **does not**, because `scripts/eval_cumulative_tube_recovery.py` is untracked and absent from `HEAD` (`git status`: `?? scripts/eval_cumulative_tube_recovery.py`).
- **Bytecode side effect (disclosure):** running `py_compile` wrote/updated `__pycache__/stage_iii_agent.cpython-315.pyc`, `__pycache__/eval_cumulative_tube_recovery.cpython-315.pyc`, and updated the existing cpython-312 `.pyc` files under `/tmp/webar_revision/patches/`. No source file was modified; the package's existing bytecode cache was touched. If byte-identical packaging is required, delete/restore those generated `.pyc` files.

## B.1 Confirmed correct wiring

- `proposal_pool: int | None = None` is added to `run_stage_iii_agentic_episode` (`patches/stage_iii_agent.py:1351`), the right function.
- The warm-up branch (`wm is None`, `t <= 2 or len(X) < 2`) uses the 384 in-box + 128 global composition when `proposal_pool` is not `None` (`:1472-1480`), matching the WM branch's 512 composition (`:1443-1450`).
- The later pool uses `proposal_pool if proposal_pool is not None else (512 if wm is not None else 84)` (`:1704-1711`).
- The planar arm still passes `wm=None` and `mode="rule_stage_wm_h0"` (`patches/eval_cumulative_tube_recovery.py:109-113`); there is no world-model ranking in the planar path.
- `prompt_variant` is added to `ImpactWorldModelAgent.__init__` (`patches/stage_iii_agent.py:1149-1151`), not another class, and `propose` selects `IMPACT_RESCUE_SYSTEM_PROMPT_GENERIC` when `self.prompt_variant == "generic"` (`:1204-1211`). No other `system_prompt=IMPACT_RESCUE_SYSTEM_PROMPT` site remains (`grep` finds only the two prompt constants and the one conditional).
- The evaluator passes `prompt_variant=impact_prompt` to the full arm (`patches/eval_cumulative_tube_recovery.py:95`) and `proposal_pool=512` to the planar arm (`:109-113`); `_run_layout` receives `pool_control` and `impact_prompt` and the `ProcessPoolExecutor` call is updated (`:48, 225`).
- CLI flags exist and match the runbook: `--env-seeds`, `--workers`, `--matched-controls`, `--pool-control`, `--impact-prompt` (`:199-203`).
- `PLANAR_512_ARM` is added to `analysis/reanalyze_cumulative.py` and its contrast list (`:20-49`), so the downstream reanalysis can compute the pool contrast if the episodes contain the arm.

## B.2 Ranked issues

### Rank B1 (Critical): The pool-control arm does not actually score the 512-candidate pool; it scores the first 64 global candidates

**Evidence.**
- `_rank_candidates_trust_weighted` returns `cands[:top_k]` when `wm is None` (`patches/stage_iii_agent.py:1232-1234`).
- `sample_candidates` emits all `n_global = n // 2` Latin-hypercube global samples first, then all `n_local = n - n_global` local perturbations (`src/webar_bbo/gp_bo.py:149-179`). With `n=512` and `local_centers` non-empty, that is 256 global followed by 256 local.
- In the later branch, `local_centers` is non-empty because `seed_center` is derived from the weak click hint (`default_weak_click_hints` confidence 0.82, above the 0.35 hard-bound threshold; `patches/stage_iii_agent.py:1392, 1702`). The planar arm calls `raw_pool = sample_candidates(512, ..., local_centers=...)` and then `_rank_candidates_trust_weighted(None, ...)` with default `top_k=64` (`:1702-1714`). Result: only the first 64 of the 256 global LHS samples reach acquisition; all 256 local candidates are discarded.
- The legacy 84-candidate planar arm splits 42 global + 42 local (`gp_bo.py:160-179`); its first 64 include 42 global + 22 local. The pool-control arm is therefore not simply "84 → 512 with the same ranking rule"; it loses local refinement entirely in later trials and can perform worse.
- The runbook explicitly says the control is "ranked only by the hint prior (no world model)" (`SIM_HARDENING_4070.md:31-41, 58-59`), but the later branch does not rank the whole pool by prior before truncating.

**Impact.** The central confound the patch is supposed to remove (candidate-pool size) is only partially manipulated, and the control's later-trial behavior is structurally different from the baseline. A null or negative pool-control result would be uninterpretable.

**Exact fix (recommended).**
- Make the opt-in planar arm score all generated candidates without WM, while leaving the legacy `proposal_pool=None` behavior unchanged:
  ```python
  # in the later branch, when wm is None
  top_k = len(raw_pool) if proposal_pool is not None else 64
  cands, wm_preds = _rank_candidates_trust_weighted(
      wm, scene_feat, raw_pool, valid_hints, wm_stage_trust,
      beta_decay=beta_decay, has_feasible=best_feas_obj is not None,
      top_k=top_k,
  )
  ```
  This gives the planar control all 512 candidates for the same prior+GP acquisition, while the legacy planar arm keeps its 64-of-84 behavior. Document that the comparison's treatment includes "more candidates available to the planar acquisition."
- Alternative if you want to keep `top_k=64`: sort `cands` by `prior_weight_at_point` before truncation when `wm is None`:
  ```python
  if wm is None:
      ranked = sorted(cands, key=lambda u: prior_weight_at_point(u, valid_hints), reverse=True)
      return ranked[:top_k], [None] * min(len(ranked), top_k)
  ```
  This changes the legacy planar arm too unless made conditional; if used, re-run all planar arms and say so.
- Log `generated_candidates=len(raw_pool)` and `scored_candidates=len(cands)` in each trial record (see B6). That makes the treatment auditable and would have exposed this bug.
- The warm-up branch also ignores the integer value of `proposal_pool` and always uses 384+128=512 (`:1472-1478`). For the current run that is correct, but the API is misleading. Either assert `proposal_pool == 512` for the warm-up path and document it, or scale the split proportionally:
  ```python
  n_in = int(round(proposal_pool * 0.75))
  n_glob = proposal_pool - n_in
  ```

### Rank B2 (High): `summary.json` omits the planned planar-vs-pool paired comparison

**Evidence.** `_summarize` builds `comparisons = [(ARMS[0], ARMS[1]), (ARMS[1], ARMS[2]), (ARMS[0], ARMS[2])]` and only extends for `NO_IMPACT_ARM` (`patches/eval_cumulative_tube_recovery.py:171-187`). `PLANAR_512_ARM` is never appended. The runbook explicitly says to add `("stage_i_gp", PLANAR_512_ARM, "candidate-pool control")` (`SIM_HARDENING_4070.md:88`), and `analysis/reanalyze_cumulative.py:49` already has the contrast, but the evaluator's own output does not.

**Impact.** `summary.json` will show the pool-control arm in `aggregates` but not its paired comparison. A reader who uses the evaluator summary (as the runbook instructs) will not see the planned test; only the later reanalysis script would. If `--pool-control` is run without `--matched-controls`, there is no planar pair at all.

**Exact fix.**
```python
comparisons = [(ARMS[0], ARMS[1]), (ARMS[1], ARMS[2]), (ARMS[0], ARMS[2])]
if CYLINDER_ARM in aggregates:
    comparisons.append((CYLINDER_ARM, ARMS[1]))
if NO_IMPACT_ARM in aggregates:
    comparisons.extend(((ARMS[1], NO_IMPACT_ARM), (NO_IMPACT_ARM, ARMS[2])))
if PLANAR_512_ARM in aggregates:
    comparisons.append((ARMS[0], PLANAR_512_ARM))
```
Add an optional `label` to `_paired` so the summary records "candidate-pool control" rather than only comparator/treatment keys.

### Rank B3 (Medium): The summary and rows do not record the experimental flags or prompt variant

**Evidence.** `_summarize` returns `env_seeds`, overlap, budget, rollouts, mujoco version, checkpoint hashes, click errors, aggregates, paired, and an example seed (`patches/eval_cumulative_tube_recovery.py:174-187`). It does not record `matched_controls`, `pool_control`, `impact_prompt`, `workers`, or a git commit. `_run_layout` rows do not include those flags either (`:114-126`). The full arm's prompt variant is not stored in the episode or LLM stats.

**Impact.** The specific and generic prompt runs live in different directories but produce indistinguishable summaries except by directory name; the same is true for pool-control and matched-control runs. Reproducibility and auditability suffer.

**Exact fix.**
1. Add to each row:
   ```python
   "design": {"matched_controls": matched_controls, "pool_control": pool_control,
              "impact_prompt": impact_prompt},
   "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
   ```
2. Include `rows[0]["design"]` in `summary.json` and add `workers`, `env_seeds`, and `candidate_counts` per arm.
3. Store `prompt_variant` in `ImpactWorldModelAgent` and include it in the episode's `impact_agent`/LLM metadata, rather than relying on the directory name.

### Rank B4 (Medium): The apply instructions are not reproducible from a clean checkout; the evaluator patch has no tracked base

**Evidence.** `patches/README.md:10` says the patches are based on the current `main` and instructs `git apply` on the 4070 checkout (`:19-25`). In this repo, `scripts/eval_cumulative_tube_recovery.py` is untracked and absent from `HEAD` (`git status` shows `??`, and `git cat-file -e HEAD:scripts/eval_cumulative_tube_recovery.py` fails). `git apply --check` against a clean `HEAD` snapshot succeeds for the stage_iii diff but fails for the evaluator diff. The patched full file is provided as a fallback (`patches/README.md:27`), but the instructions do not say the evaluator base is untracked.

**Impact.** On a clean 4070 checkout, the evaluator patch will fail with "patch does not apply"; the fallback works only if the user copies the full file.

**Exact fix.**
1. State the exact base: commit `e8dafcc` plus the untracked file `scripts/eval_cumulative_tube_recovery.py` (and any other untracked prerequisites).
2. Either ship the evaluator as a new-file diff (`git diff --no-index -- /dev/null scripts/eval_cumulative_tube_recovery.py`, adjusted to `a/` and `b/` paths) or change the instruction to:
   ```bash
   cp /path/to/patches/eval_cumulative_tube_recovery.py scripts/eval_cumulative_tube_recovery.py
   ```
3. Keep `git apply --check` as a preflight only after the base file is present; print the `sha256` of the expected base file and refuse to apply to a different file.

### Rank B5 (Low/Medium): Runbook command/doc inconsistencies

**Evidence.**
- `SIM_HARDENING_4070.md:133` says to change the prompt "在 `decide` 里"; `ImpactWorldModelAgent` has `propose`, not `decide` (`patches/stage_iii_agent.py:1153`).
- `SIM_HARDENING_4070.md:174-185` is titled "扩到 24–30 布局" but the command lists seeds 200–223 (24 layouts); the text also mentions "30布局" and "200–229", which the command does not run. Add 224–229 or change the heading to 24.
- `SIM_HARDENING_4070.md:162-170` and `patches/README.md:40-48` use `...` placeholders for the prompt runs; these are not copy-pasteable. Provide the full commands (including `--workers`, `--env-seeds`, and `--out-dir`).
- The runbook says "12 布局参考 22 分钟（五臂、6 workers）" (`SIM_HARDENING_4070.md:103`); with `--pool-control` it is six arms, so say six.
- The README says "补丁基于当前 main" (`:10`), which is false for the evaluator file (B4).

**Exact fix.** Rename `decide` to `propose`, make the seed list match the stated 24/30 layout count, expand the `...` commands, and correct the arm count/base description.

### Rank B6 (Low): No candidate-count/prompt logging, no validation, no tests for the new paths

**Evidence.**
- The episode trial record (`patches/stage_iii_agent.py:1804-1819`) has no `generated_candidates`/`scored_candidates`/`proposal_pool` fields. The paper's Table `tab:cumulative` and the runbook claim candidate counts per arm (`sections/rev_06_simulation.tex:6`; `SIM_HARDENING_4070.md:6`), but the logs cannot verify the actual counts, and B1 is invisible.
- `proposal_pool` is not validated (`int` or `None`); `prompt_variant` is not validated (`specific`/`generic`; any other value silently falls back to specific). The CLI restricts `--impact-prompt`, but direct API callers are unguarded.
- There is no test that `prompt_variant="generic"` selects the generic prompt, no test for `proposal_pool` warm-up/later branch, and no test that the planar arm has no WM ranking.
- The warm-up branch's hardcoded 384+128 ignores the `proposal_pool` integer (B1).

**Exact fix.**
1. Add to the trial record:
   ```python
   "candidate_pool": {"proposal_pool": proposal_pool,
                      "generated": len(raw_pool),
                      "scored": len(cands)}
   ```
   and the equivalent warm-up counts.
2. Validate at entry:
   ```python
   if proposal_pool is not None and (not isinstance(proposal_pool, int) or proposal_pool < 1):
       raise ValueError("proposal_pool must be a positive int or None")
   if prompt_variant not in ("specific", "generic"):
       raise ValueError("prompt_variant must be 'specific' or 'generic'")
   ```
3. Add unit tests: generic prompt selection, prompt-specific fallback, proposal_pool warm-up size, later-branch generated/scored counts, and `wm=None` no-WM ranking.
4. Add a small `--dry-run` or static `--print-config` to the evaluator that prints the resolved arms, candidate pools, prompt variant, seeds, workers, and output dir before launching MuJoCo. This would have caught B1/B3 before a 26-minute run.

---

# C. Command and CLI check

| Runbook command | Actual CLI | Verdict |
|---|---|---|
| `--workers 6 --matched-controls --pool-control --env-seeds 200 ... 211 --out-dir /tmp/cumulative-pool-control` | `--workers`, `--matched-controls`, `--pool-control`, `--env-seeds` (nargs +), `--out-dir` (required) all exist | OK |
| `--matched-controls --impact-prompt specific --out-dir /tmp/cumulative-prompt-specific` | `--impact-prompt` choices specific/generic; `--out-dir` required | OK, but the command is elided with `...` and omits `--workers`/`--env-seeds` (defaults 4 / 200–211) |
| 24-layout command `--env-seeds 200 ... 223 --out-dir /tmp/cumulative-24` | flags exist; command lists 24 seeds | OK for 24; heading/text say 24–30 and 200–229, so the command does not match the stated 30-layout run |
| Reanalysis `analysis/reanalyze_cumulative.py --episodes /tmp/cumulative-24/episodes.jsonl --out ...` | `--episodes` and `--out` required | OK |
| Camera analysis `python scripts/analyze_camera_oblique.py ...` | script exists; needs numpy/scipy/matplotlib | **Fails under system Python here**; use `third_party/.venv_autobio/bin/python` |
| Camera server `PYTHONPATH=src python scripts/serve_webar_pilot.py --open` | server is pure stdlib + repo modules; `--open` exists | OK |

---

# D. Verification performed / limitations

- Read the protocol, Sec. 5, runbook, patch README, diffs, patched full files, original sources, capture/analysis code, and relevant tests.
- Ran `py_compile` on both patched files with system Python 3.15 and the auto-bio venv Python 3.12; both passed.
- Ran `git apply --check` on both diffs against the working tree; both passed. Tested against a clean `HEAD` snapshot: stage_iii applies, evaluator fails because the base file is untracked.
- Did not run MuJoCo, AutoBio rollouts, Qwen/LLM calls, or the 4070 benchmark. The semantic findings are from static inspection and small dependency/CLI checks.
- No camera_oblique data exists in the repo (`experiments/route_a_validation/camera_oblique` is absent), consistent with the desk review's "executed 0 times." The Sec. 5 results remain pending.
- `py_compile` side effect: generated/updated `.pyc` files under `/tmp/webar_revision/patches/__pycache__/` as disclosed in B.0. No source files were changed.

---

# E. Priority fix order

1. **Camera A.1/A.2/A.3/A.4:** add calibrated K+distortion, structured design/provenance fields, a blind target lookup, height/radius/scale bounds, and rewrite the analyzer to compute both estimators with CIs and the paired model. Without these, Sec. 5 cannot be produced.
2. **Camera A.5/A.6/A.7/A.8:** implement or remove the 12 interface trials, use the hold-out residual, fix the LMM/power/60 fallback, and make failures/attempts explicit.
3. **4070 B1/B2:** fix the `wm=None` truncation so the planar pool-control scores the 512 candidates, and add the planar-vs-pool pair to `summary.json`.
4. **4070 B3/B4/B5/B6:** record flags/prompt/candidate counts, fix the apply base and runbook commands, and add validation/tests.
