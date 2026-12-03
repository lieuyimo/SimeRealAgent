# Repair prototype: 424 TD and 463 TD insertion failures — live MuJoCo

Date: 2026-12-02. Prototype, one live run per condition; not a sweep.
Repository not modified. Primary host `webar4070` (WSL2, Python 3.12.15, NumPy
2.5.5, MuJoCo 3.3.0).

## Primary results

| seed | run | completed | body | first success | first body | success trials | failed stages | repair events |
|---|---|---:|---:|---:|---:|---:|---|---:|
| 424 | baseline | False | False | — | — | 0/12 | grasp 2, insert 10 | 0 |
| 424 | repair A | **True** | **True** | 6 | 8 | 5/12 | grasp 2, insert 5 | 5 |
| 463 | baseline | False | False | — | — | 0/12 | grasp 2, insert 9, transport 1 | 0 |
| 463 | repair A | **True** | False | 10 | — | 3/12 | grasp 2, insert 7 | 7 |

- 424: first completion at trial 6; trial 8 is a body-zone completion at
  grasp_height 0.10695 m.
- 463: placement repaired at trial 10, but successful grasps remain cap-zone, so
  body compliance stays false; reported honestly, not fabricated.

## Baseline reproduction

On `webar4070`, the live baselines reproduce the recorded counterfactual exactly
for both seeds: 0 differences in trial parameters, failed stages, executed
stages, body flags, and physical cues; decision-input SHA-256 identical
(`reproduction_check.json`). The failure mechanisms are insert drop/bounce
velocity above 0.30 m/s and TRANSPORT_SHEAR_SLIP_BEFORE_INSERT with 5–13 mm
horizontal slip.

## Repair mechanism

`/tmp/webar_repair/repair_action.py` is a modified copy of
`scripts/eval_observation_matched_recovery.py`; the baseline `run_action` is
unchanged. `run_action_repair` wraps `AutoBioMuJoCoEvaluator.evaluate` to capture
the last failed stage and telemetry, then patches `_compose_effective_bounds`.
After trial 3, on failure, it narrows 7D bounds persistently:

- insert failure → `insert_speed` [0.02, 0.12], `release_height` [0.002, 0.010];
  raise `pre_place_height` lower bound to ≥0.185 only on measured barrier contact.
- transport → raise `pre_place_height` lower bound to ≥0.185.
- lift → `grip_width` [0.012, 0.016], `lift_speed` [0.05, 0.12].
- grasp → `grasp_height` ±1.5 mm around the REALIGN anchor, `approach_offset`
  [0.040, 0.090].

Only the insert branch fired: barrier contact was 0.0 N and no post-recovery
lift/grasp/transport failure remained. All trials from trial 4 onward satisfy
insert_speed ≤0.12 and release_height ≤0.010 (programmatically verified). A
slip-aware policy B is implemented but not needed/run.

## Pilot and local sensitivity

- Non-persistent pilot of the same policy also repaired both seeds (424: first
  success 6, 4/12, body false; 463: first success 10, 3/12, body false).
  Persistence improved 424 to 5/12 successes and one body-zone success; 463
  unchanged. Pilot files kept.
- Local host sensitivity: local baseline 424 unexpectedly completed at trial 4
  (body false, 6/12) instead of failing; local 463 still failed. Local used
  NumPy 2.5.4/Fedora vs remote 2.5.5/WSL2; identical sampled parameters through
  trial 3 produced slightly different telemetry, and marginal insert thresholds
  (max_drop_vz <0.30, final_horiz <4 mm) flipped trial 4. Primary artifacts use
  `webar4070`, where the recorded failure reproduces exactly. Local baselines
  preserved.

## Caveats

- Prototype, single live run per condition; no statistical claim.
- Repair changes the candidate stream after trial 3; baseline and repair are
  paired only through trial 3. This is a policy-level causal comparison, not a
  per-trial paired A/B.
- 463 remains slip-limited: the first seven post-recovery attempts fail mostly on
  4–13 mm transport slip; success appears when a low-slip transport is sampled.
  Body-zone compliance was not repaired for 463.
- The repair uses observed failure stage/telemetry only; it never reads hidden
  fault regime or oracle labels and changes no scene/controller/evaluator code.

## Artifacts

- `/tmp/webar_repair/repair_action.py`
- `/tmp/webar_repair/baseline_424.json`, `repair_424.json`, `baseline_463.json`, `repair_463.json`
- `/tmp/webar_repair/raw/` outcome JSONs and traces
- `/tmp/webar_repair/manifest.json`, `reproduction_check.json`, `summary_runs.json`
- `/tmp/webar_repair/REPORT_repair.md` (summary) and this full report
- `/tmp/webar_repair/pilot_nonpersistent_repair_424.json`, `..._463.json`
- `/tmp/webar_repair/local_baseline_424.json`, `local_baseline_463.json`
- `/tmp/webar_repair/baseline_action_orig.py`, `build_manifest.py`, `summarize_runs.py`, `compare_recorded.py`
