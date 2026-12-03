# Prototype: 463 body/slip repair + 430 wrong-click REPICK repair

Date: 2026-12-02. One live 12-attempt episode per condition; no statistical
claim; repo not modified. Host `YiLoong15Pro` (webar4070), Python 3.12.15,
NumPy 2.5.5, SciPy 1.18.1, MuJoCo 3.3.0.

## Headline

| seed | regime | action | run | completed | official body | pure-body | first success | first body | successes | failed stages | branches |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 463 | true_drift | REALIGN | baseline ref | False | False | 0/12 | — | — | 0/12 | grasp 2, insert 9, transport 1 | — |
| 463 | true_drift | REALIGN | **policy C** | **True** | **True** | 0/12 | **5** | **5** | **7/12** | grasp 2, insert 3 | insert-slow/low-release; slip grip/lift + pre-place floor; body ceiling |
| 430 | wrong_click | REPICK | baseline | False | False | 0/12 | — | — | 0/12 | grasp 3, insert 9 | — |
| 430 | wrong_click | REPICK | **policy B** | **True** | **True** | 0/12 | **6** | **6** | **4/12** | grasp 2, insert 6 | insert-slow/low-release (6x); slip grip/lift (3x) |

## 463 policy C

- Insert failures → `insert_speed [0.02,0.12]`, `release_height [0.002,0.010]`.
- On insert/transport failure with measured transport slip → `grip_width
  [0.012,0.016]`, `lift_speed [0.05,0.11]`, `pre_place_height` lower bound
  ≥0.190 m.
- Persistent commanded-grasp ceiling 0.10700 m (0.25 mm below the cap lip
  0.10725 m), inside the REALIGN action window [0.106178,0.110178] m.
- 463 live: first success attempt 5; 7/12 successes; official body-zone true;
  all success grasp heights 0.10617–0.10634 m.
- **Honesty:** all successes realized `mixed` pad contact (body+cap hits); pure-
  body audit (`realized_contact_mode=="body"` and `pad_cap_hits==0`) is false.
  Official protocol body-zone is true; pure-body is not.
- First post-recovery attempts show transport slip 13.04 mm / 6.17 mm and
  drop/bounce 0.567 m/s; success at attempt 5 with insert 0.0201 m/s, release
  0.00213 m, grip 0.01476 m, pre-place 0.19193 m.

## 430 REPICK policy B

- Baseline live REPICK: 0/12, body false, failed stages grasp 3, insert 9;
  first post-recovery attempt insert `DROP_BOUNCE:0.899mps`.
- Repair B: first success attempt 6; 4/12; official body-zone true at first
  success; pure-body false.
- Branches: insert-slow/low-release 6x; slip grip/lift 3x (transport slip
  6–13 mm). Transport-raise-pre-place and grasp-window branches did not fire.
- Persistent bounds: insert_speed [0.02,0.12], release_height [0.002,0.010],
  grip_width [0.012,0.016], lift_speed [0.05,0.11].
- Successful attempts: trial 6 body/mixed 0.10620 m; trial 9 cap/cap 0.11000 m;
  trials 11/12 body/mixed 0.10600 m. Official body-zone true at first success
  but pure-body false; 430 REPICK's REALIGN baseline also fails 0/12 (recorded).

## Pairing / provenance

- Baseline and repair have identical decision-input SHA-256 and warm-up
  trajectory SHA-256; zero differences in the first two trials. Changes start
  after trial 3.
- 463 decision hash `a388055285c5a1d5...`, 430 `b8445d8d805efa78...` (same
  within seed across baseline/repair).
- Baselines reproduce the recorded ledger with 0 trial-field differences.
- Policy reads only observed failed_stage/telemetry/action anchor; no regime,
  oracle, or fault label. Regime recorded outside policy for provenance.
- 430 used the full 24-seed ledger copied to `/tmp/webar_repair/slip_430/`
  (SHA-256 `1f1e5fb8...`), since `/tmp/webar_live12/physical_pairs.jsonl` has
  only 11 seeds.

## Caveats

- Prototype, one live run per condition; no statistical claim.
- Repair changes candidate stream after trial 3; baseline/repair paired only
  through recovery decision; 7/12 and 4/12 are not independent trials.
- Policy C combines insert, slip, clearance, and body-ceiling changes; this run
  does not isolate their contributions.
- Official body-zone is a commanded/telemetry zone criterion; 463/430 successes
  are official body-zone but realized mixed contact; strict pure-body is false.
- 463 baseline reference is a prior live run from the same host, reused; trace
  matches recorded exactly.
- Pure-body grasp likely requires leaving the REALIGN action window (strict
  body pilot used 0.068–0.082 m); this repair deliberately stayed inside.
- No repo files modified; AutoBio cwd side effects cleaned.

## Artifacts (under `/tmp/webar_repair/slip_430/`)

- `scripts/repair_runner.py` — `ed98ad52f5ebf2d7b03cf1cb84fafeec37ef33c70527d15362a8b59ef0b2a8ca`
- `scripts/summarize.py` — `72f39e2193bf47150edf9ec91aad063a78749aa620ddea2da3bdf5db36ac1a7e`
- `scripts/build_manifest.py` — `3b7796e3181e14835e28e26fcbd6213a5eeda9f2ac6b078b52bbd8e13d4eed47`
- `baseline/baseline_430_repick.json`, `raw/...`
- `baseline/baseline_463_ref.json`, `raw/...`
- `repair/repair_b_430_repick.json`, `raw/...`
- `repair/repair_c_463_body.json`, `raw/...`
- `summary_runs.json` — `43cfe8927b84ec4a3d33b1e2c07763b8d761d6c1aa609a99869660264f2bf614`
- `manifest.json` — `1238816565b234ccaf6db2d48fd0a4683761611608570d80e308a2cf8cf2109e`
- `physical_pairs.jsonl` (24-seed ledger)
