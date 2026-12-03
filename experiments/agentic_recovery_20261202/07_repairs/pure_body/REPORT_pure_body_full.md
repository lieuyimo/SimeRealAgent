# Pure-body feasibility with a relaxed grasp window (463/430) — negative

Date: 2026-12-02. Prototype, one live 12-attempt condition per seed; no
statistical claim. Repo not modified. Artifacts under
`/tmp/webar_repair/pure_body/`.

## Direct answer

**Relaxing the grasp window downward did not produce a pure-body grasp.** Both
seeds failed all 12 attempts: 0 successful grasps, 0 pure-body, 0 official
body-zone. The failures are geometric/scene-level, not a tuning problem.

The tested strict band `[0.068, 0.082] m` lies inside the source **cryo-collar**
(`z = 0.058–0.092 m` above the table). Seed 463 hit the collar on 7
post-recovery attempts (`GRASP_RACK_CONTACT` 80.5–184.0 N), displaced the tube,
and never grasped. Seed 430 mostly failed approach at 49.4–51.8 mm Z error; its
one solid lift still had `cap` contact (`pad_cap_hits=2747`) and slipped
(49.6 mm).

The audit's zero-cap pure-body ceiling is **0.082 m**; the above-collar band
(≥0.092 m, up to the cap lip 0.10725 m) is cap-contact. The standard action
windows (463 [0.106178,0.110178] m; 430 [0.106,0.110] m) sit in that cap-contact
region — hence standard runs had official body-zone true but mixed contact.

**Conclusion:** within this scene/gripper, pure body is not achievable by
relaxing the grasp window alone. It requires a new action/window **plus** a
scene or gripper change — e.g. the strict pilot's
`include_cryo_collar=False` (5/6 and 6/6 pure-body successes), or a different
approach/gripper fitting the ~7 mm tube-collar gap. Heights below the collar
(<0.058 m) are in/near the source rack and untested.

No body-zone success is claimed here. The earlier standard-action results (463
policy C 7/12 official body-zone; 430 policy B 4/12) remain protocol-metric
results only, pure-body 0.

## Experiment label

Not standard REALIGN/REPICK. The runner replaced the post-recovery grasp window
with `[0.068,0.082] m`, center 0.075, prior std 0.005; recorded
`standard_action_window=false`, `relaxed_window_experiment=true`,
`action_label=REALIGN_RELAXED_GRASP_WINDOW` / `REPICK_RELAXED_GRASP_WINDOW`.
First two pre-decision attempts unchanged; relaxed window applies from trial 3.
Policy `repair_d_slip_clearance`; no body ceiling. Policy reads only observed
failed_stage/telemetry/action anchor; no regime/oracle.

## Results

| seed | action label | attempts | successes | pure-body | official body | failed stages | collar/rack contact |
|---|---|---|---:|---:|---:|---:|---|---|
| 463 | REALIGN_RELAXED_GRASP_WINDOW | 12 | 0 | 0 | 0 | grasp 12 | 7 trials, 80.5–184.0 N |
| 430 | REPICK_RELAXED_GRASP_WINDOW | 12 | 0 | 0 | 0 | grasp 11, lift 1 | 1 trial, 23.6 N |

- 463: post-recovery grasp heights 0.0680–0.0744 m; contacts mixed 7, none 3;
  no body; cap-pad hits `[20,1812,245,683,1838,0,5,5,345,388]`; 7
  `GRASP_RACK_CONTACT`; approach displaced tube up to 41.3 mm; three air grasps.
- 430: 11 grasp + 1 lift failures; heights 0.0680–0.0750 m; 9 attempts
  `APPROACH_Z_ERR_HIGH` 49.4–51.8 mm with no grip/rack contact; trial 6 solid
  lift at 0.0743 m still `cap` contact, 23.6 N rack contact, slip 49.6 mm.

## Geometry

- Source cryo-collar boxes: world z 0.905 ± 0.017 m; table z 0.83 m → 0.058–0.092
  m above table.
- Collar inner half-width 21 mm; tube radius 14 mm → ~7 mm radial gap.
- Tube cap lower lip 0.10725 m; audit zero-cap pure-body ceiling 0.082 m.
- Tested zero-cap band 0.068–0.082 m is entirely inside the collar span; above-
  collar band ≥0.092 m is cap-contact. No accessible pure-body band for this
  gripper in this scene.
- Strict pilot used `include_cryo_collar=False`; that is the demonstrated route,
  not a grasp-window change.

## Pairing / provenance

- Both relaxed runs paired through recovery decision with standard records:
  decision-input SHA-256 equal; warm-up trajectory SHA-256 equal; first-two-trial
  field diffs 0. Relaxed change starts after trial 3.
- Matched ledger `/tmp/webar_repair/slip_430/physical_pairs.jsonl` (24 seeds,
  SHA-256 `1f1e5fb8...`).
- No repo files modified; absolute output paths; post-run scan clean.

## Caveats

- One live condition per seed; no statistical claim.
- Scoped to this scene, gripper, action family; does not prove no conceivable new
  action achieves pure body.
- Official body-zone is a secondary commanded/telemetry-zone metric; not called
  success here because pure-body false and relaxed runs had no successful grasps.

## Artifacts

- `scripts/pure_body_runner.py` — `ca8033061b43a61f9c8d0d93b8d0f4424ab863129334b59014884e350a5b6692`
- `scripts/summarize.py` — `b0966ec7d2aca5a30936c468f2914279595dd2cef8e51c4211f0462c27b3341f`
- `scripts/build_manifest.py` — `85ee75199b3e1c85652345ed3aabc6d8e195e49591bd96da198f65b305bef117`
- `runs/relaxed_463.json`, `raw/relaxed_463.outcome.json`
- `runs/relaxed_430.json`, `raw/relaxed_430.outcome.json`
- `reference/standard_repair_463_c.json`, `reference/standard_repair_430_b.json`
- `summary.json` — `6fb010c1c94fa32d53a3af0c2c934bce841f27e05bf84665f29860c46c7881a0`
- `manifest.json` — `18f62f97bb166a3863435ca9b41f8308332a9f11dcd39bb8963fe62dd7a4f36a`
