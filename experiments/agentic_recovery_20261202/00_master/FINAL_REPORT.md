# Agent experiments — final consolidated report

Date: 2026-12-02. All planned agent experiments are complete. This is an
experiment-record summary, not a manuscript edit; the repository was not
modified.

## Environment

- Agent runtime: PydanticAI 2.77.0 (except the tool smoke/CLI where noted)
- Model: `qwen38` = Qwen3.8-27B, Q4_K_M, llama.cpp, OpenAI-compatible endpoint
- Physics: AutoBio MuJoCo 3.3.0; live execution locally and on `webar4070`
- Data: matched-observation 24 pairs / 48 scenes; 12-scene selected panel for
  ablations; free-agent 48-scene offline policy evaluation

## Core results

| # | Experiment | First action | Placement | Notes |
|---|---|---:|---:|---|
| 1 | Rule fixed-evidence baseline | 38/48 | 35/48 | stage-gated rule |
| 2 | Constrained agent (4 tools) | 38/48 | 35/48 | identical to rule; no decision gain |
| 3 | Free agent (8 tools) | **48/48** | **45/48** | +10 over rule; 10 reacquisition fixes |
| 4 | 12-scene free pilot | 12/12 | 11/12 | selected panel; +3 over rule |
| 5 | Live counterfactual rerun (11 pairs) | — | 44/44 matches | hashes 11/11; 10 fixes + 2 physical controls |
| 6 | Live tool loop (12 scenes) | 12/12 | 10/12 live | 12/12 match recorded; 2 physical controls fail |
| 7 | No-WM observation ablation (12) | 12/12 | 11/12 | identical; −14.6% tokens |
| 8 | Minimal tools, 4 tools (12) | 11/12 | 10/12 | −1 did not replicate 2/2; −38.2% tokens |
| 9 | Binding recommended_action (12) | 11/12 | 10/12 | follows 8/8; inherits 424 WC 6.557 mm false positive |
| 10 | No-check / reacq-only (12) | 12/12 | 11/12 | check 0, reacq 12; outcomes identical |

The 3 physical failures in the full 48 are 424 true_drift, 430 wrong_click, and
463 true_drift: correct actions, failed execution. They are not decision errors.

## What the ablations say

- **Fixed evidence:** agent = rule. The world model / rule already carry the
  decision; adding an LLM selector does not beat them.
- **Free evidence acquisition:** the 48-scene free agent fixes the 10 rule
  errors by requesting a clear-marker reacquisition (near-threshold false
  positive + occluded/invalid fallback cases). This is the agentic gain:
  evidence acquisition, not threshold reasoning.
- **WM observation:** on the 12-case panel, removing explicit WM observation
  changes nothing; check + reacq carry the decisions. This does not prove WM is
  useless: the panel has no case where reacquisition is unavailable or low
  quality, and the fallback still embeds WM-derived information.
- **Minimal tools:** 4 tools (context/check/reacq/apply) retain the decisions;
  one 426 WC miss did not replicate. Extra observation tools cost tokens.
- **Binding:** forcing the check's `recommended_action` saves calls but inherits
  the known +6.557 mm false positive; the agentic reacquisition escape hatch is
  lost.
- **No-check:** reacquisition-only matches the full agent on this replay panel;
  clean clear-marker evidence dominates. Not evidence that a real decision-time
  check is unnecessary.

## Tool surface

All 16 requested tools were registered and 13 were exercised in the full-tool
smoke; every exercised tool passed:

- Observation: `get_belief_state`, `get_telemetry`, `query_world_model`,
  `get_history`, `check_registration`
- Evidence/control: `request_reacquisition`, `fallback_recovery`
- Language: `compile_instruction`
- WM proposal: `propose_candidates`, `rank_candidates`
- Live execution: `run_rollout`, `apply_recovery`
- State/termination: `set_stage_bounds`, `set_trust`, `ask_human`, `stop`

Not exercised in the 1-scene smoke: `fallback_recovery`, `rank_candidates`,
`set_stage_bounds` (optional-path tools; not integration failures).

Key tool validations:

- `compile_instruction`: 3/3 Qwen compiles, 0 fallbacks; trust/bounds correct on
  tall-barrier, icy-tube, and normal utterances.
- `rank_candidates`: seed-300 WM top-1 exactly reproduces the benchmark t=1
  trial (7D params and joint pass probability 0.5063); full-pool consistency
  max score delta 0.0.
- `run_rollout`: live AutoBio MuJoCo success locally and on `webar4070`
  (objective 0.6393, exec 10.622 s); bounds enforcement and trace recorded.
- `ask_human`: deterministic scripted simulator, explicitly labeled simulated,
  **not** HRI data.
- `stop`: idempotent; blocks later tool actions.

## Physical repair prototype (424 TD / 463 TD)

The two insertion-failure cases were repaired live on `webar4070` with a
stage-conditional parameter-repair policy inside the same 12-attempt episode:

| seed | baseline | repair A | first success | body |
|---|---|---:|---:|---:|
| 424 | 0/12, failed | **completed** | 6 | **true** (trial 8) |
| 463 | 0/12, failed | **completed** | 10 | false |

- Baseline live runs reproduce the recorded counterfactuals exactly (trial
  parameters, failed stages, cues, decision-input SHA-256).
- Repair policy after trial 3: insert failure → `insert_speed` ≤0.12 and
  `release_height` ≤0.010 persistently; transport → raise `pre_place_height`;
  lift → tighter grip/slower lift; grasp → ±1.5 mm around the REALIGN anchor.
  Only the insert branch fired.
- 463 placement is repaired, but its successful grasps remain cap-zone, so
  body-zone compliance is still false; the first seven post-recovery attempts
  fail mostly on 4–13 mm transport slip. This is a real limitation, not hidden.
- Caveats: one live run per condition, not a sweep; baseline and repair are
  paired only through trial 3 (policy-level comparison); local vs remote
  numerical sensitivity can flip marginal insert thresholds, so the primary
  result uses `webar4070` where baseline reproduction is exact.
- Implication: the physical failures are **parameter-repair failures**, not
  action-selection failures. The agent needs `get_execution_trace` /
  `diagnose_failure` / `set_stage_bounds` / `run_trial` / `impact_refine` /
  `restore_best`; the deterministic policy above is the `impact_refine` skill to
  expose. The LLM wrapper and 463 body-zone/slip repair remain next.

## LLM-in-the-loop repair (424/463)

Follow-up to the deterministic repair: after trial 3, on each failure, Qwen
receives only observed state (failed stage, cues/telemetry, attempts remaining,
best params, tool menu) and chooses one deterministic repair tool. No fault
labels or oracle fields reach the model (`assert_no_oracle_leak` passed).

| seed | baseline | deterministic A | LLM loop | first success | body | LLM tools |
|---|---|---|---|---:|---:|---|
| 424 | 0/12 fail | complete | **complete** | 6 | true | repair_insert x5 (1 max-token fallback) |
| 463 | 0/12 fail | complete | **complete** | 10 | false | repair_insert x6, repair_transport x1 |

- 424 LLM trace is trial-for-trial identical to deterministic A; all four parsed
  decisions chose `repair_insert`; the fifth hit max_tokens and fell back to the
  same deterministic insert tool. 5 calls, 8,280/1,091 tokens, 6.24 s mean.
- 463: at trial 9 the LLM chose `repair_transport` from
  `TRANSPORT_SHEAR_SLIP_BEFORE_INSERT` evidence instead of deterministic
  `repair_insert`; later samples were ~1.1 mm higher, but completion at trial 10
  and body-zone false are unchanged. 7 calls, 11,761/1,082 tokens, 6.10 s mean,
  0 fallbacks.
- Neither run repaired 463 body-zone compliance. One live episode per condition;
  no statistical claim. This validates the tool design: LLM diagnoses/chooses;
  deterministic bands do the numeric repair.

## 463 body/slip and 430 WC repair

One live 12-attempt episode per condition on the primary host; baselines
reproduce the recorded ledger exactly.

| seed | action | baseline | repair | first success | official body | pure-body |
|---|---|---|---:|---:|---:|---:|
| 463 TD | REALIGN | 0/12 fail | **policy C complete** | 5 | **true** | false |
| 430 WC | REPICK | 0/12 fail | **policy B complete** | 6 | **true** (at first success) | false |

- 463 policy C: insert-slow/low-release; on measured transport slip, tighter
  grip/slower lift/pre-place floor; persistent grasp ceiling 0.10700 m inside
  the REALIGN window [0.106178, 0.110178] m. 7/12 successes; all success grasp
  heights 0.10617–0.10634 m.
- 430 REPICK policy B: insert-slow/low-release (6x) + slip grip/lift (3x);
  4/12 successes. The prescribed REPICK REALIGN baseline also fails 0/12.
- **Honesty:** official body-zone is true for 463/430, but realized contact is
  `mixed` (body+cap pad hits); strict pure-body (`realized_contact_mode=="body"`
  and `cap_hits==0`) is false. Pure-body likely requires leaving the REALIGN
  window (strict pilot used 0.068–0.082 m).
- Caveats: one run/condition; repair starts after trial 3; policy C combines
  insert/slip/clearance/body-ceiling changes, so contributions are not isolated;
  no statistical claim.

## PydanticAI tool-calling repair (424/463)

A real stepwise episode runner was built: trials 1–3 run automatically; each
later trial requires a `run_trial` tool call; state persists; no reset. The
no-bounds-change validation reproduced the recorded baseline exactly.

| seed | baseline | deterministic A | tool agent | first success | body |
|---|---|---|---:|---:|---:|
| 424 | 0/12 fail | complete | **complete** | 6 | false (stopped early; deterministic A body true at trial 8) |
| 463 | 0/12 fail | complete | **complete** | 10 | false |

- Both tool-agent runs chose `impact_refine` after every failure; the shared
  trial prefix is identical to deterministic A through the first success. The
  only divergence is the agent's `stop` immediately after first placement
  success: 424 used 6 attempts instead of 12, so it missed the trial-8 body-zone
  success. **The body-zone loss is a stop-policy issue, not a repair-tool
  failure.**
- Tool-calling was reliable after configuration: 424 11 calls / 0 errors;
  463 23 calls / 0 errors; one pre-retry `max_tokens=1024` failure was preserved;
  retry used 4096 + `enable_thinking=False`.
- Usage: 424 90,014 input / 443 output tokens, 59.9 s turn; 463 367,658 / 667,
  136.9 s. Input tokens include resent tool history.
- Tool responses were oracle-free: no regime/oracle/WM-hidden strings in 11+23
  responses; audits passed.
- Implication: the tool layer works; the next agentic fix is a body-aware stop
  criterion (do not stop at placement success if body-zone is required), plus
  pure-body repair for 463/430.

## Pure-body feasibility with a relaxed window (negative)

A relaxed post-recovery grasp window `[0.068,0.082] m` was tested on 463 and 430
(labelled `REALIGN_RELAXED_GRASP_WINDOW` / `REPICK_RELAXED_GRASP_WINDOW`, not
standard actions).

| seed | attempts | success | pure-body | official body | main failure |
|---|---:|---:|---:|---:|---|
| 463 | 12 | 0 | 0 | 0 | 7× collar contact 80.5–184.0 N; tube displaced |
| 430 | 12 | 0 | 0 | 0 | 9× approach Z error 49.4–51.8 mm; one cap-contact lift slip 49.6 mm |

- The 0.068–0.082 m band is entirely inside the source cryo-collar
  (0.058–0.092 m above table); the collar leaves only ~7 mm radial gap.
- The above-collar band (≥0.092 m) is cap-contact; the standard action windows
  (0.106–0.110 m) are in that cap-contact region. That is why policy C/B had
  official body-zone true but mixed contact.
- **Pure body is not achievable by relaxing the grasp window alone.** It needs a
  new action/window plus a scene/gripper change — e.g. the strict pilot's
  `include_cryo_collar=False` (5/6 and 6/6 pure-body), or a different
  approach/gripper. The earlier official body-zone results remain protocol-metric
  only, not pure-body.
- One live condition per seed; no statistical claim; scoped to this scene,
  gripper, and action family.

## Body-aware stop tool agent (final)

The tool agent was given `get_objective_state` and body/placement status, and a
deterministic stop/restore guard: placement-only success is not enough; continue
until body-zone or budget.

| seed | baseline | deterministic A | body-aware tool agent | first success | first body |
|---|---|---|---:|---:|---:|
| 424 | 0/12 fail | complete, body at 8 | **complete, body at 8** | 5 | 8 |
| 463 | 0/12 fail | complete, body false at 10 | **complete, body at 7** | 7 | 7 |

- 424 matches deterministic A's body trial (8); first placement earlier (5 vs 6)
  because the agent used custom `set_stage_bounds`.
- 463 body true at trial 7, better than deterministic A (body false, first
  placement 10); single-run positive deviation, no statistical claim.
- First 424 body-objective attempt called `restore_best` after a trial-7 failure,
  restored the cap-zone placement-only success, and locked out body exploration;
  preserved as `agent_424_restore_best_lockout.json`. The final server adds the
  body-zone restore guard and prompt guidance; final runs had zero stop/restore
  rejections.
- 424 final: 21 tool calls, 334,114 input / 2,520 output tokens, 159.8 s;
  463: 14 tool calls, 145,020 / 1,536, 109.7 s; 0 tool errors. Input tokens
  include repeated tool history.
- Oracle-free state audited; stepwise baseline reproduction unchanged.
- The body-zone metric is the protocol metric; pure-body contact remains false
  (see the pure-body negative above).

## Full 48-scene live tool loop

One live `apply_recovery` per case on the 24-pair/48-scene matched benchmark;
observations/reacquisition are recorded deterministic inputs.

| Metric | Raw agent | Guarded |
|---|---:|---:|
| First-action correct | 47/48 | **48/48** |
| Live placement | 42/48 | **45/48** |
| Matches recorded | 46/48 | **48/48** |
| Errors / invalid | 0 / 2 | 0 / 0 |
| Live body | 27/48 | 27/48 |

Raw issues:

1. **422 true_drift**: agent output REALIGN correctly but never called
   `apply_recovery`; no live result (`invalid`, 0 apply).
2. **463 wrong_click**: agent output REPICK correctly but never called
   `apply_recovery`; no live result (`invalid`, 0 apply).
3. **426 wrong_click**: agent output REALIGN despite a +4.236 mm reading inside
   the 6 mm tolerance; wrong action.

Runtime guards applied only to these three cases: forced apply for 422/463;
threshold override to REPICK for 426. Guarded result is 48/48 action, 45/48
placement, 48/48 matches; the 3 physical failures (424 TD, 430 WC, 463 TD)
remain. The raw agent's tool-use reliability (2 skipped applies) and one
threshold error must be reported; the guards are deterministic corrections, not
raw agent behavior.

## Skill-guided flow test (3 failure cases)

A `RECOVERY_AGENT_SKILL.md` SOP (inspect → check → threshold decision →
apply-before-final → body/repair rules) was used as the system prompt with the
same 8-tool live agent, **no runtime guards**, on the three raw full-48 failures.

| case | seed | cause | skill action | correct | live | match | apply |
|---|---|---|---:|---:|---:|---:|---:|
| skill_01 | 422 | true_drift | REALIGN | true | true | true | 1 |
| skill_02 | 463 | wrong_click | REPICK | true | true | true | 1 |
| skill_03 | 426 | wrong_click | REPICK | true | true | true | 1 |

- Skill-only: **3/3 action, 3/3 live, 3/3 match**, 0 invalid, 3 apply calls;
  20,249 input / 3,037 output tokens, mean 113.6 s.
- The SOP fixed the two skipped applies (explicit apply-before-final) and the 426
  REALIGN error (explicit usable-reading threshold rule) on this sample.
- Caveats: n=3 deliberately selected failure cases; full 48 skill-only not run;
  a skill is a soft guide, so keep deterministic runtime guards for deployment.
  Skill + guards is the recommended architecture.

## Full 48 skill-only live agent on 4070 (final)

The skill-only agent was moved entirely to 4070 (PydanticAI 2.77 venv; agent,
MuJoCo action subprocess, and SSH-free loop all remote) and run on all 48
matched-observation scenes, **no runtime guards**.

| Metric | Skill-only full 48 |
|---|---:|
| First-action correct | **48/48** |
| Live placement | **45/48** |
| Matches recorded | **48/48** |
| Live body-zone | 28/48 |
| Errors / invalid | 0 / 0 |
| check / reacq / fallback / apply | 48 / 27 / 0 / 48 |
| Mean latency | 107.0 s |
| Tokens | 389,242 input / 48,610 output |

Live failures are the 3 known physical execution failures: 424 TD (REALIGN),
430 WC (REPICK), 463 TD (REALIGN). Every action was correct and matched recorded.

Comparison: raw full-48 47/48 action, 42/48 live, 46/48 match; guarded 48/48,
45/48, 48/48; skill-only 48/48, 45/48, 48/48. The skill SOP eliminated the 2
skipped applies and the 426 threshold error without guards; it matches the
guarded result. A skill is still a soft guide; keep runtime guards for
deployment.

## Caveats

- The 48-scene free-agent result is an offline policy evaluation on recorded
  real MuJoCo counterfactuals; the 12-scene live tool loop confirms the selected
  key cases, not all 48.
- Reacquisition in the replay panels is the recorded clear-marker acquisition,
  not a new physical measurement.
- Ablations use 12 deliberately selected scenes, one run per case; ±1-case
  differences are directional, not statistical. Only the main 48-scene result
  has the full panel.
- `ask_human` is simulated; no human participants were enrolled. The real
  operator study and physical tabletop calibration remain external, pending
  work; no data were fabricated.
- The full-tool smoke uses different scenes for observation, WM proposal, and
  live rollout; it is an integration test, not a performance result.
- The repository was not modified; all code/results are under `/tmp/`.

## Records

Master index: `/tmp/webar_agent_experiments/README.md`

Experiment directories:

- `/tmp/webar_agent_spike/` — 5-case spike, constrained 48, free 12/48
- `/tmp/webar_live12/` — 11-pair live counterfactual rerun
- `/tmp/webar_live_agent_loop/` — 12-scene live tool loop + remote action JSON
- `/tmp/webar_live_agent_full48/` — full 48-scene live tool loop (raw + guarded)
- `/tmp/webar_skill_test/` — recovery skill SOP + skill-only 3-case test
- `/tmp/webar_remote_agent/results/` — full 48 skill-only live agent on 4070 (48/48, 45/48, 48/48)
- `/tmp/webar_agent_ablations/` — no-WM, minimal, binding, no-check
- `/tmp/webar_full_tools/compile_rank/` — compile/rank tools
- `/tmp/webar_full_tools/runtime/` — run_rollout/bounds/trust/human/stop
- `/tmp/webar_full_tools/full_agent/` — 16-tool integration smoke

Temporary Qwen key removed after the runs. Re-copy from
`webar4070:~/.config/webar-bbo/qwen38.key` if further runs are needed.

## Not covered / next

- Raw full-48 agent tool-use reliability: 2 skipped applies and 1 threshold override; guards fix them, raw rates 47/48 action, 42/48 live, 46/48 match.
- Full 48 skill-only is complete on 4070; local partial runs are archived. Keep skill + runtime guards for deployment.
- Full-tool agent on a held-out 12-scene subset (only a 1-scene smoke).
- Real human operator study / IRB and physical tabletop calibration.
- Manuscript update/organization (deferred by user; repo untouched).
