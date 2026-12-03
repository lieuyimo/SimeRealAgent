# Recovery-agent skill test (3 failure cases)

Date: 2026-12-02. Prototype, 3 selected cases, one live run each; no statistical
claim. Repo not modified. Skill doc:
`/tmp/webar_skill_test/RECOVERY_AGENT_SKILL.md`.

## Test

Same 8-tool PydanticAI live agent as the full-48 run, but the system prompt is
replaced by the recovery skill SOP. No runtime guards. Cases are exactly the
three raw full-48 failures:

- 422 true_drift (raw: output REALIGN but skipped `apply_recovery`)
- 463 wrong_click (raw: output REPICK but skipped `apply_recovery`)
- 426 wrong_click (raw: chose REALIGN despite +4.236 mm inside 6 mm tolerance)

## Result: skill-only 3/3

| case | seed | cause | action | correct | live | matches recorded | apply calls | invalid |
|---|---|---|---:|---:|---:|---:|---:|---:|
| skill_01 | 422 | true_drift | REALIGN | true | true | true | 1 | false |
| skill_02 | 463 | wrong_click | REPICK | true | true | true | 1 | false |
| skill_03 | 426 | wrong_click | REPICK | true | true | true | 1 | false |

Aggregates: 3/3 action, 3/3 live placement, 3/3 match; 0 errors, 0 invalid;
3 check, 0 reacq, 0 fallback, 3 apply; 20,249 input / 3,037 output tokens;
mean 113.6 s.

## Comparison

| Condition | 3-case result | Raw full-48 |
|---|---:|---:|
| Skill-only (no guards) | **3/3 action, 3/3 live, 3/3 match** | — |
| Runtime guards (reference) | 3/3 live/match (2 forced apply, 1 threshold override) | — |
| Raw full-48 | — | 47/48 action, 42/48 live, 46/48 match |

The skill SOP fixed the three observed failure modes on this sample without
runtime guards:

- explicit "must call apply_recovery before final" prevented the two skipped
  applies;
- explicit "available & |offset| ≤ tolerance -> REPICK; never override a usable
  reading with telemetry" prevented the 426 REALIGN error.

## Caveats

- n=3 deliberately selected failure cases, one run each; no statistical claim.
- The skill-only test does not prove the full 48 will be clean; the raw full-48
  rate was 47/48 action, 42/48 live, 46/48 match.
- A skill is a soft guide; for deployment, keep deterministic runtime guards
  (final-result must have apply; threshold guard; body stop/restore) as hard
  constraints. Skill + guards is the recommended architecture.
- Observations/reacquisition are recorded deterministic inputs; action execution
  is live.
- No repo changes.

## Artifacts

- `/tmp/webar_skill_test/RECOVERY_AGENT_SKILL.md`
- `/tmp/webar_skill_test/skill_only_agent.py`
- `/tmp/webar_skill_test/skill_only/episodes.jsonl`, `summary.json`, `manifest.json`, `system_prompt.txt`, logs
- Guard reference: `/tmp/webar_live_agent_full48/guard_rerun.json`,
  `episodes_guarded.jsonl`
- Raw full-48: `/tmp/webar_live_agent_full48/episodes.jsonl`
