# Full 48-scene skill-only live agent — completed on 4070

Date: 2026-12-02. One live `apply_recovery` per case on the 24-pair/48-scene
matched benchmark; observations/reacquisition use recorded deterministic inputs;
the agent, PydanticAI, SSH-free action subprocess, and MuJoCo all ran on
`webar4070` (4070). No local dependency after launch; no runtime guards.

## Result

| Metric | Skill-only full 48 |
|---|---:|
| First-action correct | **48/48** |
| Live placement completed | **45/48** |
| Matches recorded | **48/48** |
| Live body-zone | 28/48 |
| Errors / invalid | 0 / 0 |
| check / reacq / fallback / apply | 48 / 27 / 0 / 48 |
| Mean latency | 107.0 s |
| Tokens (input/output) | 389,242 / 48,610 |

Live failures (all correct actions, physical execution):

- 424 true_drift — REALIGN, failed placement
- 430 wrong_click — REPICK, failed placement
- 463 true_drift — REALIGN, failed placement

## Comparison

| Version | First action | Live placement | Matches recorded |
|---|---:|---:|---:|
| Raw full-48 (no skill, no guards) | 47/48 | 42/48 | 46/48 |
| Guarded full-48 (2 forced apply + 1 threshold guard) | 48/48 | 45/48 | 48/48 |
| **Skill-only full-48 (no guards)** | **48/48** | **45/48** | **48/48** |

The skill SOP eliminated the raw failures without runtime guards:

- explicit "call apply_recovery before final" fixed the 2 skipped applies;
- explicit "available & |offset| ≤ tolerance → REPICK; never override a usable
  reading with telemetry" fixed the 426 REALIGN error.

It matches the guarded result exactly; the 3 live failures are the known physical
execution failures, not decision errors.

## Caveats

- One live episode per case; no statistical claim.
- Observations and reacquisition are recorded deterministic inputs; only action
  execution is live.
- Skill is a soft guide; keep runtime guards as hard constraints for deployment
  (final apply guard, threshold guard, body stop/restore guard).
- 28/48 live body; body-zone is the protocol metric, not pure-body contact (see
  the pure-body negative result).
- The local partial runs (14/48 and 9/48) are archived for audit; this remote run
  is the primary complete skill-only result.

## Artifacts

- Local: `/tmp/webar_remote_agent/results/episodes.jsonl`, `summary.json`,
  `manifest.json`, `run.log`, `system_prompt.txt`
- Remote: `webar4070:/tmp/webar_remote_agent/skill_full48/`
- Skill: `/tmp/webar_skill_test/RECOVERY_AGENT_SKILL.md`
