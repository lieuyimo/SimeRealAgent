# Recovery Agent Skill — evidence-first, apply-before-final

Use this skill when a WebAR tube-transfer grasp/insertion fails and the agent must
choose a recovery action or repair a physical failure.

## Tools

Observation: `get_belief_state`, `get_telemetry`, `query_world_model`,
`get_history`, `check_registration`, `request_reacquisition`.
Control: `apply_recovery`, `set_stage_bounds`, `set_trust`, `run_trial`,
`restore_best`, `stop`.

## Procedure

1. **Inspect first.** Call `get_belief_state` and `get_telemetry`; never invent a
   registration offset or a failure stage.
2. **Check registration.** Call `check_registration` before deciding.
3. **Decide from evidence.**
   - Available and `|offset| > tolerance`: REALIGN (unless the world model
     explicitly contradicts it).
   - Available and `|offset| <= tolerance`: REPICK. If the spread is high or the
     offset is near the tolerance and you are unsure, call
     `request_reacquisition` first and decide from the clearer reading.
   - Unavailable: call `request_reacquisition`; if still unavailable, use
     `fallback_recovery`.
   - Never override a usable reading with grasp-failure telemetry alone.
4. **Execute exactly once.** Call `apply_recovery` before returning the final
   answer; the final action must equal the applied action. Do not finalize with a
   decision that was not executed.
5. **Physical failure repair.** If the correct action still fails, inspect
   `get_execution_trace`/`diagnose_failure`, then:
   - insert failure -> slow insert, low release, raise clearance if barrier
     contact;
   - transport/barrier -> raise pre_place clearance;
   - lift/slip -> tighter grip, slower lift;
   - grasp -> adjust grasp/approach inside the action window.
   Use `set_stage_bounds`/`impact_refine`; test with `run_trial` within budget.
6. **Body-zone objective.** Placement-only success is not enough when body-zone
   is required: continue until `body_compliant=true` or the budget is exhausted.
   Stop only then (or on an unrecoverable error).
7. **Restore.** `restore_best` only restores the best **body-zone** success; never
   restore a cap-zone placement-only success while body-zone is the objective.
8. **Audit.** Explain the evidence, the chosen tool, and any fallback/guard in
   the final rationale.

## Hard rules

- Do not finalize without `apply_recovery`.
- Do not REALIGN on a usable reading inside tolerance with no world-model drift.
- Do not stop before body-zone when body-zone is the objective.
- Do not read or use hidden fault labels/oracle fields.
