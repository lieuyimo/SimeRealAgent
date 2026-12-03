# WebAR recovery agent experiments — master record

Status: 2026-12-02. **All planned agent experiments, physical-repair prototypes,
the body-aware PydanticAI tool-agent rerun, the full 48-scene live tool loop,
the skill-guided 3-case test, and the remote full 48 skill-only run are complete.** Raw records remain
in their original run directories. This is an experiment-record index, not the
manuscript; the repo was not modified.

## Completed experiments

| # | Experiment | Key result | Records |
|---|---|---|---|
| 1 | 5-case PydanticAI spike | advisory 5/5; binding 4/5; native tool calling works | `/tmp/webar_agent_spike/SPIKE_REPORT.md` |
| 2 | Constrained 48-scene replay (4 tools) | 38/48 first action, 35/48 placement; exactly = rule | `/tmp/webar_agent_spike/REPLAY48_REPORT.md` |
| 3 | Free-agent 12-scene pilot (8 tools) | 12/12 first action, 11/12 placement; +3 over rule | `/tmp/webar_agent_spike/FREE12_REPORT.md` |
| 4 | Free-agent 48-scene offline eval | 48/48 first action, 45/48 placement; +10 over rule | `/tmp/webar_agent_spike/FREE48_REPORT.md` |
| 5 | Live MuJoCo counterfactual rerun (11 pairs) | 44/44 outcomes, 11/11 hashes match | `/tmp/webar_live12/LIVE12_REPORT.md` |
| 6 | Live tool loop, 12 scenes | 12/12 action, 10/12 live placement (2 physical controls), 12/12 matches recorded | `/tmp/webar_live_agent_loop/LIVE_AGENT_LOOP_REPORT.md` |
| 7 | No-WM observation ablation (12) | identical 12/12, 11/12; −14.6% tokens | `/tmp/webar_agent_ablations/no_wm/REPORT_no_wm.md` |
| 8 | Minimal-tools ablation (12) | 11/12 action, 10/12 placement; −1 did not replicate; tokens −38.2% | `/tmp/webar_agent_ablations/minimal/REPORT_minimal.md` |
| 9 | Binding recommended_action ablation (12) | 11/12 action, 10/12 placement; inherits 424 WC false positive | `/tmp/webar_agent_ablations/binding/REPORT.md` |
| 10 | No-check / reacq-only ablation (12) | 12/12 action, 11/12 placement; check 0, reacq 12 | `/tmp/webar_agent_ablations/no_check/REPORT.md` |
| 11 | compile_instruction + rank/propose tools | 3/3 compiles correct; WM rank-1 reproduces benchmark t=1 | `/tmp/webar_full_tools/compile_rank/REPORT_compile_rank.md` |
| 12 | run_rollout / bounds / trust / ask_human / stop | live rollout success local + remote; bounds/trust validation; simulated human; stop | `/tmp/webar_full_tools/runtime/REPORT_runtime_tools.md` |
| 13 | Full-tool PydanticAI smoke | 16 tools registered; 13 exercised, all pass; one live rollout success | `/tmp/webar_full_tools/full_agent/REPORT_full_tool_smoke.md` |
| 14 | Deterministic insertion-repair (424/463 TD) | baseline 0/12 both; repair completed both: 424 first 6, body true; 463 first 10, body false | `/tmp/webar_repair/REPORT_repair_full.md` |
| 15 | LLM-in-the-loop insertion repair (424/463 TD) | both completed; 424 trial-identical to deterministic A; 463 one cue-driven transport choice | `/tmp/webar_repair/llm_loop/REPORT_llm_loop_full.md` |
| 16 | 463 body/slip policy C + 430 WC REPICK policy B | 463 placement true, official body true, first 5, 7/12; 430 placement true, official body true at first success, first 6, 4/12; pure-body false | `/tmp/webar_repair/slip_430/REPORT_slip_430_full.md` |
| 17 | PydanticAI tool-calling repair loop (424/463 TD) | stepwise runner PASS; both placement complete; 424 body false due early stop; 463 body false; 0 tool errors | `/tmp/webar_repair/tool_agent/REPORT_tool_agent_full.md` |
| 18 | Pure-body feasibility (relaxed window) | negative: 0/12 both; 0.068–0.082 m is inside the cryo-collar; needs new action/scene/gripper | `/tmp/webar_repair/pure_body/REPORT_pure_body_full.md` |
| 19 | **Body-aware stop PydanticAI tool agent (424/463 TD)** | **both body-zone compliant: 424 first body 8; 463 first body 7 (better than deterministic A body false at 10); 0 tool errors; restore_best lockout preserved** | `/tmp/webar_repair/tool_agent_body/REPORT_tool_agent_body_full.md` |
| 20 | **Full 48-scene live agent loop** | raw: 47/48 action, 42/48 live, 46/48 match (2 skipped apply, 1 threshold error); guarded: **48/48 action, 45/48 live, 48/48 match**; 3 physical failures remain | `/tmp/webar_live_agent_full48/FULL48_LIVE_REPORT.md` |
| 21 | **Skill-guided flow test (3 failure cases)** | skill-only **3/3 action, 3/3 live, 3/3 match**; explicit apply-before-final and threshold SOP fixed the 2 skipped applies and 426 REALIGN error; n=3 selected, guards still recommended | `/tmp/webar_skill_test/SKILL_TEST_REPORT.md` |
| 22 | Local full 48 skill-only restart (partial) | killed by low-memory protection at 9/48; 9/9 completed were correct/match; kept for audit; remote run supersedes it | `/tmp/webar_skill_test/skill_full48_restart/` (old partial: `/tmp/webar_skill_test/skill_full48/`) |
| 23 | **Full 48 skill-only live agent on 4070 (remote)** | **48/48 action, 45/48 live, 48/48 match, 0 errors/invalid; 3 physical failures; matches guarded full-48 without runtime guards** | `/tmp/webar_remote_agent/results/FULL48_SKILL_ONLY_REPORT.md` |


## Final records

- Consolidated summary: `/tmp/webar_agent_experiments/FINAL_REPORT.md`
- Raw JSONL, summaries, manifests, traces and reports remain in the directories above.
- Remote live action records: `/tmp/webar_live_agent_loop/remote_actions/`.
- Repair records: `/tmp/webar_repair/`, `llm_loop/`, `slip_430/`, `tool_agent/`, `tool_agent_body/`, `pure_body/`.
- Temporary Qwen keys removed after runs; re-copy from the remote host if needed.

## Not covered

- Pure-body contact for 463/430: relaxed window blocked by the cryo-collar; requires new action/scene/gripper (disable/raise collar). The 424/463 body-zone results are the **protocol body-zone metric**, not pure-body contact.
- Full-tool agent on a held-out 12-scene subset (only a 1-scene integration smoke).
- Raw full-48 agent tool-use reliability: 2 skipped `apply_recovery` and 1 threshold override; runtime guards fix them, raw rate 47/48 action, 42/48 live, 46/48 match.
- Full 48 skill-only is complete on 4070; local partial runs are archived. Keep skill + runtime guards for deployment.
- Real human study / IRB and physical tabletop calibration (external; not fabricated).
- Manuscript update/organization (deliberately deferred; repo untouched).
