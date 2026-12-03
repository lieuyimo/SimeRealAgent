# PydanticAI tool-calling agent on the live stepwise runner

Generated 2026-12-02T01:23:15Z.

Prototype: one live 12-attempt REALIGN episode per seed per run on remote webar4070, with a real PydanticAI tool loop. No statistical claim.

## Run summary

| seed | run | completed | body | first success | attempts | successes | failed stages | notes |
|---|---|---|---|---|---|---|---|---|
| 424 | baseline | False | False | None | 12 | 0/12 | {'grasp': 2, 'insert': 10} |  |
| 424 | deterministic_A | True | True | 6 | 6 | 5/12 | {'grasp': 2, 'insert': 5} |  |
| 424 | tool_agent | True | True | 5 | 5 | 2/8 | {'grasp': 2, 'insert': 4} | tools: impact_refine -> stop; run_trial=5; tool_errors=0; requests=22; tokens=334114/2520; stopped_early=True; stop_rejections=0; restore_rejections=0 |
| 463 | baseline | False | False | None | 12 | 0/12 | {'grasp': 2, 'insert': 9, 'transport': 1} |  |
| 463 | deterministic_A | True | False | 10 | 10 | 3/12 | {'grasp': 2, 'insert': 7} |  |
| 463 | tool_agent | True | True | 7 | 7 | 1/7 | {'grasp': 2, 'insert': 4} | tools: impact_refine -> stop; run_trial=4; tool_errors=0; requests=15; tokens=145020/1536; stopped_early=True; stop_rejections=0; restore_rejections=0 |

## Seed 424 tool calls

| # | tool | args | latency s | summary |
|---|---|---|---|---|
| 1 | state | {} | 0.166 | {"trial_index": 3, "attempts_remaining": 9, "last_failed_stage": "insert", "best_known_success_params": null, "placement_completed": false, "body_compliant": false, "current_trial_body_compliant": false, "first_body_success_trial": null, "c |
| 2 | diagnose | {} | 0.131 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=90.676N,lift_rise=210.206mm", "INSERT_DROP_BOUNCE:0.322mps"], "flags": {"barrier_contact": false, "transport_slip": true, "drop_bounce": true, "trans_end_slip_mm": 5. |
| 3 | impact_refine | {} | 0.136 | {"applied_bounds": {"insert_speed": [0.02, 0.12], "release_height": [0.002, 0.01]}, "current_bounds": {"grasp_height": [0.10635, 0.11035], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_place_ |
| 4 | run_trial | {} | 8.088 | {"trial_index": 4, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 4, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 5 | diagnose | {} | 0.132 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=90.675N,lift_rise=210.735mm"], "flags": {"barrier_contact": false, "transport_slip": true, "drop_bounce": false, "trans_end_slip_mm": 4.6, "trans_horiz_err_mm": 4.338 |
| 6 | set_bounds | {"params": {"grip_width": [0.018, 0.04]}} | 0.14 | {"applied_bounds": {"grip_width": [0.018, 0.04]}, "current_bounds": {"grasp_height": [0.10635, 0.11035], "approach_offset": [0.02, 0.16], "grip_width": [0.018, 0.04], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_sp |
| 7 | set_bounds | {"params": {"insert_speed": [0.02, 0.08]}} | 0.136 | {"applied_bounds": {"insert_speed": [0.02, 0.08]}, "current_bounds": {"grasp_height": [0.10635, 0.11035], "approach_offset": [0.02, 0.16], "grip_width": [0.018, 0.04], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_s |
| 8 | run_trial | {} | 7.293 | {"trial_index": 5, "success": true, "body_compliant_success": false, "failed_stage": null, "finished": false, "outcome_summary": {"n_trials": 5, "completed": true, "body_compliant_completed": false, "first_success_trial": 5, "first_body_suc |
| 9 | get_objective_state | {} | 0.138 | {"objective": "body_zone_completion", "body_compliant": false, "placement_completed": true, "first_placement_success_trial": 5, "first_body_success_trial": null, "attempts_used": 5, "attempts_remaining": 7, "budget_exhausted": false, "can_s |
| 10 | set_bounds | {"params": {"grasp_height": [0.10635, 0.14]}} | 0.135 | {"applied_bounds": {"grasp_height": [0.10635, 0.11035]}, "current_bounds": {"grasp_height": [0.10635, 0.11035], "approach_offset": [0.02, 0.16], "grip_width": [0.018, 0.04], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "in |
| 11 | trace | {} | 0.142 | {"n_trials": 5, "body_compliant": false, "body_compliant_success_trial": null, "placement_completed": true, "placement_success_trial": 5} |
| 12 | run_trial | {} | 8.1 | {"trial_index": 6, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 6, "completed": true, "body_compliant_completed": false, "first_success_trial": 5, "first_bod |
| 13 | diagnose | {} | 0.139 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=92.333N,lift_rise=177.847mm", "INSERT_DROP_BOUNCE:0.319mps"], "flags": {"barrier_contact": false, "transport_slip": false, "drop_bounce": true, "trans_end_slip_mm": 3 |
| 14 | set_bounds | {"params": {"grasp_height": [0.10635, 0.1095]}} | 0.162 | {"applied_bounds": {"grasp_height": [0.10635, 0.1095]}, "current_bounds": {"grasp_height": [0.10635, 0.1095], "approach_offset": [0.02, 0.16], "grip_width": [0.018, 0.04], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "inse |
| 15 | set_bounds | {"params": {"insert_speed": [0.03, 0.06]}} | 0.132 | {"applied_bounds": {"insert_speed": [0.03, 0.06]}, "current_bounds": {"grasp_height": [0.10635, 0.1095], "approach_offset": [0.02, 0.16], "grip_width": [0.018, 0.04], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_sp |
| 16 | run_trial | {} | 7.196 | {"trial_index": 7, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 7, "completed": true, "body_compliant_completed": false, "first_success_trial": 5, "first_bod |
| 17 | set_bounds | {"params": {"insert_speed": [0.035, 0.05]}} | 0.129 | {"applied_bounds": {"insert_speed": [0.035, 0.05]}, "current_bounds": {"grasp_height": [0.10635, 0.1095], "approach_offset": [0.02, 0.16], "grip_width": [0.018, 0.04], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_s |
| 18 | set_bounds | {"params": {"lift_speed": [0.05, 0.08]}} | 0.162 | {"applied_bounds": {"lift_speed": [0.05, 0.08]}, "current_bounds": {"grasp_height": [0.10635, 0.1095], "approach_offset": [0.02, 0.16], "grip_width": [0.018, 0.04], "lift_speed": [0.05, 0.08], "pre_place_height": [0.178, 0.218], "insert_spe |
| 19 | run_trial | {} | 7.469 | {"trial_index": 8, "success": true, "body_compliant_success": true, "failed_stage": null, "finished": false, "outcome_summary": {"n_trials": 8, "completed": true, "body_compliant_completed": true, "first_success_trial": 5, "first_body_succe |
| 20 | get_objective_state | {} | 0.131 | {"objective": "body_zone_completion", "body_compliant": true, "placement_completed": true, "first_placement_success_trial": 5, "first_body_success_trial": 8, "attempts_used": 8, "attempts_remaining": 4, "budget_exhausted": false, "can_stop" |
| 21 | stop | {} | 0.222 | {"stopped": true, "finished": true, "stop_rejected": null, "reason": null, "objective_state": null, "outcome_summary": {"n_trials": 8, "completed": true, "body_compliant_completed": true, "first_success_trial": 5, "first_body_success_trial" |

- Tool counts: {'state': 1, 'diagnose': 3, 'impact_refine': 1, 'run_trial': 5, 'set_bounds': 7, 'get_objective_state': 2, 'trace': 1, 'stop': 1}; errors: 0; max_turns_exceeded: False; agent_finished: True; agent_stopped: True.
- Usage: {'input_tokens': 334114, 'output_tokens': 2520, 'requests': 22}; turn latency: 159.81 s; tool latency: 40.48 s; wall: 161.23 s.
- Deterministic A full trace identical: False (diffs 32); shared prefix identical: False over 8 trials (prefix diffs 31); outcome matches: False; stopped before budget: True.
- Body-zone objective: body=True first_body_success=8 stop_rejections=0 restore_rejections=0 final_objective_state={"objective": "body_zone_completion", "body_compliant": true, "placement_completed": true, "first_placement_success_trial": 5, "first_body_success_trial": 8, "last_trial_body_compliant": true, "best_placement_success": {"trial": 5, "params": {"grasp_height": 0.109028, "approach_offset": 0.090037, "g.
- Deterministic A components: completion_match=True body_match=True first_body_match=True first_success_match=False.
- First trace differences: [{"trial": 5, "field": "success", "deterministic_A": false, "tool_agent": true}, {"trial": 5, "field": "failed_stage", "deterministic_A": "insert", "tool_agent": null}, {"trial": 5, "field": "physical_cues", "deterministic_A": ["SOLID_GRASP_AND_LIFT:grip_N=90.91N,lift_rise=183.281mm", "INSERT_DROP_BOUNCE:0.309mps"], "tool_agent": ["SOLID_GRASP_AND_LIFT:grip_N=92.136N,lift_rise=183.572mm", "INSERT_DROP_BOUNCE:0.258mps"]}, {"trial": 5, "field": "param:grip_width", "deterministic_A": 0.01981, "tool_agent": 0.021994}, {"trial": 5, "field": "param:insert_speed", "deterministic_A": 0.06328, "tool_agent": 0.045965}]

## Seed 463 tool calls

| # | tool | args | latency s | summary |
|---|---|---|---|---|
| 1 | state | {} | 0.14 | {"trial_index": 3, "attempts_remaining": 9, "last_failed_stage": "insert", "best_known_success_params": null, "placement_completed": false, "body_compliant": false, "current_trial_body_compliant": false, "first_body_success_trial": null, "c |
| 2 | diagnose | {} | 0.134 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=91.002N,lift_rise=199.102mm", "TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=359.042N,trans_slip=13.04mm,trans_herr=12.55mm"], "flags": {"barrier_contact": false, "tran |
| 3 | impact_refine | {} | 0.138 | {"applied_bounds": {"insert_speed": [0.02, 0.12], "release_height": [0.002, 0.01]}, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_plac |
| 4 | set_bounds | {"params": {"grip_width": [0.012, 0.03]}} | 0.13 | {"applied_bounds": {"grip_width": [0.012, 0.03]}, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.03], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_ |
| 5 | run_trial | {} | 7.883 | {"trial_index": 4, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 4, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 6 | diagnose | {} | 0.151 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=89.104N,lift_rise=206.026mm", "INSERT_DROP_BOUNCE:0.311mps"], "flags": {"barrier_contact": false, "transport_slip": false, "drop_bounce": true, "trans_end_slip_mm": 4 |
| 7 | set_bounds | {"params": {"insert_speed": [0.02, 0.06]}} | 0.156 | {"applied_bounds": {"insert_speed": [0.02, 0.06]}, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.03], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert |
| 8 | run_trial | {} | 9.413 | {"trial_index": 5, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 5, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 9 | set_bounds | {"params": {"grip_width": [0.018, 0.025]}} | 0.141 | {"applied_bounds": {"grip_width": [0.018, 0.025]}, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.018, 0.025], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "inser |
| 10 | run_trial | {} | 7.822 | {"trial_index": 6, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 6, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 11 | set_bounds | {"params": {"insert_speed": [0.02, 0.035]}} | 0.179 | {"applied_bounds": {"insert_speed": [0.02, 0.035]}, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.018, 0.025], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "inse |
| 12 | run_trial | {} | 8.234 | {"trial_index": 7, "success": true, "body_compliant_success": true, "failed_stage": null, "finished": false, "outcome_summary": {"n_trials": 7, "completed": true, "body_compliant_completed": true, "first_success_trial": 7, "first_body_succe |
| 13 | get_objective_state | {} | 0.13 | {"objective": "body_zone_completion", "body_compliant": true, "placement_completed": true, "first_placement_success_trial": 7, "first_body_success_trial": 7, "attempts_used": 7, "attempts_remaining": 5, "budget_exhausted": false, "can_stop" |
| 14 | stop | {} | 0.222 | {"stopped": true, "finished": true, "stop_rejected": null, "reason": null, "objective_state": null, "outcome_summary": {"n_trials": 7, "completed": true, "body_compliant_completed": true, "first_success_trial": 7, "first_body_success_trial" |

- Tool counts: {'state': 1, 'diagnose': 2, 'impact_refine': 1, 'set_bounds': 4, 'run_trial': 4, 'get_objective_state': 1, 'stop': 1}; errors: 0; max_turns_exceeded: False; agent_finished: True; agent_stopped: True.
- Usage: {'input_tokens': 145020, 'output_tokens': 1536, 'requests': 15}; turn latency: 109.72 s; tool latency: 34.87 s; wall: 111.71 s.
- Deterministic A full trace identical: False (diffs 36); shared prefix identical: False over 7 trials (prefix diffs 35); outcome matches: False; stopped before budget: True.
- Body-zone objective: body=True first_body_success=7 stop_rejections=0 restore_rejections=0 final_objective_state={"objective": "body_zone_completion", "body_compliant": true, "placement_completed": true, "first_placement_success_trial": 7, "first_body_success_trial": 7, "last_trial_body_compliant": true, "best_placement_success": {"trial": 7, "params": {"grasp_height": 0.106964, "approach_offset": 0.062842, "g.
- Deterministic A components: completion_match=True body_match=False first_body_match=False first_success_match=False.
- First trace differences: [{"trial": 4, "field": "physical_cues", "deterministic_A": ["SOLID_GRASP_AND_LIFT:grip_N=90.656N,lift_rise=202.529mm", "TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=135.536N,trans_slip=7.207mm,trans_herr=6.659mm"], "tool_agent": ["SOLID_GRASP_AND_LIFT:grip_N=89.104N,lift_rise=206.026mm", "INSERT_DROP_BOUNCE:0.311mps"]}, {"trial": 4, "field": "param:grasp_height", "deterministic_A": 0.10879, "tool_agent": 0.108009}, {"trial": 4, "field": "param:approach_offset", "deterministic_A": 0.09179, "tool_agent": 0.102187}, {"trial": 4, "field": "param:grip_width", "deterministic_A": 0.02054, "tool_agent": 0.02181}, {"trial": 4, "field": "param:lift_speed", "deterministic_A": 0.10669, "tool_agent": 0.066602}]

