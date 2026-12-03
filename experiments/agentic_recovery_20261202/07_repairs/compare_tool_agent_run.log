# PydanticAI tool-calling agent on the live stepwise runner

Generated 2026-12-02T00:55:17Z.

Prototype: one live 12-attempt REALIGN episode per seed per run on remote webar4070, with a real PydanticAI tool loop. No statistical claim.

## Run summary

| seed | run | completed | body | first success | attempts | successes | failed stages | notes |
|---|---|---|---|---|---|---|---|---|
| 424 | baseline | False | False | None | 12 | 0/12 | {'grasp': 2, 'insert': 10} |  |
| 424 | deterministic_A | True | True | 6 | 6 | 5/12 | {'grasp': 2, 'insert': 5} |  |
| 424 | tool_agent | True | False | 6 | 6 | 1/6 | {'grasp': 2, 'insert': 3} | tools: impact_refine -> impact_refine -> impact_refine -> stop; run_trial=3; tool_errors=0; requests=12; tokens=90014/443; stopped_early=True |
| 463 | baseline | False | False | None | 12 | 0/12 | {'grasp': 2, 'insert': 9, 'transport': 1} |  |
| 463 | deterministic_A | True | False | 10 | 10 | 3/12 | {'grasp': 2, 'insert': 7} |  |
| 463 | tool_agent | True | False | 10 | 10 | 1/10 | {'grasp': 2, 'insert': 7} | tools: impact_refine -> impact_refine -> impact_refine -> impact_refine -> impact_refine -> impact_refine -> impact_refine -> stop; run_trial=7; tool_errors=0; requests=24; tokens=367658/667; stopped_early=True |

## Seed 424 tool calls

| # | tool | args | latency s | summary |
|---|---|---|---|---|
| 1 | state | {} | 0.151 | {"trial_index": 3, "attempts_remaining": 9, "last_failed_stage": "insert", "best_known_success_params": null, "finished": false} |
| 2 | diagnose | {} | 0.17 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=90.676N,lift_rise=210.206mm", "INSERT_DROP_BOUNCE:0.322mps"], "flags": {"barrier_contact": false, "transport_slip": true, "drop_bounce": true, "trans_end_slip_mm": 5. |
| 3 | impact_refine | {} | 0.176 | {"applied_bounds": {"insert_speed": [0.02, 0.12], "release_height": [0.002, 0.01]}, "current_bounds": {"grasp_height": [0.10635, 0.11035], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_place_ |
| 4 | run_trial | {} | 8.814 | {"trial_index": 4, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 4, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 5 | diagnose | {} | 0.208 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=90.675N,lift_rise=210.735mm"], "flags": {"barrier_contact": false, "transport_slip": true, "drop_bounce": false, "trans_end_slip_mm": 4.6, "trans_horiz_err_mm": 4.338 |
| 6 | impact_refine | {} | 0.135 | {"applied_bounds": null, "current_bounds": {"grasp_height": [0.10635, 0.11035], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_speed": [0.02, 0.12], "rel |
| 7 | run_trial | {} | 7.685 | {"trial_index": 5, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 5, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 8 | diagnose | {} | 0.151 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=90.91N,lift_rise=183.281mm", "INSERT_DROP_BOUNCE:0.309mps"], "flags": {"barrier_contact": false, "transport_slip": true, "drop_bounce": true, "trans_end_slip_mm": 4.7 |
| 9 | impact_refine | {} | 0.139 | {"applied_bounds": null, "current_bounds": {"grasp_height": [0.10635, 0.11035], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_speed": [0.02, 0.12], "rel |
| 10 | run_trial | {} | 7.932 | {"trial_index": 6, "success": true, "body_compliant_success": false, "failed_stage": null, "finished": false, "outcome_summary": {"n_trials": 6, "completed": true, "body_compliant_completed": false, "first_success_trial": 6, "first_body_suc |
| 11 | stop | {} | 0.229 | {"stopped": true, "finished": true, "outcome_summary": {"n_trials": 6, "completed": true, "body_compliant_completed": false, "first_success_trial": 6, "first_body_success_trial": null, "n_success_trials": 1, "n_body_success_trials": 0, "sto |

- Tool counts: {'state': 1, 'diagnose': 3, 'impact_refine': 3, 'run_trial': 3, 'stop': 1}; errors: 0; max_turns_exceeded: False; agent_finished: True; agent_stopped: True.
- Usage: {'input_tokens': 90014, 'output_tokens': 443, 'requests': 12}; turn latency: 59.94 s; tool latency: 25.79 s; wall: 61.42 s.
- Deterministic A full trace identical: False (diffs 1); shared prefix identical: True over 6 trials (prefix diffs 0); outcome matches: False; stopped before budget: True.
- First trace differences: [{"trial": null, "field": "n_trials", "deterministic_A": 12, "tool_agent": 6}]

## Seed 463 tool calls

| # | tool | args | latency s | summary |
|---|---|---|---|---|
| 1 | state | {} | 0.196 | {"trial_index": 3, "attempts_remaining": 9, "last_failed_stage": "insert", "best_known_success_params": null, "finished": false} |
| 2 | diagnose | {} | 0.15 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=91.002N,lift_rise=199.102mm", "TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=359.042N,trans_slip=13.04mm,trans_herr=12.55mm"], "flags": {"barrier_contact": false, "tran |
| 3 | impact_refine | {} | 0.143 | {"applied_bounds": {"insert_speed": [0.02, 0.12], "release_height": [0.002, 0.01]}, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_plac |
| 4 | run_trial | {} | 8.461 | {"trial_index": 4, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 4, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 5 | diagnose | {} | 0.214 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=90.656N,lift_rise=202.529mm", "TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=135.536N,trans_slip=7.207mm,trans_herr=6.659mm"], "flags": {"barrier_contact": false, "tran |
| 6 | impact_refine | {} | 0.186 | {"applied_bounds": null, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_speed": [0.02, 0.12], "r |
| 7 | run_trial | {} | 8.991 | {"trial_index": 5, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 5, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 8 | diagnose | {} | 0.164 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=90.086N,lift_rise=218.222mm", "TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=39.365N,trans_slip=6.247mm,trans_herr=5.552mm", "INSERT_DROP_BOUNCE:0.433mps"], "flags": {" |
| 9 | impact_refine | {} | 0.169 | {"applied_bounds": null, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_speed": [0.02, 0.12], "r |
| 10 | run_trial | {} | 8.395 | {"trial_index": 6, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 6, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 11 | diagnose | {} | 0.156 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=90.573N,lift_rise=182.065mm", "TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=64.671N,trans_slip=6.316mm,trans_herr=4.585mm", "INSERT_DROP_BOUNCE:0.548mps"], "flags": {" |
| 12 | impact_refine | {} | 0.143 | {"applied_bounds": null, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_speed": [0.02, 0.12], "r |
| 13 | run_trial | {} | 9.1 | {"trial_index": 7, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 7, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 14 | diagnose | {} | 0.185 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=93.506N,lift_rise=214.879mm", "TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=15.68N,trans_slip=6.465mm,trans_herr=6.061mm", "INSERT_DROP_BOUNCE:0.725mps"], "flags": {"b |
| 15 | impact_refine | {} | 0.181 | {"applied_bounds": null, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_speed": [0.02, 0.12], "r |
| 16 | run_trial | {} | 8.217 | {"trial_index": 8, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 8, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 17 | diagnose | {} | 0.22 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=90.935N,lift_rise=198.942mm", "TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=99.934N,trans_slip=6.285mm,trans_herr=4.85mm", "INSERT_DROP_BOUNCE:0.528mps"], "flags": {"b |
| 18 | impact_refine | {} | 0.17 | {"applied_bounds": null, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_speed": [0.02, 0.12], "r |
| 19 | run_trial | {} | 8.419 | {"trial_index": 9, "success": false, "body_compliant_success": false, "failed_stage": "insert", "finished": false, "outcome_summary": {"n_trials": 9, "completed": false, "body_compliant_completed": false, "first_success_trial": null, "first |
| 20 | diagnose | {} | 0.141 | {"failed_stage": "insert", "physical_cues": ["SOLID_GRASP_AND_LIFT:grip_N=97.651N,lift_rise=207.345mm", "TRANSPORT_SHEAR_SLIP_BEFORE_INSERT:trans_gt=152.67N,trans_slip=8.839mm,trans_herr=7.519mm"], "flags": {"barrier_contact": false, "trans |
| 21 | impact_refine | {} | 0.144 | {"applied_bounds": null, "current_bounds": {"grasp_height": [0.106178, 0.110178], "approach_offset": [0.02, 0.16], "grip_width": [0.012, 0.055], "lift_speed": [0.05, 0.6], "pre_place_height": [0.178, 0.218], "insert_speed": [0.02, 0.12], "r |
| 22 | run_trial | {} | 8.966 | {"trial_index": 10, "success": true, "body_compliant_success": false, "failed_stage": null, "finished": false, "outcome_summary": {"n_trials": 10, "completed": true, "body_compliant_completed": false, "first_success_trial": 10, "first_body_ |
| 23 | stop | {} | 0.235 | {"stopped": true, "finished": true, "outcome_summary": {"n_trials": 10, "completed": true, "body_compliant_completed": false, "first_success_trial": 10, "first_body_success_trial": null, "n_success_trials": 1, "n_body_success_trials": 0, "s |

- Tool counts: {'state': 1, 'diagnose': 7, 'impact_refine': 7, 'run_trial': 7, 'stop': 1}; errors: 0; max_turns_exceeded: False; agent_finished: True; agent_stopped: True.
- Usage: {'input_tokens': 367658, 'output_tokens': 667, 'requests': 24}; turn latency: 136.9 s; tool latency: 63.35 s; wall: 138.34 s.
- Deterministic A full trace identical: False (diffs 1); shared prefix identical: True over 10 trials (prefix diffs 0); outcome matches: True; stopped before budget: True.
- First trace differences: [{"trial": null, "field": "n_trials", "deterministic_A": 12, "tool_agent": 10}]

