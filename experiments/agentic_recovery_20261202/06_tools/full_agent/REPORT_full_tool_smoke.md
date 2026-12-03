# Full-tool PydanticAI agent smoke

Date: 2026-12-01T17:45:54.174+00:00. Scope: one scene / one candidate / one live rollout.

**Overall status:** PASS

## What was called

Called (13): `get_belief_state`, `get_telemetry`, `query_world_model`, `get_history`, `check_registration`, `request_reacquisition`, `compile_instruction`, `propose_candidates`, `set_trust`, `ask_human`, `run_rollout`, `apply_recovery`, `stop`

Not called (3): `fallback_recovery`, `rank_candidates`, `set_stage_bounds`

Call order: `get_belief_state` -> `query_world_model` -> `get_telemetry` -> `get_history` -> `check_registration` -> `request_reacquisition` -> `compile_instruction` -> `propose_candidates` -> `set_trust` -> `ask_human` -> `run_rollout` -> `apply_recovery` -> `stop`

## Pass/fail per tool

| Tool | Called | Calls | Pass | Latency (ms) | Tokens | Note |
|---|---:|---:|---|---:|---|---|
| `get_belief_state` | True | 1 | PASS | 0.41 |  |  |
| `get_telemetry` | True | 1 | PASS | 2.0 |  |  |
| `query_world_model` | True | 1 | PASS | 0.46 |  |  |
| `get_history` | True | 1 | PASS | 1.36 |  |  |
| `check_registration` | True | 1 | PASS | 0.15 |  |  |
| `request_reacquisition` | True | 1 | PASS | 0.15 |  |  |
| `fallback_recovery` | False | 0 | NOT_CALLED |  |  |  |
| `compile_instruction` | True | 1 | PASS | 13015.57 | 1101/559 |  |
| `propose_candidates` | True | 1 | PASS | 765.45 | 1101/559 |  |
| `rank_candidates` | False | 0 | NOT_CALLED |  |  |  |
| `set_stage_bounds` | False | 0 | NOT_CALLED |  |  |  |
| `set_trust` | True | 1 | PASS | 1.11 |  |  |
| `ask_human` | True | 1 | PASS | 1.82 |  | simulated=True, human_study=False |
| `run_rollout` | True | 1 | PASS (live_mujoco) | 40504.12 |  | PASS (live_mujoco) |
| `apply_recovery` | True | 1 | PASS | 0.18 |  | correct=True (oracle=REPICK) |
| `stop` | True | 1 | PASS | 0.81 |  |  |

## Language compile

- Utterance: 'The tube is wet and slippery and the first two grasps failed. Grip the barrel firmly near 0.11 m, lift slowly, and keep clear of the divider while carrying it across.'
- Parsed hints: 3
- Trust map: `{"grasp": 0.25, "insert": 0.95, "lift": 0.25, "transport": 0.85}`
- Fallback status: `{"api_error_count": 0, "call_succeeded": true, "downgraded": false, "fallback_count": 0, "fallback_reason": "", "used_fallback": false}`
- Tokens: `{"completion_tokens": 559, "prompt_tokens": 1101, "total_tokens": 1660}`
- Wall time: 12809.26 ms

## World-model proposal

- Tool: `propose_candidates`
- Scene: `{"feature_dim": 20, "held_out_benchmark_seed": true, "provenance_kind": "logged_benchmark_episode", "scene_seed": 300}`
- Ranker consistency: `{"max_abs_score_delta": 0.0, "recomputed_scores_non_increasing": true, "returned_predictions_match_full_pool_batch": true, "score_formula": "_rank_candidates_trust_weighted branch has_feasible=False recomputed verbatim", "top_k_unit_vectors_match_recomputed_top_k": true}`

| Rank | Params | Score | Joint pass prob |
|---:|---|---:|---:|
| 1 | `{"approach_offset": 0.056225, "grasp_height": 0.111784, "grip_width": 0.01775, "insert_speed": 0.083194, "lift_speed": 0.090546, "pre_place_height": 0.201004, "release_height": 0.002414}` | 0.11423567 | 0.575174 |
| 2 | `{"approach_offset": 0.059224, "grasp_height": 0.110406, "grip_width": 0.013898, "insert_speed": 0.214066, "lift_speed": 0.077678, "pre_place_height": 0.191635, "release_height": 0.007523}` | 0.10001775 | 0.327025 |
| 3 | `{"approach_offset": 0.065732, "grasp_height": 0.108743, "grip_width": 0.015249, "insert_speed": 0.152166, "lift_speed": 0.077186, "pre_place_height": 0.190071, "release_height": 0.006722}` | 0.09300946 | 0.392541 |

## Live rollout

```json
{
  "collided": false,
  "dropped": false,
  "effective_bounds": {
    "approach_offset": [
      0.02,
      0.16
    ],
    "grasp_height": [
      0.02,
      0.14
    ],
    "grip_width": [
      0.012,
      0.055
    ],
    "insert_speed": [
      0.02,
      0.45
    ],
    "lift_speed": [
      0.05,
      0.6
    ],
    "pre_place_height": [
      0.03,
      0.22
    ],
    "release_height": [
      0.002,
      0.05
    ]
  },
  "exec_time_sec": 13.214000000001082,
  "executed_stages": [
    "grasp",
    "lift",
    "transport",
    "insert"
  ],
  "failed_stage": null,
  "live": true,
  "max_tilt_rad": 0.00639853326908469,
  "objective_score": 0.5718003591765589,
  "ok": true,
  "params": {
    "approach_offset": 0.056225,
    "grasp_height": 0.111784,
    "grip_width": 0.01775,
    "insert_speed": 0.083194,
    "lift_speed": 0.090546,
    "pre_place_height": 0.201004,
    "release_height": 0.002414
  },
  "pos_error_m": 0.0006754093646352081,
  "requested_source": "local",
  "runtime_error": null,
  "seed": 0,
  "sim_ms": 32227.12172998581,
  "simulated": false,
  "source": "live_mujoco",
  "success": true,
  "trace_path": "/tmp/webar_full_tools/full_agent/runtime_state/run_20261201T174139Z_19e75d/run_rollout_trace.json",
  "variant": "nominal",
  "wall_ms": 40497.482
}
```

## Observation, recovery and simulated human

- Observation case: `obs_453_wrong_click` (seed 453, wrong_click, stratum occluded).
- Recorded oracle: `REPICK`; deterministic rule: `REALIGN`.
- apply_recovery: `{"body_compliant": true, "correct_action": true, "executed_action": "REPICK", "new_physical_execution": false, "oracle_action": "REPICK", "placement_success": true, "recorded_counterfactual": true}`
- ask_human (SIMULATED): question='The tube is wet and slippery and the two recorded trials ended in air-grasps. Rank-1 candidate would grip at ~0.112 m with a gripper opening of ~17.8 mm (near the top of the 12-18 mm hint band) and lift at ~0.09 m/s. Is that grip tightness acceptable for the wet tube, or should I expect slippage and treat a failed grasp as a wrong-target (re-pick) rather than a registration issue?'; answer='Use a tighter grip near 0.015-0.018 m; the 50 mL tube can be slick and cap contact is unreliable.'; rule='grip_tightness'; confidence=0.82.

## Token and latency accounting

- Agent usage: `{"input_tokens": 100939, "output_tokens": 8099, "requests": 10, "total_tokens": 109038}`
- External compile/propose tokens: `{"completion_tokens": 1118, "prompt_tokens": 2202, "total_tokens": 3320}`
- Episode wall time: 254.5 s

## Final structured output

```json
{
  "candidate_params": {
    "approach_offset": 0.056225,
    "grasp_height": 0.111784,
    "grip_width": 0.01775,
    "insert_speed": 0.083194,
    "lift_speed": 0.090546,
    "pre_place_height": 0.201004,
    "release_height": 0.002414
  },
  "candidate_rank": 1,
  "failed_stage": null,
  "recovery_action": "REPICK",
  "rollout_success": true,
  "scene": "Runtime live scene seed 0 (nominal variant); WM proposal from logged held-out benchmark scene seed 300; observation/recovery from matched recorded case obs_453_wrong_click (seed 453, cause wrong_click).",
  "simulated_human_used": true,
  "stopped": true,
  "summary": "Observation showed a grasp-stage bottleneck with NO_GRIP_CONTACT_AIR_GRASP cues on both recorded trials and no WM drift or bad-suggestion flags; the initial registration check was unavailable (only 1 marker), so the single allowed clear-marker reacquisition replay returned a -0.287 mm vertical offset, within the 6.0 mm tolerance, so fallback was not needed. The operator utterance was compiled once (no fallback), producing hints near 0.11 m grasp, slow lift, and high divider clearance, and propose_candidates on WM scene 300 reused that bundle to rank 3 candidates; rank 1 was executed after setting grasp-stage WM trust to 0.25 and after the scripted (simulated, not human) operator confirmed a tight 0.015-0.018 m grip band. The live MuJoCo rollout (seed 0, nominal, local) succeeded on all four stages with no drop or collision (pos error 0.68 mm; grasp margin 0.984). Because registration was within tolerance and the recorded failure cause was a wrong click target, the single recovery was REPICK, which matched the recorded oracle action (placement_success=true, recorded counterfactual replay), and the loop was then stopped.",
  "used_check": true,
  "used_fallback": false,
  "used_reacquisition": true
}
```

## Integration gaps and limitations

- Observation case obs_453_wrong_click (seed 453, wrong_click) is a recorded matched-observation case, not runtime scene seed 0. get_belief_state/check_registration/request_reacquisition/apply_recovery replay recorded measurements and recorded counterfactual outcomes; they are not new physical measurements at the runtime scene.
- The WM proposal scene seed is 300 (logged held-out benchmark scene), while run_rollout uses runtime seed 0. The executed candidate is a world-model proposal, not a physics-validated optimum for the runtime scene.
- ask_human is a deterministic scripted simulator. Its answer is labeled SIMULATED and must not be reported as human-participant or HRI data.
- One scene, one candidate and one live rollout: this is an integration smoke, not a sweep and not a statistical result.
- compile_instruction/propose_candidates/rank_candidates run in the AutoBio venv through a JSON-file subprocess bridge. Their tokens/latency are per external call; agent token usage is the PydanticAI episode total.
- Runtime state (effective bounds, trust, stopped flag) is in-process for this episode only; invoking runtime_tools.py separately would start fresh state.
- ask_human policy rule='grip_tightness', confidence=0.82; simulated=True, human_study=False.

## Artifacts and SHA-256

- `full_agent.py`: `a11d6bc8344775e6b32826fc5914988911f48faa327b192980e589d8be49a3f4`
- `observation_tools.py`: `b64ec0245e6d9d4e177f41041af836751e4c503534983e8b9d2b117680cb7621`
- `compile_rank_bridge.py`: `cc25109b3c6da0da5b490f2bf8cff709277df1a3c250387419ca9aad32629a92`
- `runtime_tools.py`: `71ea3fb9f53b221e298697e6aaee6a9d244083f63d8ea606046ef5c257cc7ed6`
- `rollout_worker.py`: `016ef9ec9d8b9478b4adae4da92e60304e5a783e0ceb73f1d606e4f92c5ea31f`
- `compile_rank_tools.py`: `f7ccf3624d0ca4a6bf62de90522981fe2786803bb9d2be59dc402a1f6d97336a`
- `stage_wm_portable.json`: `c4efb5e9afd7a0a2ac608820e809829a95dae81864c67706b7f1ce400432df4a`
- `protocol.py`: `b3e3601e8f709a00d59cf8de5751f0db4889da97acabf828a543c9ad3e768ef1`

- Trace: `/tmp/webar_full_tools/full_agent/trace.jsonl`
- Episodes: `/tmp/webar_full_tools/full_agent/episodes.jsonl`
- Summary: `/tmp/webar_full_tools/full_agent/summary.json`
