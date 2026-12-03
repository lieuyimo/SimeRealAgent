# Runtime agent tools — implementation and smoke report

Date: 2026-12-02. Read-only w.r.t. repository; all artifacts under `/tmp/webar_full_tools/runtime/`.

## Summary

| Tool | Status | Evidence |
|---|---|---|
| `run_rollout(params)` | Complete, live-verified (local) | One live AutoBio MuJoCo 3.3.0 rollout (nominal, seed 0): success=true, objective 0.6393, all 4 stages executed |
| `set_stage_bounds(bounds)` | Complete | Partial update, `replace=True`; 5/5 expected rejections |
| `set_trust(stage, value)` | Complete | grasp 0.5->0.80, insert 0.5->0.65; 3/3 rejections |
| `ask_human(question)` | Complete | 5 scripted responses, all labeled simulated |
| `stop(reason)` | Complete | Writes stopped.json; later rollout raises RuntimeStoppedError |

Final smoke: `set_stage_bounds=PASS`, `set_trust=PASS`, `ask_human=PASS`, `run_rollout=PASS (live)`, `stop=PASS`; exit 0.

## Environment

- Live interpreter: `third_party/.venv_autobio/bin/python` (Python 3.12.15), MuJoCo 3.3.0, NumPy 2.5.4.
- Tool interpreter: `/tmp/webar_full_tools/runtime/.venv/bin/python` (Python 3.15.2), Pydantic 2.14.4. AutoBio venv lacks Pydantic, so the worker returns plain JSON and the parent validates into Pydantic `RolloutResult`.
- Live env: `MUJOCO_GL=egl`, `JAX_PLATFORMS=cpu`, `MPLCONFIGDIR=/tmp/matplotlib_cfg`, single-thread BLAS.
- Local live MuJoCo used; the `webar4070` backend is implemented but was not smoke-tested.

## Live run_rollout result

Candidate: grasp_height=0.105, approach_offset=0.065, grip_width=0.020, lift_speed=0.25, pre_place_height=0.110, insert_speed=0.20, release_height=0.004.

```json
{
  "ok": true, "source": "live_mujoco", "simulated": false, "live": true,
  "success": true, "failed_stage": null, "dropped": false, "collided": false,
  "objective_score": 0.6392604475655873,
  "exec_time_sec": 10.622,
  "pos_error_m": 0.0003807159227747826,
  "max_tilt_rad": 0.01703226375064593,
  "executed_stages": ["grasp", "lift", "transport", "insert"],
  "sim_ms": 500221.7, "wall_ms": 535419.1, "runtime_error": null
}
```

The earlier direct worker run produced the identical discrete result (success, objective 0.6392604475655873, exec_time 10.622 s). The 500 s final `sim_ms` reflects first-call lazy JAX/IK compilation plus concurrent host load, not physics duration; `exec_time_sec=10.622` is the simulated execution time.

## Validation

- Bounds: partial update, `replace=True`; rejections for unknown param, inverted bounds, outside global bounds, malformed pair, bool bound. Effective-bounds enforcement rejected grasp_height=0.135; replace restored [0.02,0.14].
- Trust: grasp 0.80, insert 0.65; rejects 1.01, 0.05, unknown stage.
- ask_human: 5 distinct scripted rules; all `simulated=true`, `human_study=false`, disclaimer logged.
- Fallbacks: same candidate -> `replay_live_trace` (simulated replay of real trace); bad candidate -> synthetic `mock_replay` (not MuJoCo).
- stop: `stopped=true`; post-stop rollout rejected with `RuntimeStoppedError`.

## Limitations

1. `ask_human` is a deterministic scripted simulator, not a human participant/HRI study.
2. Synthetic `mock_replay` values are not MuJoCo physics; `replay_live_trace` is a replay.
3. One candidate/seed only; not a sweep/statistical experiment.
4. Live wall time is load-sensitive; use `exec_time_sec` for physics duration.
5. Tool state is in-process; separate CLI invocations start fresh; `stopped.json` is a marker, not auto-loaded.
6. `webar4070` backend implemented but unverified.

## Remote backend verification (`webar4070`)

Follow-up one-rollout probe: **PASS**.

- `source=live_mujoco`, `live=true`, `simulated=false`
- Worker host `YiLoong15Pro` (webar4070), repo `/home/yimo/Proj/VR-webAR`; remote MuJoCo 3.3.0, NumPy 2.5.5
- Success true, all stages, `failed_stage=null`; objective 0.6392530711
- 12.879 s local wall; 10.088 s worker wall; `exec_time_sec=10.622`
- Remote temp dir `/tmp/webar_runtime_rollout/20261201T172532Z_575b27d0`
- Minor observability gap: `_run_live_remote` does not record the SSH return code; the valid remote worker result + `worker_host=YiLoong15Pro` prove remote execution.

## Artifacts

- `/tmp/webar_full_tools/runtime/runtime_tools.py`
- `/tmp/webar_full_tools/runtime/rollout_worker.py`
- `/tmp/webar_full_tools/runtime/smoke_results.json`
- `/tmp/webar_full_tools/runtime/run_rollout_trace.json`
- `/tmp/webar_full_tools/runtime/run_rollout_mock_trace.json`
- `/tmp/webar_full_tools/runtime/runtime_events.jsonl`
- `/tmp/webar_full_tools/runtime/human_simulations.jsonl`
- `/tmp/webar_full_tools/runtime/stopped.json`
- `/tmp/webar_full_tools/runtime/jobs/` (live jobs)
