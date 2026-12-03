# Report: `compile_instruction` and `rank_candidates` agent tools

Date: 2026-12-02. Read-only w.r.t. repository; all artifacts under `/tmp/webar_full_tools/compile_rank/`.

## What was built

`compile_rank_tools.py` exposes:

- `compile_instruction(utterance, click_grasp_height_m)` — wraps `SemLangCompiler` against Qwen `qwen38`; returns raw structured output, normalized hints, trust map, fallback status, tokens, HTTP attempts, latency.
- `rank_candidates(scene_seed, top_k)` — loads `PortableStageWorldModel` (`experiments/stage_ii_virtual_space/models/stage_wm_portable.json`), builds the 20D scene feature from the logged held-out benchmark episode, samples the benchmark t=1 pool with the same seed formula, and ranks with `_rank_candidates_trust_weighted`; no MuJoCo.
- `propose_candidates(...)` — composes compile + rank; accepts a cached compile bundle to avoid a second Qwen call.

## Headline results

### compile_instruction

All 3 Qwen compiles succeeded: HTTP 200, finish reason stop, 0 fallbacks/errors.

| Case | Trust (grasp/lift/transport/insert) | Key bounds | Tokens (prompt/completion) | Wall |
|---|---|---|---|---:|
| Tall 19.2 cm barrier | 0.90 / 0.90 / **0.20** / 0.90 | `pre_place_height` [0.195, 0.220] | 1104 / 368 | 15.6 s |
| Icy/frosty tube | **0.20 / 0.20** / 0.90 / 0.90 | `grip_width` [0.012, 0.018], `lift_speed` [0.05, 0.12] | 1105 / 446 | 16.8 s |
| Normal transfer | 0.95 across | moderate bounds | 1097 / 492 | 23.7 s |

### rank_candidates

- Seed-300 held-out scene, 512 candidates, top-8 returned; clean run 1.28 s.
- Top-1: score 0.323655, `joint_pass_prob` 0.506302, `joint_fail_prob` 0.493698.
- Ranker consistency: top-k vectors/predictions exactly match full-pool recomputation; `max_abs_score_delta = 0.0`.
- Strong validation: rank-1 exactly reproduces the logged benchmark t=1 trial for seed 300 / true_drift (7D params and `wm_joint_pof` 0.5063).

### propose_candidates

- Cached-compile tall-shield bundle: trust transport 0.20; `pre_place_height` bounds intersect to [0.195, 0.218]; top-1 score 0.135883, PoP 0.5165; consistency flags true.

## Readiness

| Tool | Ready? | Conditions |
|---|---|---|
| `compile_instruction` | Yes | Surface `used_fallback`/`call_succeeded`; timeout >= 60 s; do not silently consume fallback hints. |
| `rank_candidates` | Yes, with scope | CPU-only, deterministic for a sample seed; it is a WM proposal, not a physics verdict; keep scene provenance visible. |
| `propose_candidates` | Yes, cached compile preferred | Passing `compiled_bundle` avoids a second Qwen call. |

## Limitations

- `rank_candidates` does not run MuJoCo; PoP/PoF are WM estimates.
- Preferred scene feature comes from a logged benchmark episode; pure-Python proxy differs materially (L2 0.4538 for seed 300).
- The WM is the nominal trained twin; `regime` only selects initial hints.
- Ranking score is the benchmark t=1 explore score, not a closed-loop controller.
- `joint_pof` naming is ambiguous; tool labels it `joint_pass_prob` and `joint_fail_prob = 1 - PoP`.
- Qwen latency 15.6–23.7 s/call and endpoint load-dependent; failures return visible fallback hints.
- The normal-transfer utterance is constructed, not a verbatim repo string; provenance recorded.

## Artifacts / hashes

- Code: `/tmp/webar_full_tools/compile_rank/compile_rank_tools.py` — `f7ccf3624d0ca4a6bf62de90522981fe2786803bb9d2be59dc402a1f6d97336a`
- Compile: `compile_smoke.jsonl` — `ada4884d74fb7290ec763ac0b15bad43d1aa969f92699057a391d643e637f662`
- Rank: `rank_smoke.json` — `7dc309dc0e424f5568df4ca0a52acda15cb95f859e83c3f4fe00f2a469beaa95`
- WM checkpoint: `c4efb5e9afd7a0a2ac608820e809829a95dae81864c67706b7f1ce400432df4a`
- Benchmark scene log: `b29885b2f6469f90d2ee6d588271a8858cdf167e2f16b94fedd691b12c6b2aaa`
