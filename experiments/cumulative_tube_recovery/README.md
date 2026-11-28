# Archived three-arm ablation on the AutoBio tube-transfer task

The revised manuscript reports the [five-arm paired rerun](editor_matched/README.md) as its main comparison. This directory retains the earlier three-arm run and its service fallbacks.

All three configurations use the same twelve layout seeds (200–211), rendered RGB frame and scripted tube click per layout, AutoBio controller, and trial budget. We verified that these seeds are disjoint from both Stage II datasets. Each episode has 12 trials and zero follow-up queries. The simulator resets to the same layout between trials. The divider is 192 mm high and the tube has 7.5× nominal mass and friction 0.105. The world model sees the same rack coordinates with its nominal divider, mass, and friction.

- **Stage I core** uses the planar click, online hint revision, and stage-residual GP search in the shared loop. The Stage I query coordinator is outside this zero-follow-up comparison.
- **Stage I+II** uses the vision model's click height and the four-stage world's feasibility predictions, including its candidate warm start. The vision model uses rendered RGB and the synthetic camera metadata expected by its existing checkpoint, which includes a cylinder-based height estimate.
- **Stage I+II+III** also uses live `qwen38` to compile one scripted instruction and, when triggered, to propose revised search regions using 50 Hz execution summaries. The original instruction and all revised bounds are logged.

The paired observations are layouts. Success means any successful transfer within 12 trials. For the mean trial of first success, unsolved episodes count as trial 13. The two additions are evaluated as packages. The compound perturbation and scripted wording are shared across all layouts. The click is 112 mm above the tube base, within the CAD cap-height envelope. The scripted wording calls it a barrel click, and the success criterion permits any grasp contact mode. This is a simulation test of integration within the tube task. The separate round-nut and thermal-cycler comparisons address optimizer portability.

## Results

| Configuration | Layouts solved | Mean first-success trial, capped at 13 | Successful final verification | LLM calls |
|---|---:|---:|---:|---:|
| Stage I core | 0/12 | 13.00 | 0 | 0 |
| Stage I+II | 7/12 | 9.50 | 6 | 0 |
| Stage I+II+III | 11/12 | 5.33 | 11 | 35 |

All 432 trials completed without simulator runtime errors. Mean absolute click-height error was 8.10 mm for planar grounding, 0.00 mm for the simulator cylinder input, and 1.80 mm for the learned estimate. Stage I+II gained seven layouts over Stage I core with zero losses (two-sided exact McNemar, unadjusted p = 0.015625). The full system gained four layouts over Stage I+II with zero losses (p = 0.125). The full arm recorded nine fallbacks, including two compiler calls and seven impact calls. All layouts enter the comparison. Layout 209 exhausted the budget in all three arms.

[Summary and checkpoint hashes](summary.json) · [Complete episode ledger](episodes.jsonl) · [Illustrated layout's input frame](frames/layout_206.png)

## Illustrated run

The original layout 206 trace is described below. The [manuscript figure](../../paper/latex_v3/figures/cumulative_tube_recovery.pdf) depicts the five-arm rerun. The planar and learned click estimates are 103.904 and 111.384 mm for the 112 mm scripted target. SemLang initializes the pre-place height range to 180–220 mm. The first transport attempt records a 9.6 N contact peak compared with the world-model prediction of 0.3 N. Before trial 3, the impact agent reduces transport trust from 0.85 to 0.15 and raises the pre-place height range to 195–220 mm. The controller tries 195.42 mm and succeeds. The vision-plus-world-model arm first succeeds on trial 6. This case uses live model responses throughout.

## Reproduction

From the project root, use the existing AutoBio environment with MuJoCo 3.3.0 and the portable Stage II checkpoints and datasets. The full arm uses the configured Qwen service. Response variation can change proposals across reruns. Use a fresh results directory.

```bash
MUJOCO_GL=egl PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 third_party/.venv_autobio/bin/python \
  scripts/eval_cumulative_tube_recovery.py --workers 6 --out-dir /tmp/cumulative-tube-recovery
```
