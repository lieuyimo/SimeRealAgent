# Five-arm matched tube-transfer rerun

The rerun evaluates the same layouts 200–211 and portable checkpoints as the archived three-arm experiment. The revised GP residual fit re-centers historical margins when a stage trust value changes. Each arm uses 12 MuJoCo trials per layout and zero follow-up queries. The language arms share the compiler output and initial trust on every layout. The analysis checks that the two arms agree on parameters, outcomes and trust for 64 trials before Impact is called or on layouts where it is never called.

| Configuration | Layouts solved | Mean first-success trial, capped at 13 | Mean time including compilation (s) |
| --- | ---: | ---: | ---: |
| Planar click + search | 0/12 | 13.00 | 40.4 |
| Cylinder + world model | 7/12 | 9.08 | 77.6 |
| RGB + geometry + world model | 7/12 | 9.50 | 76.0 |
| Compiled, no Impact | 10/12 | 5.75 | 102.4 |
| Compiled + Impact | 12/12 | 4.08 | 137.6 |

The simulator completed all 720 trials without a runtime error. The full arm used 12 compiler and 16 Impact responses with zero fallbacks. The two exclusive successes for Impact were layouts 205 and 211, with no exclusive successes for the matched compiled control (two-sided exact paired p = 0.50). Changing the grounding input from the direct simulator cylinder estimate to the RGB-plus-geometry network produced one exclusive success in either direction. The suite permits cap and mixed contact. Seven first successes in the full arm used cap-only contact and five used mixed contact.

The revised comparison estimates the effect of enabling the full Impact policy under this compound shift. The archived run used an earlier residual fit and encountered service fallbacks. Differences across those runs combine software and model-response variation.

From the project root, run the following with AutoBio installed, the recorded dependencies available, and an accessible Qwen service configured. Use a fresh output directory.

```bash
MUJOCO_GL=egl PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 third_party/.venv_autobio/bin/python \
  scripts/eval_cumulative_tube_recovery.py --workers 4 --matched-controls \
  --out-dir /tmp/cumulative-tube-review-rerun
```

`episodes.jsonl` records the full trial traces and `summary.json` stores the checkpoint hashes and paired results. `matched-source.sha256` and `matched-dependencies.txt` preserve the original run's source and package versions. `autobio-source.sha256` lists the upstream sources and assets verified against the revision identified in `runtime.txt`.
