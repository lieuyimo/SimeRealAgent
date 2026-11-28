# Round Nut Assembly transfer

The study transfers the Stage I optimizer to one Franka Panda contact task. The same 20 Hz operational-space controller is used in all arms. It reads nut-handle and peg poses from the simulator, commands fixed XY during insertion, and requires the robosuite placement check and gripper release for success. Priors and query replies are scripted.

- [Comparison table](robosuite_bbo_table.md)
- [Run counts, engine versions, budgets and paired statistics](robosuite_bbo_summary.json)
- [1,440 individual trial records](robosuite_bbo_trials.jsonl)
- [Reference and failure-injection smoke results](robosuite_bbo_smoke.json)

All six methods keep the same ten placement seeds and receive 12 evaluations per episode. The reference parameters solve eight seeds. Interactive methods have up to two follow-up hints. B1 and B4 receive no initial hint and repeat their trajectories across regimes. Paired tests use ten seed pairs within each regime. Pooled counts are descriptive because the regimes share those seeds.

The full coordinator solves 7/10 noisy and 8/10 misleading episodes. B4 solves 10/10 in each regime with 2.00 follow-up queries per episode. The full arm uses 1.10 and 1.20 respectively. Under misleading priors, static-prior BO solves 0/10 and the arm without stage credit solves 9/10. The change in robot, fixture, and controller tests Stage I optimizer portability. Learned Stage II and Stage III modules remain untested on this task.

## Reproduction

Use Python 3.12 with `robosuite==1.5.1`, `mujoco==3.3.7`, `numpy==2.5.5` and `scipy==1.18.1`. The recorded headless environment used `opencv-python-headless` in place of the GUI OpenCV distribution. Run from the repository root using that interpreter and a fresh results directory. The runner flushes each finished episode to `completed_jobs.jsonl` before writing the final tables.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python scripts/eval_robosuite_bbo.py --smoke
python scripts/eval_robosuite_bbo.py --seeds 0 1 2 3 4 5 6 7 8 9 \
  --budget 12 --human-budget 2 --workers 4 --out-dir /tmp/webar-nut-assembly
```
