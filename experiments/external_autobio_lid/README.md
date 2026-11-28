# AutoBio thermal-cycler lid closure

The same Stage I optimizer and six methods from the [round-nut comparison](../external_robosuite/README.md) control a UR5e with a Robotiq 2F-85. Each condition shares the thermal-cycler fixture and uses six arm-reset seeds. The simulator supplies the lever and knob waypoints. The four stages check bilateral lever contact, lid angle after the swing, knob approach error, and closure with more than 1 rad of knob rotation. The smoke test used seeds 0–2. The matched comparison used seeds 3–8.

- [Comparison table](autobio_lid_bbo_table.md)
- [Budgets, run counts, versions and paired statistics](autobio_lid_bbo_summary.json)
- [864 individual trial records](autobio_lid_bbo_trials.jsonl)
- [Reference, high-grasp, and wide-grip probes](lid_smoke.json)

All methods solved 6/6 episodes with noisy priors. With misleading priors, the static prior method solved 4/6 and the other five methods solved 6/6. Full coordination recovered the two episodes missed by the static method (paired exact McNemar \(p=0.50\)). In the misleading regime, standard constrained BO, scheduled interactive BO and full coordination took an average of 5.5, 3.5 and 4.0 trials to first success and used 0, 2 and 1 follow-up hints. The six seeds are reused across prior regimes. Guidance is scripted, and the results cover one fixture with randomized arm resets.

## Reproduction

Use the AutoBio environment with MuJoCo 3.3.0, NumPy 2.5.5 and TOPPRA 0.6.11. Run from the repository root. Use a fresh results directory.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python scripts/eval_robosuite_bbo.py --autobio-dir third_party/AutoBio/autobio --smoke
python scripts/eval_robosuite_bbo.py --autobio-dir third_party/AutoBio/autobio \
  --seeds 3 4 5 6 7 8 --budget 12 --human-budget 2 --workers 2 \
  --out-dir /tmp/webar-thermal-cycler
```
