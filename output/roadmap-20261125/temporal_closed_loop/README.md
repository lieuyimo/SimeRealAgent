# Fresh MuJoCo evaluation of across-rollout belief

- [Protocol, seeds, metrics and paired comparisons](summary.json)
- [All 32 layouts and 2,304 trials](layouts.jsonl)
- [Checkpoint training and fixed-trace ablations](../temporal_train/report.json)

The runner selects one scene per held-out environment seed using sorted scene identifiers. The six arms receive the same candidate pools within each layout, evaluate one candidate per round, and reset simulator physics between trials. The ordered arms retain the stage margins for the trials they select. Three checkpoint seeds are ensembled per trained arm. `selected_rollout_brier` is evaluated on each arm's own selected trials. The candidate outcomes can differ across policies, so these values answer a different question from the fixed-trace stage Brier in the training report.

The 20D static, ordered GRU, empty-history GRU and shuffled-history GRU solve 14/32, 13/32, 14/32, and 14/32. The two RGB-fused arms each solve 14/32. The ordered 20D GRU reduces the selected-trial Brier score from 0.0904 to 0.0773, with the shuffled GRU at 0.0772. All reported paired success comparisons give exact McNemar \(p=1.0\). The results give no evidence of improved recovery within the tested budget.

## Reproduction

From the repository root, use the AutoBio environment and a fresh run directory. The recorded models use MuJoCo 3.3.0, NumPy 2.5.5 and PyTorch 2.6.0+cu124. Training used an RTX 4070 Laptop GPU. The closed loop loads the checkpoints onto CPU and limits threads per worker.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl
archive=experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/physics_rollouts.jsonl
autobio=third_party/AutoBio/autobio
root=$(mktemp -d /tmp/webar-temporal-repro-XXXXXX)
python scripts/prepare_temporal_scene_dataset.py "$archive" --autobio-dir "$autobio" --workers 2 --out-dir "$root/dataset"
python scripts/train_temporal_scene_model.py "$root/dataset" --out-dir "$root/models" --device cuda
python scripts/eval_temporal_scene_closed_loop.py "$archive" "$root/dataset" "$root/models" \
  --autobio-dir "$autobio" --budget 12 --candidates 512 --workers 2 --out-dir "$root/closed_loop"
```
