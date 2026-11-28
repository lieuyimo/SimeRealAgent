# 4070 代码补丁

## 文件

- `stage_iii_agent.py.diff`：等候选池（`proposal_pool`）+ 通用 Impact prompt（`prompt_variant`）。
- `stage_iii_agent.py`：补丁后的完整文件（可直接覆盖）。
- `eval_cumulative_tube_recovery.py.diff`：新增 `--pool-control`、`--impact-prompt`、`PLANAR_512_ARM`。
- `eval_cumulative_tube_recovery.py`：补丁后的完整文件。

补丁基于当前工作树生成；应用前先 `git rev-parse HEAD` 记录版本。

**注意**：`scripts/eval_cumulative_tube_recovery.py` 在当前仓库中是未跟踪文件，`git apply` 对干净 HEAD 会失败；请直接复制 `eval_cumulative_tube_recovery.py` 覆盖，或用 `git apply --check` 对工作树确认。`stage_iii_agent.py` 的 diff 可对 HEAD 应用。

## 在 4070 上应用

```bash
ssh webar4070
cd ~/Proj/My/VR-webAR
git status --short
git rev-parse HEAD
git apply --check /path/to/stage_iii_agent.py.diff
git apply /path/to/stage_iii_agent.py.diff
git apply --check /path/to/eval_cumulative_tube_recovery.py.diff
git apply /path/to/eval_cumulative_tube_recovery.py.diff
third_party/.venv_autobio/bin/python -m py_compile \
  src/webar_bbo/stage_iii_agent.py scripts/eval_cumulative_tube_recovery.py
```

若 `git apply` 因版本差异失败，用完整文件覆盖前先 diff 确认只包含预期改动。

## 运行

```bash
# 等候选池 + 现有五臂
MUJOCO_GL=egl PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
third_party/.venv_autobio/bin/python scripts/eval_cumulative_tube_recovery.py \
  --workers 6 --matched-controls --pool-control \
  --env-seeds 200 201 202 203 204 205 206 207 208 209 210 211 \
  --out-dir /tmp/cumulative-pool-control

# 通用 prompt（同布局，另一目录）
... --matched-controls --impact-prompt generic \
  --out-dir /tmp/cumulative-prompt-generic

# 24 布局
... --matched-controls --pool-control \
  --env-seeds 200 201 202 203 204 205 206 207 208 209 210 211 \
              212 213 214 215 216 217 218 219 220 221 222 223 \
  --out-dir /tmp/cumulative-24
```

回传 `episodes.jsonl`、`summary.json` 后，在本机跑：

```bash
third_party/.venv_autobio/bin/python /tmp/webar_revision/analysis/reanalyze_cumulative.py \
  --episodes /tmp/cumulative-24/episodes.jsonl \
  --out /tmp/cumulative-24/reanalysis.json
```

## HRI harness

`study/hri_study.py` 是 2×3 首次选择状态机的可运行参考实现，`study/test_hri_study.py` 有 7 个单元测试。浏览器端按 `HRI_PROTOCOL.md` §7–§8 接三个按钮、信心滑块、固定视角；分析用 `analysis/analyze_study.py`。
