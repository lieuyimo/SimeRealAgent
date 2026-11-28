# 仿真加固：4070 执行清单

本机只做日志分析与排版；所有 MuJoCo/LLM 重跑在 `webar4070` 上串行/限并发执行。4070 是 RTX 4070 Laptop（WSL2），MuJoCo 物理在 CPU，Qwen 通过 OpenAI-compatible 端点；单进程峰值约 970 MiB。

## 0. 优先级

1. **等候选池**：给平面基线同样的 512 候选，剥离“配准 vs 候选池”混淆。
2. **通用 Impact prompt**：删除任务特定净空示例，在相同布局上重跑 full 臂。
3. **扩到 24–30 布局**：trial-level 主终点，预注册。
4. **Diagnostic v2 fresh layouts**：只在未参与调参的布局上报告主结果。
5. **归档 bug 表**：已在补充材料，不再作为主证据。

## 1. 等候选池补丁

### 1.1 `src/webar_bbo/stage_iii_agent.py`

`run_stage_iii_agentic_episode` 增加参数：

```python
def run_stage_iii_agentic_episode(
    ...,
    proposal_pool: int | None = None,
    ...
):
```

热启动分支（当前 `else: cands = sample_candidates(48, ...)`）改为：

```python
else:
    if proposal_pool is not None:
        # Same 384 in-box + 128 global composition as the WM arms,
        # but ranked only by the hint prior (no world model).
        in_box = sample_candidates(384, len(PARAM_NAMES), rng,
                                   bounds_dict=eff_bounds,
                                   local_centers=[seed_center] if seed_center else None)
        glo_box = sample_candidates(128, len(PARAM_NAMES), rng,
                                    bounds_dict=global_bounds)
        cands = in_box + glo_box
    else:
        cands = sample_candidates(48, len(PARAM_NAMES), rng,
                                  bounds_dict=eff_bounds,
                                  local_centers=[seed_center] if seed_center else None)
```

后续候选池（当前 `512 if wm is not None else 84`）改为：

```python
raw_pool = sample_candidates(
    proposal_pool if proposal_pool is not None else (512 if wm is not None else 84),
    len(PARAM_NAMES), rng,
    bounds_dict=eff_bounds,
    local_centers=local_centers or None,
    subspace_indices=sub_indices,
)
```

**关键**：`_rank_candidates_trust_weighted` 在 `wm=None` 时只返回 `cands[:top_k]`；`sample_candidates` 先 256 个全局 LHS、再 256 个局部扰动，所以 512 池会被截成前 64 个全局样本，丢掉全部局部候选。必须加 `rank_prior`：

```python
def _rank_candidates_trust_weighted(..., top_k: int = 64, rank_prior: bool = False):
    if wm is None:
        if rank_prior:
            ranked = sorted(cands, key=lambda u: prior_weight_at_point(u, valid_hints), reverse=True)
            return ranked[:top_k], [None] * min(len(cands), top_k)
        return cands[:top_k], [None] * min(len(cands), top_k)
```

并在后续调用传 `rank_prior=(proposal_pool is not None and wm is None)`。这样平面 512 池生成 512、按 prior 取 top-64，与 WM 臂的 512→top-64 对齐。旧 `proposal_pool=None` 行为保持不变。

> 注意：等候选池只改变候选数量/组成；平面臂仍然没有世界模型排序。这正好隔离“候选池”这一项。

### 1.2 `scripts/eval_cumulative_tube_recovery.py`

新增常量与参数：

```python
PLANAR_512_ARM = "stage_i_planar_pool512"
```

`_run_layout` 增加 `pool_control: bool`，在 `if matched_controls:` 后加：

```python
if pool_control:
    arms[PLANAR_512_ARM] = run_stage_iii_agentic_episode(
        **common,
        initial_hints=default_weak_click_hints(planar_height),
        wm=None,
        mode="rule_stage_wm_h0",
        proposal_pool=512,
    )
```

CLI 增加：

```python
parser.add_argument("--pool-control", action="store_true",
                    help="Add planar arm with the same 512-candidate pool")
```

调用处把 `args.pool_control` 传进 `_run_layout`。`_summarize` 的 aggregates 会自动包含新 arm；配对统计里加 `("stage_i_gp", PLANAR_512_ARM, "candidate-pool control")`。

### 1.3 运行

```bash
ssh webar4070
cd ~/Proj/My/VR-webAR
MUJOCO_GL=egl PYTHONPATH=$PWD/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
third_party/.venv_autobio/bin/python scripts/eval_cumulative_tube_recovery.py \
  --workers 6 --matched-controls --pool-control \
  --env-seeds 200 201 202 203 204 205 206 207 208 209 210 211 \
  --out-dir /tmp/cumulative-pool-control
```

12 布局参考 22 分钟（五臂、6 workers）；加 pool-control 为六臂，约 26 分钟。扩到 200–229（30 布局）约 60–70 分钟。

## 2. 通用 Impact prompt 补丁

### 2.1 新增常量

在 `src/webar_bbo/stage_iii_agent.py` 中新增：

```python
IMPACT_RESCUE_SYSTEM_PROMPT_GENERIC = """You are an Interaction-to-Impact Physical World-Model Mismatch Agent steering 7D continuous robot skill optimization (H = 0 additional human queries allowed).

You receive recent_trials with 50 Hz telemetry cues, exact parameter vectors, failed_param_summary, and wm_mismatch_cues comparing WM predictions against real MuJoCo telemetry.

TASK:
1. Identify mismatched_stages: stages where real telemetry contradicts WM predictions.
2. Propose 1 to 3 diverse, concrete 7D search region hypotheses as bound_adjustments, constrained within param_bounds. Each proposed interval must cover at least 12% of the global parameter span.
3. When execution evidence shows that some parameters already produced a solid grasp or a stable phase, keep those parameters anchored near their demonstrated values in at least one hypothesis.
4. Do not prescribe task-specific numeric intervals; derive each region from the observed mismatch and the bounds.
Keep physical_diagnosis and each rationale concise (<= 20 words). Output strict JSON only."""
```

### 2.2 选择 prompt

`ImpactWorldModelAgent.__init__` 增加：

```python
prompt_variant: str = "specific",
self.prompt_variant = prompt_variant
```

在 `propose` 里把 `system_prompt=IMPACT_RESCUE_SYSTEM_PROMPT` 改为：

```python
system_prompt = (
    IMPACT_RESCUE_SYSTEM_PROMPT_GENERIC
    if self.prompt_variant == "generic"
    else IMPACT_RESCUE_SYSTEM_PROMPT
)
```

### 2.3 评估脚本

`_run_layout` 增加 `impact_prompt: str`，full 臂：

```python
impact_agent=ImpactWorldModelAgent(
    seed=841 + seed, timeout_sec=25.0, prompt_variant=impact_prompt
),
```

CLI：

```python
parser.add_argument("--impact-prompt", choices=("specific", "generic"),
                    default="specific")
```

### 2.4 运行（同一布局，两个目录）

```bash
# 任务特定 prompt（现有基线）
... --matched-controls --impact-prompt specific \
    --out-dir /tmp/cumulative-prompt-specific

# 通用 prompt
... --matched-controls --impact-prompt generic \
    --out-dir /tmp/cumulative-prompt-generic
```

比较 full 臂在两组中的 solved、trial success、first-success trial、LLM calls/fallbacks；不要只看 solved（12 布局二值端点没有功效）。

## 3. 扩到 24–30 布局

```bash
EVAL="third_party/.venv_autobio/bin/python scripts/eval_cumulative_tube_recovery.py"
MUJOCO_GL=egl PYTHONPATH=$PWD/src $EVAL --workers 6 --matched-controls --pool-control \
    --env-seeds 200 201 202 203 204 205 206 207 208 209 210 211 \
                212 213 214 215 216 217 218 219 220 221 222 223 \
    --out-dir /tmp/cumulative-24
# 30 layouts: add 224 225 226 227 228 229
```

- 先确认这些 env_seed 不与 Stage II 数据集重叠（脚本会自动检查并报错）。
- 12 布局约 22 分钟；24 布局约 45 分钟；30 布局约 60–70 分钟（6 workers）。
- 不要与用户研究/训练同时跑；每 worker 约 1 GB 内存。

## 4. 统计：主终点改为 trial-level

**预注册主分析**（写进 `SIM_HARDENING_4070.md` 的 runbook，并在论文中注明）：

1. 主终点：trial-level success（12 trials/layout），以 layout 为 cluster 的配对置换检验；24–30 布局。
2. 三个计划对比，Holm 校正：
   - RGB+WM → Compiled（语言编译）；
   - Compiled → Compiled+Impact（同一编译条件，Impact）；
   - RGB+WM → Full（整套策略）。
3. 次要：first-success trial（配对 Wilcoxon，unsolved=13）；布局级 exact McNemar；报告效应量 + bootstrap CI。
4. 等候选池臂用于分离 candidate pool；通用 prompt 臂用于分离任务启发式。

**当前 12 布局的重算已完成**（`analysis/cumulative_reanalysis.json`，本机只读日志）：

| 对比 | 布局 gains/losses | McNemar p | First-trial diff | Wilcoxon p | Trial-rate diff [95% CI] | Perm p |
|---|---:|---:|---:|---:|---:|---:|
| Cylinder vs RGB | 1/1 | 1.0 | -0.42 | 0.906 | +2.8 pp [-7.6, 15.3] | 0.798 |
| Compiled vs RGB | 4/1 | 0.375 | -3.75 | 0.064 | **+23.6 pp [7.6, 40.3]** | **0.027** |
| Impact vs Compiled | 2/0 | 0.50 | -1.67 | 0.188 | +8.3 pp [-1.4, 19.4] | 0.218 |
| Full vs RGB | 5/0 | 0.0625 | -5.42 | 0.0068 | **+31.9 pp [16.7, 47.2]** | **0.0059** |
| Planar vs RGB | 7/0 | 0.0156 | -3.50 | 0.0156 | +13.9 pp [5.6, 23.6] | 0.017 |

解读：编译与整套策略的结论在 trial-level 上成立；Impact 增量仍不确定；Planar→RGB 仍受候选池混淆。这正是 why 等候选池与通用 prompt 必须先跑。

复算命令（本机，轻量）：

```bash
third_party/.venv_autobio/bin/python /tmp/webar_revision/analysis/reanalyze_cumulative.py \
  --episodes /tmp/cumulative-24/episodes.jsonl \
  --out /tmp/cumulative-24/reanalysis.json
```

## 5. Diagnostic v2 的 fresh-layout 评估

- 主证据只放在未参与 v1→v2 调参的布局：`multilayout6`（env_seed 1,4,11,2,7,9）+ extension（101,105,106,107,108,109）。
- `overlap80` 保留为 descriptive same-benchmark comparison；表题与正文都要写清楚。
- 若时间允许，再加 6 个全新布局（如 230–235）只跑 v2 + rule + compiled 三臂，作为确认集。

## 6. 验收清单

- [ ] equal-pool 臂跑完，平面臂候选数与 WM 臂一致。
- [ ] generic prompt 与 specific prompt 在同一布局上各跑一遍。
- [ ] 24–30 布局主实验完成，预注册 trial-level 主终点。
- [ ] 三组计划对比 Holm 校正；报告 CI。
- [ ] Impact 增量按“整套策略 vs 同一编译条件”写，不写成单模块因果。
- [ ] v2 主结果在 fresh layouts；overlap80 标 descriptive。
- [ ] 所有重跑在 4070，日志与 `summary.json` 回传后本机复算。

## 7. 实际运行目录（2026-11-26 启动）

- 4070 仓库：`/home/yimo/Proj/VR-webAR`
- 独立运行副本：`.pool-prompt-20261126`（从 `.editor-cumulative.FT6eff` 复制 `src`/`scripts`，`experiments`/`third_party` 软链）
- 已应用的补丁：`proposal_pool`、`rank_prior`、`IMPACT_RESCUE_SYSTEM_PROMPT_GENERIC`、`--pool-control`、`--impact-prompt`、summary `design`
- 运行脚本：
  - `run_pool_specific.sh` → `pool_specific/`（12 布局，6 臂，specific prompt）
  - `run_generic.sh` → `prompt_generic/`（12 布局，5 臂，generic prompt）
  - `run_24.sh` → `pool_24/`（24 布局，6 臂，specific prompt）
- 烟测：`smoke_live/`（env_seed 206，live Qwen，2 calls/0 fallback）
- 12 布局 live 结果：`pool_specific/`；0/0/7/7/10/12；**planar 512 = 0/12，exact p=1.0 vs planar 84**；full 27 calls/0 fallback/0 API error
- 回传：`scp -r webar4070:~/Proj/VR-webAR/.pool-prompt-20261126/pool_24/{episodes.jsonl,summary.json} /tmp/webar_revision/remote/`
- 本机复算：`analysis/reanalyze_cumulative.py --episodes ... --out ...`

## 8. Live results (2026-11-26)

- `pool_specific` 12 layouts, 6 arms, 2 workers: 0/0/7/7/10/12; full 27 live calls, 0 fallback, 0 API error; planar 512 = 0/12 (exact p=1.0 vs planar 84).
- `prompt_generic` 12 layouts, 5 arms: full 7/12 vs compiled 11/12 (specific: full 12/12 vs compiled 10/12); 4 of 5 full failures had 0 fallback. The task-specific examples contribute materially; the paper reports this as a negative ablation for unaided LLM reasoning.
- `pool_24` 24 layouts, 6 arms, 2 workers, direct `.64`: 0/0/11/13/21/23; full 49 calls, 0 fallback, 0 API error; planar 512 = 0/24; full vs RGB 10/0 p=0.00195; Impact vs compiled 3/1 p=0.625.
