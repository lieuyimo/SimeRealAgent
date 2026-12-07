# Human-Guided Agentic Black-Box Optimization for Robot Skill Adaptation in WebAR

**面向 WebAR 机器人技能适应的人类引导黑盒优化智能体**

本仓库的[当前论文方向](#当前论文方向)聚焦全自动虚拟演练与机械臂精密插装。以下稿件条目对应前期人类引导 WebAR 研究。

- **Target Journal**: ***Virtual Reality* (Springer Nature)** — Special Issue: *AI Agents and Multi-Agent Systems in VR/AR/MR* (`https://link.springer.com/collections/bieeejgcab`, deadline `2027-01-31`)
- **Frozen Stage I Milestone (`11/30` Advisor Draft)**: `paper/latex/` + `output/pdf/webar_bbo_revised_draft.pdf` + [paper/progress_memo_1130.md](paper/progress_memo_1130.md)
- **Unified Three-Stage Manuscript (`v3`)**: `paper/latex_v3/` + `output/pdf/webar_bbo_v3.pdf` + `dist/webar_bbo_v3_overleaf.zip`
- **v1 Archive**: Prior neuro-symbolic task repair baseline preserved at `archive/v1_neuro_symbolic_repair/`

---

## 当前论文方向

**双向反馈驱动的 Agent 虚拟演练**面向 Springer Nature 的 *Virtual Reality*，以机械臂精密搬运和插装为场景。虚拟工位同步真机的可观测状态，Agent 从抓持、越障或对孔等关键时刻分支，在 GPU 上并行试验不同动作。通过仿真核验的技能部署到真机，执行结果再用于更新虚拟工位和技能图。从任务下发到结果核验，主实验采用零人工示范，动作选择和结果判定均由系统完成。

**研究问题**是在匹配观测权限、底层控制器及仿真预算的条件下，关键状态分支演练与经真机验证的技能复用，能否提高未见工件或工装上的首次自主完成率，并减少达到同等成功率所需的真机试验次数。

### 虚实双向反馈

1. **Real-to-Sim**。观测 Agent 从相机和机器人日志中估计工件、夹具和机械臂状态，更新虚拟工位。把真实轨迹与执行前预测按时间对齐，用可观测的滑移、位姿偏差和接触事件校准场景。
2. **虚拟演练**。技能 Agent 用几何规划冷启动，生成可执行的抓取、搬运、对准和插入程序。实验 Agent 从同一关键状态调度 GPU 批量推演，改变孔位、夹持方式或物理参数，记录成功轨迹和反例。3D 工位显示实际观测、仿真分支和对应结果，支持回放与虚实轨迹对照。
3. **Sim-to-Real**。执行 Agent 将通过仿真验证的技能绑定到当前实体工位。夹爪退出后，独立传感按预先固定的判据核验目标位置、落座深度和稳定性。核验结果及偏差回写至虚拟工位和对应技能版本，供下一轮演练使用。

虚实两端共用一份**可执行的神经符号技能图**。技能记录包含前置条件、动作程序及连续参数、预期效果、适用范围，以及关联的仿真和真机证据。神经模型提出或修订候选，规则引擎检查前置条件和程序，几何优化与物理仿真检验动作。条件、参数和程序可以根据新证据局部修订，修订记录按版本保存。练习预算分配单独评估图优化与决策导向学习（DFL），基线为均匀采样及固定排序。

### 任务、对照和验收

| 任务 | 留出条件与验证目标 | 复用基础 |
| --- | --- | --- |
| 试管跨架搬运与精密入位 | 留出试管型号、架型和邻孔占用组合。自动核验指定试管在目标孔释放后稳定落座。 | [DexBioLab 的试管入架与 GPU 仿真入口](https://github.com/CumulusAlpha/DexBioLab)及[现有 AutoBio 评估器](src/webar_bbo/autobio_evaluator.py) |
| 圆螺母套柱 | 留出孔销间隙、销柱位置和工装组合，验证抓持、运输与对准技能能否跨任务复用。 | [robosuite `NutAssemblyRound` 评估器与记录](experiments/external_robosuite/README.md) |
| 公开仿真扩展 | 热循环仪关盖检验铰接操作。RoboCasa 的开抽屉和餐具整理任务检验技能组合。 | [现有关盖评估](experiments/external_autobio_lid/README.md)与 [RoboCasa 任务和数据](https://robocasa.ai/) |

以公开任务的状态机或几何规划、固定虚拟工位下的仿真训练、同预算从头搜索作为对照。两条反馈做 `2 × 2` 消融，分别控制真机偏差是否用于下一轮校准、经核验技能是否写入共享图并跨回合复用。另比较从任务起点演练与从关键状态分支演练。公开演示用于外部基线，使用演示的结果单列。可用资源包括 [DexBioLab](https://github.com/CumulusAlpha/DexBioLab) 和 [MimicGen](https://mimicgen.github.io/)。

主指标是留出实体工位上的首次自主完成率和达到目标成功率所需的真机试验次数。另报预算内完成率、人工接管或中止、虚实状态同步延迟和 GPU 仿真吞吐。规模实验比较不同 GPU 预算下完成的有效演练量，以及增加演练能节省多少真机试验。

### 工程起点

项目已有 [Browser 3D Studio](web/webar_pilot/studio_3d.html)、[Viser 工位](scripts/launch_viser_studio.py)和上述评估器。旧 AutoBio 的刚体代理已完成 RTX 4070 回放诊断，精密入位仍有接触模型失配。当前实验默认在四卡 V100 服务器运行。2026 年 12 月 4 日，四张卡各完成 32 个试管搬运回放环境，单个环境 901 步，均无缓冲区溢出。同日，DexBioLab 官方 `XHand-Tube-Insert` 采集脚本在单卡 4 环境测试中保存了 1 条成功入位轨迹。正式入位成功率、并行规模收益和真机反馈闭环待单独评估。[实验主机与环境入口](AGENTS.md#experiment-host)

每项需求先核查论文、公开代码和本仓库已有实现。技能图执行优先评估 [GaP](https://github.com/graph-robots/graph-as-policy)及其[自学习组件](https://github.com/graph-robots/agentic-self-learning)，物理校准以 [SimOpt](https://arxiv.org/abs/1810.05687)作方法对照。现成实现满足验收条件就复用，接口差异只做适配。参见[仓库复用规则](AGENTS.md#research-and-implementation-reuse)。

---

## Core Research Problem & Three-Stage Architecture

The stages below document the earlier human-guided WebAR study and its experiment artifacts.

Given a fixed manipulation workflow (`grasp` $\to$ `lift` $\to$ `transport` $\to$ `insert`) built atop open-source **AutoBio MuJoCo 3.3.0** scenes with a custom 7D skill-parameterization protocol, an AI agent adapts a continuous robot skill parameter vector:

$$\theta = \left( h_{\text{grasp}},\ \Delta_{\text{app}},\ w_{\text{grip}},\ v_{\text{lift}},\ h_{\text{pre}},\ v_{\text{ins}},\ h_{\text{rel}} \right) \in \Theta \subset \mathbb{R}^7$$

through an expensive black-box virtual execution evaluator:

$$\theta \;\longrightarrow\; \text{Sim}(\theta) \;\longrightarrow\; \left( \text{success},\ \text{failed\_stage},\ \text{drop},\ \text{collision},\ \tau_{\max},\ e_{\text{pos}},\ t_{\text{exec}},\ \{m_s(\theta)\}_{s \in \mathcal{S}} \right)$$

under bounded simulation rollout budget $B$ and human interaction budget $H$.

### Stage I (Frozen) — Dual-Evidence Recovery, `overlap80`, and Diagnostic v2
- Separates spatial grounding residuals ($\delta_{\text{click}}$ / PnP) from four-stage execution margins $\{m_s(\theta)\}$ with stage-owned parameter subspaces, online per-hint reliability revision, VoI-gated `ASK_HUMAN`, and selective `TransferScope` reuse (`1,161` frozen rollouts + `960` ten-seed stress rollouts + `overlap80` / `multilayout6` with live `qwen38` Diagnostic v2 + single-operator RoboCOIN replay + OpenCV planar stereo check).
- Source & frozen records: `paper/latex/` (frozen), `experiments/pilot_1130/`, `experiments/remote_webar4070_v2/`, `experiments/route_a_validation/`.

### Stage II (Complete) — Virtual-Space 4-Stage Task-Level World Model & Parallax Vision Grounding
- Trained on `3,000` coupled virtual-space MuJoCo rollouts and `2,400` oblique click RGB frames (`ood_leakage_seeds = []`) into pure-NumPy/JSON portable artifacts:
  - **$K=5$ Four-Stage Structured Physics World Model** (`stage_wm_portable.json`): task-level outcome & 50 Hz telemetry surrogate for millisecond counterfactual screening, residual GP warm-starting, and physical surprise drift falsification.
  - **PnP-Dropout `DualHeadGroundingNet`** (`vision_grounding_portable.npz`): 2D-to-3D oblique cylinder height estimation (`6.300 mm` OOD MAE vs. `9.413 mm` planar raycast) and low-PnP false-negative drift recall (`1.000` vs. `0.000`).
- Artifacts & reports: `experiments/stage_ii_virtual_space/` (`eval_ood*`, `eval_hidden_drift*`, `eval_biolab_props_ood`, `eval_e2e_vision_wm`, `report/`).

### Stage III (Complete) — Decoupled Planning-Grounding Upgrade & Interactive 3D Studios
- Upgrades `qwen38` across three decoupled roles paired with per-stage world-model trust weights $\tau_s \in [0.1, 1.0]$:
  1. **`SemLangCompiler` (`suite1_semlang`, $H=0$)**: compiles negated and idiomatic operator instructions into stage-scoped 7D priors/bounds and initial $\tau_s$.
  2. **`SpokenConflictVerifier` (`suite2_spoken_conflict`, $H=2$)**: arbitrates natural-language diagnosis against 50 Hz contact/slip telemetry and WM surprise (`REALIGN`, `APPLY_SPOKEN_REFINEMENT`, `OVERRIDE_WITH_PHYSICAL_REFINEMENT`).
  3. **`ImpactWorldModelAgent` (`suite3_ood_impact`, $H=0$)**: detects unannounced OOD physics mismatches (tall shields, icy friction, heavy tubes) and scores counterfactual region hypotheses under trust-weighted WM prediction.
- Delivered alongside interactive **Viser + MuJoCo 3D Studio** (`scripts/launch_viser_studio.py`), **Browser 3D Studio** (`web/webar_pilot/studio_3d.html`), **Human-Readable Belief View** overlays (`src/webar_bbo/belief_view.py`, `POST /api/studio3d/belief_view`, 4-stage PoF/uncertainty ribbons & `REALIGN`/`REPICK` counterfactuals), and unified Springer Nature **`v3` manuscript** (`paper/latex_v3/`).
- Post-v3 physical-contact audit & journal-submission roadmap (real webcam calibration, human-subject evaluation, external `robosuite` benchmark): tracked in [paper/stage_ii_revision_plan.md](paper/stage_ii_revision_plan.md).

---

## Directory Layout

```text
VR-webAR/
├── README.md
├── .gitignore
├── archive/
│   └── v1_neuro_symbolic_repair/           # Preserved v1 neuro-symbolic repair baseline
├── dist/
│   ├── webar_bbo_overleaf.zip              # Initial 11/23 Stage I Overleaf archive
│   ├── webar_bbo_revised_overleaf.zip      # Frozen 11/24 Stage I Overleaf archive
│   └── webar_bbo_v3_overleaf.zip           # Unified Stages I-III Overleaf archive (v3)
├── experiments/
│   ├── offline_registration/               # OpenCV planar stereo homography check
│   ├── offline_video/                      # RoboCOIN formal-10 replay & annotations
│   ├── pilot_1130/                         # Frozen Stage I pilot CSV/JSONL & 1D/7D logs
│   ├── remote_webar4070_v2/                # Frozen corrected Stage I MuJoCo 7D & paired logs
│   ├── route_a_validation/                 # Stage I 10-seed, overlap80, Diagnostic v1/v2 & multilayout6
│   ├── stage_ii_virtual_space/             # Stage II portable WM/vision models, OOD evals & report
│   └── stage_iii_agentic/                  # Stage III suites 1-3, paired stats, report & interactive logs
├── output/
│   ├── pdf/                                # Compiled Stage I & unified v3 manuscript PDFs
│   ├── stage-iii-4070/                     # Remote live-Qwen Viser & browser E2E verification artifacts
│   └── video/                              # Screen recordings of Stage III interactive closed loop
├── paper/
│   ├── 01_outline.md                       # v2 outline & H1-H4 hypotheses
│   ├── plan_20261130.md                    # November first-draft workplan
│   ├── progress_memo_1130.md               # 1-page 11/30 advisor progress memo
│   ├── stage_ii_revision_plan.md           # Journal submission revision plan (webcam, HRI, robosuite)
│   ├── latex/                              # FROZEN Stage I Springer manuscript (main.tex + TikZ/figs)
│   └── latex_v3/                           # Unified Stages I-III Springer manuscript (main.tex + 10 figs)
├── presentations/
│   ├── webar_revision/                     # Stage I revision slide deck sources & renders
│   └── webar_20261124/                     # Group meeting presentation v2 scripts & outputs
├── schemas/
│   ├── pilot_experiment_log.schema.json
│   ├── skill_params_and_eval.schema.json
│   ├── spatial_hint_and_trial.schema.json
│   └── virtual_scene_spec.schema.json
├── scripts/
│   ├── audit_draft_1130.py                 # Frozen Stage I LaTeX, data parity & WebAR audit
│   ├── audit_v3_manuscript.py              # Unified v3 manuscript, Stage I-III parity & Overleaf ZIP audit
│   ├── analyze_stage_iii_pairs.py          # Exact McNemar & layout-level sign-flip paired stats
│   ├── launch_viser_studio.py              # Interactive Viser + AutoBio MuJoCo 3D Studio (--smoke supported)
│   ├── serve_webar_pilot.py                # Browser WebAR + 3D Studio + SemLang/WM HTTP backend
│   ├── pack_overleaf.py                    # Packages latex/ or latex_v3/ into Overleaf-ready ZIPs
│   ├── eval_stage_ii_closed_loop.py        # Stage II OOD, hidden drift, CAD props & E2E vision evals
│   ├── eval_stage_iii_agentic.py           # Stage III Suites 1-3 real MuJoCo + live Qwen runner
│   └── ...                                 # Stage I-III data collection, training & report scripts
├── src/
│   └── webar_bbo/
│       ├── __init__.py
│       ├── protocol.py                     # Pure-stdlib 7D bounds, stage subspaces, hints & ABCs
│       ├── simulator.py                    # Pure-Python diagnostic 4-stage physics surrogate
│       ├── spatial_guidance.py             # Hint compilation, reliability revision & selective transfer
│       ├── gp_bo.py                        # Pure-stdlib RBF Gaussian Process, Cholesky jitter & EI/PoF
│       ├── optimizers.py                   # B1-B4, FullAgenticWebARBBOOptimizer & JSONL logger
│       ├── pilot_log.py                    # Unified Stage I pilot schema & LaTeX table exporter
│       ├── autobio_evaluator.py            # Real MuJoCo 3.3.0 AutoBio 7D evaluator + 50 Hz telemetry
│       ├── diagnostic_agent.py             # Telemetry-grounded Qwen diagnostic coordinator (v1/v2)
│       ├── virtual_space.py                # Coupled virtual scene sampler, props & synthetic click renderer
│       ├── world_model.py                  # Pure-NumPy/Python K=5 4-stage WM & surprise detector
│       ├── vision_grounding.py             # Pure-NumPy PnP-dropout DualHeadGroundingNet inference
│       ├── wm_optimizer.py                 # Residual GP + WM counterfactual screening + surprise arbitration
│       ├── stage_iii_agent.py              # SemLangCompiler, SpokenConflictVerifier, ImpactWorldModelAgent
│       └── belief_view.py                  # Pure-stdlib Human-Readable Belief View & REALIGN/REPICK engine
├── tests/
│   ├── test_webar_bbo.py                   # Core protocol, GP, guidance, transfer & Stage I regression tests
│   ├── test_stage_ii_world_model.py        # Virtual space, Stage II WM, vision grounding & studio tests
│   ├── test_stage_iii_agentic.py           # Pure-stdlib boundary, Stage III agent, endpoints & smoke tests
│   └── test_belief_view.py                 # Belief View engine, Eq. 5 trust fusion, OOD warnings & HTTP tests
├── third_party/
│   ├── AutoBio/                            # AutoBio MuJoCo 3.3.0 benchmark scenes & assets (git-ignored)
│   └── .venv_autobio/                      # Pinned Python 3.12 + mujoco 3.3.0 + numpy + viser env (git-ignored)
└── web/
    └── webar_pilot/                        # WebAR calibration UI, RoboCOIN replay & Browser 3D Studio
```

Commit project source, tests, configuration, documentation, and the fixtures and
assets that builds or reproducibility checks consume. Commit experiment scripts,
inputs, and the results that support the reports. Keep routine logs, temporary run
state, and generated delivery packages in the local checkout. Use
`scripts/pack_overleaf.py` to regenerate the v3 Overleaf ZIP. For later drafts,
see the build instructions in each manuscript directory and run BibTeX on a
fresh checkout to generate the bibliography cache.

---

## Verification, Manuscript Audits & Interactive Studios

### 1. Pure-Stdlib Core Unit Tests & Manuscript Audits (System Python)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/audit_draft_1130.py
PYTHONPATH=src python3 scripts/audit_v3_manuscript.py
```

### 2. Full NumPy / MuJoCo 3.3.0 / Viser Environment Tests

```bash
PYTHONPATH=src third_party/.venv_autobio/bin/python -m unittest tests.test_belief_view tests.test_stage_ii_world_model tests.test_stage_iii_agentic -v
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=src third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --smoke
```

### 3. Overleaf v3 Packaging & Interactive Web/Viser Launchers

```bash
python3 scripts/pack_overleaf.py --latex-dir paper/latex_v3 --output dist/webar_bbo_v3_overleaf.zip
PYTHONPATH=src python3 scripts/serve_webar_pilot.py --port 8081
MUJOCO_GL=egl PYTHONPATH=src third_party/.venv_autobio/bin/python scripts/launch_viser_studio.py --port 8080
```

---

## Roadmap & TODO

This roadmap applies to the earlier human-guided WebAR study.

### A. Short-Term Closure (Studios, Docs & Reproducibility)

- [x] Implement **Human-Readable Belief View** interface layer (4-stage PoF/uncertainty, OOD support warnings, `REALIGN`/`REPICK` counterfactuals & isolated decision logging in [`src/webar_bbo/belief_view.py`](src/webar_bbo/belief_view.py), Web 3D Studio & Viser Studio; commit `ed9d996`).
- [x] Wire live `DualHeadGroundingNet` (`vision_grounding_portable.npz`) `vision_pred` into `compute_belief_view` in [`scripts/serve_webar_pilot.py`](scripts/serve_webar_pilot.py) and [`scripts/launch_viser_studio.py`](scripts/launch_viser_studio.py) so hidden low-PnP drift is flagged interactively upon clicking.
- [x] Capture live browser ([`web/webar_pilot/studio_3d.html`](web/webar_pilot/studio_3d.html)) and Viser Belief View screenshots/recordings for UI visual verification and figure assets.
- [x] Update group-meeting slide deck to **`v3`** (covering Stages I–III + Cap vs. Body pad-contact audit + Belief View) and integrate Belief View into [the v3 manuscript](paper/latex_v3/main.tex). See the [v3 meeting deck](presentations/webar_20261124/output/WebAR机器人技能自适应_组会汇报_v3.pptx) and [Web](output/roadmap-20261125/web_belief.png) / [Viser](output/roadmap-20261125/viser_belief.png) verification screenshots.
- [x] Configure the private SSH Git remote `backup4070` and archive raw Stage II `pilot_3k_2k` physics JSONL + rendered vision training images alongside [`experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/manifest.json`](experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/manifest.json). The snapshot verifies via `sha256sum -c SHA256SUMS` from the dataset directory and syncs committed `main` revisions to `backup4070/main`.

To enable RGB prediction in Web Studio, launch the server with the AutoBio Python environment and pass `--studio3d-autobio-dir third_party/AutoBio/autobio`. Viser loads the portable checkpoint from its Studio model directory.

### B. December Compute & Modeling Extensions (RTX 4070)

- [x] Extend Stage III SemLang and Impact to 12 distinct held-out layouts, compare Qwen and SmolLM3 on the same six new SemLang layouts, and run the `body_only` constraint with and without the collar at `B=12`. The matched model comparison records per-call time and tokens. The spoken-conflict suite stays on its original layouts. [SemLang](output/roadmap-20261125/suite1_new_layouts_b12/paired_extension.json) · [Impact](output/roadmap-20261125/suite3_new_layouts_b12/paired_extension.json) · [Model comparison](output/roadmap-20261125/suite1_smollm3_b12/paired_models.json) · [Body-only comparison](output/roadmap-20261125/body_only_b12_comparison.json)
- [x] Run a matched Stage I optimizer transfer comparison on round nut assembly in `robosuite` across 10 seeds, two prior regimes, and six methods (`B=12`, `H=2`, 1,440 rollouts). Full Stage I succeeds on 7/10 and 8/10. Scheduled interactive BO reaches 10/10 in each regime using both queries per episode. [Protocol, results and raw trials](experiments/external_robosuite/README.md) · [Manuscript](paper/latex_v3/main.tex)
- [x] Run a matched Stage I optimizer transfer on the AutoBio thermal cycler (`B=12`, `H=2`, 864 rollouts). All six arms solve 6/6 with noisy priors. Under misleading priors static-prior BO solves 4/6 and the other five solve 6/6. [Protocol, results and raw trials](experiments/external_autobio_lid/README.md)
- [ ] Extend optimizer evaluation to the remaining AutoBio manipulators. Upstream reference audits cover the three centrifuges, thermal cycler, thermal mixer and pipette. The vortex mixer still needs a task success criterion. [Hinge-state audit](output/roadmap-20261125/autobio_lid_reference.json) · [Thermal mixer](output/roadmap-20261125/autobio_other_references.json) · [Pipette and vortex](output/roadmap-20261125/autobio_liquid_references.json)
- [x] Evaluate a shared scene encoder and recurrent belief as an experimental alternative for the Studio. The 20D GRU lowered the fixed-trace OOD stage Brier from `0.1743` to `0.1242`. In 2,304 fresh MuJoCo rollouts across 32 layouts, the ordered GRU solved 13/32 and the static, empty-history and shuffled-history variants each solved 14/32. Both RGB-fused arms solved 14/32. The production Studio retains the existing vision and feasibility models. [Training ablation](output/roadmap-20261125/temporal_train/report.json) · [Closed-loop protocol and results](output/roadmap-20261125/temporal_closed_loop/README.md)

### C. *Virtual Reality* Journal Submission Hard Evidence (Deadline: 2027-01-31)

- [ ] Execute real tabletop webcam closed-loop runs (`camera_oblique`, currently `0` trials) using the printed [A4 sheet](web/webar_pilot/calibration_sheet_a4.svg), physical vial/rack, and an independent metric ruler. The capture UI records same-frame marker corners, PnP pose, two height estimates and the independent ruler reading. The [capture analysis](scripts/analyze_camera_oblique.py) counts failed acquisitions separately and reports pixel residuals versus millimeter errors on measured trials.
- [ ] Build **3DGS / SuperSplat** photorealistic benchtop backdrop: record empty physical workstation video $\to$ COLMAP/`gsplat` `.ply` $\to$ SuperSplat floater cleanup/compression (`SOG`/`SPZ`) $\to$ ArUco metric alignment $\to$ overlay Belief View for ecological-validity HRI comparisons. The [offline alignment tool](scripts/fit_splat_alignment.py) emits the bench transform and held-out anchor errors in millimeters. The [browser importer](paper/stage_ii_revision_plan.md#在演练中加载对齐后的-2d-与-3dgs) is verified with a synthetic PLY and fixed image.
- [ ] Conduct multi-participant HRI user study (IRB protocol, counterbalanced Belief View ON vs. OFF and 2D vs. 3DGS conditions, NASA-TLX & trust questionnaires). The browser [rehearsal](paper/stage_ii_revision_plan.md#浏览器演练) exercises assignment, timed rounds, condition-specific UI, ratings and log analysis using synthetic Studio scenes.
- [ ] Finalize manuscript metadata & compliance in [`paper/latex_v3/main.tex`](paper/latex_v3/main.tex): author list, affiliations, grant/funding IDs, ethics/IRB approval statement, CRediT roles, and public/anonymous code & dataset archive URLs.
