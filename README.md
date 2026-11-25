# Human-Guided Agentic Black-Box Optimization for Robot Skill Adaptation in WebAR

**面向 WebAR 机器人技能适应的人类引导黑盒优化智能体**

- **Target Journal**: ***Virtual Reality* (Springer Nature)** — Special Issue: *AI Agents and Multi-Agent Systems in VR/AR/MR* (`https://link.springer.com/collections/bieeejgcab`, deadline `2027-01-31`)
- **Frozen Stage I Milestone (`11/30` Advisor Draft)**: `paper/latex/` + `output/pdf/webar_bbo_revised_draft.pdf` + [paper/progress_memo_1130.md](paper/progress_memo_1130.md)
- **Unified Three-Stage Manuscript (`v3`)**: `paper/latex_v3/` + `output/pdf/webar_bbo_v3.pdf` + `dist/webar_bbo_v3_overleaf.zip`
- **v1 Archive**: Prior neuro-symbolic task repair baseline preserved at `archive/v1_neuro_symbolic_repair/`

---

## Core Research Problem & Three-Stage Architecture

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

### A. Short-Term Closure (Studios, Docs & Reproducibility)

- [x] Implement **Human-Readable Belief View** interface layer (4-stage PoF/uncertainty, OOD support warnings, `REALIGN`/`REPICK` counterfactuals & isolated decision logging in [`src/webar_bbo/belief_view.py`](src/webar_bbo/belief_view.py), Web 3D Studio & Viser Studio; commit `ed9d996`).
- [x] Wire live `DualHeadGroundingNet` (`vision_grounding_portable.npz`) `vision_pred` into `compute_belief_view` in [`scripts/serve_webar_pilot.py`](scripts/serve_webar_pilot.py) and [`scripts/launch_viser_studio.py`](scripts/launch_viser_studio.py) so hidden low-PnP drift is flagged interactively upon clicking.
- [x] Capture live browser ([`web/webar_pilot/studio_3d.html`](web/webar_pilot/studio_3d.html)) and Viser Belief View screenshots/recordings for UI visual verification and figure assets.
- [x] Update group-meeting slide deck to **`v3`** (covering Stages I–III + Cap vs. Body pad-contact audit + Belief View) and integrate Belief View into [the v3 manuscript](paper/latex_v3/main.tex). See the [v3 meeting deck](presentations/webar_20261124/output/WebAR机器人技能自适应_组会汇报_v3.pptx) and [Web](output/roadmap-20261125/web_belief.png) / [Viser](output/roadmap-20261125/viser_belief.png) verification screenshots.
- [x] Configure the private SSH Git remote `backup4070` and archive raw Stage II `pilot_3k_2k` physics JSONL + rendered vision training images alongside [`experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/manifest.json`](experiments/stage_ii_virtual_space/datasets/pilot_3k_2k/manifest.json). The snapshot verifies via `sha256sum -c SHA256SUMS` from the dataset directory and syncs committed `main` revisions to `backup4070/main`.

To enable RGB prediction in Web Studio, launch the server with the AutoBio Python environment and pass `--studio3d-autobio-dir third_party/AutoBio/autobio`. Viser loads the portable checkpoint from its Studio model directory.

### B. December Compute & Modeling Extensions (RTX 4070)

- [ ] Expand Stage III held-out evaluations to `12–18` independent layouts, benchmark at least one additional LLM comparator beyond `qwen38` with per-decision latency/token tracking, and run Stage III under explicit `body_only` (`<= 82 mm`) hard contact constraints. Six added layouts completed both combined scenarios at `B=12`. SemLang succeeded on 6/6 with Qwen, 3/6 with click and 1/6 with regex. Impact succeeded on 5/6 with Qwen, 2/6 with the stage-WM baseline and 1/6 with the rule baseline. [Matched SemLang comparison](output/roadmap-20261125/suite1_new_layouts_b12/paired_extension.json) · [Matched Impact comparison](output/roadmap-20261125/suite3_new_layouts_b12/paired_extension.json) · [Body-only pilot](output/roadmap-20261125/body_only/stage_iii_eval_summary.json)
- [ ] External multi-task validation: extend beyond `50 mL` centrifuge tube transfer to additional AutoBio tasks (`third_party/AutoBio/autobio/mani_*.py`) and contact-rich `robosuite` (`NutAssembly`). The simulator-state Round Nut Assembly reference succeeds on 5/6 seeds; the 7-task × 3-seed AutoBio expert reference sweep passes **9/21** across `3/7` complete tasks (`centrifuge_5430`, `centrifuge_mini`, `thermal_cycler` at `3/3` each; `centrifuge_5910` & `thermal_mixer` hit upstream `serializer=None`, while `pipette` & `vortex_mixer` require `trimesh`), leaving closed-loop BBO optimizer transfer as next work. [Round Nut Assembly reference](output/roadmap-20261125/robosuite_round_reference.json) · [AutoBio 7-task reference sweep](output/roadmap-20261125/autobio_manipulation_references.json) · [AutoBio thermal-cycler reference](output/roadmap-20261125/thermal_cycler_reference.json)
- [ ] Upgrade **Tesla Reality View model layer**: replace decoupled vision / 20D-feature encoders with a shared scene encoder + lightweight recurrent temporal belief state carried across rollout trials. The [experimental model](src/webar_bbo/temporal_scene_model.py) completed 500-scene (`400/50/50`), 4-arm × 3-seed CUDA training/ablation: `features_gru` reduces OOD stage Brier from `0.1743` (`features_static`) to **`0.1242`** (`0.9295` joint AUROC) and `fused_gru` reaches **`0.1307`** (vs `0.1782` `fused_static`; `0.1895` empty / `0.2824` mismatched), with two explicit caveats—shuffled-order history matches archived order and naive RGB fusion (`10.78 mm`) trails 20D-only (`7.50 mm`) and standalone `DualHeadGroundingNet` (`6.300 mm`), so closed-loop ordered rollout evaluation remains open. [500-scene temporal belief ablation](output/roadmap-20261125/temporal_train/report.json)

### C. *Virtual Reality* Journal Submission Hard Evidence (Deadline: 2027-01-31)

- [ ] Execute real tabletop webcam closed-loop runs (`camera_oblique`, currently `0` trials) using printed [`web/webar_pilot/calibration_sheet_a4.svg`](web/webar_pilot/calibration_sheet_a4.svg), physical vial/rack, and an independent metric ruler to quantify px residual vs. mm height error and real low-PnP false-negative drift cases. The capture UI binds click, PnP pose and height estimates to one measurement and requires an independent ruler reading.
- [ ] Build **3DGS / SuperSplat** photorealistic benchtop backdrop: record empty physical workstation video $\to$ COLMAP/`gsplat` `.ply` $\to$ SuperSplat floater cleanup/compression (`SOG`/`SPZ`) $\to$ ArUco metric alignment $\to$ overlay Belief View for ecological-validity HRI comparisons. The [offline alignment tool](scripts/fit_splat_alignment.py) emits the bench transform and held-out anchor errors in millimeters. The [browser importer](paper/stage_ii_revision_plan.md#在演练中加载对齐后的-2d-与-3dgs) is verified with a synthetic PLY and fixed image.
- [ ] Conduct multi-participant HRI user study (IRB protocol, counterbalanced Belief View ON vs. OFF and 2D vs. 3DGS conditions, NASA-TLX & trust questionnaires). The browser [rehearsal](paper/stage_ii_revision_plan.md#浏览器演练) exercises assignment, timed rounds, condition-specific UI, ratings and log analysis using synthetic Studio scenes.
- [ ] Finalize manuscript metadata & compliance in [`paper/latex_v3/main.tex`](paper/latex_v3/main.tex): author list, affiliations, grant/funding IDs, ethics/IRB approval statement, CRediT roles, and public/anonymous code & dataset archive URLs.
