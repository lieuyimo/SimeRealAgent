# Human-Guided Agentic Black-Box Optimization for Robot Skill Adaptation in WebAR

**面向 WebAR 机器人技能适应的人类引导黑盒优化智能体**

- **Target Journal**: ***Virtual Reality* (Springer Nature)** — Special Issue: *AI Agents and Multi-Agent Systems in VR/AR/MR* (`https://link.springer.com/collections/bieeejgcab`, deadline `2027-01-31`)
- **Advisor First-Draft Milestone**: `2026-11-30` (Overleaf source + PDF + [paper/progress_memo_1130.md](paper/progress_memo_1130.md))
- **v1 Archive**: Prior neuro-symbolic task repair baseline preserved at `archive/v1_neuro_symbolic_repair/`

---

## Core Research Problem & Two-Stage Roadmap

Given a fixed manipulation workflow (`grasp` $\to$ `lift` $\to$ `transport` $\to$ `insert`), an AI agent adapts a **7-dimensional continuous robot skill parameter vector**:

$$\theta = \left( h_{\text{grasp}},\ \Delta_{\text{app}},\ w_{\text{grip}},\ v_{\text{lift}},\ h_{\text{pre}},\ v_{\text{ins}},\ h_{\text{rel}} \right) \in \Theta \subset \mathbb{R}^7$$

through an expensive black-box virtual execution evaluator:

$$\theta \;\longrightarrow\; \text{Sim}(\theta) \;\longrightarrow\; \left( \text{success},\ \text{drop},\ \text{collision},\ \text{tilt},\ e_{\text{pos}},\ t_{\text{exec}},\ \text{stage\_margins} \right)$$

under both a limited simulation trial budget $B$ and a limited human interaction budget $H$.

### Stage I — November 30 Advisor Draft Pilot (`1 Tube, 1 Target Slot, 1D grasp_height`)
- Compare **WebAR oblique-camera pointing error $\delta_{\text{click}}$ (mm)** on a graduated empty tube against **1D grasp-height sensitivity margin $\Delta h_{\text{sens}}$ (mm)** on AutoBio cross-rack tube transfer.
- Data freeze on **11/28** retaining all executed successes and failures honestly in `experiments/pilot_1130/pilot_trials.{csv,jsonl}`.

### Stage II — December Full Benchmark & User Study
- Full 7D optimization across 6 tasks, 3 prior regimes, full LLM comparison (`B3_GENERIC_LLM_BBO`), multi-layout repeats, 4 ablations, and formal user evaluation.

| Date | Writing Milestone | Experiment / Log Milestone |
| :--- | :--- | :--- |
| **11/21** | Reorganize manuscript, lock RQ, Flowchart (`fig1`) & Pilot Tables (Tables 4–5) | Unified log schema, CLI (`scripts/log_pilot_trial.py`), empty log init |
| **11/22–23** | Complete Section 1 (Intro) & Section 2 (Related Work + AutoBio) | AutoBio cross-rack tube transfer reproduction (save trajectory & raw score) |
| **11/24–25** | Complete Section 4 (Method + single grasp-failure walkthrough) | Fixed-context 1D `grasp_height` sweep $\to$ Table 4 |
| **11/26–27** | Complete Sections 6, 8, 9 (Design, Discussion, Limitations) | Oblique-camera graduated-tube pointing error + `realign` vs. `repick` |
| **11/28–30** | Data freeze (11/28), full audit (11/29), Overleaf PDF + 1-page memo (11/30) | Export summary + LaTeX tables via `log_pilot_trial.py summarize` |

---

## Pilot Experiment Logging Quick-Start (Zero External Dependencies)

```bash
# Inspect current pilot trial summary (starts empty at 0 trials)
PYTHONPATH=src python3 scripts/log_pilot_trial.py summarize

# Log a real AutoBio / simulator 1D grasp_height trial
PYTHONPATH=src python3 scripts/log_pilot_trial.py add \
  --trial-id sim_001 --date 2026-11-24 --source-backend autobio_sim \
  --tube-id tube_01 --target-slot rack_B_s01 --grasp-height-mm 68.0 \
  --failed-stage none --approach-ok true --tube-slipped false --stable-insert true \
  --human-time-sec 12.0 --sim-count 1 --action-taken sweep --raw-score 1.0

# Log an oblique-camera graduated-tube pointing measurement
PYTHONPATH=src python3 scripts/log_pilot_trial.py add \
  --trial-id cam_001 --date 2026-11-26 --source-backend camera_oblique \
  --tube-id tube_grad_01 --target-slot rack_B_s01 \
  --true-height-mm 70.0 --system-est-height-mm 73.4 \
  --human-time-sec 15.0 --sim-count 0 --action-taken realign
```

---

## Directory Layout

```text
VR-webAR/
├── README.md
├── archive/
│   └── v1_neuro_symbolic_repair/           # Preserved v1 neuro-symbolic repair code & manuscript
├── experiments/
│   └── pilot_1130/                         # Clean unified 11/21–11/28 pilot logs (CSV + JSONL)
├── paper/
│   ├── 01_outline.md                       # v2 outline, central RQ, 11/21–11/30 schedule & H1–H4
│   ├── progress_memo_1130.md               # 1-page 11/30 advisor progress memo template
│   └── latex/
│       ├── main.tex                        # Overleaf-ready Springer Nature Virtual Reality (sn-jnl) manuscript
│       ├── references.bib                  # All 18 verified BibTeX references (incl. lan2025autobio)
│       ├── README_SPRINGER.md              # Overleaf upload & compilation instructions
│       └── figures/
│           ├── fig1_webar_bbo_loop.tex     # Pure-TikZ Fig. 1: WebAR Agentic BBO system flowchart
│           └── fig2_stage_credit_and_prior.tex # Pure-TikZ Fig. 2: Stage credit, revision & selective transfer
├── schemas/
│   ├── skill_params_and_eval.schema.json   # Draft 2020-12: 7D skill params, TaskContext & SkillEvalResult
│   ├── spatial_hint_and_trial.schema.json  # Draft 2020-12: WebAR hints, TransferScope & optimization logs
│   └── pilot_experiment_log.schema.json    # Draft 2020-12: Unified Nov pilot sim & camera log contract
├── scripts/
│   ├── pack_overleaf.py                    # Packages main.tex, references.bib & figures/*.tex into ZIP
│   └── log_pilot_trial.py                  # CLI for unified pilot trial init, append, summarize & LaTeX export
├── src/
│   └── webar_bbo/
│       ├── __init__.py
│       ├── protocol.py                     # 7D bounds, 4-stage subspaces, schemas, ABCs & validators
│       ├── simulator.py                    # Pure-Python 4-stage physics black-box simulator & 6 benchmark tasks
│       ├── spatial_guidance.py             # Hint-to-prior compilation, reliability revision & transfer filtering
│       ├── gp_bo.py                        # Pure-stdlib RBF Gaussian Process, Cholesky jitter, EI/PoF
│       ├── optimizers.py                   # B1–B4, FullAgenticWebARBBOOptimizer, ablations & JSONL logging
│       └── pilot_log.py                    # Unified Nov pilot trial schema, stats (delta_click vs delta_h) & export
└── tests/
    └── test_webar_bbo.py                   # Simulator, GP, guidance, 5-optimizer, transfer, pilot log & LaTeX tests
```

---

## Verification & Overleaf Packaging (Zero External Dependencies)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v && python3 scripts/pack_overleaf.py
```
