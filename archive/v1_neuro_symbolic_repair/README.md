# Human-Guided Robot Task Programming with Dependency-Aware Neuro-Symbolic Repair in Web-Based Augmented Reality

**面向 WebAR 机器人任务编程的神经符号复用与局部修复**

- **Target Journal**: ***Virtual Reality* (Springer Nature)** — Special Issue: *AI Agents and Multi-Agent Systems in VR/AR/MR* (`https://link.springer.com/collections/bieeejgcab`)
- **Submission Deadline**: 2027-01-31
- **Authoritative Proposal**: Synchronized with `WebAR_NeuroSymbolic_Research_Proposal.docx` (v1.0, 2026-11-20)
- **Sprint Goal**: 10-Day First-Draft & Offline Replay MVP Sprint (started 2026-11-20)
- **Current Milestone**: **Day 3** — Decoupled 6-Module Offline Replay Engine (`B1`–`B4` + `FULL_DEPENDENCY_AWARE_NS`), Ablations, Skill Executor & JSONL Event Logger

---

## Core Research Thesis

When a human operator programs and revises virtual robot manipulation tasks in video-see-through WebAR, spatial instructions carry heterogeneous **binding semantics** (`object_id`, `slot_role`, `dynamic_selector`, `zone_constraint`), **reference frames**, **evaluation timings** (`at_confirm` vs. `per_execution`), **substitution rules** (`allow_substitution`), and **scope lifecycles** (`single_item`, `current_batch`, `persistent_class`).

By coupling these instruction semantics to multi-stage program contracts via a **four-tuple dependency representation**:

$$D(p) = \langle D_{\text{intent}}(p),\ D_{\text{binding}}(p),\ D_{\text{geometry}}(p),\ D_{\text{state}}(p) \rangle$$

alongside state provenance (`observed`, `simulated`, `unknown`), task-level three-state decapping (`attached`, `loose`, `detached`), and **lazy frontier re-verification** (`stale_pending_reverify`), the repair engine escalates incrementally from zero-cost display registration and frame-relative parameter updates to policy-aware rebinding, bounded symbolic repair, targeted user clarification, and minimal subgraph LLM patching with optimistic concurrency verification.

---

## Directory Layout & 6-Module Architecture

```text
VR-webAR/
├── README.md
├── paper/
│   ├── 01_outline.md                       # Full publication outline (Sec 1–9), ablations & 6×4 matrix
│   ├── 02_formalization_and_algorithm.md   # Formal model, CapState, StateSource, lazy Algorithm 1, B1–B5
│   └── latex/
│       ├── main.tex                        # Overleaf-ready Springer Nature Virtual Reality (sn-jnl) manuscript
│       ├── references.bib                  # All 16 verified BibTeX references from the proposal
│       ├── README_SPRINGER.md              # Overleaf & local compilation guide
│       └── figures/
│           ├── fig1_webar_architecture.tex # Pure-TikZ Fig. 1: Dual-state WebAR grounding loop
│           └── fig2_repair_pipeline.tex    # Pure-TikZ Fig. 2: Tier 0–6 lazy frontier repair pipeline
├── scripts/
│   └── pack_overleaf.py                    # Packages main.tex, references.bib & figures/*.tex into ZIP
├── schemas/
│   ├── instruction_and_binding.schema.json # Draft 2020-12: binding types, scopes, allow_substitution
│   ├── task_program.schema.json            # Draft 2020-12: DSL, 4-tuple D(p), StateSource, VerificationStatus
│   └── replay_event.schema.json            # Draft 2020-12: dual-world state, CapState, MechanismDiagnostics
├── examples/
│   ├── task_decap_batch.json               # Concrete 3-tube decap-and-transfer program
│   └── replay_scenario_sample.json         # Concrete 7-event composite + explicit-conflict scenario
├── src/
│   └── webar_ns/
│       ├── __init__.py                     # Package exports
│       ├── protocol.py                     # Pure-stdlib dataclasses, enums, serialization & strict validators
│       ├── contracts.py                    # MethodId (B1–B4 + Full), capability matrix, MechanismDiagnostics
│       ├── scene_registry.py               # Dual real/sim state, frame transforms, selectors & apply_event
│       ├── task_dsl.py                     # DSL traversal, frontier extraction, splicing & canonical builder
│       ├── dependency_index.py             # 4-tuple D(p), 3-level validity checks & flat B4 causal invalidation
│       ├── skill_executor.py               # Shared safety gate, weld grasp & 3-state CapState decapping
│       ├── repair_engine.py                # B1-B4 & Full backends, AblationConfig & DeterministicMockLLMAdapter
│       └── event_log.py                    # ReplayRunner, JsonlEventLogger & 4-pillar summary aggregator
└── tests/
    ├── test_contracts.py                   # Schema, protocol invariants, contracts & Overleaf lint tests
    └── test_replay_engine.py               # 5-method replay, policies, ablations & execution constraint tests
```

---

## 10-Day First-Draft Sprint Roadmap

| Day | Core Deliverable | Status |
| :--- | :--- | :--- |
| **Day 1** | Synchronize with Proposal v1.0, build Springer `sn-jnl` LaTeX scaffold (`paper/latex/`), update Schemas & Python contracts | **Done** |
| **Day 2** | Write full **Sections 3–4** prose + pure-TikZ **Fig. 1–2** + **Tables 1–6** directly in Overleaf-ready `main.tex` & `pack_overleaf.py` | **Done** |
| **Day 3** | Implement 6-module offline replay MVP + `B1`–`B4` & `FULL_DEPENDENCY_AWARE_NS` + ablations + unit tests | **Done (Current)** |
| **Day 4** | Run 6×4×3 = 72 pilot replay suite + export JSONL cost/diagnostic logs | Planned |
| **Day 5** | Flesh out **System Implementation** & **Experimental Setup** in `paper/latex/main.tex` | Planned |
| **Day 6** | Generate pilot plots/tables & draft **Evaluation & Analysis** (H1–H3) | Planned |
| **Day 7** | Run & write 5-axis **Ablation Study** & **Failure Case Analysis** (H2 breakeven) | Planned |
| **Day 8** | Polish **Introduction** (Gap–Innovation–Insight) & **Related Work** (16 citations) | Planned |
| **Day 9** | Finalize **Discussion / Limitations / Conclusion** + Springer `Declarations` + visual polish | Planned |
| **Day 10** | Finalize **Abstract**, check cross-references, citations, symbol parity, and export `dist/webar_ns_overleaf.zip` | Planned |

---

## Verification & Overleaf Packaging

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 scripts/pack_overleaf.py
```
