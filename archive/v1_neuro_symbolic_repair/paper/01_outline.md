# Paper Outline & Execution Blueprint

**Working Title**: Human-Guided Robot Task Programming with Dependency-Aware Neuro-Symbolic Repair in Web-Based Augmented Reality  
**中文对照题目**：面向 WebAR 机器人任务编程的神经符号复用与局部修复  
**Target Journal**: ***Virtual Reality* (Springer Nature)** — Special Issue: *AI Agents and Multi-Agent Systems in VR/AR/MR* (`sn-jnl`, Deadline: 2027-01-31)  
**Authoritative Alignment**: Synchronized with `WebAR_NeuroSymbolic_Research_Proposal.docx` (v1.0, 2026-11-20)

---

## Section-by-Section Outline (Sections 1–9 + Abstract + Declarations)

### Abstract *(Draft on Day 10; follow Proposal §12 template)*
- Frame around the thesis: different information in continuous AR spatial instruction has distinct applicability scopes; dependency-aware neuro-symbolic repair tracks intent, binding, geometry, and execution state within a restricted task language using lazy on-demand verification and local rewriting; evaluated via paired offline replay and interactive WebAR studies across task quality, total model cost, human burden, and applicability boundaries.

---

### 1. Introduction *(Polish on Day 8 — derived backwards from verified Method & Evaluation)*
- **1.1 Motivation: Video-See-Through WebAR Robot Authoring** (`Azuma 1997`)
  - Browser-based RGB video + 3D registration + virtual manipulator rehearsal on physical tabletops (tubes, racks, collection zones); no HMD or physical robot required for task programming study.
  - WebAR serves as the semantic grounding entry point (object IDs, rack-local reference frames, spatial constraints, in-situ visual rehearsal), not a mere passive backdrop.
- **1.2 The Reuse-vs-Over-Invalidation Dilemma (Gap)**
  - Spatial instructions, task semantics, object identity, geometry, and execution state have distinct validity lifetimes.
- **1.3 Connecting Spatial Instruction Semantics to Program Contracts (Innovation)**
  - Core insight: *scene change $\neq$ action illegality; rebinding $\neq$ program rewrite*.
- **1.4 Research Hypotheses (H1–H3) & Contributions (Insight)**
  - **H1**: Perturbation semantic layer (vs. visual change magnitude) dictates repair demand.
  - **H2**: Dependency blast radius governs local repair net gain and breakeven vs. full replanning.
  - **H3**: Instruction reuse lifetime (1, 4, 8 tasks) determines when structured maintenance amortizes.

---

### 2. Related Work *(Polish on Day 8 — explicit claim-by-claim positioning)*
- **2.1 AR/MR Robot Programming & Spatial Authoring**
  - **PRogramAR** (`ikeda2024programar`): spatial rules, continuous checking, rule modification, virtual preview — storing spatial instructions as rules is not blank space; we study how sparse semantic revisions propagate into multi-stage program contracts.
  - **ORCESTRA** (`snegirev2026orcestra`): MR VLM visual robot programming with digital-twin waypoints and structured plan checks.
  - **TIM** (`mcgowan2025tim`): transparent, interpretable multimodal AR memory and task guidance.
- **2.2 Multimodal LLM Task Programming & Geometric Constraints**
  - **Instruct2Act** (`huang2023instruct2act`): click + multimodal instruction to robot code + environment cache — insufficient without scope isolation and fragment-level validity contracts.
  - **ReKep** (`huang2024rekep`): relational keypoint constraints, closed-loop geometry optimization, stage fallback.
  - **KnowNo** (`ren2023knowno`): uncertainty alignment and asking humans for help — we adopt explicit, auditable clarification rules rather than claiming generic help-seeking as novel.
- **2.3 Incremental Dependency Maintenance & Plan Repair**
  - **MIND** (`abouagour2026mind`): streaming instruction dependency compilation and incremental semantic/target maintenance — direct method neighbor; evaluated via fair `B4` baseline sharing identical inputs.
  - **Plan Stability** (`fox2006planstability`): structural preservation and plan stability metrics during plan repair.

---

### 3. Problem Formulation & System Model *(Day 1–2)*
- **3.1 Video-See-Through WebAR Dual-State Model**
  - $\mathcal{S}_t = \langle \mathcal{S}_t^{\text{real}}, \mathcal{S}_t^{\text{sim}}, T^{\text{cam}\leftarrow\text{world}}_t, v_t \rangle$ with round-boundary snapshot sync invariant and explicit state provenance `StateSource` $\in \{\texttt{observed}, \texttt{simulated}, \texttt{unknown}\}$.
- **3.2 Spatial Instruction Semantics & Binding Polymorphism**
  - $g = \langle \text{id}, \tau_{\text{bind}}, \sigma, \mathcal{F}_{\text{ref}}, \tau_{\text{time}}, \omega_{\text{scope}}, \text{allow\_sub}, \kappa_{\text{constraint}}, \nu_g, \text{status} \rangle$.
  - Emphasize `allow_substitution`: explicit user targets (`"T2 must go to B2"`) forbid silent fallback to `B3`.
- **3.3 Three-Level Validity Separation**
  - Action Legality vs. Selection Compliance (`satisficing` vs. `optimal_order`) vs. Intent Adequacy.

---

### 4. Methodology: Dependency-Aware Neuro-Symbolic Repair *(Day 2)*
- **4.1 Neuro-Symbolic Division of Responsibility**
- **4.2 Restricted JSON Task Program DSL & Task-Level Decapping**
  - 11-skill library + `skill_step` / `conditional_branch` / `batch_loop` (`item_overrides`).
  - Three-state cap model: `CapState` $\in \{\texttt{attached}, \texttt{loose}, \texttt{detached}\}$ backed by simulated `cap_rel_angle_rad` and `cap_axial_disp_m` (never assuming success from LLM action output alone).
- **4.3 Four-Tuple Dependency Representation $D(p)$**
  - $\langle D_{\text{intent}}, D_{\text{binding}}, D_{\text{geometry}}, D_{\text{state}}, \text{footprint\_complete} \rangle$.
  - Tracks candidate sets, negative occupancy footprints (`slot_empty`), swept-corridor AABBs, state provenance (`required_source`), and enforces `footprint_complete=False` conservative fallback on `custom_unverified` predicates.
- **4.4 Lazy Frontier Re-Verification & Tier 0–5 Escalation (Algorithm 1)**
  - `dependency_closure` marks affected nodes `stale_pending_reverify` (`VerificationStatus`), verifying only the next executable frontier on demand; future nodes remain `stale_pending_reverify` until reached.
  - Enforces all 4 execution constraints: (1) shared pre-action safety checks; (2) entry/exit interface validation against preserved fragments; (3) optimistic version check against concurrent state updates during LLM latency; (4) explicit-target non-substitution (`allow_substitution=False`).
- **4.5 Architectural Separation from Incremental Causal Repair (`B4`)**
  - Explicit capability table separating `B1`–`B4` and `FULL_DEPENDENCY_AWARE_NS` under identical raw perception/ID/corridor inputs.

---

### 5. WebAR System Implementation *(Day 5)*
- **5.1 Three.js Video-See-Through Interface & Dual-State Rendering** (`threejs`)
- **5.2 OpenCV ArUco/PnP Registration & Round-Boundary Sync** (`opencv_aruco`)
- **5.3 Python robosuite/MuJoCo Virtual Robot Backend** (`robosuite`, `mujoco`, kinematic weld + task-level decapping)
- **5.4 WebSocket Protocol & 6-Module Architecture** (`scene_registry`, `task_dsl`, `dependency_index`, `repair_engine`, `skill_executor`, `event_log`)

---

### 6. Experimental Setup *(Day 5 — aligned with Proposal §8)*
- **6.1 Three Task Families**: Selection & Transfer; Decapping Workflow; Continuous Batch & Structural Revision.
- **6.2 Perturbation Taxonomy & Structural Revisions**: 7 base conditions + composite events + structural revisions defeating `B1_PARAM_BT` + explicit-target conflict (`allow_substitution=False`).
- **6.3 Baselines (`B1`–`B4` + Full Method) & Shared Fairness Foundation**
- **6.4 Five-Axis Ablations & Diagnostics** *(budgeted separately from main 420-sequence run)*:
  1. Generic conservative vs. instruction-scoped dependencies (same raw inputs);
  2. Local vs. whole-program verification under identical representation;
  3. Local vs. whole-program LLM repair under identical dirty detection;
  4. **Lazy frontier on-demand vs. eager all-dirty re-verification** (measuring wasted re-checks when overwritten by subsequent events);
  5. Controlled blast-radius sweep (`single_item` $\to$ `single_station` $\to$ `batch` $\to$ `global`) for H2 breakeven.
- **6.5 Five Evaluation Dimensions**:
  1. **Task Quality**: sequence completion rate, wrong object/target, constraint violations, stale-constraint errors, plan edit distance — explicitly separating **rejected candidate programs** from **actual execution failures**;
  2. **Model Cost**: input/output tokens across initial generation, structuring, summary, patch, retry, clarification (plus logical vs. cached tokens if prefix caching is used);
  3. **Human Cost**: initial authoring time, correction seconds, clarification turns, clicks;
  4. **System Cost**: calibration/setup time, dependency index maintenance, symbolic/geometry checking, sim/render latency;
  5. **Mechanism Diagnostics**: `dirty_fragment_ratio`, `reverified_count`, `reused_without_recheck_count`, `local_patch_fragment_count`, `event_to_recovery_ms`, `candidate_rejected_count`.
- **6.6 Study A & Study B Budgets**:
  - **Study A Pilot**: $6 \times 4 \times 3 = 72$ short runs (`B1`, `B4`, `Full`).
  - **Study A Main**: $12 \text{ held-out scenarios} \times 7 \text{ conditions} \times 5 \text{ methods} = 420 \text{ sequences} \times 4 \text{ tasks} = 1,680 \text{ executions}$ (clustered CIs by scenario family; train/test split by layout, item arrangement, targets, and event sequence).
  - **Study B Interactive WebAR**: 4–6 pilot $\to$ 20–24 formal participants, $2 \times 2$ design (`Text vs. AR Spatial Pointing` $\times$ `Plain Cache vs. Full Method`), 3-task sequences, counterbalanced across matched layouts. Explicit boundary note: comparing against explicit rule editors requires adding a PRogramAR-style condition.

---

### 7. Evaluation & Analysis *(Day 6–7)*
- **7.1 Main Offline Replay Comparison (Study A)**
- **7.2 Hypothesis Verification (H1–H3)**
- **7.3 Five-Axis Ablation Study**
- **7.4 Failure Cases & Negative Controls**
- **7.5 Study B Interactive Study Design & Placeholder Results Table**

---

### 8. Discussion, Limitations, and Threats to Validity *(Day 9)*
- Known IDs/racks & planar ArUco markers (no monocular transparent tube 3D reconstruction); virtual rehearsal only (no physical torque/force claim).
- Role of public egocentric video benchmarks: **IndustReal** (WACV 2024 step-recognition dataset handling execution errors — explicitly *not* NVIDIA's IndustReal robotic assembly method) and **HoloAssist** (ICCV 2023 human interventions) — useful for step-state monitoring & realistic revision design, not counterfactual replay.

---

### 9. Conclusion *(Day 9)* + Mandatory Springer `Declarations`

---

## 6×4 Pilot Replay Matrix (72 Runs across B1, B4, and Full Method)

| Scenario | Task Family | C1: Display / Rigid Frame | C2: Binding / Occupancy | C3: Scoped Exception + Conflict | C4: Structural Revision + Obstacle |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **S1** | Selection & Transfer | `camera_move` + `RackOut` shift $+12\text{ cm}$ | `T1`$\leftrightarrow$`T3` swap + `B2` occupied | Single-batch `BufferZone` route + expiry; plus `allow_substitution=False` conflict test | Insert `avoid_zone` + conditional check before placement (defeats B1) |
| **S2** | Selection & Transfer | `camera_move` + `RackIn` shift $-8\text{ cm}$ | `RackOut.B1` freed under `satisficing` (`B2` kept) + tube swap | Single-item priority override + `batch_advance` expiry | Conditional fallback branch `if slot_occupied: BufferZone` + corridor obstacle (defeats B1) |
| **S3** | Selection & Transfer | Independent `RackIn` & `RackOut` rigid shifts | `RackOut.B1` freed under `optimal_order` (Level 2 rebind to `B1`, 0 LLM) | Temporary `single_item` pin to `B4` + expiry | Post-place verify branch + fixture avoid zone (defeats B1) |
| **S4** | Decapping Workflow | $45^\circ$ camera orbit + `DecapStation` shift | `T2`$\leftrightarrow$`T5` swap + `B1` occupied | `T2` `"keep cap"` (`single_item`) + `"T2 must go B2"` conflict (`TIER4_CLARIFY_USER`) | `sim_outcome_anomaly`: cap stays `loose` / clamp fails $\to$ retry/fallback branch (defeats B1) |
| **S5** | Decapping Workflow | `camera_move` + dual rack shift | Mid-batch `T1`$\leftrightarrow$`T4` swap + `B1` freed (lazy frontier avoids eager re-checks) | Item #2 `"keep cap"` while `current_batch` avoid-zone persists | Structural revision: `"verify tube_uncapped (CapState==detached); retry once else BufferZone"` (defeats B1) |
| **S6** | Continuous Batch & Revision | `camera_move` + `RackOut` shift + `real_resync` | `tube_swap` + `slot_occupancy_change` + outside-corridor obstacle | Composite `single_item` expiry + `current_batch` target shift + `batch_advance` | Global structural revision across batch (tests H2 blast-radius breakeven vs. B2) |
