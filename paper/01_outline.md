# Paper Outline (v2): Human-Guided Agentic Black-Box Optimization for Robot Skill Adaptation in WebAR

**Target Venue**: *Virtual Reality* (Springer Nature) — Special Issue: *AI Agents and Multi-Agent Systems in VR/AR/MR* (`sn-jnl`, Final Submission Deadline: `2027-01-31`)
**Immediate Milestone**: Advisor First Draft (`2026-11-30` Overleaf link + PDF + editable source + 1-page progress memo `paper/progress_memo_1130.md`)

---

## Central Research Question & Two-Stage Empirical Scope

### Central Research Question (RQ)
> **When human spatial guidance entered via oblique-camera WebAR exhibits registration/pointing error $\delta_{\text{click}}$ (mm), how does its magnitude compare against the physical grasp-height sensitivity margin $\Delta h_{\text{sens}}$ (mm) of robotic tube manipulation, and how should an agentic optimizer convert stage-level failure feedback (`approach_ok`, `tube_slipped`, `stable_insert`, `failed_stage`) into autonomous exploration/verification versus targeted human re-indication under finite simulation ($B$) and human ($H$) budgets?**

### Two-Stage Scope Separation
- **Stage I — November advisor draft.** Existing 1D sensitivity and AutoBio camera projection records, 1,134 corrected 7D rollouts, a 432-rollout matched recovery comparison, and a ten-episode RoboCOIN image replay. The original frozen suite remains archived in `experiments/pilot_1130/`.
- **Stage II — December Full Benchmark & User Study** *(hypotheses & controls defined in draft; execution in Dec)*:
  - Full 7D skill space across 6 tasks, 3 prior regimes (`accurate`, `noisy`, `misleading`), real LLM optimizer comparisons (`B3_GENERIC_LLM_BBO`), multi-layout repetitions, 4 component ablations, live physical webcam trials (`camera_oblique`), and formal user evaluation testing **H1–H4**.

---

## Advisor draft deliverables

The dated milestones and evaluation scope are in [the execution plan](plan_20261130.md). The advisor package consists of the Springer-format PDF, source archive, progress memo, and annotated replay figure.

## Revised manuscript structure

1. Introduction and related work define the two failure sources and the scope of the evaluation.
2. Problem formulation and method describe the seven-parameter skill, evidence channels, the rule scheduler, and simulated execution.
3. Experimental setup documents controlled recovery, real-image replay, and the AutoBio optimization suites.
4. Results present the matched recovery comparison, RoboCOIN replay, simulated camera and grasp sensitivity tests, followed by component and held-out-layout comparisons.
5. Discussion separates real-image observability, simulated recovery, and open questions in calibrated WebAR and user interaction.

The full WebAR and scheduler studies are specified in [the revision plan](stage_ii_revision_plan.md).

**Verified BibTeX Keys (30/30 cited 1-to-1)**: `azuma1997survey`, `mayr2022userpriors`, `hvarfner2022pibo`, `gardner2014cbo`, `feith2024ibo`, `yang2024opro`, `liu2024llambo`, `ikeda2024programar`, `snegirev2026orcestra`, `abouagour2026mind`, `huang2023instruct2act`, `ren2023knowno`, `threejs`, `opencv_aruco`, `robosuite`, `mujoco`, `lan2025autobio`, `butterworth2023vial`, `chen2024tuberack`, `chen2022clearpose`, `laurent2026fmac`, `weisz2017argrasp`, `kaarlela2023xr`, `monteiro2023teachable`, `adachi2024coexbo`, `tran2025mrbo`, `ungredda2022bico`, `ungredda2023elicit`, `chen2026agenticbbo`, `wu2025robocoin`.
