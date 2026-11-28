# Cover letter（重投草稿）

> 数据回填后再定稿；不要现在发送。

Dear Editor,

We thank you for the editorial assessment of our manuscript “Recovering from Unreliable Spatial Guidance in Simulated Robot Manipulation: A WebAR Belief-View System for Stage-Decomposed Skill Adaptation,” submitted to the *Virtual Reality* special issue on AI Agents and Multi-Agent Systems in VR/AR/MR.

We agree with the central criticism: the previous version was a simulation-and-prototype draft, not a *Virtual Reality* paper. The revision makes the following changes.

1. **Human evidence.** We specify a protocol for a within-subject operator study (N=24), to be preregistered, that measures the first recovery decision (REALIGN / REPICK / CONTINUE) across true-drift, misleading-click, and false-alarm scenarios. The study holds viewpoint, available actions, time limit, and simulation backend fixed; only the information panel changes. The primary analysis is a participant-level paired sign-flip permutation on pooled first-choice accuracy; a logistic mixed-effects model with participant and vignette random intercepts is a secondary sensitivity analysis.
2. **Physical evidence.** We specify a tabletop calibration protocol against an independent ruler: 120 measured clicks across three camera elevations, two distances, and two board offsets, with the same pixel click fed to the planar-raycast and cylinder-aware estimators. We report bias, MAE, RMSE, the PnP-vs-height-error relation, and the low-PnP/high-error tail.
3. **Structure.** The main manuscript is 24 pages (about 20 pages of body text) and contains seven tables and three figures; a separate 19-page supplement contains the stage-level diagnostics, external-task matrices, temporal ablation, and archival runs.
4. **Statistics.** The main comparison is now a 24-layout live confirmatory run with 0 fallbacks and 0 API errors: planar 0/24, cylinder 11/24, RGB 13/24, compiled 21/24, full 23/24. Full versus RGB is 10 gains/0 losses (exact p=0.00195); compilation adds +24.0 percentage points at the trial level (Holm p=0.0002); the Impact increment is +5.6 points (Holm p=0.22), which remains uncertain. A matched-candidate planar arm also solved 0/24, so the gain is not a candidate-pool artifact. A generic-prompt ablation solved 7/12 versus 11/12 for compiled, so the task-specific examples contribute materially.
5. **Honesty.** We retain the negative results (GRU 13/32 vs 14/32; RGB 6.300 vs cylinder 5.413 mm), report Suite 2C as 1/5 first-feedback refinement and 4/6 ever-realign, and move the archived residual-GP run out of the main evidence chain.

The revision is designed to match the journal’s scope: it evaluates a WebAR/VR interaction artifact with human operators and a physical camera, while keeping the simulation evidence auditable. The operator and calibration studies are protocols until ethics approval and data collection. We would be grateful for reconsideration.

Sincerely,
[Authors]
