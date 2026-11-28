# Desk review requirements (source: editorial assessment pasted by the user)

Decision: desk reject with invitation to resubmit / major restructuring before peer review.

## Core strengths to preserve
- Distinguishes spatial grounding error (E_ground) from suggestion utility error (E_util); realign vs repick/explore.
- Honest reporting of null/negative results (Impact p=0.50; RGB 6.300 vs cylinder 5.413 mm; GRU 13/32 vs 14/32; unconstrained optimization favors cap).
- Engineering: MuJoCo/robosuite closed loops, browser/Viser prototypes, auditable logs.

## Hard concerns
1. Journal fit / evidence chain
   - Physical WebAR calibration executed 0 times (`camera_oblique`).
   - Real images: one annotator, 10 RoboCOIN frames, 4 stereo chessboard pairs; no 3D cylinder registration on a real tabletop.
   - Human factors: 0 participants; belief view only smoke-tested; all human feedback/timing scripted.
2. Structure
   - 30 pages main / 46 total, 21 tables, 13 figures; reads as a three-stage R&D log.
   - Reader cannot identify the single contribution.
3. Main experiment power/confounds
   - 5-arm on 12 layouts: p=1.0, p=0.375, p=0.50; time 76.0 -> 137.6 s.
   - Candidate pool 48/84 vs 512/512 confounds grounding/ranking/pool.
   - Impact prompt contains task-specific recovery heuristics (divider clearance examples).
   - Diagnostic v2 revised after inspecting v1 failures on overlap80, then re-tested on the same benchmark.
   - Appendix C Panda: without stage credit 8/10, 9/10 > full 7/10, 8/10; B4 10/10; thermal cycler no separation.
4. Realism/implementation
   - Suite 2C: first feedback physical refinement 1/5; 4/6 eventually realigned; 5/6 final success.
   - Archived residual GP kept old trust targets; mixes code fix and LLM service variation. Remove Table 19 from main evidence.
5. Minor/technical
   - Missing author/funding/competing interests/CRediT; ethics annotator/IRB pending.
   - Table 1 illegible/missing body on page 5.
   - Figures 7-13 too dense; Tables 11/17/18 column widths.
   - Code paths/identifiers in prose (`web/webar_pilot/index.html`, `scripts/launch_viser_studio.py`, `experiments/...`, `pilot_3k_2k`, `overlap80`, `multilayout6`, `wet_nocryo`, `GRASP_OK_BUT_LIFT_HEIGHT_TOO_LOW`); `qwen38` inconsistent.
   - References missing venue/DOI/arXiv for several recent entries; Snegirev et al. author list incomplete.

## Recommended Route A (Virtual Reality)
1. Controlled user study N=16-24: video+failure vs Belief View + REALIGN/REPICK counterfactuals; scenarios true drift, misleading click, false alarm; measures decision accuracy, recovery time, NASA-TLX, trust calibration.
2. Physical desktop camera calibration: ArUco + real tube/ruler; planar raycast vs cylinder-aware error under pitch; close motivation -> simulation -> reality.
3. Slim to 18-22 pages: remove stage chronology, move overlap80/archived/GRU/non-main ablations to Online Resource; expand main layouts to n=24-30; equalize candidate pools; remove prompt heuristics.

## Route B (if no human/physical evidence)
- Drop WebAR/HITL claims; retitle as agentic black-box skill recovery with stage-decomposed world models; target RA-L / RAS / Autonomous Robots; add multi-seed and leakage-free ablations.
