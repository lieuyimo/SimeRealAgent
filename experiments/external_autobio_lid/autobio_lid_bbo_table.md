# AutoBio thermal-cycler lid closure (UR5e, Robotiq 2F-85) 7D BBO Summary

- Budget: `B=12`, `H=2`, seeds `[3, 4, 5, 6, 7, 8]`, total rollouts `864`, runtime errors `0`

| Regime | Method | Success | Mean Obj | First Succ Trial | Mean Queries | Simulated Hint Sec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| noisy | B1_STANDARD_CBO | 6/6 (100.0%) | 0.5738 | 5.50 | 0.00 | 0.0 |
| noisy | B2_STATIC_PRIOR_BO | 6/6 (100.0%) | 0.5792 | 1.00 | 0.00 | 8.5 |
| noisy | B4_INTERACTIVE_BO | 6/6 (100.0%) | 0.5792 | 3.50 | 2.00 | 15.0 |
| noisy | FULL_NO_STAGE_CREDIT | 6/6 (100.0%) | 0.5782 | 1.00 | 0.00 | 8.5 |
| noisy | FULL_NO_PRIOR_REV | 6/6 (100.0%) | 0.5793 | 1.00 | 0.00 | 8.5 |
| noisy | FULL_AGENTIC_WEBAR_BBO | 6/6 (100.0%) | 0.5793 | 1.00 | 0.00 | 8.5 |
| misleading | B1_STANDARD_CBO | 6/6 (100.0%) | 0.5738 | 5.50 | 0.00 | 0.0 |
| misleading | B2_STATIC_PRIOR_BO | 4/6 (66.7%) | 0.5361 | 10.25 | 0.00 | 8.5 |
| misleading | B4_INTERACTIVE_BO | 6/6 (100.0%) | 0.5792 | 3.50 | 2.00 | 15.0 |
| misleading | FULL_NO_STAGE_CREDIT | 6/6 (100.0%) | 0.5777 | 4.00 | 1.00 | 16.0 |
| misleading | FULL_NO_PRIOR_REV | 6/6 (100.0%) | 0.5792 | 4.00 | 1.00 | 12.5 |
| misleading | FULL_AGENTIC_WEBAR_BBO | 6/6 (100.0%) | 0.5760 | 4.00 | 1.00 | 12.5 |

## Descriptive Counts Across Both Hint Regimes

The two regimes reuse environment seeds. McNemar tests are reported by regime in the JSON.

- vs `B1_STANDARD_CBO`: Full `12/12` vs `12/12` (Full-only `0`, Comp-only `0`)
- vs `B2_STATIC_PRIOR_BO`: Full `12/12` vs `10/12` (Full-only `2`, Comp-only `0`)
- vs `B4_INTERACTIVE_BO`: Full `12/12` vs `12/12` (Full-only `0`, Comp-only `0`)
- vs `FULL_NO_STAGE_CREDIT`: Full `12/12` vs `12/12` (Full-only `0`, Comp-only `0`)
- vs `FULL_NO_PRIOR_REV`: Full `12/12` vs `12/12` (Full-only `0`, Comp-only `0`)
