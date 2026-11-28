# External `robosuite` (`NutAssemblyRound`) 7D BBO Summary

- Budget: `B=12`, `H=2`, seeds `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`, total rollouts `1440`, runtime errors `0`

| Regime | Method | Success | Mean Obj | First Succ Trial | Mean Queries | Simulated Hint Sec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| noisy | B1_STANDARD_CBO | 2/10 (20.0%) | 0.5512 | 7.00 | 0.00 | 0.0 |
| noisy | B2_STATIC_PRIOR_BO | 6/10 (60.0%) | 0.4761 | 4.50 | 0.00 | 8.5 |
| noisy | B4_INTERACTIVE_BO | 10/10 (100.0%) | 0.4663 | 5.50 | 2.00 | 15.0 |
| noisy | FULL_NO_STAGE_CREDIT | 8/10 (80.0%) | 0.4525 | 3.75 | 1.10 | 16.8 |
| noisy | FULL_NO_PRIOR_REV | 8/10 (80.0%) | 0.4659 | 4.00 | 1.10 | 12.9 |
| noisy | FULL_AGENTIC_WEBAR_BBO | 7/10 (70.0%) | 0.4875 | 3.14 | 1.10 | 12.9 |
| misleading | B1_STANDARD_CBO | 2/10 (20.0%) | 0.5512 | 7.00 | 0.00 | 0.0 |
| misleading | B2_STATIC_PRIOR_BO | 0/10 (0.0%) | -- | -- | 0.00 | 8.5 |
| misleading | B4_INTERACTIVE_BO | 10/10 (100.0%) | 0.4663 | 5.50 | 2.00 | 15.0 |
| misleading | FULL_NO_STAGE_CREDIT | 9/10 (90.0%) | 0.4317 | 4.56 | 1.50 | 19.8 |
| misleading | FULL_NO_PRIOR_REV | 7/10 (70.0%) | 0.4763 | 4.00 | 1.00 | 12.5 |
| misleading | FULL_AGENTIC_WEBAR_BBO | 8/10 (80.0%) | 0.4631 | 4.25 | 1.20 | 13.3 |

## Descriptive Counts Across Both Hint Regimes

The two regimes reuse environment seeds. McNemar tests are reported by regime in the JSON.

- vs `B1_STANDARD_CBO`: Full `15/20` vs `4/20` (Full-only `11`, Comp-only `0`)
- vs `B2_STATIC_PRIOR_BO`: Full `15/20` vs `6/20` (Full-only `10`, Comp-only `1`)
- vs `B4_INTERACTIVE_BO`: Full `15/20` vs `20/20` (Full-only `0`, Comp-only `5`)
- vs `FULL_NO_STAGE_CREDIT`: Full `15/20` vs `17/20` (Full-only `0`, Comp-only `2`)
- vs `FULL_NO_PRIOR_REV`: Full `15/20` vs `15/20` (Full-only `1`, Comp-only `1`)
