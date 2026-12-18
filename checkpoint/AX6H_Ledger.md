# AX6H — Personnel-conditioned defensive help, nested qualification
Date 2026-12-17. Development experiment executed, no model/rating/attribution freeze. Protocol fixed before outputs (AdvantageX_AX6H/PROTOCOL.md). Same AX5B target and AX6G population: 55,013 states, 1,581 chances, 10 games; forward 38,330 states, 1,085 chances, 7 games; 5,457 exact fallback states in earliest forward fold, leaving 32,873 supported states. Provider-quality weighted nominal expected points of first qualifying shot in next 75 frames within chance (zero if none). Not actual points, possession value, or causal rating. Prior development exposure; no independent external games.
## Method
AX6G exact nested base predictions; 100 distinct historical profiles with outer and inner validation exclusions for other-game history, strictly earlier dates; same-game earlier completed chances only. 17 outer game folds; 192 residual fits (16 supported folds x 2 fit objectives x 6 candidates). Fixed ridge10, zero intercept, ±.35 logit caps, no conditional quality update. Geometry-help residual trained first, role residual atop its matched predictions; outer outcomes never used in fitting. Role-only baseline provided. 27 role features, 11 explicit help-role interactions, 38 full, 9 shooting block features. Historical propensity not immutable player identity or shooting efficiency. Provider matchup/scheme annotation used only as retrospective evaluation (historical coverage counts available before the chance).
## Results
| Fit objective / candidate | Held state RMSE | Forward state RMSE | Held chance RMSE | Forward chance RMSE | Held/forward class LL |
|---|---:|---:|---:|---:|---|
| state / base | 0.404126 | 0.407496 | 0.471460 | 0.473764 | 0.643658/0.645047 |
| state / base_role | 0.404061 | 0.407520 | 0.471556 | 0.473811 | 0.643451/0.645038 |
| state / help_geometry | 0.404110 | 0.407770 | 0.471377 | 0.473693 | 0.643495/0.645728 |
| state / help_shoot | 0.404070 | 0.407762 | 0.471398 | 0.473709 | 0.643393/0.645672 |
| state / help_role | 0.404048 | 0.407783 | 0.471484 | 0.473721 | 0.643292/0.645747 |
| state / help_interactions | 0.404111 | 0.407771 | 0.471377 | 0.473694 | 0.643497/0.645730 |
| state / help_full | 0.404049 | 0.407784 | 0.471484 | 0.473722 | 0.643294/0.645750 |
| chance / base | 0.407896 | 0.412170 | 0.464211 | 0.466758 | 0.658314/0.664012 |
| chance / base_role | 0.407653 | 0.412236 | 0.464152 | 0.466800 | 0.657800/0.664297 |
| chance / help_geometry | 0.407923 | 0.413617 | 0.464136 | 0.466819 | 0.658108/0.667374 |
| chance / help_shoot | 0.407743 | 0.413463 | 0.464051 | 0.466802 | 0.657740/0.667039 |
| chance / help_role | 0.407665 | 0.413542 | 0.464080 | 0.466833 | 0.657568/0.667370 |
| chance / help_interactions | 0.407924 | 0.413618 | 0.464136 | 0.466819 | 0.658111/0.667378 |
| chance / help_full | 0.407667 | 0.413543 | 0.464080 | 0.466834 | 0.657570/0.667373 |

State objective: held full-role improves state RMSE only ~0.019% relative to geometry-help; forward full-role worsens state RMSE relative to both geometry-help and original base. Shooting block partially rescues forward geometry-help but does not beat original base. Forward geometry-help state MSE delta +.000223 ([+.000025,+.000493], 1 game improved). Forward state help-shoot vs geometry-help delta -.00000641 (CI crosses zero). Chance-weighted help-shoot vs matched help geometry forward state MSE -.000127 (game bootstrap [-.000189,-.000068], 6 games improved), but remains adverse vs original chance base and equal-chance CI crosses zero. Explicit interaction-only increments essentially null/adverse. Held results cannot override forward results. Do not promote any adjustment. Small game clusters, overlapping cohorts, no multiplicity correction; bootstrap diagnostic not independent confirmation.
## Assignment and support
All 55,013 states: 46,121 complete provider bijections; slot agreement 91.361% on 255,042 unique labelled slots; complete-bijection exact agreement 81.113%; 95.612% on 133,506 qualified labelled offball slots, 93.057% on 26,140 labelled helper slots (gate >=.1). 41,555 states have >=1 qualified offball slot, 22,783 >=1 help geometry slot. Forward 28,839 / 15,648; 7,863 have help-perimeter player history >=20 chances. 24,214 carrier20; 16,464 all-offball20; 31,934 scheme20. Geometry represents current minimum-distance assignment, not responsibility, intent, actual help or scheme causality. Matchup annotations may share source tracking assumptions and are not independent video ground truth.
## Acceptance and next step
Independent audit PASS: 55,013 source labels reconstructed, 1,581 chances, 100 profile split receipts, 192 fit receipts, 1,302 metric cohorts, independently recomputed optimal assignment and second-best margin using Hungarian algorithm and edge exclusion, help gates and provider matchups, exact old base and fallback; probability sum error 2.22e-16; max assignment margin and help-gate error 0. Fit receipts checked, not independent gradient reapplication; exact replay will separately reconstruct profile counts and coefficients. Per-game metrics in acceptance.json. No role, value or attribution freeze. Next AX6I: test temporal assignment persistence, switch ambiguity, recovery and rotation paths with outcome-blind donor/receiver linkage; qualify against provider interval transitions and support, then prospectively test incremental value with matched geometry, preserving abstention. Investigate independent match availability and verify actual coverage from evidence, rather than forcing more residual features. Keep unadjusted geometry baseline for development, chance base separate estimand. Retain immutable Master_Data.zip and latest cumulative checkpoint.

## Isolated replay
PASS: authenticated 328 candidate payloads and original source from fresh extraction, reproduced all seven AX6H output hashes exactly. Final package adds replay receipt; previous stages authenticated, not rerun.
