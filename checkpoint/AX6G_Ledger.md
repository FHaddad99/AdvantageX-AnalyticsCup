# AX6G — Tactical calibration and weighting separation
Date 2026-12-17. Status: development analysis executed, no model/rating/attribution freeze. Fadi's personnel/tactical question continues from AX6D–F. Protocol: AdvantageX_AX6G/PROTOCOL.md. Same population and target as AX6F: 55,013 frames/states, 1,581 chances, 10 games; 38,330 states / 1,085 chances / 7 chronological held-out games (earlier three warm-up). Provider-quality-weighted nominal expected points of first qualifying next-3s shot, otherwise zero. This is not actual scoring, full possession value, or a causal offensive/defensive rating. Prior development exposure; no new independent games. 
Nested calibration: 124 distinct base fits (state/chance, training-only transforms), 17 outer folds, 96 calibrator fits; on first forward fold 5,457 states exact fallback because only one eligible inner validation game; supported forward 32,873 states / six games. Held fold inner fit excludes both held and inner validation games, forward uses strictly earlier games only. All 1,304,426 inner prediction rows retained. Numerical refinement same convex objective, not tuned to outer results. Role models retained immutable as comparators: new nested role calibration deferred pending double exclusion of profile histories. 

## Results
| Model | Held state RMSE | Forward state RMSE | Held chance RMSE | Forward chance RMSE | Held/forward class logloss |
|---|---:|---:|---:|---:|---|
| AX6F state base exact | .404126 | .407496 | .471460 | .473764 | .643658/.645047 |
| Chance-weighted base | .407896 | .412170 | .464211 | .466758 | .658314/.664012 |
| State global probability | .404188 | .408217 | .471695 | .474596 | .643089/.644485 |
| State global quality | .404131 | .407820 | .471508 | .473256 | .643658/.645047 |
| State global full | .404198 | .408473 | .471755 | .473985 | .643089/.644485 |
| State regime full | .404218 | .408766 | .472075 | .474206 | .642936/.645660 |
| State chance global | .406973 | .413046 | .465123 | .469441 | .652609/.655244 |
| State chance regime | .407163 | .413518 | .464797 | .469132 | .653251/.656734 |
| Chance global | .408341 | .415574 | .464375 | .467807 | .658726/.666223 |
| Chance regime | .408203 | .415707 | .464143 | .467887 | .658050/.666573 |
| AX6F joint local | .403791 | .407786 | .471242 | .474497 | .646316/.647508 |
| AX6F role shoot | .404087 | .407468 | .471464 | .473784 | .643562/.644945 |
| AX6F role combined | .404062 | .407442 | .471558 | .473781 | .643452/.645019 |

Chance base vs state base: chance weighted MSE delta -.006782 held (95% game bootstrap [-.010501,-.002757], 9/10 games), -.006589 forward ([-.011146,-.001163], 5/7), state MSE adverse +.003061 and +.003831 (both CI exclude zero). Chance bias moves -.06199 to -.00182 held and -.06290 to -.00435 forward, while state bias moves -.00031 to +.05185 and +.00541 to +.05737. Not dominance: equal-chance versus equal-state are different estimands; continuous state sampling is near fixed cadence but missingness and unequal chance durations preclude exact wall-clock claim. No aggregation of these probabilities as realized scoring.
Global probability calibration forward class LL improves .000561 (CI crosses zero), but EP MSE +.000588 ([+.000217,+.000961]); tactical regime correction forward EP MSE +.001036 ([+.000480,+.001752]) and class LL worsens. Global quality-only slightly improves forward chance RMSE, but uncertainty crosses zero and state loss adverse. Do not promote calibration. Held-state role gains at most ~0.016% RMSE and forward ~0.013%, still exploratory. Role effects not isolated scheme causality.

## Tactical diagnostics
Valid source-event records in eligible chances: 589 drives, 1,417 picks, 380 handoffs, 999 off-ball screens; only intervals/trailing event windows and valid lineup/team records. Held eligible states: drive 6,652, pick 6,837, handoff 1,803, off-ball screen 4,039; forward 4,713/4,780/1,208/2,808. Cohorts may overlap. Forward uncalibrated state RMSE: active drive .511851, recent pick .451826, recent handoff .384928, recent off-ball screen .320242; late clock <=3s .498409 vs >8s .397153. Different conditional populations, not causal effect comparisons. Forward tactical regime correction worsens three of four action strata, slightly improves handoff. Forward role combined shows tiny changes in those strata, not a confident role-conditioned improvement. Historical scheme20 support 31,934 forward states, historical scheme activated in 9,691; actual on-court help not labelled or inferred; lane helper geometry is merely a proximity proxy. Provider coverage labels tied to picks/handoffs only, retrospective. 43 named cohorts (including 15 provider masks) reported, not independent tests.

## Validation and decision
Independent acceptance PASS: 55,013 source rows, 1,581 chances, 124 base receipts, 96 calibration fits, 1,105 metric cohorts, 15 tactical masks, 5,457 exact fallback states, maximum gradient 9.69e-8, max application error 0, max probability error 4.44e-16; all four AX6F references exact. Preserve uncalibrated state hurdle-local as main interpretable development comparator; joint-local and AX6F role variants retained. Chance base is a separate promising chance-balanced estimator, not a replacement or finalized aggregate metric. No freeze. 
Next AX6H: role-context identification under double-excluded nested history, investigate shooter/non-shooter and slasher propensity with support-aware player-specific partial pooling, role-conditioned off-ball help geometry and prospective current screen-coverage proxies; compare incremental predictive value to matched geometry and both weighting objectives. Explicitly distinguish actual defensive assignment, historical scheme tendency, observed event coverage and inferred help opportunities; qualified labelled validation before claims. Consider additional independent eligible matches if available, otherwise disclose limited generalization. No exact attribution rerun until value qualification. Preserve original Master_Data.zip and cumulative checkpoint.

## Isolated replay
Fresh extraction authenticated 315 candidate payloads and immutable source. AX6G stage and independent audit reproduced six output hashes exactly. Final archive includes separate replay receipt; earlier stages authenticated, not rerun.
