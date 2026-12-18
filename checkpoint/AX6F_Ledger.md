# AX6F — Action-specific opportunity decomposition
Dec 17, 2026. User approved next step; prior multipart delivery worked, single large ZIP download failed. Continue cumulative checkpoint with immutable Master_Data.zip separately. No production/valuation/player rating freeze.

## Scope and source
Exact 55,013 AX5B states / 1,581 chances / 10 games; 38,330 states / 1,085 chances / 7 chronological forward games. Source event label reconstructed from first future qualifying shot within 75 frames and same chance; identical existing shot and provider-EP target, exact AX6E outcome masks. 41,716 no-shot, 5,249 3PA, 2,857 restricted-area 2PA, 5,191 other 2PA states; associated chances 1,413 / 427 / 224 / 385 (overlap in same chance from horizons). No retained null shot region. No label in features. Target provider shotQuality*nominal points, not realized scoring; AX5B population excludes upcoming fouled/unknown quality and postshot states, overlapping horizons, not live operation or full possession EP. Geometry features, gates, prior player/scheme definitions and dates preserved exactly. Prior 3P accuracy used for role-related shot/type probability only, not direct conversion or quality correction.

## Model and controls
See README: 8 initial candidates before results, two supplemental local-role matched controls after preliminary evidence (not independent preregistration). All initial 16 model/split prediction arrays and metrics exact upon widening. State-weighted fit, chance-weighted reporting sensitivity. 4 coherent event probabilities and 3 conditionally valued provider EPs; no-shot zero. Bounded penalty 10 residuals, no intercept, exact zero-feature fallback, per-logit ±.35, conditional quality ±.10, physically bounded value. Fit training-only scalers, LOO and chronological forward; strict as-of history; no unseen games. No attribution recalculation.

## Results (state RMSE / chance RMSE / 4-class log loss)
AX6E direct state_combined held .405303/.469688; forward .409525/.473990 (not coherent 4-class probability).
| Candidate | Held | Forward |
|---|---|---|
| hurdle_geometry | .405117/.472575/.648142 | .408685/.475272/.648754 |
| hurdle_local_geometry | .404126/.471460/.643658 | .407496/.473764/.645047 |
| joint_geometry | .405557/.473873/.652145 | .409721/.477555/.652671 |
| joint_local_geometry | .403791/.471242/.646316 | .407786/.474497/.647508 |
| hurdle_role_shoot | .405076/.472521/.648072 | .408661/.475260/.648693 |
| hurdle_role_combined | .405047/.472536/.647928 | .408644/.475194/.648805 |
| hurdle_role_quality | .405052/.472483/.647928 | .408665/.475160/.648805 |
| joint_role_combined | .405472/.473839/.651842 | .409686/.477473/.652711 |
| hurdle_local_role_shoot (supplement) | .404087/.471464/.643562 | .407468/.473784/.644945 |
| hurdle_local_role_combined (supplement) | .404062/.471558/.643452 | .407442/.473781/.645019 |

Local geometry adds more than role profiles: hurdle local vs hurdle geometry state MSE delta -.000802 held CI [-.001427,-.000160], -.000970 forward CI [-.001607,-.000146]; type logloss delta -.004484 / -.003707, 9/10 and 6/7 better. Local joint is best held state RMSE; local hurdle is better forward state RMSE and 4-way logloss both splits. Local hurdle combined vs fixed AX6E direct state_combined improves held RMSE ~.306% and forward ~.509%, but 6/10 and 5/7 games; state MSE CI [-.002180,+.000135] held and [-.003106,-.000263] forward. Chance RMSE adverse held, slight improvement forward and wide intervals both. No dominance claim.
Local shooting vs local geometry matched state MSE delta -.0000321 held (8/10), -.0000230 forward (6/7); empirical paired game bootstrap intervals [-.0000611,-.00000174],[-.0000437,-.00000145]. Chance-weighted RMSE slightly worse both. Local combined -.0000516 held (6/10) interval crosses zero; -.0000445 forward (5/7) interval [-.0000943,-.00000522]; chance weighted slightly worse both. Type logloss gains extremely small and mixed. Supplemental exploratory, multiplicity/exposure, small game clusters. No strong role conclusion. Quality residual worsens state RMSE both; do not promote it. Joint role fails material absolute improvement. Retain all adverse outputs.

## Calibration
Local hurdle geometry held overall predicted fractions no shot 75.79%, 3PA 9.55%, RA 5.22%, other 2PA 9.45% vs observed 75.83%, 9.54%, 5.19%, 9.44%. Forward observed 76.08%, 9.76%, 5.35%, 8.82% vs predicted 74.89%, 9.89%, 5.08%, 10.13%. Forward overprediction of other 2PA and total shot occurrence, underprediction of RA. Forward mean contribution target/prediction: 3 .103922/.106468, RA .065303/.058863, other 2 .075065/.084367. Aggregate bias +.005409 EP obscures opposing per-type errors. Held conditional quality RMSE 3 .1766, RA .4437, other2 .2912; forward .1768/.4514/.3023. Discrimination and calibration not interchangeable; saved fixed bins by class. Not calibrated enough for deployment.

## Independent checks
All 55,013 rows source reconciled; 310 candidate-cohort metrics, 1,240 class-cohort metrics; 85 multinomial residual fits gradient inf max 8.33225e-8, quality normal residual max 1.39e-16. Probability conservation max 4.44e-16, EP sum error 0, shot probability comparator parity 5.55e-17, pairwise logodds shift max .2794, quality EP shift max .0320. 604 held/318 forward exact combined fallback, 751/409 shooting. No claim source history reconstruction newly independently audited beyond authenticated AX6E implementation and prior receipt; AX6F reused exact feature prefix. Initial eight outputs compared exact; isolated replay separately documented.

## Decision / AX6G
Keep AX6D and AX6E direct as benchmarks. Retain hurdle-local geometry as leading interpretable developmental baseline, not freeze, joint-local geometry as held-state comparator, modest supplementary shooting/combined as role candidates. Next: prospective calibration qualification using inner training-only chronological/block folds, explicitly check class probability and conditional-quality calibration separately, shot clock/opportunity regime, held and forward chance/time weighting sensitivity with fixed objective, source eligibility limitations. Investigate role support via out-of-game profiles, soft priors and true role/context distinctions; if no additional independent games, disclose and do not claim external validation. Do not regress role adjustments against actual realized points without a separate actual-outcome target. Examine tactical action windows and human/video annotation for drive, pick coverage, help off, switch/drop before claiming scheme identification. Revisit exact action-specific Shapley only after valuation is qualified. Keep standalone latest cumulative continuation + separate immutable source, deliver byte-split ZIP because full link failed previously.

## Replay acceptance
Fresh candidate extraction authenticated all 303 checkpoint files and immutable source. AX6F stage and independent audit reproduced all six output hashes exactly. Final package adds receipt and paragraph, regenerates manifest, and is separately extracted/authenticated; prior stages not rerun.
