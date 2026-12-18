# AX6L — Calibration, clock regime, weighting and leakage-controlled roles
> **Reconciliation note (Dec 18, 2026):** first run in a Claude project session as "AX6G" on the AX6F checkpoint, in parallel with the separate ChatGPT AX6G–AX6K tactical line. Renumbered AX6L and rebuilt unchanged on the AX6K checkpoint (identical upstream AX3C–AX6F files), so the line is AX6A–AX6K (ChatGPT) then AX6L–AX6N (this branch). Earlier mentions of checkpoint sizes refer to the original branch.
Dec 18, 2026. User approved full AX6L (continuation moved from ChatGPT to a Claude project thread). AX6F checkpoint (304 files) and immutable Master_Data.zip authenticated; AX6F replay reproduced all six output hashes exactly before AX6L work began. No production, valuation or player-rating freeze.

## Scope
Same AX6F population and targets (55,013 states / 1,581 chances / 10 games; forward 38,330 / 7 games). AX6L outer folds recompute AX6F HLG, JLG, local role-shoot and local role-combined bit-exact (asserted). Design, penalties, regime cut points and candidate list fixed in code before results. See AdvantageX_AX6L/README.md.

## Results (state RMSE / chance RMSE / 4-class log loss)
| Model | Held | Forward |
|---|---|---|
| HLG (AX6F hurdle local geometry) | .404126/.471460/.643658 | .407496/.473764/.645047 |
| HLG_cal (inner-fold calibrated) | .404523/.472773/.643118 | .408401/.476448/.644191 |
| HLG_calR (clock-regime intercepts) | .404813/.473349/.643723 | .409110/.477343/.646815 |
| JLG (AX6F joint local geometry) | .403791/.471242/.646316 | .407786/.474497/.647508 |
| JLG_cal | .404011/.472232/.645954 | .408330/.476808/.646849 |
| HLG_chance (chance-weighted fit) | .407896/.464211/.658314 | .412170/.466758/.664012 |
| HLRS_online (= AX6F local role shoot) | .404087/.471464/.643562 | .407468/.473784/.644945 |
| HLRS_outgame | .404125/.471464/.643645 | .407497/.473771/.645038 |
| HLRC_online (= AX6F local role combined) | .404062/.471558/.643452 | .407442/.473781/.645019 |
| HLRC_outgame | .404121/.471462/.643613 | .407498/.473784/.645015 |
| HLRC_soft | .404091/.471526/.643559 | .407462/.473817/.644972 |

### 1. Calibration (training-only inner folds)
Recalibration fixes the *shape* of the model but not its cross-game drift. Held HLG class calibration slopes no-shot/3PA/RA/other2 .966/1.121/.886/.932 → .996–1.19 after; conditional value slopes .830/.705/.773 → .939/.941/.951 (forward .808/.626/1.053 → .936/.816/1.429). Log loss improves slightly (held state −.00054, CI [−.00170,+.00049], 5/10 games; chance-weighted −.00203 CI [−.00369,−.00033], 8/10), but EP MSE worsens (held +.00032 CI [−.000005,+.00065]; forward +.00074 CI [+.000009,+.00153], 2/7). JLG_cal same pattern (forward chance log loss −.00307, 7/7 games, CI excludes 0; EP MSE worse). The forward errors AX6F flagged persist after calibration: other-2PA share over-predicted (10.07% vs 8.82%), RA under-predicted (5.03% vs 5.35%), RA conditional value biased −.061. Since calibrators fitted on earlier games cannot remove them, they are game-to-game drift (opponent/game mix), not a fixable calibration-shape error. Per-game max class ECE up to ~.05 (no shot) for every model. Decision: do not promote recalibration for EP; keep as a candidate for class-probability outputs only.

### 2. Shot clock / opportunity regime
Clear, consistent late-clock signal: with effective clock ≤5 s the model under-predicts 3PA (held observed 26.4% vs predicted 20.6%; forward 26.5% vs 22.1%) and over-predicts RA 2PA (held 7.6% vs 9.4%; forward 5.6% vs 10.0%). 10–16 s forward over-predicts shots (no-shot 76.8% predicted vs 79.1%). End-of-period states (game clock ≤24 s, 994 held / 596 forward) over-predict other 2PA (~9.6–10% vs ~7%) and under-predict 3PA. Simple regime intercepts (calR) are unstable: they overshoot in forward (≤5 s no-shot 41.5% vs 47.8% observed) and worsen overall EP and log loss in both splits. Decision: the regime effect is real but needs a structural clock×geometry interaction (e.g. clock-gated perimeter/rim terms), not intercepts; reject calR.

### 3. Weighting
Objectives genuinely diverge. Chance-weighted fitting improves chance-weighted EP MSE (held −.0068 CI [−.0105,−.0028], 9/10; forward −.0066 CI [−.0111,−.0012]) but worsens state MSE (held +.0031, forward +.0038, CIs exclude 0), state log loss (0/10 and 0/7 games improved) and introduces +.052/+.057 EP bias with 3PA share 12.7–13.0% vs 9.5–9.8% observed (likely because short chances that end in shots get up-weighted). State weighting remains primary; any chance-level product must be fitted and judged on the chance estimand explicitly, not swapped in.

### 4. Role inference without leakage
No leakage found: 170 out-of-game profile audits exact; all calibrators trained only on outer-training games (forward: strictly earlier). But the small AX6F role gain depends almost entirely on same-game earlier history. Out-of-game profiles alone are indistinguishable from geometry (HLRS_outgame .404125 vs HLG .404126 held; .407497 vs .407496 forward). Online vs out-of-game shooting: state MSE +.000031 held CI [+.0000015,+.000059], +.000024 forward CI [+.0000025,+.000044] in favour of online. Soft priors (3× shrinkage) land between. With ≤9 prior games, other-game player profiles carry no usable signal here; the same-game online signal is live-compatible (uses only completed earlier chances) but tiny (≈.01% RMSE). No role claim.

## Independent checks
validate.py from AX5B rows, AX6F outputs and source only: regime counts 2,621/9,650/23,291/19,451; 8 AX6F parity arrays exact; probability sum error max 4.4e-16; all recomputed metrics exact (max relative difference 0); calibration gradient max 8.8e-11 (17 fold receipts); role gradient max 8.5e-8 (136 receipts); 170 out-of-game audits. Isolated second build reproduced all five output files byte-for-byte (replay_receipt.json).

## Decision / AX6M
Keep HLG as the leading interpretable baseline, JLG as comparator, AX6D/AX6E direct as benchmarks; do not freeze. Next AX6M: (a) structural shot-clock interaction — clock-gated versions of the existing local perimeter, rim and drive gates and an explicit late-clock (≤5 s) and end-of-period term, fixed before results, evaluated held and forward with regime cohorts; (b) characterise game-level drift (opponent/team identity, pace, game mix) as the source of forward class errors rather than recalibrating; (c) treat role effects as within-game online updating only and report as such, unless more games become available; (d) keep chance-level estimand as a separate model if a coach-facing chance product is wanted. No scheme identification, causal claims or player ratings. Deliver standalone cumulative continuation + byte-split parts.
