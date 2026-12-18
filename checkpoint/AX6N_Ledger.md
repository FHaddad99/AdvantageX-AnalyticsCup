# AX6N — Targeted late-clock correction
> **Reconciliation note (Dec 18, 2026):** first run in a Claude project session as "AX6I" on the AX6F checkpoint, in parallel with the separate ChatGPT AX6G–AX6K tactical line. Renumbered AX6N and rebuilt unchanged on the AX6K checkpoint (identical upstream AX3C–AX6F files), so the line is AX6A–AX6K (ChatGPT) then AX6L–AX6N (this branch). Earlier mentions of checkpoint sizes refer to the original branch.
Dec 18, 2026. Follows AX6M in the same session; hypothesis, three variants and promotion rule fixed in build.py before results.

## Results (forward ≤5 s: observed 3PA 26.5%, rim 5.6%)
| Variant of HLGS | Forward EP MSE vs HLGS | Held vs HLGS | Late 3PA pred | Late rim pred | Promote |
|---|---|---|---|---|---|
| HLGS (AX6M) | — | — | 22.0% | 9.9% | — |
| HLGS_ct (clock in shot-type model only) | +0.10% [−0.11, +0.33] | −0.02% [−0.10, +0.08] | 23.9% | 11.0% | no (3PA gap −41%, rim gap larger) |
| HLGS_ct_s2 (+ clock main terms in shot probability) | +0.32% [−0.28, +1.07] | +0.04% | 26.9% | 11.8% | no |
| HLGS_c2 (clock main terms only) | +0.31% [−0.23, +0.96] | +0.08% | 27.4% | 11.7% | no |

None passes. Every clock specification that raises late 3PA predictions also raises late rim predictions (the late-clock shot surge is attributed to all shot types), and none lowers EP error. Across AX6M–AX6N seven clock specifications were tried; the late-clock 3PA under-prediction is **not fixable with the available geometry and clock features** in this model class without harming EP. Late-clock states are 4.8% of the population. It is documented as a known limitation; a fix likely needs action context (who has the ball, dribble count, end-of-clock heave or bail-out) or a non-linear model, which is beyond this step.

## Independent checks
HLGS parity with AX6M ≤1e-10; probability sum error 3.3e-16; metrics recomputed exactly; promotion recomputed. Isolated replay byte-identical.

## Step status: calibration and cross-game generalisation — COMPLETE (by the rule fixed in AX6M)
1. Calibration qualified with training-only inner folds (AX6L): shape good, recalibration not promoted.
2. Cross-game generalisation quantified per game with intervals (AX6L–AX6M) and drift diagnosed: small share of error, driven by game-level shot frequency, halved by season lineup context.
3. One promoted improvement: HLGS (−1.34% held, −0.71% forward EP MSE).
4. Late-clock error shown not fixable with available features without harm (AX6M–AX6N), documented.

## Next (AX7)
Freeze HLGS as the qualified opportunity model for the submission and build the coach-facing layer on it: per-moment opportunity and secondary-action exploitation (the original AdvantageX question), using the qualified model as its value function. Optional research items: action-context features for the late clock; external validation if more games become available.
