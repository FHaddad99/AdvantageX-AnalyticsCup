# AX7B Ledger: possession-horizon advantage and physical breakpoints

Checkpoint AX7B (on AX7A). Preregistration `AdvantageX_AX7B/PREREG.json`, sha256 a2a837e4…2f0e, locked before results. Preceded by DATA_AUDIT.md (provider docs retrieved into Provider_Docs/).

## What changed from AX7A
- Outcome fixed per provider definitions (DATA_AUDIT D1): stop = the possession scores 0 from this chance on. 5,926 of 55,013 states (from 477 chances) were wrongly counted as stops in AX7A. Stop rate .634 -> .527.
- A calibrated probability cannot have a breakpoint against its own outcome, so thresholds were sought on three physical dimensions instead: P1 carrier separation, P2 primary defender goal-side margin, P3 most open teammate.

## Part A: possession-horizon advantage model
| Held-out (10 games) | log loss/state |
|---|---|
| B0 base rate | .69237 |
| B1 near-term EP, recalibrated | .69088 (beats B0 in 8/10, -.0015 [-.0027, -.0002]) |
| B2 gradient boosting on state + clock + start type | .71048 (worse than B1 in 9/10; calibration slope .21) |
Forward (7 games): B1 -.0011 [-.0027, +.0007] vs B0; B2 again worse. Decision: B2 not promoted (fails tier 1); the curve stays B1. B2 overfits game-specific patterns: ~1,400 possessions are the effective sample.

## Part B: physical breakpoints (outcome = possession stop)
| Dimension | (i) beats linear | (ii) vs smooth | (iv) shape | knots (ft) | Result |
|---|---|---|---|---|---|
| P1 separation | no (+.00014 to +.00096) | yes | yes (slide between 8.1 and 10.7 ft) | 8.08 / 10.74 | not supported |
| P2 goal-side margin | no | yes | no | -4.99 / -1.43 | not supported |
| P3 open teammate | no | yes | no | 11.11 / 12.05 | not supported |
No dimension reached tier 2. S2 (last second dropped) identical verdicts.

## Sensitivity S1 (separates the label fix)
Near-term EP with the corrected outcome: the three-part curve now beats a straight line on held-out games (-.0022 [-.0040, -.0004], 6/10), but the shape is still a cliff at the top (slopes +1.32, -0.60, -2.72), not plateau-slide-plateau. The label fix mattered; the shape did not change.

## Interpretation
Whether a possession scores is close to a coin flip from any tracked moment (best model improves log loss by 0.2% over the base rate). Shot make/miss luck dominates the outcome, so ten games cannot locate thresholds against realized points. The P1 separation curve has the hypothesised shape (a slide between about 8 and 11 ft), but it does not predict new games better than a straight line.

## Validation
Independent recomputation (labels from the possessions table, sklearn refits of B0/B1 per game, decision logic): 34/34 PASS. Build replay byte-exact. Build 22 s.

## Decision / next
AX7C: denoise the outcome with expected possession points (provider shotQuality 0-100 per shot, plus free-throw expectation, 0 for turnovers), an outcome-side quantity per DATA_AUDIT D6, which removes make/miss luck. Re-test P1-P3 and the near-term EP ruler for optimum/breakpoint against it under a new preregistration. Then the play viewer (AX7D) using the B1 curve.

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax7b
