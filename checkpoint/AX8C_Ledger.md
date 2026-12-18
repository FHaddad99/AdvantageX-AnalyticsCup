# AX8C Ledger: movement value added for each attacker (half-court), 18 Dec 2026

## Request (Fadi, 19:10 UTC)
A continuous value-added measure for each offensive player: movement serves to create an advantage (space, a driving lane, an open shooter), so credit each attacker for it and show it in the viewer.

## Preregistration
AdvantageX_AX8C/PREREG.json, sha256 9e4abaefe03fdabcb17fbca75dfa1db766f44a945a4f7a905f6ab6553beee30d, written before any result.
- Advantage: HLGS held near-term EP (AX6M), leave-own-game-out.
- Units: 41,920 half-court AX6F states with a state 1 s later in the same chance.
- Target: EP(t+1 s) - EP(t).
- Player state functions: own space (distance to nearest defender), closeness to the rim, space beyond the arc. Movement features: their 1-s changes summed by role (ball handler, off-ball): 6 features. As differences of state functions they add up exactly over 0.2-s steps.
- M0 = OLS on the 19 AX6F features + EP(t); M1 = M0 + movement; M1_off = M0 + off-ball movement only. Leave-one-game-out; keep if the bootstrap 95% interval of the relative MSE change is below 0 and >= 7/10 games improve.

## Results
- Held-out R2: M0 0.128, M1 0.490, M1_off 0.188.
- M1 vs M0: MSE -41.5% [-44.3%, -38.6%], 10/10 games. KEPT.
- Off-ball block alone: -6.9% [-7.9%, -5.8%], 10/10 games. KEPT (Fadi's off-ball idea holds up).
- Coefficients (expected points per ft, 95% game-bootstrap CI): handler own space +0.020 [0.018, 0.022], handler toward rim +0.036 [0.034, 0.038], handler space beyond arc -0.002 [-0.004, -0.000]; off-ball own space +0.0047 [0.0042, 0.0055], off-ball toward rim +0.0029 [0.0026, 0.0034], off-ball space beyond arc +0.0004 [0.0000, 0.0007].
- Interpretation: the advantage line is built from geometry, so this is a decomposition of how it moves into each attacker's movement, validated out of sample, not a causal effect. Not a rating (the individual reliability gate failed in AX7X/AX7Z).

## Deviation from the preregistration (display only)
PREREG described a cumulative value over the possession. Cumulating omits the situation baseline (mean reversion), so totals drift and can't be read as points. The viewer therefore shows each attacker's value added over the last 1 s, the window the model was tested on. Recorded before publishing; the test and coefficients are unchanged.

## Checks
validate.py 8/8: prereg hash; units; held-out MSE changes recomputed with sklearn; keep rule; coefficients recomputed; viewer values recomputed with separate code (3,547 samples); rows complete. Replay byte-identical.

## Viewer
Lineup: live value per attacker (bar + number) and a colour swatch; a chart "Movement value added, last second" under the advantage chart, one line per attacker. Labelled as a model tested on unseen games.

## Also fixed in AX8B (same session)
The on-court shot clock now uses SkillCorner's own per-frame shotClock from the tracking feed (tracking_data.md) instead of start clock minus elapsed, which was wrong in possessions where the clock reset (8 of 60). AX8B validator 22/22.
