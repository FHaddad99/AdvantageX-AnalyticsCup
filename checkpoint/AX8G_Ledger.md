# AX8G ledger: value of dribbling (Fadi request 19:56 UTC)

PREREG.json sha256 a01a2deaaf6430c169645772c7c09d90b9c0c534bb1e06d9fa9926a1b97aa67c, written before any result. Base: AX8F M3 (movement + ball-handler spacing + passes), same units, half-court, leave-one-game-out. 13962 SkillCorner dribbles (bounces); 25329 of 41920 windows contain a handler dribble.

- P1 dribble block (count, count x handler space change, count x handler rim change): held-out MSE -1.8% [-2.2, -1.5], 10/10. KEPT. R2 0.574 -> 0.582.
- Coefficients: per dribble -0.0004 EP (no value of its own); x space change +0.0002; x ground toward the rim +0.0038 per ft per dribble: ground gained toward the rim on the dribble is worth more than the same ground without it.
- P2 per-dribble value (handler movement between bounces, kept-model coefficients), 6759 dribbles: 1-2 +0.023 [+0.018, +0.028] (n 2308); 3-5 +0.083 [+0.077, +0.088] (n 1847); 6-9 +0.079 [+0.071, +0.085] (n 1753); 10+ +0.053 [+0.046, +0.061] (n 851).
- Diminishing returns as preregistered (10+ minus 1-2): +0.031 [+0.023, +0.038]: NOT claimed (10+ still above 1-2). Descriptive: value per dribble peaks on dribbles 3-9 and falls from the 10th (0.05 vs 0.08), not tested by the preregistered contrast. No bin is a cost.
- 84% of the ball handler's movement value falls in windows with a dribble (60% of windows).
- Viewer: dribble terms in value added (applied to the 1 s after each bounce, a display approximation of the window feature); each dribble marked on the value chart in the handler's colour, D for the first of a touch, number in the tooltip. va dataset v4, index v15.

Checks: validate.py 14/14 (independent dribble rebuild iterating dribbles, sklearn refit matches, 60 per-dribble values recomputed from positions, bin means). Replay byte-exact.

## Decision / next
Value added = movement + spacing + dribbling + passing. Next: push after Fadi's go.
