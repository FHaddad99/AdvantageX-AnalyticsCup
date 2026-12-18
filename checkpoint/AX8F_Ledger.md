# AX8F ledger: general value added (passes and shot selection; Fadi request 19:46 UTC)

PREREG.json sha256 3c457ffba808291e20735399124481d63180f809cb3518ddf2db0e7ed59ccd19, written before any result. Same units, target and base model as AX8D (M2_move), half-court, leave-one-game-out.

- Pass block (SkillCorner complete non-inbound passes released in the window; transfer change = receiver's state at the catch minus passer's state at release, for own space, closeness to rim, space beyond arc; plus pass count): held-out MSE -16.0% [-20.1, -12.1], 10/10 games. KEPT. Held-out R2 0.493 -> 0.574 (situation alone .128).
- Pass coefficients: per pass -0.0125 EP; per ft more space for the receiver than the passer had +0.0262; per ft closer to the rim +0.0115; space beyond the arc -0.0106 per ft (space at the arc worth about 60% of space inside it).
- 7559 pass-window entries with geometry, 4 count only. Viewer: 124 passes credited to the passer at release, 7 skipped (no holder found); pass values 5/50/95%: [-0.07425, 0.03325, 0.2510699999999998].
- Shot selection (descriptive, prereg): SkillCorner shot quality x value minus HLGS EP at release, mean +0.41 (n 893). DEVIATION: not displayed. The near-term EP at the release state is not a like-for-like baseline for a shot already taken (almost every shot rates positive), so showing it would mislead.
- Viewer: value added now = movement + spacing + passing (va dataset v3, index v14). Screens, shots, turnovers, fouls not credited, stated in the viewer.

Checks: validate.py 6/6 (independent pass rebuild iterating passes, sklearn refit matches, viewer pass values recomputed from provider frames). Replay byte-exact.

## Decision / next
General value added (movement, spacing, passing) is the tool's one model. Next: push after Fadi's go.
