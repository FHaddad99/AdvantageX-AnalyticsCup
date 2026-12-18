# AX8D ledger: spacing and screen value added (Fadi request 19:26 UTC)

PREREG.json sha256 60f4792f5ae1a034241857578b3eb2db397f9e909ed68b375b216a34a7feff17, written before any result. Half-court (AX7Z HC), leave-one-game-out, AX6F states, HLGS held EP.

## Part A: spacing (versus AX8C movement model M1, 41,920 units)
- M2_move (each attacker's 1 s change in spacing from teammates, capped 25 ft, and in being beyond the arc, by role): held-out MSE -0.56% [-0.84, -0.25], 9/10 games. KEPT. R2 .490 -> .493.
- M2_level (team spacing at t: mean off-ball spacing, off-ball attackers beyond arc, hull area): -0.06% [-0.29, +0.21], 6/10. NOT KEPT.
- Exploratory split (not preregistered): the gain is all ball-handler spacing (-0.58%, 9/10); off-ball spacing adds nothing (+0.004%, 6/10). Handler coefficients: stepping beyond the arc -0.012 EP, moving away from teammates -0.002 EP/ft; off-ball spacing ~0.
- Display (prereg rule): viewer value added now uses M2_move coefficients (correlation .998 with AX8C values; largest change .044 EP).

## Part B: screens (2,334 of 3,040 provider picks, off-ball screens and handoffs usable)
- Dropped: 244 chances without AX6F states, 145 no state within 5 frames, 26 transition, 291 no state 2 s later.
- Space gain for the user over 2 s: picks +0.15 ft, off-ball screens +0.46 ft, handoffs -1.08 ft on average; spread around expectation ~2.4 ft.
- H_S1 (space beyond expected explains EP change over 2 s beyond the situation): -0.15% [-0.42, +0.14], 7/10. NOT KEPT.
- H_S2 (screener contact with the user's defender explains the extra space): -0.68% [-1.96, +0.56], 6/10. NOT KEPT.
- Stop rule: screens carry no value numbers in the viewer; no screener credit.

## Checks
validate.py 12/12 (independent loop rebuild of features, sklearn refit matches relative MSE, events re-read, 60 space gains recomputed, viewer values recomputed). Build replay byte-exact (11 s).

## Decision / next
Spacing (ball handler) folded into value added; team spacing and screen value not supported in ten games. Next: push after Fadi's go; deadline 7 PM ET.
