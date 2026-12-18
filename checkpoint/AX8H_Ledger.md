# AX8H ledger: court-zone value and inside-out (Fadi request 20:06 UTC)

PREREG.json sha256 5e7500c0a91959337ffd9752763de02611bb2a83d470340bc5370eefe81b0b94, written before any result.
Zones by rim-relative geometry calibrated to SkillCorner region labels (96.9% agreement on 3,970 locations). League points per shot (season aggregates): RA 1.353, corner three 1.131, above-break three 1.052, paint non-RA 0.982, mid-range 0.809 (Fadi's ordering confirmed).

- H1 zone-weighted ground (handler, off-ball and pass-transfer change in zone value) on top of M4: held-out MSE -0.54% [-1.02, +0.07], 9/10. NOT KEPT (interval reaches above 0). Coefficients: handler -0.024, off-ball +0.009, pass transfer +0.185 EP per point of zone value (passes into higher-value zones carry the signal; not established). Viewer value added unchanged (identical to AX8G).
- H2 inside-out: 448 half-court threes with shot quality, 67 after a paint touch in the prior 6 s. Shot quality +3.22 points [+2.10, +4.37] with corner, catch-and-shoot and shot clock held fixed: SIGNIFICANT. Nearest defender +0.91 ft [+0.47, +1.35] farther. Raw means 38.1 vs 34.4.
- Mechanism (descriptive): defenders in the paint when a touch starts there 1.84 (n 166) vs 1.12 at other touch starts (n 2490).
- Viewer: threes after a paint touch tagged "inside-out" on the shot result (2 in the 60 possessions); zone values and finding stated in Learn more. va dataset v5, index v16.

Checks: validate.py 11/11 (provider-region agreement, zone values from aggregates, independent zone features and sklearn refit, paint flag recomputed for 80 threes, value added unchanged). Replay byte-exact.

## Viewer layout (Fadi 20:17 UTC)
Value added moved above the advantage chart and redrawn as one labelled row per attacker (colour swatch, jersey and name, live value on the right, the player adding the most right now highlighted, red area for value taken away, dribble ticks in the handler's row). Display only; no numbers changed. Page index v17.
Fadi 20:26 UTC: readout tiles moved above the value chart; the separation / goal-side / most-open line chart removed; SkillCorner action labels, shot release and result lines, and pass ticks moved onto the value chart; chart explanations behind expanders. Page index v18.

## Decision / next
Inside-out supported in these games (associational). Zone weighting of ground not kept. Next: push after Fadi's go.
