# AX8E ledger: value of team spacing for half-court possessions (Fadi request 19:40 UTC)

PREREG.json sha256 12d9005f50065c2aac67cdaa01f2154cc3122851096147ef6472c0f4ec8eceda, written before any result.
1,215 half-court possessions (chances) with >= 2 s of play before the final second. Outcome: shot-quality expected points of the rest of the possession (AX7C xrest), mean 1.09. Spacing averaged over the possession, excluding the final second: off-ball spacing (mean 15.4 ft), off-ball attackers beyond the arc (mean 2.6), floor area of the five attackers (mean 625 sq ft). Baseline: shot clock at start, start type, length.

- P1 (spacing predicts possession value on unseen games): +0.55% error [-0.37, +1.54], 6/10. NOT KEPT.
- P2 (effect size): +0.038 expected points per possession per 1 SD of spacing, 95% CI [-0.027, +0.093]. NOT significant. Top third minus bottom third: +0.066 [-0.101, +0.226].
- Single features (descriptive): off-ball spacing +0.028 [-0.028, +0.076] per SD (2.3 ft); shooters beyond arc +0.041 [-0.032, +0.104] per SD (0.7 players); floor area +0.029 [-0.020, +0.075] per SD (160 sq ft).
- Reading: point estimates all positive (about +4 points per 100 possessions per SD), but ten games cannot distinguish that from zero; the data rule out effects above about +0.09 per SD.
- Display rule: viewer unchanged.

Checks: validate.py 6/6 (40 possessions recomputed with an independent hull, sklearn refits). Replay byte-exact (12 s).

## Decision / next
Spacing value not established at possession level in ten games; reported as a finding with its interval. Next: push after Fadi's go.
