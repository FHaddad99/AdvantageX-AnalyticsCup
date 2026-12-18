# AX7D Ledger: recovery speed (how long an offensive edge lasts)

Checkpoint AX7D (on AX7C). Preregistration `AdvantageX_AX7D/PREREG.json`, sha256 2cdd13c0…2cfb, locked before results.

## Question
How much of a moment's near-term edge (HLGS held EP minus its mean) shows up in the possession's eventual expected points (AX7C xrest), by the time until the possession's next shot (tau)?

## Carry-over by time until the next shot (whole-game 95% intervals, 10,000 draws)
| tau | moments | carry slope |
|---|---|---|
| 0-1 s | 4,689 | .46 [.37, .57] |
| 1-2 s | 4,575 | .29 [.19, .41] |
| 2-4 s | 8,840 | .04 [-.14, .21] |
| 4-8 s | 13,323 | -.09 [-.31, .13] |
| 8+ s | 14,495 | .13 [-.04, .30] |
| no later shot | 9,091 | .03 [-.11, .16] |
An edge used within 1 s carries about half its size into the possession's value; within 1-2 s, under a third; after 2 s, nothing detectable.

## Preregistered decay model
Exponential decay (C1) vs constant carry (C0), held-out MSE: -.00012 [-.00040, +.00018], better in 6/10 games; forward -.00007, 3/7. Rule not met (needs 7/10, interval below 0, forward below 0): no half-life is claimed. The full-data fit would put it at 1.4 s, but that is not validated. Reason: the moments the decay affects (tau < 2 s, 17% of states) are too few to move whole-state MSE.

## Caveats
- tau is a future quantity and depends on the edge (strong edges are used sooner); this describes how edges that were used after tau seconds carried over, not a causal effect of waiting.
- Near-term EP has a 3 s horizon by design, so part of the fade within 3 s is built into the ruler. A horizon-free recovery measure needs the tracked geometry itself (next stage).

## Validation
Independent recomputation (tau via sorted shot list and bisect, numpy polyfit slopes, decision logic): 18/18 PASS. Build replay byte-exact. Build 23 s.

## Decision / next
AX7E: recovery measured in the court geometry itself, which avoids the ruler's 3 s horizon. After a moment of advantage (e.g. large ball-handler separation, primary defender beaten, or help pulled out of the lane), how quickly does the defence restore normal spacing, and which defenders close the space? This gives a horizon-free league recovery curve and the raw material for defender recovery ranges. Then AX7F viewer.

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax7d

## AX7V update (2026-12-18)
The 0-1 s carry stays positive in every subset (0.34-0.52). The 1-2 s carry is not robust: 0.06 when all 10 players are detected, 0.12 [-0.03, 0.28] in half-court, positive only in transition and early clock. It is withdrawn as a league-wide claim. See VALIDITY_AUDIT.md.
