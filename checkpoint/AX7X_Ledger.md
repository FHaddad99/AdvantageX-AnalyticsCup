# AX7X Ledger: expected advantage and expected capitalization baselines

Checkpoint AX7X (on AX7F). Preregistration `AdvantageX_AX7X/PREREG.json`, sha256 f88a5ff8…67ca. Exposure was checked before lock (no outcomes): 174 of 199 ball handlers and 177 of 202 nearest defenders appear in one game, so reliability is tested between game halves.

## Measures (every state with a state 1 s later)
| Measure | Outcome | Credited to | Expected model | Held-out R2 |
|---|---|---|---|---|
| DEF recovery over expected | change in ball handler separation over 1 s (same handler) | nearest defender | HGB (better in 10/10 games) | 0.54 |
| OFF edge creation over expected | change in near-term EP over 1 s | ball handler | HGB (10/10) | 0.20 |
| CAP capitalization over expected | luck-free value of the rest of the possession (AX7C) | ball handler | OLS (HGB better in 1/10) | 0.002 |

League baseline: separation reverts strongly. From 9-12 ft the league expects -3.4 ft within 1 s (actual -3.36); from 0-3 ft it expects +0.9. Expected and actual agree within about 0.03 ft in every band.

## Individuals (gate: Q p < .05, half-split permutation p < .05, Spearman-Brown >= .5)
| Measure | Players (>= 150 states) | Q p | Half-split r (players) | perm p | Spearman-Brown | Published |
|---|---|---|---|---|---|---|
| DEF | 85 | < .001 | 0.23 (63) | .038 | 0.37 | no |
| OFF | 85 | < .001 | 0.18 (75) | .067 | 0.30 | no |
| CAP | 104 | .004 | 0.07 (87) | .248 | 0.13 | no |

## Validation
Shared independent checker (vectorised rebuild of measures and attribution, residuals from stored expectations, clustered SEs, DL, reliability, decisions): 34/34 PASS. Replay byte-exact. Build 20 s.

## Decision / next
AX7Y: Fadi's context factors as preregistered candidates, then re-run the gate.

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax7x
