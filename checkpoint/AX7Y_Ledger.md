# AX7Y Ledger: context factors for the expected baselines, and the individual gate re-run

Checkpoint AX7Y (on AX7X). Preregistration `AdvantageX_AX7Y/PREREG.json`, sha256 32285e87…a0db (G6 was added at Fadi's request before any result existed).

## Candidate context groups (keep if held-out MSE is lower in >= 7/10 games AND the pooled change CI < 0)
| Group (Fadi's factor) | DEF | OFF | CAP |
|---|---|---|---|
| G1 teammate shooting gravity (season 3P, leave-own-game-out) | +0.08% (5/10) | +0.63% (2/10) | +4.4% (3/10) |
| G2 off-ball movement | +0.13% (7/10, CI crosses 0) | -0.17% (6/10) | -0.30% (6/10) |
| G3 defender reaction (closing speed, defender speeds) | **-4.13% [-5.08, -3.16] (10/10), kept** | **-1.50% [-1.94, -1.05] (10/10), kept** | **-0.34% [-0.62, -0.05] (8/10), kept** |
| G4 clock situation (period clock, 2-for-1 window, shot clock off) | +0.20% (2/10) | +0.24% (2/10) | +3.5% (1/10) |
| G5 score margin | +0.43% (4/10) | +0.42% (3/10) | +11.0% (1/10) |
| G6 defender capability (online, earlier chances same game) | +0.82% (2/10) | +0.51% (3/10) | +8.5% (0/10) |

Final models = base + G3. Held-out R2: DEF 0.56, OFF 0.21, CAP -0.03 (CAP stays unusable; HGB here as preregistered).
Reading: how the defence is reacting at that moment matters a lot; who the teammates are (season shooting), clock situations and score add nothing detectable in ten games. A null for gravity is about these data (one-game players, season totals), not proof that gravity doesn't matter.

## Individuals (same gate as AX7X)
DEF: Q p < .001, half-split r 0.25 (63 players), perm p .023, Spearman-Brown 0.40. OFF: r 0.21, p .037, SB 0.35. CAP: r 0.10, p .171, SB 0.19. **None published.** Defenders do differ beyond chance and the ranking carries some signal from half to half, but not enough (0.40 < 0.50) to rate individuals responsibly from ten games.

## Viewer layer
`viewer_layer.py` adds to the AX7F viewer the league-expected separation (given the moment 1 s earlier) and per-possession scores over expectation, with percentiles, for DEF and OFF.

## Validation
Shared independent checker plus the keep-rule logic: 34/34 PASS. Replay byte-exact. Build about 4.5 min (190 LOGO fits on 4 cores).

## Decision / next
Final write-up update (README) and the repo push decision with Fadi. Individual values are the main thing more games would unlock: by the Spearman-Brown formula, about 1.5 times the current minutes per defender (1.9 times for ball handlers), roughly one more game each, would reach a reliability of 0.5.

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax7x --ax7y
