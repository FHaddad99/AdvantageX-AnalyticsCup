# AX7C Ledger: continuous possession advantage curve with a luck-free target

Checkpoint AX7C (on AX7B). Preregistration `AdvantageX_AX7C/PREREG.json`, sha256 b1cc7454…c67f, locked before results. Focus per Fadi (08:04 UTC): thresholds are no longer a research goal; this stage builds the continuous line.

## Target
xrest = expected points of the rest of the possession from each moment: provider shotQuality/100 x shot value for every shot still to come in the possession (null quality on 26 shots replaced by the pooled make rate), plus free throws x pooled FT% (.765). shotQuality behaves as P(make) here (twos .481 vs .464 made, threes .347 vs .333). Variance .585 vs 1.390 for realized points (correlation .40): the target removes about 58% of the make/miss noise.

## Results (per-state R² against xrest)
| Model | Held (10 games) | Forward (7 games) |
|---|---|---|
| R1 near-term EP, affine | +.0007 | -.0007 |
| R2 gradient boosting, state features | -.0150 | -.0411 |
| R3 ridge, state features | -.0000 | -.0068 |
R2 and R3 each beat R1 in only 4/10 held games (tier 1 needs 7): neither promoted. The line stays R1 (near-term EP), per the stop rule.

## What it means (descriptive, not preregistered)
Near-term EP predicts the next 3 seconds well (correlation .50 with the 3 s outcome) but barely relates to what the whole possession eventually yields (correlation .04). Mean xrest is about 1.08-1.10 for the bottom 90% of EP moments, 1.16 for the next 9% and 1.56 only for the top 1%. Momentary advantages mostly do not survive: unless converted almost at once, the possession's eventual value returns to the average. That is the bend-but-not-break pattern itself, seen at league level, and it is measurable as a decay rate.

## Validation
Independent recomputation (target via a different join, sklearn refits of R1 per game, decision logic): 18/18 PASS. Build replay byte-exact. Build 17 s.

## Decision / next
AX7D (natural next step): advantage persistence. Measure how much of a moment's excess near-term EP still shows up in the possession's eventual expected points as a function of how long the offence takes to use it (time to the possession's next shot), with whole-game intervals. That decay curve is the league "recovery speed" (how fast defences bend back), the basis for defence- and player-level recovery ranges later, and the line for the viewer (AX7E).

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax7c
