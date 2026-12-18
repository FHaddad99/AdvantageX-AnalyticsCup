# AX7E Ledger: recovery in the court geometry

Checkpoint AX7E (on AX7D). Preregistration `AdvantageX_AX7E/PREREG.json`, sha256 b81366a6…f07f, locked before results. Horizon-free: no value model is involved, only tracked positions.

## Advantage onsets (two consecutive 0.2 s states past the threshold, same chance and carrier)
| Dimension | Threshold | Episodes | Onset excess | Half recovered (T50) | Left at 1 s | Left at 2 s |
|---|---|---|---|---|---|---|
| SEP: ball handler separation | >= 9.0 ft (P90; median 5.1) | 174 | +4.9 ft | 1.2 s [1.0, 1.4] | 50% | 20% |
| BEAT: primary defender beaten | goal-side margin <= 0.45 ft (P10; median 4.4) | 903 | 5.6 ft | 1.6 s [1.4, 2.0] | 61% | 37% |
Whole-game bootstrap, 2,000 draws. Share of episodes still running (same carrier) at 1 s: 64% (SEP), 47% (BEAT).

## Who closes the gap (SEP episodes running at 1 s, n = 111)
- Help arrives (a different defender becomes nearest within 1 s) in 30% [21%, 39%]; in the rest the beaten defender recovers on their own.
- The originally nearest defender closes 0.78 ft/s [0.21, 1.43] on average.
- Defender differences: no defender has 5 or more episodes, so the preregistered test has nothing to compare (p = 1.0) and no defender ranges are published. Onset episodes are too rare per player in ten games; a defender-level measure needs every moment, not just onsets.

## Reading
Geometry tells the same story as AX7D's value analysis, now without the value model's 3 s horizon: a separation advantage is half gone in about 1.2 s and a beaten defender is half recovered in about 1.6 s. Both line up with the ~2 s window in which an edge still carries into possession value.

## Caveats
Selecting extreme moments guarantees some reversion (regression to the mean, incl. tracking error); the two-state onset rule limits it. Later lags describe advantages the offence held on to.

## Validation
Independent recomputation (vectorised onset detection, curves, T50, running shares, help share): 12/12 PASS. Build replay byte-exact. Build 13 s.

## Decision / next
AX7F play viewer: court animation of selected possessions with the live near-term edge line and the recovery shown as it happens (separation and beaten-defender traces), built from the authenticated 5 Hz states, as a static, self-contained page. Then AX7G defender recovery ranges from every moment (continuous closing speed relative to expectation, defender random effects, shrinkage), not only onsets.

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax7e
