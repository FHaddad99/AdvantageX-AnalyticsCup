# AX7W Ledger: clean secondary-action suppression test

Checkpoint AX7W (on AX7V). Preregistration `AdvantageX_AX7W/PREREG.json`, sha256 f3038748…de19, locked before results.

## Design (fixes the AX7V flaw)
The stifle is judged over [f0, f0+W]; only secondary actions that start at or after f0+W count, so no frame can enter both windows (asserted in code). Every qualifying secondary within 3 s after the window is used (game-clustered bootstrap), which takes the held-out sample from 178 to 1,126 pairs. Two stifle definitions: S_EP (EP not higher after W) and S_GEO (geometry only: separation never reaches 9 ft and the primary defender is never beaten, using the AX7E thresholds). Controls: shot clock, time in chance, action family, EP level at the secondary's start. They agree on only 41-45% of primaries, so they capture different things.

## Primary cells (W = 1 s, secondary EP gain over 2 s)
| Stifle | Forward (7 games) | Held-out (10 games) | Held MDE |
|---|---|---|---|
| S_EP | -0.003 [-0.075, 0.092], n 426 | -0.011 [-0.042, 0.018], n 1,126 | 0.044 |
| S_GEO | -0.057 [-0.132, 0.046], n 426 | +0.010 [-0.036, 0.049], n 1,126 | 0.061 |

Decision: **inconclusive** under the locked rule (no cell excludes 0; the geometry cell's MDE 0.061 exceeds the 0.05 needed to call it absent). In plain terms: held-out data rule out suppression larger than about 0.04 EP per 2 s of the secondary action, and nothing smaller is detectable. W = 2 s agrees (held -0.015 and -0.006). The possession-value outcome O2 is too noisy (MDE 0.29-0.83).

## Transition check of the advantage line
Leave-one-game-out offset (+0.13) removes the mean bias (+0.131 to -0.002) and lowers error in 7 of 10 games, but the corrected bias interval [-0.065, 0.068] is wider than the +-0.02 rule allows: **not fixed**, transition stays flagged.

## Validation
Independent rebuild of all pairs and refits (lstsq), offsets and decisions: 78/78 PASS. Replay byte-exact. Build 17 s.

## Decision / next
The suppression question is answered as far as ten games allow: no detectable suppression of secondary actions, with large effects ruled out. AX7F viewer next (kept measures only), then the final write-up and repo.

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax7w
