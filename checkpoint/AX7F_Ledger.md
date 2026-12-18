# AX7F Ledger: play viewer

Checkpoint AX7F (on AX7W). Preregistration `AdvantageX_AX7F/PREREG.json`, sha256 c02fd376…b472: selection rule and displayed measures fixed before any possession was looked at.

## What it shows (kept measures only)
- Court animation at 5 Hz, offence attacking right (provider court feet), ball handler ringed.
- Live advantage line: HLGS held near-term EP (calibrated overall and per game, AX7V); transition possessions carry a warning (understated by ~0.13, AX7V/AX7W).
- Recovery traces: ball handler separation (SEP threshold 9.0 ft, half closed in ~1.2 s) and primary defender goal-side margin (BEAT threshold 0.45 ft, half recovered in ~1.6 s), AX7E.
- Not shown: withdrawn AX6Q suppression gap, AX7D 1-2 s carry, any team/player/defender rating.

## Selection (pool 989 chances with >= 5 s of states and finite EP)
3 largest separation onsets (one per game), 2 clearest beaten-defender onsets, 3 random (seed 62031): 8 possessions, 412 states, in `viewer_data.json`.

## Validation
Independent re-derivation of the pool, onset candidates and selection, and every exported state against the source arrays: 10/10 PASS. Replay byte-exact. Page tested headless (no script errors; play, pause, scrub, switch possession).
Viewer page source: `AdvantageX_AX7F/viewer/` (static HTML for the Claude Data artifact; data from viewer_data.json).

## Decision / next
Final write-up (README as the paper) and repo update; GitHub push needs Fadi's go.

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax7f
