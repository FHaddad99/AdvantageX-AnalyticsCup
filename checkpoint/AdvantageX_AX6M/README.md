# AX6M — shot-clock × geometry, season lineup context, cross-game drift diagnosis

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6M/build.py /path/Master_Data.zip . /tmp/ax6h
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6M/validate.py /path/Master_Data.zip . /tmp/ax6h

Python 3.13.18, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0; ~4 minutes. Reuses the SHA-256-authenticated AX6F prefix (and through it the AX6E features). HLG is refitted and asserted equal to AX6F `hurdle_local_geometry` (≤1e-10).

## Fixed design (declared in code before results)
* **Clock block (C):** `late = clip((10 − effective clock)/8, 0, 1)`, `end_period = game clock ≤ 24 s`, and `late ×` each of the nine AX6E local-geometry gates (11 columns).
* **Season lineup context (S):** from the supplied `acb_shotsaggregates_20252026.csv` (same source zip, no external data), aliases merged. For each on-court offensive player: season 3PA share and restricted-area share of attempts (shrunk 20 pseudo-attempts to league), shrunk log attempts per game. **Leave-own-game-out:** that player's shot events in the state's own game are subtracted. Eight columns: carrier 3PA-share deviation × handler-shoot gate, carrier RA-share deviation × drive gate, off-ball 3PA share × perimeter gate, off-ball RA share × rim gate, lineup mean 3PA/RA deviations, late × lineup 3PA deviation, carrier usage. Forward results for S models are *season-context*, not strictly prospective, because the season aggregates also contain later games.
* Models: HLG (reference), HLGC, JLGC, HLGS, HLGCS, JLGCS; all components fitted directly (standardised features, logistic C=1, ridge α=20), state-weighted.
* **Promotion rule:** forward state EP MSE paired 95% game-bootstrap CI entirely below 0 vs HLG and held CI upper ≤ +0.25% of HLG MSE.
* **Drift diagnosis:** per-game EP bias and shot-rate gap, share of squared error from game-level mean bias, Spearman association with game covariates (date rank, states, late share, observed shot rate, observed 3PA share, lineup season 3PA deviation); n = 10 / 7 games, descriptive only.

## Artifacts
`predictions.npy.gz` (deduplicated columns, `summary.prediction_layout`), `season_profile.npy.gz` (N×5×4: 3PA-share dev, RA-share dev, usage dev, leave-own-game-out attempts), `summary.json`, `acceptance.json` (independent recomputation including the season profile of every 97th row from the raw CSV), `replay_receipt.json`.
