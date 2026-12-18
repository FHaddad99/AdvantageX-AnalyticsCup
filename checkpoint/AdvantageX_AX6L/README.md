# AX6L — prospective calibration, clock regime, weighting and leakage-controlled role qualification

Run from checkpoint root with the separately retained, immutable Master_Data.zip:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6L/build.py /path/Master_Data.zip . /tmp/ax6g
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6L/validate.py /path/Master_Data.zip . /tmp/ax6g

Tested Python 3.13.18, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0; one BLAS/OpenMP thread; ~7 minutes on 4 cores.
Reuses the AX6F build definitions by exact SHA-256-authenticated prefix (which in turn reuses the authenticated AX6E feature prefix). AX6F folds are not rerun as such; the AX6L outer folds recompute AX6F hurdle_local_geometry (HLG), joint_local_geometry (JLG), hurdle_local_role_shoot and hurdle_local_role_combined and assert bit-exact equality with the stored AX6F predictions before anything new is fitted.

## Population, targets, folds
Unchanged from AX6F: 55,013 AX5B states, 1,581 chances, 10 games; four classes (no qualifying shot within 75 frames, 3PA, restricted-area 2PA, other 2PA); provider shotQuality × nominal points as conditional value. Outer folds: 10 leave-one-game-out (held) and 7 strict chronological forward folds (38,330 states). No independent external games exist; nothing here is external validation.

## Fixed design (declared in code before any AX6L result was computed)
1. **Calibration (training-only).** For every outer fold, inner leave-one-training-game-out out-of-fold HLG/JLG components are produced on the outer training games only (forward folds: earlier-dated games only). Calibrators are fitted on those inner predictions and applied once to the outer test game:
   * HLG_cal: Platt scaling of the shot logit + vector scaling (common temperature, class intercepts) of the conditional 3-way type logits + per-type affine map of conditional provider value, all shrunk toward identity (penalty 1 on probability parameters, 10 on value parameters), value clipped to [0, nominal points].
   * JLG_cal: vector scaling of the joint 4-class logits + the same value map.
   * *_calR: as above but with class intercepts per effective-clock regime (≤5 s, 5–10, 10–16, >16 s; effective clock = min(period, shot clock), AX5B context column 0).
   Calibration solvers are certified by exact-Hessian Newton to a 1/n-scaled gradient ≤1e-8.
2. **Clock / opportunity regime reporting.** Every model is reported by the four regimes and separately for states with game clock ≤24 s (shot clock may be switched off; reporting only, never fitted, never imputed).
3. **Weighting.** HLG_chance / JLG_chance refit every component with inverse-states-per-chance weights (normalised to mean 1). State-weighted RMSE remains the declared primary objective; chance-weighted metrics are reported for both.
4. **Role inference without leakage.** Four profile definitions for the AX6F local role-shooting (HLRS) and local role-combined (HLRC) residuals: `online` (AX6F definition: earlier dated other games, excluding the held game, plus earlier completed chances in the same game), `outgame` (earlier dated other games only, no same-game history), `soft` (online, 3× player pseudo-counts: 60 chances, 30 3PA) and `outgame_soft`. Same penalties, caps and fallbacks as AX6F. An audit asserts, for every fold and game, that out-of-game profile counts equal the sum of complete earlier-dated games other than the held game.

## Artifacts
* predictions.npy.gz: deduplicated float64 columns; `summary.prediction_layout[kind][model]` gives seven column indices (p_none, p_three, p_rim, p_other_two, q_three, q_rim, q_other_two). Forward warm-up rows NaN.
* regime.npy.gz: int8 effective-clock regime per AX5B row.
* summary.json: per kind/model cohorts (all, direct, end_period, 4 regimes, per game) with EP RMSE, chance RMSE, bias, 4-class log loss (state and chance weighted), Brier, per-class observed/predicted/ECE/calibration slope and intercept/fixed bins, per-type conditional value bias/RMSE/slope; paired game-cluster bootstrap (10,000 draws, seed 62031) vs matched reference for state/chance MSE and log loss; cross-game dispersion.
* fit_receipts.json: per outer fold training games, calibrator parameters and gradient certificates; role solver certificates.
* acceptance.json: independent checks (validate.py) from AX5B rows, AX6F outputs and the source only.
* replay_receipt.json: isolated second build compared byte-for-byte.

## Limitations
Ten games, game-clustered intervals with 7–10 clusters, many comparisons (no multiplicity correction). Provider shot quality is the value target, not realized points. Regime cut points are conventional, not tuned. No scheme identification, no causal claim, no player rating, no deployment calibration claim.
