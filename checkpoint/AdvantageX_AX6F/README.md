# AX6F — coherent action-specific near-term opportunity model

Run from checkpoint root with original separately retained Master_Data.zip:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6F/build.py /path/Master_Data.zip . /tmp/ax6f
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6F/validate.py /path/Master_Data.zip . /tmp/ax6f

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0; one BLAS/OpenMP thread. Reuses exact authenticated AX6E feature prefix by SHA-256, not AX6E terminal output generation. Prior feature definitions, chronology, thresholds and count guards unchanged. AX6D and AX6E per-state direct predictions are matched comparators, not refitted for model selection. No new attribution or player rating.

## Targets and eligible population
AX5B states, three-second (75 source frames) first future qualifying shot inside same chance, zero if none; condition excludes fouled/unknown-quality upcoming shot, and post-shot frames, offensive-rebound start and other AX5B ineligible rows. Rebuilt from original provider events; no unknown region among retained shot labels. Classes ordered: no qualifying shot, 3PA, restricted-area 2PA (region ra), other 2PA. Target Y=provider shotQuality/100 * (2 or 3) for observed label, else 0. Not realized points, true shooting ability, all scoring outcomes, complete possession, counterfactual causal advantage, or a calibrated action detector. Attempts to detect actual drive, screen, matchup or help intent are not implied. Frames overlap and chance labels are retrospective training targets (not features). No future/current chance action labels are in the features.

## Fixed candidates and controls
Original 8 candidate designs fixed before AX6F results:
* hurdle_geometry: original AX6D geometry shot probability, conditional multinomial type given shot; conditional ridge for each type (provider EP, clipped to 0–nominal points).
* hurdle_local_geometry: append nine existing AX6E local-geometry-only gates (same local geometry shot model as AX6E), conditional type and conditional value independently fitted.
* joint_geometry and joint_local_geometry: joint four-class multinomial logistic; same three type-conditioned ridge valuation models as matched hurdle.
* hurdle_role_shoot and hurdle_role_combined: matched AX6E state shooting-only/combined probability correction, with same respective localized role feature residual on conditional type logits. No additional conditional quality correction.
* hurdle_role_quality: combine previous role adjustment with conditional ridge residual on three conditional values; exclude two historical 3P accuracy columns. This tests association with provider quality, not individual expected make percentage.
* joint_role_combined: joint four-class residual using AX6E role features, no quality correction.

Two supplemental exploratory controls added **after the initial eight results were seen**: hurdle_local_role_shoot and hurdle_local_role_combined using exact AX6E local-state shooting/combined probability and bounded conditional type residual over local geometry. No new hyperparameter tuning. Initial eight numerical output columns preserved exactly; see initial comparison receipt.

Scaler fit on training rows only; logistic C=1, maxiter=2000, tolerance 1e-8 for class models, ridge alpha20. Conditional type and quality fit only shot rows, on training fold, type-specific quality fit only realized types. Shot probability baseline and residual exactly AX6E state-weighted settings (numerical parity independent audit). No shot probability = 1 minus shot probability; three type probabilities = shot probability times conditional-three-way distribution. Joint softmax sums to one; conditional q within [0, nominal points]. For role residual softmax: ridge penalty 10; state weights scaled to effective training chance count, no intercept, fit symmetrically with L-BFGS and damped Newton refinement as needed, infinity gradient <=1e-7, component logit shifts capped at ±.35 (pairwise odds shift <=.70). Conditional value residual penalty 10, ±.10 EP cap, no intercept; no historical accuracy correction to provider valuation. Exact zero-feature fallback to matched geometry or role base. Separate probabilities from conditional points; EP=sum(p_type*q_type).

## Evaluation and artifacts
Ten leave-one-game-out development folds; seven strict chronological forward folds (first three warm-up games excluded); no independent external test. Fold-local role profiles exclude held game from other-game history and use only earlier completed chances and earlier-game dates; online earlier held observations allowed by original AX6E definition. State RMSE primary, inverse-qualified-state-count per chance sensitivity; no outcome-driven candidate selection/freeze. Multiclass log loss, summed multiclass Brier, classwise AUC/Brier/mean calibration, fixed probability bins, conditional-quality RMSE on realized type, contributions, shot AUC/Brier, EP bias; game-cluster bootstrap of paired EP MSE and type log loss, exploratory small-cluster intervals. Cohorts: all, direct, by game, geometric gates (overlap). Per-state and chance-level estimands may diverge; no claim chance weighting optimizer here. No scheme inference or causality.

predictions.npy.gz: float64 lossless deduplicated whole columns; reconstruct seven columns for each kind/model with summary.prediction_layout. First four are probabilities ordered by outcome; last three conditional provider expected points. Forward warmup rows NaN. Value=sum(columns 1:4 times 4:7).
labels.npy.gz: int8 source labels, AX5B row order.
active.npy.gz: bool, AX5B row order, summary.active_order.
summary.json and fit_receipts.json: all evaluations and residual solver receipts.
acceptance.json: independent source, metric, cap, fallback and conservation checks.
initial_comparison.json: confirms initial 8 candidate predictions are exactly unchanged following supplementary matched controls.
replay_receipt.json: separately isolated replay.
