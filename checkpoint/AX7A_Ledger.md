# AX7A Ledger: bend-but-not-break curve, universal optimum and breakpoint

Checkpoint AX7A (on AX6Q). Preregistration `AdvantageX_AX7A/PREREG.json`, sha256 3299dcfd…6783, written and hash-locked before any result.

## Question
Fadi asked for a continuous defensive measure across each possession with two league-wide thresholds: an **optimum** (below it the defence very likely ends the chance without conceding) and a **breakpoint** (above it the defence rarely recovers).

## Design (as preregistered)
- Advantage a(t) = HLGS held-out near-term expected points (AX6M), every 5 Hz state (55,013 states, 10 games).
- Outcome: defence stop = chance ends with 0 points.
- States pooled into 200 quantile cells. M0 linear logit; M1 three-segment hinge (optimum k1 < breakpoint k2, grid 5th-95th percentile, >=10 points apart); M2 cubic B-spline (4 quantile knots, ridge 1).
- Validation: leave-one-game-out log loss with whole-game bootstrap (10,000 draws); forward check on earlier games only; knot bootstrap (2,000 game resamples).
- Rule: (i) M1 beats linear (interval below 0); (ii) M1 no worse than the smooth curve (upper bound < .001); (iii) optimum and breakpoint intervals separate; (iv) plateau-slide-plateau shape (middle slope steepest); forward same sign. Stop rule: if not all met, publish M2 and claim no thresholds.

## Result: rule NOT supported, stop rule applied
| Test | Result | Met |
|---|---|---|
| (i) M1 vs linear, held | -0.00187 [-0.00403, +0.00057] nats/state, 7/10 games better | no |
| (ii) M1 vs smooth | -0.00012 [-0.00044, +0.00021] | yes |
| (iii) knot separation | k1 .164 [.026, .351]; k2 .732 [.227, .732] | no |
| (iv) shape | slopes +1.68, -0.60, -2.39 (steepest at the top, not in the middle) | no |
| forward sign | -0.00079 (4 evaluable games) | yes |

- Base stop rate .634. Empirical stop rate by advantage decile: .616 .635 .633 .652 .659 .662 .666 .653 .625 .542. The curve is nearly flat across 90% of states and only drops in the top decile.
- S1 (drop last second before chance end): same picture, k1 .134, k2 .694, M1 vs linear interval crosses 0.
- S2 (shot-clock bands): knots move widely (k2 .444 when clock <= 8 s, .73 when > 16 s); no universal shape in any band.
- S3 (forward EP): only 4 evaluable games; no support.
- Validation: independent recomputation (scipy optimiser, per-state labels from raw events) 22/22 checks PASS. Build replay byte-exact. Build 124 s, validation 15 s.

## Interpretation
The published curve is the smooth M2 fit. No optimum or breakpoint is claimed. The diagnosis is the horizon: near-term (3 s) expected points measures shot imminence, not how far ahead the offence is in the possession. Most states are low-EP "setup" moments whose eventual outcome is decided later, so stop probability barely moves with this advantage until a shot is imminent. A defensible breakpoint needs an advantage measured on the same horizon as the outcome.

## Decision / next
AX7B (new preregistration, not a re-fit of AX7A): a possession-horizon advantage, P(offence scores in the rest of the chance | state), learned with leave-one-game-out and forward training from the same geometry and HLGS features, checked for calibration, then the same optimum/breakpoint test on it. Then the play viewer prototype (court animation synced to the advantage line, threshold bands only if supported). Player contribution ranges later. GitHub held until the end.

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax7a
