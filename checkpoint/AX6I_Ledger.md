# AX6I — Dynamic assignment, rotations and concurrent off-ball actions
Date 2026-12-17. Development only, no freeze. Owner explicitly requested concurrent off-ball screens. Protocol fixed before results: AdvantageX_AX6I/PROTOCOL.md. Same 55,013 states / 1,581 chances / 10 games, 38,330 states / 1,085 chances / 7 chronological forward games; 5,457 first forward states exact baseline fallback. Target: provider-quality-weighted nominal EP first qualifying shot in next 75 frames same chance, zero otherwise. Not actual scoring/full-possession value/causal responsibility. Prior development exposure, no independent games.
## Source co-occurrence and assignment
999 validated offball events across eligible chances, 276 within ±1s of another offball event, 107 within ±1s of pick/handoff, 42 during a drive interval, 2 exact point coincidences with pick/handoff. Overlap counts not exclusive; point events do not establish actual duration. Trailing 1s sampled windows give 4,039 offball states, 196 overlapping pick/handoff, 227 overlapping drive, 382 union (283 forward), 3,657 without primary (2,525 forward). No source event labels predictive. Multiple same-family events not collapsed into exclusive labels. No action-specific credit reassignment.
50,985 contiguous states, 4,028 resets; prior assignments penalized 2 ft per changed defender, no future frames. Instant vs persistence all label slots 91.361% vs 93.993%, full bijections 81.113% vs 87.659%; individually qualified all slots 170,528 vs 203,971, accuracy 94.737% vs 95.662%; common qualified 159,735 slots, 96.406% vs 96.417%. Forward slots 91.303% vs 94.039%, full 80.718% vs 87.499%. Qualification coverage broadened under penalized margin; common cohort accuracy nearly identical. Provider labels may themselves encode stable intervals, so agreement is not independent video truth. Actual adjacent labelled changes only 54 slots. Instant TP 5 FP 8,409 FN 49; persistence TP 6 FP 2,724 FN 48, precision 0.220%, recall 11.11%. Sparse provider interval boundaries and unmatched/gap states prevent reliable switch timing qualification. No switch detection promoted. Temporal donor 16,017 states, rotation 2,432, recovery 2,767, strictly geometry proxies and censored episodes (not true help intention). Offball proxy >.1 only 576 states, onball 422, joint interaction threshold 188. Full development diagnostic AUCs 0.559 offball, 0.533 onball, 0.588 concurrent against retrospective event windows: weak recognition, not meaningful action labels.
## Model comparison
Nested AX6G out-of-inner-game base predictions; 17 outer folds, two objectives; six residual configurations per supported fold, 192 fits. Static ten features; backward temporal 14; concurrent 10; chance fit as sensitivity. Conditional provider shot quality unchanged, exact unsupported/zero-feature fallback. All source outcomes preserved.
| Fit objective / model | Held state RMSE | Forward state RMSE | Held chance RMSE | Forward chance RMSE | Held/forward LL |
|---|---:|---:|---:|---:|---|
| state/base | 0.404126 | 0.407496 | 0.471460 | 0.473764 | 0.643658/0.645047 |
| state/static | 0.404142 | 0.407722 | 0.471464 | 0.473780 | 0.643573/0.645587 |
| state/temporal | 0.404120 | 0.408183 | 0.471794 | 0.474412 | 0.643403/0.646624 |
| state/concurrent | 0.404142 | 0.407722 | 0.471464 | 0.473781 | 0.643573/0.645587 |
| state/joint | 0.404120 | 0.408184 | 0.471794 | 0.474413 | 0.643402/0.646624 |
| state/temporal_only | 0.404089 | 0.408124 | 0.471779 | 0.474389 | 0.643431/0.646441 |
| state/concurrent_only | 0.404127 | 0.407497 | 0.471460 | 0.473764 | 0.643658/0.645046 |
| chance/base | 0.407896 | 0.412170 | 0.464211 | 0.466758 | 0.658314/0.664012 |
| chance/static | 0.407899 | 0.413368 | 0.464199 | 0.466876 | 0.658120/0.666856 |
| chance/temporal | 0.407838 | 0.414046 | 0.464073 | 0.467366 | 0.658197/0.668655 |
| chance/concurrent | 0.407899 | 0.413368 | 0.464200 | 0.466876 | 0.658119/0.666856 |
| chance/joint | 0.407838 | 0.414047 | 0.464073 | 0.467367 | 0.658196/0.668654 |
| chance/temporal_only | 0.407815 | 0.413831 | 0.464099 | 0.467271 | 0.658250/0.668038 |
| chance/concurrent_only | 0.407897 | 0.412170 | 0.464212 | 0.466759 | 0.658313/0.664012 |

Temporal-only forward state MSE delta +.000512 vs base (whole-game bootstrap 95% [.000153,.001001], 0/7 improved including 1 fallback). Concurrent-only +.000000147 (CI crosses zero, 3/7 improved). On 283 forward measured co-occurrence states baseline RMSE .522292, concurrent-only .522300, joint .523535; offball+onball 168 rows, offball+drive 148; overlapping groups. No improvement justified. Very sparse geometry screen proxy and adverse temporal model results likely restrict predictive representation; cannot conclude that actual concurrent actions lack value. No adjustment promoted, retain prior state/chance comparators and no attribution freeze.
## Next AX6J
Prioritize geometry screen recognition and temporal event detection qualification rather than expanding residuals. Reconstruct candidate target/screener/defender pairs with multi-frame proximity, movement direction, separation, body path and relative displacement; use provider point windows as retrospective diagnostics, not prediction inputs; distinguish event occurrence vs duration and retain simultaneous multiple candidates, independent game splits and explicit abstention. Investigate timing windows/lineup identity with prospective labels and test concurrent value only after candidate detection is credible. Preserve immutable Master_Data.zip and latest cumulative checkpoint.

## Independent acceptance
PASS: 55,013 source target rows, 1,581 chances, 15 source tactical masks; 17 outer folds, 192 fits, 1,414 metric cohorts, 5,457 fallback; independently reconstructed Hungarian assignment margins max error 2.84e-14, causal features max 4.00e-15, gradient 9.94e-8, reapplication error 3.33e-16.

## Isolated replay
PASS: authenticated 341 candidate payloads and original source from fresh extraction, reproduced all seven AX6I output hashes exactly. Final package adds replay receipt; previous stages authenticated, not rerun.
