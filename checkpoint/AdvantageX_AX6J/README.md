# AX6J
Recognition only, no change to valuation. Read PROTOCOL.md and ../AX6J_Ledger.md.
Replay using authenticated AX3C states and original Master_Data.zip:
```sh
python verify.py /path/to/Master_Data.zip
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax6j
```
Score array shape [2 modes,3 models,3 families,states * 20]; NaN = outside supported fold. Candidate order sorted (game,chance,frame), restricted usable valid-lineup AX3C rows; lexicographic ordered offensive indices (excluding self). Labels shape [states,20,3]. Provider point events independently qualify identity and timestamps, not exact duration; triggers record row/pair and score. Retrospective model is forbidden as prospective input. Training background sample uses deterministic balanced congruence (17*state_index + 13*pair_index) mod 20 = 0, weight 20; exact positives weight 1. Receipt includes fold-specific scaler, coefficients, threshold, support and iteration count. Summary 'chances' includes valid event chances with no eligible directional states; only states counted in candidate population. Reproduce all outputs byte-exact within same software environment; earlier artifacts authenticated not recomputed.
