# AX6N — targeted late-clock correction on the promoted season-context model

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6N/build.py /path/Master_Data.zip . /tmp/ax6i
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6N/validate.py /path/Master_Data.zip . /tmp/ax6i

Needs the AX6M outputs in the checkpoint. Reuses the authenticated AX6M prefix and metric code; HLGS is refitted and asserted equal to AX6M (≤1e-10). ~3 minutes.

Hypothesis fixed before results: the clock acts on shot *choice*, not on shot occurrence or quality. Three variants of HLGS: `HLGS_ct` (full clock block only in the conditional shot-type model), `HLGS_ct_s2` (plus late/end-period main terms in shot probability), `HLGS_c2` (late/end-period main terms only, in shot and type models). Promotion: forward and held paired EP MSE CI upper ≤ +0.25% of HLGS MSE, forward ≤5 s 3PA gap reduced ≥50%, and forward ≤5 s rim gap not enlarged.

Artifacts: `predictions.npy.gz`, `summary.json`, `acceptance.json`, `replay_receipt.json`.
