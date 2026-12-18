# S0 - fast workflow infrastructure (no new science)
Adds `axlib/` (store, par, tiers, prereg) and WORKFLOW.md. Acceptance (`check.py`): refits the AX6M base models
HLG and HLGS on all 17 held-out and forward folds (34 fits) with forked parallel workers, and requires every
prediction to equal the stored AX6M predictions byte for byte, and the parallel run to equal a serial run.
Result: PASS, 4 workers, 24.6 s parallel vs 90.2 s serial (3.7x); tier-1 screen of HLGS vs HLG passes (9/10 games),
consistent with its AX6M tier-2 promotion. acceptance.json timings vary by machine; replay checks status only.
