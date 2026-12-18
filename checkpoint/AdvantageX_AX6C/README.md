# AX6C
Exact 11-group Shapley benchmark and exposure-adjusted player aggregation.
- exact.jsonl.gz: one record per AX6B eligible transition keyed game/chance/frame; phi first ten in AX6B player order and clock last; hybrid_close_flag diagnostic.
- benchmark.json: approximation error by budget, game, direct status and high AX6B order-range stratum. Error is against numerical reference, not external outcome.
- player_exposure.json: side-oriented rates and exposure, direct subset, chance halves and per-game summaries.
- summary.json: numerical audits, fixed orders, comparison/stability stats.
- acceptance.json: independent persisted-output reconciliation.
Run from archive root with authenticated Master_Data.zip:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 AX6C_WORKERS=5 python AdvantageX_AX6C/build.py /path/to/Master_Data.zip . /tmp/ax6c-replay
python AdvantageX_AX6C/validate.py . /tmp/ax6c-replay
```
Then compare all five output hashes to REPLAY_SPEC.json. Linux/macOS fork-capable environment, requirements-r4.txt. Model, feature definitions, source states and AX6B population unchanged. Does not score causality or establish player reliability. Read AX6C_Ledger.md for limitations.
