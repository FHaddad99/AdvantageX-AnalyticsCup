# AX6K
Read PROTOCOL.md and root AX6K_Ledger.md. Execute root reproduce.py MASTER --ax6k, or direct stage replay with authenticated checkpoint root ROOT and separate output OUT:
```
python ROOT/AdvantageX_AX6K/build.py MASTER ROOT OUT
python ROOT/AdvantageX_AX6K/validate.py MASTER ROOT OUT
python ROOT/AdvantageX_AX6K/linkage.py MASTER ROOT OUT
python ROOT/AdvantageX_AX6K/diagnostics.py OUT
```
Use OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. Compare all nine output hashes in REPLAY_SPEC.json. Source zip immutable, retained separately. No change to earlier scientific artifacts.
