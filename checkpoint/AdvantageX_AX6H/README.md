# AX6H
Read PROTOCOL.md and ../AX6H_Ledger.md. Requires immutable original Master_Data.zip, authenticated cumulative checkpoint and pinned historical requirements. From extracted root:
```sh
python verify.py /path/to/Master_Data.zip
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax6h
```
Direct stage-only replay into separate directory (prior cached payloads authenticated, not rerun):
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6H/build.py /path/to/Master_Data.zip . /tmp/ax6h-replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6H/validate.py /path/to/Master_Data.zip . /tmp/ax6h-replay
```
Compare seven outputs against REPLAY_SPEC.json. Prediction layout in summary.json; mask names in summary.json; assignment columns: 5 defender indices, second-best margin, 5 distances, 5 qualifying flags, 5 help gates, 5 provider indices (-1 unknown), 5 unique labels flags, complete bijection flag. All rows in AX5B order. No model promotion.
