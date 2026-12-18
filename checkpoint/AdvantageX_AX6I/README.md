# AX6I
Read PROTOCOL.md and ../AX6I_Ledger.md. From extracted root:
```sh
python verify.py /path/to/Master_Data.zip
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax6i
```
Stage-only exact replay (earlier payloads authenticated, not rerun):
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6I/build.py /path/to/Master_Data.zip . /tmp/ax6i-replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python AdvantageX_AX6I/validate.py /path/to/Master_Data.zip . /tmp/ax6i-replay
```
Compare seven output hashes against REPLAY_SPEC. All arrays AX5B row order. Features layout/names and forecast column indices in summary.json. Temporal array: previous row index (-1 reset), 5 assigned defender indices, penalized margin, 5 qualification flags, 5 anchor indices (-1 inactive), 5 episode ages (seconds, capped/censored), 5 donor gates, 5 rotation gates, 5 recovery gates, 5 exposure gates, offball score, onball score, distinct-pair score, causal drive score. D columns trailing offball/onball, distinct pair score, drive score, active episode count. D diagnostics only. No source outcome/event labels as features.
