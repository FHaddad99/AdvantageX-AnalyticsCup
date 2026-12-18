# AX7V Ledger: measurement-validity battery

Checkpoint AX7V (on AX7E). Preregistration `AdvantageX_AX7V/PREREG.json`, sha256 4e83084e…dcb9, locked before results. Full claims table: VALIDITY_AUDIT.md.

## New input: provider tracking confidence
`tracking_conf.py` reads isDetected / predError (Provider_Docs tracking_data.md) for the 10 players at every one of the 55,013 states (ids canonicalised with player_id_aliases.csv): 74.0% of states have all 10 detected; mean predError 0.97 ft. Stored as tracking_conf.npz (aligned with AX6F state order).

## Results
| Test | Result | Verdict |
|---|---|---|
| T1 line calibration | all: slope 0.97 [0.93, 1.02], bias 0.000; each game, each shot-clock band, tracking subsets within bounds; transition bias +0.131 [0.076, 0.193], slope 0.80 (flagged) | line kept; transition understated |
| T2 tracking error | T50 (both) inside CI; calibration inside; carry all-detected 0.34 / 0.06 outside the primary CIs | recovery kept; carry qualified |
| T3 regression to mean | SEP T50 1.0 (three-state), 1.0 (all detected) vs 1.2; BEAT 1.4 / 1.4 vs 1.6; R(2 s) <= 0.5 | recovery kept |
| T4 context | no T50 subgroup excludes the pooled value; carry 1-2 s positive only in transition (0.38) and shot clock > 8 (0.34) | 1-2 s carry withdrawn league-wide |
| T5 one-game drops | all hold | kept |
| T6 suppression H1 | V0 -0.043 / -0.097; V2 -0.047 / -0.098; V4 -0.047 / -0.102; V1 +0.036 / +0.054; **V3 +0.029 fwd, +0.014 [-0.061, 0.080] held** | **H1 withdrawn (window overlap artefact)** |
| T7 selection | excluded 144 chances: 0.78 vs 0.84 pts, more dead-ball starts | note only |

## Validation
Independent validator (full JSON parse of 200 sampled tracking frames, polyfit slopes, bisect tau, lstsq H1 with independent filters, all verdicts): 77/77 PASS. Full replay including the tracking parse is byte-exact, 61 s.

## Decision / next
AX7W: preregistered clean test of secondary-action suppression, with windows that cannot overlap by construction and more power (all secondaries after the stifle window, shorter stifle window, geometry-based stifle from AX7E as an alternative), plus a transition check of the line. Then AX7F viewer showing only kept measures.

Replay: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py /path/to/Master_Data.zip --ax7v
