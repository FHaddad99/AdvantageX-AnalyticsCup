# AX6J — Pair-level tactical action recognition and temporal qualification
Date 2026-12-18. Development only. Authenticated immutable Master_Data.zip and AX6I (342 payloads). Protocol fixed before fit; background sample uses balanced deterministic state/pair congruence rather than sequential flattened stride to avoid selecting only one pair index. No outcome labels, scheme or player identity predictors; carrier is source touch-derived, hence prospective timing is conditional on known carrier and not established raw-tracking live inference. The preceding tracking-only geometry history is causal within that state convention. Retrospective features prohibited for predictive valuation.
## Coverage
88,660 states on usable valid-lineup chances from AX3C directional population (not AX5B future-shot-selected); 50,036 directly detected at current/prior source frames, 83,289 connected sampled states. 1,773,200 ordered target/screener pair-state candidates. 1,821 chance dictionary keys include event chances without any eligible state. 10 games, 10 held and 7 earlier-game forward folds (three initial games unavailable forward). 153 fits. 2,888 valid point events: 1,018 offball, 1,465 picks, 405 handoffs; 152 rejected (85/55/12). Weak pair-window positives 3,902/6,100/1,453. All unlabelled background is uncertain; no verified-negative assumption.
## Recognition results
AP = average precision, AUC = ROC AUC; all values against provider point-window annotations, not independent video truth. Precision = matched triggers / all triggers, recall = matched / observable point events (within ±25 frames). ±10 matches separate stricter timing sensitivity.
| Mode | Family | Model | AP | AUC | Direct AP | Weak precision | Observable recall | Matched ±25 | Matched ±10 | Trigger count |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| held | off_ball_screens | instant | 0.567386 | 0.996286 | 0.618936 | 0.412132 | 0.920319 | 924 | 714 | 2242 |
| held | picks | instant | 0.616751 | 0.997872 | 0.639618 | 0.517788 | 0.923448 | 1339 | 894 | 2586 |
| held | handoffs | instant | 0.293475 | 0.995255 | 0.324129 | 0.172947 | 0.883951 | 358 | 321 | 2070 |
| held | off_ball_screens | causal | 0.646406 | 0.996802 | 0.679625 | 0.425968 | 0.931275 | 935 | 613 | 2195 |
| held | picks | causal | 0.740531 | 0.998524 | 0.755556 | 0.548902 | 0.948276 | 1375 | 860 | 2505 |
| held | handoffs | causal | 0.388708 | 0.996799 | 0.437177 | 0.195722 | 0.903704 | 366 | 313 | 1870 |
| held | off_ball_screens | retrospective | 0.644092 | 0.997355 | 0.679370 | 0.442141 | 0.913347 | 917 | 556 | 2074 |
| held | picks | retrospective | 0.757596 | 0.998674 | 0.766148 | 0.560369 | 0.963448 | 1397 | 719 | 2493 |
| held | handoffs | retrospective | 0.426564 | 0.997144 | 0.467654 | 0.198827 | 0.920988 | 373 | 303 | 1876 |
| forward | off_ball_screens | instant | 0.568558 | 0.996187 | 0.610907 | 0.377985 | 0.923186 | 649 | 492 | 1717 |
| forward | picks | instant | 0.624411 | 0.997849 | 0.646016 | 0.516182 | 0.922549 | 941 | 622 | 1823 |
| forward | handoffs | instant | 0.283086 | 0.995546 | 0.310472 | 0.173343 | 0.871795 | 238 | 213 | 1373 |
| forward | off_ball_screens | causal | 0.646007 | 0.996569 | 0.678449 | 0.390811 | 0.931721 | 655 | 406 | 1676 |
| forward | picks | causal | 0.738455 | 0.998493 | 0.755324 | 0.525551 | 0.957843 | 977 | 581 | 1859 |
| forward | handoffs | causal | 0.405284 | 0.997019 | 0.445930 | 0.195793 | 0.886447 | 242 | 207 | 1236 |
| forward | off_ball_screens | retrospective | 0.638441 | 0.996949 | 0.666862 | 0.397643 | 0.911807 | 641 | 373 | 1612 |
| forward | picks | retrospective | 0.757366 | 0.998575 | 0.766901 | 0.530360 | 0.967647 | 987 | 477 | 1861 |
| forward | handoffs | retrospective | 0.423359 | 0.997035 | 0.459100 | 0.197874 | 0.886447 | 242 | 195 | 1223 |

## Concurrent / sequential point-event pairs
Distinct ordered target/screener pairs; concurrent ±25 frames, sequential 26–75 frames within chance. No duration inferred.
| Mode | Model | Concurrent source/observable | Both matched | Both predicted within ±25 | Sequential observable/both matched | Offball concurrent source/both matched | Predicted concurrent pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| held | instant | 348/345 | 295 | 253 | 854/745 | 258/219 | 3065 |
| held | causal | 348/345 | 303 | 261 | 854/769 | 258/227 | 2708 |
| held | retrospective | 348/345 | 304 | 247 | 854/780 | 258/221 | 2785 |
| forward | instant | 256/253 | 218 | 188 | 544/473 | 191/159 | 2240 |
| forward | causal | 256/253 | 226 | 199 | 544/503 | 191/167 | 2095 |
| forward | retrospective | 256/253 | 227 | 190 | 544/488 | 191/164 | 2163 |

## Paired game AP difference: causal minus instantaneous
Whole-game percentile bootstrap descriptive only (small, previously exposed game population; not independent evidence).
- held off_ball_screens: +0.076913, 95% [+0.063034,+0.089014], 10/10 games improved.
- held picks: +0.123293, 95% [+0.113186,+0.132885], 10/10 games improved.
- held handoffs: +0.098166, 95% [+0.062442,+0.129907], 9/10 games improved.
- forward off_ball_screens: +0.077823, 95% [+0.057693,+0.094316], 7/7 games improved.
- forward picks: +0.117081, 95% [+0.107439,+0.126914], 7/7 games improved.
- forward handoffs: +0.116038, 95% [+0.077488,+0.145555], 7/7 games improved.

## Decision
Causal temporal recognition promoted only as the research comparator for AX6K, not as production detector or valuation input. Forward AP improved in all seven games for all three families; ±25 event agreement broadly improves but stricter ±10 matches decrease (offball 492→406, pick 622→581, handoff 213→207). Weak event precision remains low (39.08%,52.56%,19.58%) and predicted concurrent pairs (2,095 vs 256 source pairs) greatly exceed annotation counts; cannot interpret unmatched triggers as verified false positives or confirmed screens. Earlier triggers, repeat detections, inaccurate timestamps and incomplete labels all possible. No valuation refit, no attribution rerun, no freeze, no independent game/video evaluation.
## Next AX6K — Temporal event localization and multi-action episode qualification
Compare first crossings, causal onset/peak confirmation, hysteresis and refractory/dedup policies with thresholds selected only within inner chronological games, time tolerance and delay reporting, source point labels as weak truth. Keep distinct pair identities, preserve simultaneous actions and sequential screen chains, investigate direct-only and assignment uncertainty. Quantify false alarms per possession/time, event timing bias and overlap/concurrent precision, independently video-audit a stratified sample if video becomes available. Only after credible recognition test whether multi-action features improve the frozen comparator target (first qualifying same-chance shot in next 75 frames, provider quality × nominal points, zero otherwise), with chronological folds, no future detector features or outcome leakage.
## Independent audit
PASS: 88,660 source rows, 1,773,200 pairs, exact source event identities and point labels, 153 fits, 34,291 trigger identities/thresholds/refractory reapplications, 24 metric rows, one-to-one counts and co-occurrence diagnostics. Independent game sensitivity reproduced. Earlier stages authenticated not rerun.

## Isolated replay
PASS: Fresh authenticated AX6I extraction, separate exact new AX6J code archive, immutable source; eight output hashes identical, including independent auditor and game diagnostics. Earlier stages authenticated not rerun. Final cumulative ZIP checked separately.
