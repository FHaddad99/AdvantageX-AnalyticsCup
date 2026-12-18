# AX6Q - Controlled suppression test, safety-net creators, value for net rating, defensive traits
Date 2026-12-18. PREREG.json hash-locked (c4a1d22e...) at 06:52 UTC before any result. Same primaries as AX6P (rebuilt and asserted identical). Forward (7 games, AX6K detector, forward HLGS) is primary; held-out (10 games, AX6J held causal triggers, held HLGS) confirms. Whole-game bootstrap 10,000 draws with refits; permutation tests 10,000.

## Results
| Hypothesis | Forward | Held-out | Rule met |
|---|---|---|---|
| H1 secondary gain after stifled vs gaining primary, controlling shot clock, time in chance, action type | -.043 [-.075, -.001], n 344 | -.097 [-.122, -.070], n 637 | **Yes** |
| H2 safety-net: lineup self-creator x stifled on realised minus expected value (per SD) | +.003 [-.028, .109] | -.014 [-.045, .030] | No (Holm p 1.0) |
| H2 sensitivity: isolation-drive creator | -.020 [-.077, .025] | -.014 [-.055, .044] | descriptive |
| H3 offensive post-stifle efficiency vs team-game net rating (Spearman) | -.20 (p .50, 14 team-games) | -.39 (p .09, 20) | No |
| H4 chance points, multi-suppressed minus secondary-gained | -.12 [-.42, .27] (18 of 79) | -.05 [-.17, .07] (72 of 155) | No |
| H4 implied per 100 possessions for +10 pp multi-suppression | -.09 [-.32, .18] | -.05 [-.17, .07] | descriptive |
| H5 tightness (defender to assigned attacker distance), slope on secondary gain per SD | +.044 [.019, .103], Holm p .001 | +.003 [-.018, .022] | Yes (same sign; held small) |
| H5 paint protection (mean defender distance to rim) | +.043 [.013, .087], Holm p .002 | +.010 [-.011, .030] | Yes (same sign; held small) |
| H5 ball pressure | +.005 [-.021, .034] | -.017 [-.037, -.002] | No |
| H5 activity (defender speed) | +.011 [-.020, .039] | +.009 [-.013, .039] | No |

## Reading
1. The suppression signature is confirmed: after a stifled primary, the next action gains .04 (forward) to .10 (held) fewer expected points, beyond what shot clock, time used and action type explain.
2. No safety-net effect is detectable from lineup self-creation. Post-stifle shots are spread thin (forward 98 shots by 65 players; held 163 by 100; no player above 5), so player-level safety-net ratings are not estimable from ten games.
3. Net rating and multi-action suppression value are not detectable at team-game level (14-20 team-games, 10 results); win-loss is not estimable. The chance-level value of a second stifle is small and uncertain.
4. Tighter man coverage and defenders closer to the rim at the stifle point go with less secondary gain. The preregistered rule (forward Holm p < .05 and same sign held) is met, but the held slopes are small and not significant, so this is weak evidence.

## Scope
Season aggregates are player-season totals with no game results, opponents or tracking, so they cannot link suppression to season net rating or wins without external data (not allowed). They can rank players' self-creation for scouting (descriptive).

## Acceptance
Independent validator: PASS, 48 checks (populations; H1 coefficient by normal equations and interval by an independent bootstrap stream; H3 net ratings recomputed from chance points; H4 counts and difference; H5 tightness by scipy assignment and slope; decisions). Build 22 s (forward and held in parallel); rebuild byte-identical.

## Next
AX6R robustness of H1 and H5 (detector threshold, carrier definition, shot-clock gating, window), then AX7 coach-facing layer built on the confirmed population effect.

## AX7V update (2026-12-18)
H1 is WITHDRAWN. The stifle window and the secondary-gain window shared frames whenever the secondary started within 2 s of the primary, so one EP drop counted as both a stifle and a smaller gain. With non-overlapping windows (AX7V V1/V3) the gap is null: forward +0.029, held +0.014 [-0.061, 0.080]. See VALIDITY_AUDIT.md.
