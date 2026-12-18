# AX7Z Ledger: half-court only as the default scope

**Why.** Fadi (overseer): fast breaks are fundamentally different plays and advantages behave differently in them; the research must measure half-court sets only. Before AX7Z, transition was only flagged (AX7V line calibration) or used as a sensitivity split (AX7V recovery and carry); AX7W, AX7X and AX7Y included it.

**Preregistration.** `AdvantageX_AX7Z/PREREG.json`, sha256 df34f59ccb01df7e6817ebb44a718c0c58916bed75550d48f7d8c8fd179908b1, written before any rerun.
- HC (primary, new default): drop every chance with provider `chance.transition == true` (Provider_Docs chances.md: "True if the chance is a transition"). 51,916 of 55,013 states kept.
- HC2 (sensitivity): HC, and also drop states with shot clock >= 18 s in chances starting from a live ball (FGDRB, FTDRB, TO). 49,727 states kept.

**Method.** `build.py` reads the AX7W and AX7Y build sources, checks their sha256, inserts a one-line scope patch (`scope.py`), writes the patched sources to `patched/` and runs them into `HC/` and `HC2/`. Decision rules unchanged. `collect.py` writes the all/HC/HC2 comparison (`summary.json`).

**Results (all chances -> HC; HC2 in brackets).**
| Result | All chances | Half-court (HC) | HC2 |
|---|---|---|---|
| Line calibration (AX7V) | slope 0.97 [0.93, 1.02], bias 0.000 | slope 0.95 [0.90, 0.99], bias -0.008 [-0.020, 0.004] | - |
| Separation half-recovered (AX7V/AX7E) | 1.2 s [1.0, 1.4], 174 onsets | 1.2 s [1.0, 1.4], 161 | - |
| Beaten defender half-recovered | 1.6 s [1.4, 2.0], 903 | 1.6 s [1.4, 2.0], 821 | - |
| Edge carry, shot within 1 s (AX7V) | 0.46 [0.37, 0.56] | **0.36 [0.24, 0.49]** | - |
| Edge carry, shot in 1-2 s | 0.29 (withdrawn) | 0.12 [-0.03, 0.28], not detectable | - |
| Suppression, EP stifle (held, AX7W) | -0.011 [-0.042, 0.018], 1,126 pairs | -0.011 [-0.042, 0.018], 1,124 | -0.012 [-0.047, 0.020], 1,086 |
| Suppression, geometry stifle (held) | +0.010 [-0.036, 0.049] | +0.011 [-0.036, 0.049] | +0.007 [-0.040, 0.047] |
| Suppression decision | inconclusive | inconclusive | inconclusive |
| DEF expected, held-out R2 | 0.56 | 0.545 | 0.527 |
| DEF kept factors | defender reaction (-4.1%) | defender reaction (-4.7%, 10/10) + off-ball movement (-0.44%, 9/10) | defender reaction only |
| OFF expected, held-out R2 | 0.21 | 0.20 (reaction -1.9%, 10/10) | 0.19 |
| CAP expected | ~0 | ~0, nothing kept | ~0 |
| Individual gate (Spearman-Brown, needs 0.50) | DEF 0.40, OFF 0.35, CAP 0.19 | DEF 0.35, OFF 0.42, CAP 0.35 | DEF 0.31, OFF 0.43, CAP 0.38 |

**Reading.**
- The recognised-action suppression test was already almost entirely half-court (2 of 1,126 held pairs were transition), so its answer does not change: no detectable suppression; more than about 0.04-0.05 EP ruled out.
- Recovery times are identical in half-court.
- The one material change: in half-court only about a third of a momentary edge (0.36) carries into possession value when the shot comes within 1 s. The higher all-chance figure was inflated by fast breaks (transition 0.52).
- Off-ball movement passes the keep rule for defensive recovery in HC but not in HC2 (5/10 games), and its gain is small (0.4%). Reported as kept by rule, fragile.
- No individual values pass in any scope.

**Checks.** `validate.py`: 12/12 (patched sources differ only by the patch; the AX7W and AX7Y validators re-run with an independently written scope filter: 78/78 and 34/34 on HC and HC2). Replay: build rerun byte-identical (see REPLAY_SPEC).

**Decision / next.** HC is the default scope for every headline number, the README and the viewer (baselines and percentiles now half-court). The advantage line itself (AX6M) stays trained on all chances: it is calibrated in half-court, so no refit is needed.
