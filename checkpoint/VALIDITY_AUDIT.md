# AdvantageX measurement-validity audit (AX7V, 2026-12-18)

Preregistration: AdvantageX_AX7V/PREREG.json (sha256 4e83084e...dcb9), written before any AX7V result.
Run: `python reproduce.py MASTER --ax7v` (about 2 min including the tracking-confidence parse). Independent check 77/77. Replay byte-exact.
Tracking confidence comes from the provider fields isDetected / predError (Provider_Docs, tracking_data.md): all 55,013 states matched, 74.0% have all 10 players detected, mean predError 0.97 ft.

| Measure | Claim before AX7V | Threats tested | Result | Verdict |
|---|---|---|---|---|
| Advantage line (HLGS near-term EP, AX6M) | Calibrated expected points over the next 3 s | calibration by shot clock, transition, tracking quality, each game (T1) | Overall slope 0.97 [0.93, 1.02], bias 0.000. Every game and every shot-clock band within bounds. Tracking quality: slope 1.01 (all detected) vs 0.92 (not). **Transition flagged: bias +0.131 [0.076, 0.193], slope 0.80** (the line understates transition chances; 5.6% of states). Half-court bias -0.008. | KEPT for half-court; QUALIFIED in transition (understated by ~0.13 EP per 3 s) |
| Suppression gap H1 (AX6Q) | After a stifled first action, the next action gains 0.04-0.10 less EP | overlapping windows (V1), mean reversion (V2), both (V3), strict stifle (V4) (T6) | Original V0: fwd -0.043, held -0.097. Level control only (V2): unchanged. Strict stifle (V4): fwd -0.047 [-0.093, 0.014], held -0.102. **Non-overlapping windows (V1/V3): fwd +0.029, held +0.014 [-0.061, 0.080]**, n 136 / 178. | WITHDRAWN as a finding. The gap came from windows that shared frames: an EP drop inside the shared part counts both as a stifle and as a smaller secondary gain. The clean test is null and underpowered; its interval excludes the original -0.097. |
| Carry of an edge into possession value (AX7D) | 0.46 if the shot comes within 1 s, 0.29 at 1-2 s, ~0 after | tracking quality (T2), shot clock, transition (T4), one-game drops (T5) | 0-1 s: positive in every subset (0.34 all detected, 0.36 half-court, 0.52 transition). 1-2 s: 0.06 [-0.17, 0.25] all detected, 0.12 [-0.03, 0.28] half-court, 0.06 late clock; positive only in transition and early clock. T2 fails for both bins. | 0-1 s QUALIFIED (positive and robust in sign, size 0.34-0.52 by context); 1-2 s WITHDRAWN as a league-wide claim (transition / early-clock only) |
| Recovery speed in geometry (AX7E) | Separation half closed in 1.2 s; beaten defender half recovered in 1.6 s | regression to the mean (three-state onset, T3), tracking quality (T2), shot clock and transition (T4), one-game drops (T5) | SEP 1.0-1.4 s and BEAT 1.4-1.6 s across every variant; no subgroup interval excludes the pooled value; R(2 s) <= 0.5 everywhere; every one-game drop keeps T50 < 2.5 s. | KEPT |
| Usable-chance filter (provider qualityIndex) | Excluded chances are ignorable | selection (T7) | 144 excluded vs 1,911 kept: transition 14.6% vs 17.6%, 0.78 vs 0.84 points per chance, more dead-ball starts (DEFOB 40% vs 26%). | KEPT, with a note: excluded chances are slightly lower-value dead-ball possessions, so results may slightly overstate typical possession value |

## What cannot be fixed with these data
- **Ten games.** Team, defender and player ratings stay out of reach (AX6P, AX6Q, AX7E); every interval resamples whole games.
- **The 3 s horizon of the advantage line** builds part of the AX7D fade into the ruler. AX7E measures recovery without any value model and agrees (about 1-2 s).
- **Transition** is only 5.6% of states (13 separation onsets), too few to refit the line for transition with held-out games. The viewer marks transition chances.
- **Event marking.** Actions come from provider labels and the AX6K detector (F1 0.68); misses dilute action-based tests (H1) toward zero.
- **Associational.** Nothing here is a causal effect of a defensive choice.

## Consequences
- The research question "do defences suppress secondary actions after stifling the primary?" has **no valid evidence either way** at present. The next stage must test it with windows that cannot overlap by construction.
- The viewer (AX7F) shows only KEPT measures: the advantage line (half-court as is, transition flagged) and the geometry recovery traces.

## AX7W follow-up (clean test)
With windows that cannot overlap by construction and every qualifying secondary kept (1,126 held-out pairs), the stifle coefficient is -0.011 [-0.042, 0.018] (EP stifle) and +0.010 [-0.036, 0.049] (geometry stifle). Verdict: inconclusive by the locked rule; suppression larger than about 0.04 EP is ruled out on held-out games. The advantage-line transition offset did not meet the rule, so transition stays flagged. See AX7W_Ledger.md.

## AX7X/AX7Y follow-up (expected baselines and individual values)
League expected-advantage baselines hold on unseen games (recovery R2 0.56, edge creation 0.21 with defender reaction kept; capitalization not predictable). Per-possession scores over expectation are descriptive and shown in the viewer. Individual player values did NOT pass the preregistered reliability gate (best: defenders, Spearman-Brown 0.40 vs 0.50 required), so none are published.

## AX7Z follow-up (half-court only, now the default scope)
Every chance the provider marks as transition is excluded (51,916 of 55,013 states; sensitivity HC2 also drops early offence after live-ball starts). Recovery times unchanged (1.2 s, 1.6 s). Suppression test unchanged (it was already 99.8% half-court): inconclusive, >~0.04 EP ruled out. Edge carry within 1 s falls to 0.36 [0.24, 0.49] (fast breaks inflated it). Baselines: recovery R2 0.545 (defender reaction -4.7%, off-ball movement -0.4% kept; the latter not in HC2), edge creation R2 0.20. Individual gate still fails (DEF SB 0.35, OFF 0.42). See AX7Z_Ledger.md.

## AX8A (blow-by recovery and rotation quality)
Response measured from raw tracking (no dropped kick-outs), truncated before any release so it never shares frames with the graded shot; switches excluded by provider coverage labels; outcome is luck-free possession value. No response block passes the keep rule; profile results are descriptive leads only. See AX8A_Ledger.md.

## AX8B (analytics viewer)
Only position-based measures are displayed; every displayed number is recomputed independently from the shipped positions (19/19) and matches the AX6F state table where they overlap (separation exact in 628/628 handler-matched samples). Outcome and value layers removed from the viewer. See AX8B_Ledger.md.

## AX8C (movement value added)
Kept by the preregistered rule (MSE -41.5% [-44.3, -38.6], 10/10 games; off-ball alone -6.9%, 10/10). A validated decomposition of the advantage line's movement by attacker, not causal and not a rating. Display uses the last-1-s window (recorded deviation). See AX8C_Ledger.md.

## AX8D (spacing and screens)
Ball-handler spacing moves kept (-0.56% [-0.84,-0.25], 9/10); off-ball and team spacing, screen value (H_S1) and screener execution (H_S2) not kept, so not displayed. 12/12 independent checks, exact replay. See AX8D_Ledger.md.

## AX8E (possession value of spacing)
Not established: +0.038 [-0.027, +0.093] EP per possession per SD; P1 6/10. 6/6 checks, exact replay. See AX8E_Ledger.md.

## AX8F (general value added)
Pass block kept (-16.0% [-20.1, -12.1], 10/10). Shot-selection comparison not displayed: near-term EP at release is not a like-for-like baseline (recorded deviation). 6/6 checks, exact replay. See AX8F_Ledger.md.

## AX8G (dribbling)
Dribble block kept (-1.8% [-2.2, -1.5], 10/10). Diminishing-returns contrast (10+ vs 1-2) not met; peak at 3-9 is descriptive. 14/14 checks, exact replay. See AX8G_Ledger.md.

## AX8H (zones and inside-out)
Zone weighting not kept (-0.54% [-1.02, +0.07], 9/10). Inside-out significant (+3.2 [2.1, 4.4] shot-quality points; associational). 11/11 checks, exact replay. See AX8H_Ledger.md.
