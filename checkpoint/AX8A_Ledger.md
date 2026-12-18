# AX8A Ledger: blow-by recovery and rotation quality (half-court)

**Question (Fadi).** After a defender is beaten, does the quality of the defence's response (help, ground covered, scrambled rotations, rim protection, primary recovery, who is left open) lower the value of the possession beyond the size of the advantage that triggered it? Are controlled closeouts better than fast ones?

**Preregistration.** `AdvantageX_AX8A/PREREG.json`, sha256 3776b69d9a8317db91f51dd48594862a3843ef31816b2623217a8324c2053a6e, written after counts and distributions only.

**Data.**
- B: 821 half-court beaten-defender onsets (AX7E BEAT rule); 50 with a called switch (provider coverage labels) excluded: 771 episodes, 10 games. B_after (no shot within 1.2 s): 599.
- Response measured from raw 25 fps tracking over 1 s after onset, truncated 0.2 s before any release (kick-outs are kept; the state table has no rows while a pass is in the air, which would have dropped 290 episodes).
- Rotations: provider `matchups` reassignments of helpers that are not called switches.
- C: 535 half-court provider closeouts with arrival speed from tracking.
- Outcomes: luck-free value of the rest of the possession (provider shotQuality x points, FTs at league %), from onset (y_full), from 1.2 s after (y_after), from the catch (y_co); closeout attacked off the dribble.

**Results.**
| Test | Result | Decision |
|---|---|---|
| T1 B y_full: response block vs triggering advantage | held-out MSE +0.8% [-0.1, +1.6], 3/10 games | not kept |
| T1 B_after y_after | +0.8% [-0.9, +2.5], 5/10 | not kept |
| T1 C y_co (closeout arrival) | +0.9% [-0.1, +2.0], 3/10 | not kept |
| T1 C attacked | +2.7% [-8.0, +20.6], 6/10 | not kept |
| Robustness (HC2, provider blow-bys only, matchup primary, HGB) | none kept (HGB -2.4% [-5.1, +0.6], 8/10) | - |
| Base model (triggering advantage + context) | held-out R2 0.007 (y_full) | possession value after a blow-by is barely predictable |
| T2 provider rotation (non-switch reassignment) | +0.041 EP per SD [0.004, 0.077] (y_full); +0.061 [0.027, 0.103] (y_after); about +0.16 to +0.21 EP when one happens | lead (8 features tested; not kept by T1) |
| T2 rim protection, primary recovery, open man, help, ground | all intervals include 0 | - |
| T3 scramble (rotation or helper >= 10 ft/s), 22% of blow-bys | +0.039 per SD [-0.000, 0.080] (about +0.09 EP), MDE 0.057 | not significant |
| T4 successful vs failed responses (465 vs 306) | rim protected 82% vs 75%; scramble 20% vs 25%; forced rotation 6% vs 10%; ball kicked out 22% vs 28% (all CIs exclude 0); help, ground, primary recovery no difference | descriptive |
| T5 team-game response | teams differ (Q p .023) but halves don't agree (SB 0.45, perm p .19) | no team grade |
| T5 scramble rate, players | SB 0.05; no player with 15+ episodes per half | none |

**Reading.** With ten games, the defence's measured response after a blow-by adds no predictive power for the possession's luck-free value beyond the advantage that triggered it, and the value itself is barely predictable from any moment (consistent with AX7B/AX7C). The descriptive profile matches coaching intuition (successful responses protect the rim, avoid forced reassignments and stop the kick-out), and provider-detected rotations are associated with higher possession value, but none of this passes the preregistered keep rule. Closeout arrival (distance, speed, too fast) shows no measurable link; the smallest detectable effect is large (about 0.2 EP per SD).

**Checks.** validate.py 41/41 (own outcome loop from the provider tables, switch scan, sklearn refits of every T1 decision, T3/T4/T5). Replay byte-identical (about 30 s).

**Decision / next.** Stop rule applies: no rotation-quality or closeout score is built, the viewer is unchanged. The rotation lead (provider reassignments) is the candidate to confirm when more games are available.
