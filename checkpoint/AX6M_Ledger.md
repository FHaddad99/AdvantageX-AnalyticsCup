# AX6M — Shot clock × geometry, season lineup context, cross-game drift
> **Reconciliation note (Dec 18, 2026):** first run in a Claude project session as "AX6H" on the AX6F checkpoint, in parallel with the separate ChatGPT AX6G–AX6K tactical line. Renumbered AX6M and rebuilt unchanged on the AX6K checkpoint (identical upstream AX3C–AX6F files), so the line is AX6A–AX6K (ChatGPT) then AX6L–AX6N (this branch). Earlier mentions of checkpoint sizes refer to the original branch.
Dec 18, 2026. User asked to keep executing the modelling and to close the "calibration and cross-game generalisation" step. AX6L checkpoint (314 files) and source authenticated. Design, features, promotion rule and step-completion rule written into build.py before any result. No rating or valuation freeze.

## Results (state EP RMSE / log loss; paired EP MSE change vs HLG, 95% game bootstrap)
| Model | Held | Forward |
|---|---|---|
| HLG (AX6F baseline) | .404126 / .643658 | .407496 / .645047 |
| HLGC (+ clock block) | .404302 / .645018 · +0.09% [−0.36, +0.55] | .407903 / .647556 · +0.20% [−0.56, +0.98] |
| HLGS (+ season lineup) | **.401406 / .639142 · −1.34% [−1.77, −0.88], 9/10** | **.406058 / .644041 · −0.71% [−1.29, −0.11], 5/7** |
| HLGCS (clock + season) | .401549 / .640390 · −1.27% [−1.93, −0.63] | .406353 / .646686 · −0.56% [−1.39, +0.29] |
| JLGC / JLGCS | .404263 / .402072 | .408374 / .407655 |

**Promoted: HLGS** (only model meeting the fixed rule). Season lineup shot profiles (leave-own-game-out) improve EP error and log loss in held and forward tests. Caveat: forward is season-context, not strictly prospective (aggregates include later games; own game removed). Lineup coverage 99.7% of player slots.

**Clock block:** fixes the late-clock 3PA share (forward ≤5 s predicted 27.6% vs observed 26.5%, HLG 22.1%) but over-predicts late rim attempts more (11.5% vs 5.6%) and does not lower EP error or log loss. Not promoted.

## Cross-game drift diagnosis
Game-level mean EP bias explains only 0.44% (held) / 0.55% (forward) of squared EP error for HLG, falling to 0.23% / 0.28% with clock + season context. Per-game EP bias is strongly associated with the game's own observed shot rate (Spearman −0.83 held, −0.93 forward): the model under-predicts high-volume games and over-predicts low-volume ones. Only weak association with date (0.05 held, 0.36 forward), so no clear season trend. Drift is therefore mainly game-level shot *frequency* (pace/style), partly captured by lineup profiles; with 10 games it cannot be attributed further. Descriptive only (n = 10 / 7).

## Independent checks
validate.py: HLG parity with AX6F ≤1e-10; probability sum error 4.4e-16; all recomputed metrics exact (max abs 2.7e-19); season profile recomputed from the raw CSV and shot events for 2,840 player slots (exact, leave-own-game-out verified); promotion decision recomputed. Isolated replay byte-identical (replay_receipt.json).

## Decision
Leading model is now **HLGS** (local geometry + leave-own-game-out season lineup context). The late-clock item moves to AX6N.
