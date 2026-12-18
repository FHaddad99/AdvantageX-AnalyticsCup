# AX6O - Multi-label action linkage (first stage under the S0 workflow)
Date 2026-12-18. PREREG.json written and hash-locked (e25b1097...) at 06:27 UTC before any result. Inputs authenticated: AX6J forward causal scores, thresholds and provider events; AX6K grid metrics, selection and selected triggers; AX6M forward HLGS predictions. No score or value model refit. 7 forward games; primary evaluation on the 6 tuned games.

## Question
AX6K left handoff sensitivity (selected policy observable recall .886 to .623 in AX6K's ledger), overlapping off-ball recall and duplicate credit open. Can family-specific confidence (a recall floor) or duplicate-credit control improve recognition over the AX6K selected policy (O0)?

## Tier 1 screen (all-family pooled F1 +-10 frames, tuned games; pass = delta > 0 and >= 4/6 games)
| Policy | Triggers | F1 +-10 | Precision +-10 | Obs. recall +-25 | Handoff F1 / obs. recall | Delta F1 vs O0 | Games improved | Pass |
|---|---:|---:|---:|---:|---|---:|---:|---|
| O0 AX6K selected | 1909 | .6817 | .6564 | .7804 | .503 / .595 | - | - | reference |
| O1 recall floor .85 | 2875 | .5769 | .4657 | .8658 | .311 / .874 | -.1048 | 0/6 | no |
| O2 O1 + exclusive family | 2465 | .6106 | .5241 | .8343 | .369 / .802 | -.0711 | 0/6 | no |
| O3 O1 + screener dedup | 2868 | .5773 | .4665 | .8647 | .311 / .874 | -.1044 | 0/6 | no |
O0 reproduces AX6K's tuned F1 (.6817) exactly. Concurrent-pair recall rises from .546 (O0) to .630 (O1) but weak pair precision falls from 124/357 to 143/919.

## Decision
Nothing passed tier 1, so no tier-2 bootstrap was run and the stop rule applies: O0 remains the recognition policy; null recorded; no further variants in this stage. Reading: buying back recall with lower thresholds costs roughly three weak-unmatched triggers per extra match; exclusivity across families recovers part of that (O2 vs O1 +.034), which suggests cross-family duplicates are real but not the main loss. Handoffs remain the weak family. Not tested, for a future preregistered stage only if needed: exclusivity applied to O0 itself.

## Value linkage (descriptive, input to AX6P)
O0 forward triggers: 2508 in 911 chances; 2132 (85%) link to an AX5B value state at the same game/chance/frame. 473 chances (52%) contain a secondary action (a different pair or family within 3 s after an earlier one). Mean HLGS EP at trigger and 1/2/3 s later: picks .181/.295/.349/.339 (n=1040), handoffs .196/.267/.307/.310 (n=361), off-ball screens .107/.150/.195/.231 (n=731); primary .155/.246/.290/.286 (n=1137), secondary .162/.240/.283/.299 (n=995). Expected points rise after recognised actions; whether the defence suppresses the follow-up is AX6P's question.

## Acceptance
Independent validator (own matching code, no AX6K functions): PASS, 1156 checks (O0 equals AX6K selected exactly; all pooled counts, F1, recalls, per-game screens, O1 recall-floor choices, O2/O3 conflict-freedom, decision rule and linkage summary re-derived). Build ~20 s; parallel (4 workers) and serial builds byte-identical.

## Next AX6P
Secondary-action suppression: for chances where the primary action is stifled (EP gain after the primary action at or below a preregistered threshold), measure how the defence limits the next action's EP gain, with team and lineup effects, held and forward, under the S0 workflow.
