# AX8J ledger: scoreboard and proportional scaling (display only)
- Request: Fadi 2026-12-18 21:10 UTC: score and game clock above the shot clock, below the play bar; keep the layout's proportions on larger screens.
- PREREG.json sha256 313a974e2f92ec56f708eb67c2b1a68da2bef008282c2b94c1c088c283e6daff. No model or test.
- Game clock: SkillCorner tracking gameClock at every viewer sample (3,547/3,547; never increases within a possession; start matches the chance startGameClock to 1.5e-5 s). Score: chance homeStartScore/awayStartScore at the start of the possession, offence first. Build 3 s; validate pass; replay --ax8j exact.
- Viewer (index v25; datasets plays v6, states v4): dark scoreboard at the top of the left column (offence, score, defence, quarter, live game clock). The whole tool is laid out at its 1080 px design width and scaled uniformly to fill wider screens (up to 2x), so every section keeps its proportions.
