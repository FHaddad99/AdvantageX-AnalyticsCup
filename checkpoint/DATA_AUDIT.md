# Data audit against provider documentation (2026-12-18, before AX7B)

Primary reference: SkillCorner opendata-basketball docs (MIT licence), retrieved 2026-12-18 into `Provider_Docs/` with sha256 and git-blob hashes in `Provider_Docs/provider_manifest.json`. `docs/KNOWN_ISSUES.md` is byte-identical to the copy inside Master_Data.zip. The earlier P1A pack could not retrieve these (no DNS in that container); this closes that gap.

## Coverage of the 20 dynamic-event tables (10 games)
| Table | Rows | Used so far | Note |
|---|---|---|---|
| chances | 2,055 | yes (unit of analysis, `usable` filter, startType, frontcourtFrame) | `outcome`, `endOfPossession` were not used: see D1 |
| possessions | 1,564 | partly | possession ptsScored = sum of its chances in all 1,564 (checked) |
| shots | 1,459 | yes (shotQuality 0-100, contest) | `closestDefDist` unused |
| picks / handoffs / off_ball_screens / drives / posts | 1,520 / 417 / 1,103 / 660 / 105 | yes (AX6J-AX6Q recognition labels) | coverage types (`bhrDefType`...) used in AX6 |
| isolations | 180 | AX6Q only (safety-net) | |
| closeouts | 601 | barely | candidate defensive-response factor |
| matchups | 14,416 | yes (AX6H-AX6I assignment) | |
| chance_players | 20,540 | no | `minutesPlayedBefore` = fatigue proxy; matchups at start/end |
| touches / passes / dribbles | 6,662 / 4,786 / 13,962 | touches, passes yes; dribbles no | `passes.toReceiverId` = interceptor (KNOWN_ISSUES) |
| rebounds / turnovers / fouls / free_throws / timeouts | 768 / 248 / 443 / 430 / 65 | barely | needed for outcome semantics (D1) |
| tracking `predError`, `isDetected` | per player-frame | isDetected yes, predError no | candidate state-confidence weight (D4) |

## Decisions
- **D1 (material): a chance ending with 0 points is not always a defensive stop.** Provider: a chance ends on a shot, turnover, shooting foul, end of period or jump ball, and an offensive rebound starts a new chance in the same possession; a possession lasts until the other team gains the ball. In the 10 games, 1,302 chances scored 0 points, but 477 of them did not end the possession (221 missed shots rebounded by the offence, 183 fouls and 62 out-of-bounds where the offence kept the ball, 11 other). AX7A counted these as stops. From AX7B on, a **stop = the possession scores 0 points from this moment on** (this chance plus later chances of the same possession). AX7A is reported as-is (its rule was locked) and re-run with the corrected outcome as an AX7B sensitivity.
- **D2:** Fadi's convention "offensive rebound = new possession, not a secondary action" stays for action linkage (AX6O-AX6Q). It does not change D1: the defence has not stopped the possession until it gains the ball.
- **D3:** `usable` (qualityIndex >= 3) filter stays (provider tracking-confidence flag); 144 chances excluded.
- **D4 (open):** `predError` could down-weight extrapolated frames; test as a preregistered robustness check, not silently.
- **D5:** team points: use shots + free_throws, not chance `offTeamId` sums (KNOWN_ISSUES); in these 10 games both close exactly.
- **D6:** `shotQuality` is SkillCorner's 0-100 score (shots.md); only ever an outcome-side benchmark, never an input to a contemporaneous state.
- **D7 (candidates for Fadi's factor list):** closeouts (distance at start/touch/end), chance_players minutes played (fatigue), transition flag, score margin at chance start, matchups switches.
