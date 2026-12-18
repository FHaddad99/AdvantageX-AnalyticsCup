> Full technical write-up (stage by stage). The README is the submission summary; its Reproduce section supersedes the one below (the data is not in this repository).

# AdvantageX

**How do basketball defences bend an offensive advantage back during a possession, and do they suppress the second action once the first is stifled?**

Entry for the SkillCorner × PySport Analytics Cup 2.0 (basketball, Liga Endesa ACB 2025–26). Only the supplied SkillCorner data is used. Provider definitions come from SkillCorner's own open documentation, bundled in `checkpoint/Provider_Docs/` (MIT).

## Answer in brief
All headline numbers are **half-court only**: every chance SkillCorner marks as transition is excluded (stage AX7Z; fast breaks are different plays). How each result changed is in `checkpoint/AX7Z_Ledger.md`.

1. **Defences bend advantages back fast.** Measured from player positions alone, with no model, half of a ball handler's separation advantage is gone in **1.2 s** (95% interval 1.0–1.4). A beaten primary defender is half recovered in **1.6 s** (1.4–2.0). Help arrives in about 30% of cases; in the rest, the beaten defender recovers on their own. These times survive every robustness test we ran.
2. **An edge only pays off if it is used at once.** In half-court sets, about **a third of a momentary edge in near-term expected points (0.36, 0.24–0.49) carries into the possession's value when the shot comes within 1 s**. After that, no robust carry-over remains. (Including fast breaks inflated this to 0.46.) Across the league, possession value is flat (about 1.09 points) for 95% of moments.
3. **No detectable suppression of second actions.** An earlier result said second actions gain less after a stifled first action. Our own validity audit found that it came from overlapping measurement windows, and we withdrew it. A clean re-test (no shared frames, 1,124 held-out half-court pairs, two independent definitions of a stifle) finds nothing, and rules out a suppression effect larger than about **0.04 expected points**.
4. **Every moment now has a league expectation.** On unseen games the baseline explains 55% of how separation changes over the next second (edge creation 20%). Each possession can be scored above or below it (a research result; the viewer doesn't show these scores). Of the context factors tested, defender reaction clearly adds (−4.7% error); off-ball movement adds a little (−0.4%) and only in the main half-court scope.
5. **Individual player values are not yet reliable enough to publish.** Players do differ, but a defender's score from one game half predicts the other half only weakly: reliability 0.35 for defenders and 0.42 for ball handlers, against the 0.50 required. By the Spearman-Brown formula, roughly one to two more games per player would be enough. Team and player ratings are therefore not reported.

**What we ship as the tool.** Because outcome and individual-rating layers can't be validated with ten games, the AdvantageX viewer is an analytics tool built on positions, with one validated model layer (value added: movement, spacing, dribbling and passing, AX8C to AX8G). It shows each attacker's value added as the main chart, alongside live readouts of the offence's advantage and the defence's recovery measured from positions alone (stage AX8B, below). The research results above stay in this write-up.

![Recovery curves](docs/figures/recovery_curves.png)

## Data
- 10 ACB games with 25 Hz tracking, provider dynamic events (chances, possessions, shots with `shotQuality`, screens, drives) and game data. We use 1,911 usable chances and 55,013 *states* sampled at 5 Hz; 51,916 of them are half-court (the provider `transition` flag is false), which is the default scope.
- Season shot/pick/drive aggregates are player-season totals. They are used only as leave-own-game-out shooter profiles.
- Data decisions that follow the provider docs are logged in `checkpoint/DATA_AUDIT.md`. The most important is that a defensive stop is **possession-level**: 477 of 1,302 zero-point chances kept the ball, through offensive rebounds, non-shooting fouls or out of bounds.

## Methods
**Advantage line (HLGS, stage AX6M).** At each state, a model of court geometry and the shot clock predicts the next 3 seconds: no shot, a three, a rim two or another two, plus the provider shot quality of that shot. The result is the *near-term expected points* (EP). Leave-own-game-out lineup shot profiles from the season aggregates refine it. It is calibrated overall (slope 0.97, 0.93–1.02) and in every one of the 10 games. It understates transition by about 0.13 EP; in half-court it is calibrated (slope 0.95, bias −0.008, interval includes 0), so every headline result uses half-court states only (AX7Z).

**Recovery (AX7E).** An advantage *onset* is two consecutive states past a threshold: ball handler separation of 9 ft or more (the 90th percentile), or a primary defender goal-side margin of 0.45 ft or less (the 10th percentile). From each onset we follow the excess every 0.2 s. No value model is involved.

**Carry-over (AX7D).** We take the slope of the luck-free value of the rest of the possession (provider shot quality, AX7C) on the near-term edge, split by the time until the next shot.

**Suppression (AX6P, AX6Q, AX7W).** Primary and secondary actions come from provider screen, pick and handoff labels and a temporal detector (AX6J/AX6K, F1 0.68). The clean test (AX7W) judges a stifle over [f0, f0+1 s] and uses only second actions that start after that window. The outcome is the second action's EP gain over 2 s. Controls: shot clock, time in chance, action family and EP level at its start. Intervals come from a whole-game bootstrap.

**How every stage is run.** The preregistration (`PREREG.json`) is hash-locked in `build.py` before any result exists. A quick screen comes first, with the full bootstrap only for survivors. Each stage has a stop rule, an independent `validate.py`, and a byte-exact replay. Every checkpoint file is SHA-256 authenticated (`MANIFEST.json`).

## Expected advantage and individual values (AX7X, AX7Y)
Three measures are scored against leave-one-game-out expectations, built on the 19 state features plus EP:
- **Defensive recovery over expected:** the 1 s change in separation, credited to the nearest defender.
- **Edge creation over expected:** the 1 s change in EP, credited to the ball handler.
- **Capitalization over expected:** the luck-free value of the rest of the possession.

Context factors were each preregistered and kept only if they improved at least 7 of 10 unseen games with an interval below zero. The candidates were teammate shooting gravity, off-ball movement, defender reaction, clock situation (including the 2-for-1 window), score margin, and defender capability learned earlier in the same game. In half-court, **defender reaction** was kept for recovery (−4.7% error, 10/10 games) and edge creation (−1.9%), and **off-ball movement** for recovery (−0.4%, 9/10 games; not kept in the stricter HC2 scope).

Individual values use empirical-Bayes shrinkage (DerSimonian–Laird) over players with at least 150 moments. They are published only if players differ beyond chance (Q test) and are stable between game halves (permutation p < .05 and Spearman-Brown ≥ 0.5). No measure passed, so no player values are reported. Capitalization cannot be predicted beyond the average, so it is not scored.

## Blow-by recovery and rotation quality (AX8A)
After a half-court blow-by (771 beaten-defender episodes, called switches excluded), we measured the defence's response over the next second from raw 25 fps tracking: help arrival, ground covered, non-switch rotations (provider matchup reassignments), rim protection, the beaten defender's recovery and who was left open. The window stops before any shot so it never overlaps the shot being graded. We then asked whether the response predicts the luck-free value of the rest of the possession beyond the size of the advantage that triggered it. 535 closeouts were tested the same way for controlled arrival (end distance, arrival speed, too fast).
- **No response measure adds predictive power on unseen games** (held-out error +0.8%, 3 of 10 games better). Closeout arrival shows no measurable link either. By the preregistered stop rule, no rotation or closeout score is built.
- **The possession value after a blow-by is barely predictable at all** (held-out R² 0.007), consistent with AX7B/AX7C.
- **Leads, not findings:** non-switch rotations go with higher possession value (about +0.16 expected points when one happens, interval excludes 0). Successful responses protect the rim more (82% vs 75%), force fewer rotations (6% vs 10%) and allow fewer kick-outs (22% vs 28%).
- Teams differ in how they respond, but the two halves of a game don't agree (reliability 0.45), so there are no team or player grades.

## Movement value added for each attacker (AX8C)
Every attacker's movement serves to create an advantage: getting free of their defender, attacking the rim, or finding space beyond the arc. We tested, under a preregistered rule, whether those movements explain how the team's advantage line (near-term expected points) changes over the next second, beyond what the situation already predicts. On unseen games they do: the share of second-to-second change explained rises from **13% to 49%** (error −41.5%, interval −44.3% to −38.6%, better in all ten games). **Off-ball movement adds on its own** (−6.9%, all ten games). Per foot, a ball handler gains about 0.036 expected points by getting closer to the rim and 0.020 by gaining space from their defender. Off-ball players gain about 0.005 per foot of their own space and 0.003 per foot toward the rim. The viewer shows each attacker's value added over the last second as the play runs. This is a validated decomposition of how the advantage line moves, not a causal effect and not a player rating. Ledger: `checkpoint/AX8C_Ledger.md`.

## Spacing and screens (AX8D)
We then tested, again under a preregistered rule, whether **floor spacing** and **screens** add to the value-added model. Each attacker's spacing moves (distance to the nearest teammate, stepping in or out of the arc) lower the error a little further on unseen games (−0.56%, interval −0.84% to −0.25%, 9 of 10 games), so they are now part of each attacker's value added. Nearly all of that gain comes from the ball handler stepping inside or outside the arc; off-ball spacing moves and the team's overall spacing (average spacing, shooters beyond the arc, the area the five attackers cover) add nothing measurable in ten games.

For screens (2,334 SkillCorner picks, off-ball screens and handoffs) we measured how much space the user of the screen gained over the next 2 seconds compared with what the situation would predict. That extra space did not explain the change in the advantage line beyond the situation (−0.15%, interval crossing zero), and how closely the screener got to the user's defender did not explain the extra space (−0.68%, interval crossing zero). Screens therefore carry **no value numbers** in the viewer and screeners get no credit. On average the user gained 0.5 ft off an off-ball screen, 0.2 ft off a pick, and lost 1.1 ft after a handoff.

Finally, we asked whether **better-spaced possessions produce more** (1,215 half-court possessions, judged by SkillCorner shot quality rather than makes, with the final second excluded so the shot itself doesn't count). Every spacing measure points the right way: about +0.04 expected points per possession for one standard deviation more spacing, or roughly +4 points per 100 possessions. But the interval runs from −0.03 to +0.09, and spacing doesn't improve predictions on unseen games (6 of 10). So ten games can't establish the value of spacing; they only rule out effects much above +0.09 per standard deviation (AX8E).

## General value added: passing (AX8F)
Value is added by more than movement, so we tested the next ball action that SkillCorner times precisely: **passes**. A pass's value is the jump in the team's advantage when the ball moves from the passer's spot at release to the receiver's spot at the catch: more space from the nearest defender, closer to the rim. Under a preregistered rule, adding passes lowers the error on unseen games by **16%** (interval −20% to −12%, all ten games), and the share of second-to-second change explained rises from 49% to **57%** (13% for the situation alone). Per foot, getting the ball to a teammate with more space is worth about +0.026 expected points, about 60% of that when the space is beyond the arc, and +0.011 per foot closer to the rim. The viewer's value added now covers movement, spacing and passing; each pass is credited to the passer at release, and receivers keep their own movement credit for getting open. Screens failed their test (AX8D), turnovers and fouls end the chance, and comparing shot quality with our advantage at release was not like for like, so shots are not scored.

## Dribbling (AX8G)
Each of the 14,000 SkillCorner dribbles is a timestamped bounce. Under a preregistered rule, adding dribbling to value added lowers the error on unseen games by a further **1.8%** (interval −2.2% to −1.5%, all ten games; 58% of second-to-second change explained). A dribble has no value of its own; what it changes is how much ground is worth: ground gained toward the rim **on the dribble** is worth more than the same ground gained without it. Measured bounce to bounce, the handler's movement gains about **0.02** expected points per dribble on the first two dribbles of a touch, **0.08** on dribbles three to nine, and **0.05** from the tenth on. That fall after the ninth dribble is descriptive: the contrast we preregistered (tenth-plus against the first two) did not show diminishing returns, because the first two dribbles are the least productive. No group of dribbles costs value on average, and 84% of the handler's movement value happens in seconds that include a dribble. The viewer marks every dribble on the value chart.

## Court zones and inside-out (AX8H)
League points per shot by zone (season shot aggregates, about 37,500 attempts): **rim 1.35, corner three 1.13, above-the-break three 1.05, paint outside the restricted area 0.98, mid-range 0.81**, the order coaches use when they talk about playing inside-out. We placed every player in a zone using court geometry matched to SkillCorner's own region labels (97% agreement) and ran two preregistered tests.

- **Zone-weighted ground.** Crediting movement and passes by how much they raise the zone value of where the ball and players are came close on unseen games (−0.54% error, better in 9 of 10 games), but its interval reaches above zero, so value added does not use it. Most of the signal sits in passes into higher-value zones.
- **Inside-out.** Of 448 half-court threes, 67 came within 6 seconds of a touch in the paint or at the rim. Those threes had higher SkillCorner shot quality, **+3.2 points (interval +2.1 to +4.4)**, and the nearest defender was **0.9 ft farther away (+0.5 to +1.4)**, with corner or above the break, catch-and-shoot and shot clock held fixed. When a touch started in the paint, defences had 1.8 players in the paint, against 1.1 otherwise: the collapse that opens the three. The viewer tags these threes as inside-out. This is an association in ten games, not proof of cause.

## Validity audit (AX7V, AX7W)
| Claim | Tests | Verdict |
|---|---|---|
| Advantage line is calibrated | by shot clock, transition, tracking quality (provider `isDetected`/`predError`), each game | **Kept** (half-court); transition flagged |
| Recovery in 1.2 s / 1.6 s | stricter onsets (regression to the mean), all-players-detected, shot clock, transition, dropping each game | **Kept** |
| Edge carry, shot within 1 s | tracking quality, context, dropping each game | **Qualified** (0.34–0.52 by context) |
| Edge carry, shot in 1–2 s | same | **Withdrawn** (transition and early clock only) |
| Rotation quality after a blow-by (AX8A) | response measured before the shot, switches excluded, provider blow-bys only, scope HC2, gradient boosting | **Not supported**; leads only |
| Results hold in half-court only (AX7Z) | rerun of suppression, baselines and individual gate without transition chances (and without early offence after live-ball starts) | **Kept**; carry within 1 s lowered to 0.36 |
| Suppression gap after a stifle (AX6Q) | non-overlapping windows, level control, strict stifle; clean re-test | **Withdrawn**; clean test null, >0.04 EP ruled out |

![Suppression tests](docs/figures/suppression_tests.png)

Full table: `checkpoint/VALIDITY_AUDIT.md`; half-court comparison: `checkpoint/AX7Z_Ledger.md`. Every stage ledger (`checkpoint/AX*_Ledger.md`) records results, checks and decisions, including nulls.

## Play viewer (AX8B): a pure analytics tool
The viewer animates **60 half-court possessions** (six per game), chosen by a rule fixed before any possession was looked at: in each game, three with a space advantage, two with a beaten defender and one with neither, drawn at random within each group (seed 62031). The court is drawn head-on, with the basket at the top and the offence attacking up the screen. The ten players and the ball are drawn every 0.2 s from SkillCorner's raw tracking. Beside the court, live readout tiles sit above the **value-added chart, which shows the whole possession with a cursor that follows the play**, so both can be watched at once:

- **Ball handler separation** (readout tile), the distance to the nearest defender. An advantage starts at 9 ft, the top 10% of half-court moments.
- **Goal-side margin** (readout tile) of that defender, which shows whether they are still between the ball and the rim. A defender counts as beaten at 0.45 ft, the bottom 10%.
- **Most open teammate** (readout tile), which shows whether help has left someone free. On the court, that player carries a dashed halo and a small "MOST OPEN" tag.
- **Lineups**: each dot carries the player's jersey number, and a panel beside the court lists both lineups by name and number, highlighting the ball handler. SkillCorner doesn't publish positions, so none are shown.
- **Shot results**: when the ball reaches the rim, a large badge above the court says made or missed (2 or 3, fouled, blocked, shooter), the rim lights up, and the value chart marks the release and the result in green or red. Playback slows around each shot. Possessions without a shot show how they ended.
- **SkillCorner's own metrics**, labelled as theirs: shot quality (0–100), contest level, nearest defender at release, catch-and-shoot and assisted for every shot, plus a list of its action markings for the whole possession, also drawn as labels along the top of the value chart (picks with the coverage called, handoffs, off-ball screens, drives with blow-bys, isolations, post-ups and closeouts with distances). SkillCorner publishes no possession-value (EPV) field for basketball, so none is shown.
- **Shot clock**: SkillCorner's own per-frame shot clock, shown on a display behind the basket, above the baseline, so it never covers the rim, the players or the ball in flight. It turns red and shows tenths in the last 5 seconds.
- **Controls**: the space bar always plays or pauses. Shot results stay hidden until the ball reaches the rim, unless the viewer chooses to show them from the start.
- **Value added** (AX8C movement, AX8D ball-handler spacing, AX8F passing, AX8G dribbling): the main chart, one labelled row per attacker with their value over the last second, the player adding the most right now highlighted, and every dribble and pass marked; also live in the lineup panel. Explanations sit behind expanders. It is labelled as a model tested on unseen games.
- **Value-added breakdown** (AX8I, display only): click a player's name or value to show, in a panel under the lineup, how their value splits into getting open, moving toward the rim, space beyond the arc, spacing, dribbling and passing, for the last second (live), any advantage window, or the whole possession. The parts are an exact accounting split of the kept model (each part is the model's weight times the change in that measure), so they add up to the total. They are not causal effects.
- **Scoreboard** (AX8J): above the court, the score at the start of the possession (offence first), the quarter and the live game clock from SkillCorner's tracking. The tool is laid out at a 1080 px design width and scales uniformly on wider screens, so every section keeps its proportions.
- **Linked selection**: clicking an attacker anywhere (value chart, lineup, parts chart, or their dot on the court) selects them everywhere at once: their row and lineup card are highlighted in their colour, their dot gets a ring, and the parts chart and breakdown panel show them. ▲ marks the attacker adding the most right now. The lineup shows each attacker's net value for the whole possession, which stays fixed during playback.
- **Where the value comes from**: a second chart under the value chart. Pick an attacker to see each of the six parts as its own continuous line (last-second value every 0.2 s), adding up to that player's value row.
- **Advantage windows** appear as a compact strip under the game picker, with their timestamps, kind and how each ended, next to how the possession ended (the shot result stays hidden until the ball lands unless the toggle is on). Each window ends when the defence pushes the measure back across its line, when the ball leaves the handler, or when the possession ends. Clicking one jumps there and opens the breakdown panel on it.

Apart from SkillCorner's shot quality and the movement value added above, there is no model in the tool: no expected-points line of ours, no scores against expectation and no player or team ratings. Every displayed number is recomputed independently from the shipped positions (22/22 checks, including names, numbers, shot results, shot quality and action markings against the provider tables). Where the samples coincide with the modelling state table, the separation matches it exactly (628 of 628 handler-matched samples). Across the 60 possessions there are 141 advantage windows. The defence closed 89% of space windows (median 0.6 s past the line) and recovered 50% of beaten-defender windows; the rest ended with a pass, shot or the end of the possession. Data: `checkpoint/AdvantageX_AX8B/viewer_data.json`; page source: `checkpoint/AdvantageX_AX8B/viewer/`; ledger: `checkpoint/AX8B_Ledger.md`.

## Limitations
- **Ten games.** All intervals resample whole games. Team, defender and player ratings are out of reach.
- The advantage line looks 3 s ahead, so part of any fade is built into it. The geometry-only recovery measure avoids this and agrees with it.
- Action recognition is imperfect (F1 0.68), which pulls action-based tests toward zero.
- The season aggregates include later games, so "forward" tests that use them are season-context rather than strictly prospective.
- The results are associational; no causal effect of a defensive choice is claimed.
- Viewer: the ball handler is the attacker within 4 ft of the ball, so there is no handler while a pass is in the air. The 60 possessions illustrate the measures and are not a sample for inference.

## Reproduce
Requirements: Python 3.12 or 3.13 and the pinned packages in `requirements.txt` (NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0).

```bash
git clone https://github.com/FHaddad99/AdvantageX && cd AdvantageX
git lfs pull                                 # Master_Data.zip (363 MB) and two large checkpoint arrays
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cd checkpoint
python verify.py ../Master_Data.zip          # authenticates every checkpoint file + the source data (SHA-256)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py ../Master_Data.zip --ax7c --ax7d --ax7e --ax7v --ax7w --ax7f --ax7x --ax7y --ax7z --ax8a --ax8b --ax8c
```

`reproduce.py` rebuilds each named stage in a temporary directory, runs its independent validator, and compares every output's SHA-256 with `REPLAY_SPEC.json`. The AX7 stages take a few minutes each; AX7Z (four full reruns) takes about 12 minutes. Any earlier stage replays the same way (`--ax6m`, `--ax6q`, …). The source must be the unmodified `Master_Data.zip` (SHA-256 `58147c88…4e4534`). Figures: `pip install matplotlib && python docs/make_figures.py && python docs/make_figures_ax7.py`.

## Repository layout
| Path | Contents |
|---|---|
| `checkpoint/CONTINUE.md`, `START_HERE.md` | Current state, locked rules and stage summaries, newest first |
| `checkpoint/VALIDITY_AUDIT.md`, `DATA_AUDIT.md` | Claims and verdicts; data decisions from the provider docs |
| `checkpoint/AX*_Ledger.md` | One ledger per stage (results, checks, decisions) |
| `checkpoint/AdvantageX_*` | Each stage's `PREREG.json`, `build.py`, `validate.py` and outputs |
| `checkpoint/axlib/`, `WORKFLOW.md` | Shared feature store, parallel folds, tiers and preregistration lock |
| `checkpoint/verify.py`, `reproduce.py`, `MANIFEST.json`, `REPLAY_SPEC.json` | Authentication and exact replay |
| `checkpoint/Provider_Docs/` | SkillCorner open documentation (MIT) with hashes |
| `docs/` | Figures and the scripts that make them |

Stage naming: PlayOptix R1–R6, then AdvantageX AX1–AX7. AX6G–AX6K were run in a parallel ChatGPT line, and AX6L–AX6N are the Claude stages reconciled onto it.

## License
MIT. See `LICENSE`. The SkillCorner data remains subject to its provider's terms.
