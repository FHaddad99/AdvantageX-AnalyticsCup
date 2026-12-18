# AdvantageX: how defences bend an advantage back

**SkillCorner × PySport Analytics Cup 2.0 · Basketball (Liga Endesa ACB 2025–26)**

AdvantageX measures, moment by moment, how a half-court offence creates an advantage and how fast the defence takes it back. It also credits each attacker with the value their movement, spacing, dribbling and passing add. Only the supplied SkillCorner data is used.

## Question
Three questions the eye can't answer reliably:
1. How long does an offensive advantage last before the defence recovers?
2. Once the first action is stifled, does the defence also suppress the second action?
3. Which attackers add value during a possession, and through what?

## Data and scope
- 10 ACB games: 25 Hz tracking, SkillCorner dynamic events (chances, shots with `shotQuality`, picks, handoffs, drives, closeouts, dribbles, passes) and game data. Season player aggregates are used only as leave-own-game-out shooter profiles.
- **Half-court only.** Every chance SkillCorner flags as `transition` is excluded (51,916 of 55,013 states sampled at 5 Hz).
- Semantics follow SkillCorner's open documentation. Decisions are logged in `checkpoint/DATA_AUDIT.md`; for example, a defensive stop is possession-level, because 477 of 1,302 zero-point chances kept the ball.

## Method
- **Advantage, from positions alone:** the ball handler's separation from the nearest defender, whether that defender is still goal-side, and how open the best teammate is. An advantage window opens when separation reaches 9 ft (top 10% of half-court moments) or the defender falls behind (bottom 10% of goal-side margin).
- **Advantage line:** a model of court geometry and the shot clock predicts the shot outcome over the next 3 s, scored with SkillCorner shot quality. This gives near-term expected points (EP).
- **Value added:** every 0.2 s, the change in EP is credited to the attacker whose movement, spacing, dribble or pass produced it (each pass goes to the passer). The credit is an exact sum of parts, so a player's value splits cleanly into getting open, moving toward the rim, space beyond the arc, spacing, dribbling and passing.
- **Validation rules:** every test was hash-locked in a `PREREG.json` before results existed. Models are scored on unseen games (leave-one-game-out) with whole-game bootstrap intervals. A component is kept only if its 95% interval excludes zero and it improves at least 7 of 10 held-out games. Every stage has an independent validator and replays byte for byte.

## Results

| Finding | Estimate (95% interval) | Status |
|---|---|---|
| Separation advantage half gone | 1.2 s (1.0–1.4) | Robust to every check |
| Beaten defender half recovered | 1.6 s (1.4–2.0) | Robust |
| Edge that carries into possession value when used within 1 s | 0.36 (0.24–0.49) | None after 1 s |
| Second-action suppression after a stifle | −0.011 EP (−0.042 to +0.018) | Not detected; effects above ~0.04 ruled out |
| Value added explains second-to-second change in advantage (unseen games) | R² 0.58, vs 0.13 for the situation alone | Kept, 10/10 games |
| Threes after a paint touch (inside-out) | +3.2 shot-quality points (2.1–4.4) | Confirmed |
| Player ratings (split-half reliability) | 0.35 defenders, 0.42 handlers | Below the 0.50 bar: not published |

What this means for a coach:
- **Defences bend fast.** Most advantages are gone within about 1.5 s, and about 70% of the time the beaten defender recovers without help. An edge pays off only if the offence uses it within a second.
- **No extra suppression of second actions.** An early result suggesting it came from overlapping measurement windows. Our own validity audit withdrew it, and a clean re-test found nothing.
- **Movement carries the most value, then passing.** Movement alone explains 49% of second-to-second change; adding passes cut held-out error by a further 16%, and dribbling by 1.8%. Ground gained toward the rim on the dribble is worth more than the same ground without it.
- **Inside-out holds up.** Threes taken within 6 s of a paint touch were better: on average the nearest defender was 0.9 ft farther away, because the defence had collapsed (1.8 vs 1.1 defenders in the paint).

## The viewer
![AdvantageX viewer](docs/viewer.png)

`viewer/index.html` is a self-contained page (open it in any browser). It shows 60 half-court possessions, six per game, chosen by a rule fixed in advance. The court is drawn head-on with jersey numbers, a scoreboard and the shot clock. Next to it:
- **Value added:** a live chart with one row per attacker, plus a breakdown of where that value comes from.
- **Advantage windows:** listed as clickable timestamps.
- **SkillCorner's markings:** its action markings and shot quality.

Click any attacker (chart, lineup or court dot) to follow them everywhere. Press the space bar to play or pause.

## Limitations
- Ten games: ratings for individual defenders and teams are not reliable yet (about one to two more games per player would be needed). Effects are associations, not causes.
- The advantage line understates fast breaks, which is one reason they are excluded.
- Value added is an accounting of a predictive model, not a player rating.

## Reproduce
The repository contains no SkillCorner data. Place the competition file `Master_Data.zip` in the repository root. Requires Python 3.12+.

```bash
git clone https://github.com/FHaddad99/AdvantageX-AnalyticsCup && cd AdvantageX-AnalyticsCup
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python join_large_files.py              # rejoins one file split for GitHub's size limit
cd checkpoint
python verify.py ../Master_Data.zip      # checks every file and the source data (SHA-256)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py ../Master_Data.zip --ax7e --ax7w --ax7z --ax8b --ax8g --ax8h
cd .. && python viewer/build_viewer.py  # rebuilds viewer/index.html from the checkpoint
```

`reproduce.py` rebuilds each named stage in a temporary folder, runs its validator and checks every output's hash against `REPLAY_SPEC.json`. Any stage can be replayed this way (`python reproduce.py --help`). The full research log, with one ledger per stage, preregistrations and a validity audit, is in `checkpoint/` and `docs/technical_report.md`.

## License
MIT (`LICENSE.md`). Open-source libraries: NumPy, SciPy, scikit-learn, D3 (ISC). The SkillCorner data stays subject to SkillCorner's terms and is not redistributed here.
