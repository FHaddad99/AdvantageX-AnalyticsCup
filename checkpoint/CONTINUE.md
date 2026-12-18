# CONTINUE: resume AdvantageX in a fresh session (keep this file current every stage)

Updated 2026-12-18 after AX7E. Owner: Fadi (overseer; suggests factors to test). Entry: SkillCorner x PySport Analytics Cup 2.0, basketball, ACB 2025-26.

## 1. Restore (about 2 minutes)
`bash /mnt/project-files/RESUME/restore.sh /tmp/uni` rebuilds the full checkpoint (AX6N parts + deltas listed in RESUME/DELTAS.txt), creates /tmp/venv (numpy 2.3.5, scipy 1.17.0, scikit-learn 1.8.0), copies Master_Data.zip to /tmp/md and runs verify.py. Master_Data.zip sha256 58147c88...4e4534 is immutable.

## 2. Where the research stands
- Research question: continuous offensive advantage through a possession; how defences suppress secondary actions after a stifled primary; a continuous "bend but not break" curve per possession, a viewer with a live line, player contribution ranges later.
- FOCUS DECISION (Fadi, 2026-12-18 08:04 UTC): universal optimum/breakpoint thresholds are NOT a research goal any more. Do not run further threshold tests; if thresholds emerge naturally from later work, note them. AX7A/AX7B threshold nulls stay on record.
- Base value model: HLGS (AX6M), near-term 3 s expected points, held + forward predictions in AdvantageX_AX6M (load with axlib.store.prediction(root,'AdvantageX_AX6M',kind,'HLGS'); EP = sum(a[:,1:4]*a[:,4:])).
- WITHDRAWN (AX7V): AX6Q H1 suppression gap. It came from overlapping EP windows; with non-overlapping windows the gap is null (held +0.014 [-0.061, 0.080]). AX7W clean test (no shared frames, 1,126 held pairs): inconclusive by rule; held-out rules out suppression larger than ~0.04 EP per 2 s; nothing detectable.
- Validity (AX7V, VALIDITY_AUDIT.md): advantage line calibrated overall and per game, but understates transition by ~0.13 EP per 3 s; AX7E recovery times robust to tracking error, regression to the mean, context and one-game drops; AX7D carry robust only in the 0-1 s bin.
- Not supported (preregistered nulls): team suppression ratings (AX6P), safety-net players, net-rating link, multi-suppression value (AX6Q), universal thresholds on near-term EP (AX7A) and on separation / goal-side margin / open teammate with possession stops (AX7B).
- SCOPE (AX7Z, Fadi): half-court only = drop chances with provider transition true (51,916 of 55,013 states). Half-court changes: edge carry within 1 s 0.36 [0.24, 0.49] (was 0.46 with fast breaks); recovery 1.2 s / 1.6 s unchanged; suppression unchanged (inconclusive, >~0.04 EP ruled out); DEF baseline R2 0.545 with defender reaction (-4.7%) and off-ball movement (-0.4%, fragile) kept; individual gate still fails (DEF SB 0.35, OFF 0.42).
- AX8A (blow-by recovery/rotations): response measures add no held-out predictive power beyond the triggering advantage (R2 of possession value after a blow-by ~0.007); leads only: provider non-switch reassignments +0.16 EP when they occur; successful responses protect the rim, avoid forced rotations, stop kick-outs. No team/player grades (team SB 0.45). Closeout arrival: no measurable link.
- AX8C: movement value added per attacker kept (49% vs 13% held-out R2; off-ball adds 10/10); shown as last-1-s value, not a rating.
- AX8D: player spacing moves kept (-0.56%, 9/10; all from the ball handler, off-ball spacing adds nothing); team spacing level not kept; screen space-gain value and screener execution not kept (no screen values shown). Viewer VA now from AX8D/va_viewer.json.
- AX8E: possession-level team spacing value NOT established (+0.038 EP/possession per SD, CI -0.027 to +0.093; prediction 6/10). Viewer unchanged.
- AX8F: passes KEPT in value added (held-out MSE -16.0%, 10/10; R2 .493 -> .574); value added = movement + spacing + passing, pass value credited to the passer at release. Shot selection not displayed (EP at release not like for like; recorded deviation). Viewer va from AX8F/va_viewer.json (va v3, index v14).
- AX8G: dribbling KEPT (held-out MSE -1.8%, 10/10; R2 .574 -> .582; ground toward the rim on the dribble worth more). Per-dribble handler value 1-2: .023, 3-5: .083, 6-9: .079, 10+: .053; preregistered diminishing contrast not met. Viewer va from AX8G/va_viewer.json (va v4, index v15), dribble ticks on value chart.
- AX8H: zone values (season aggregates) RA 1.35, C3 1.13, AB3 1.05, paint .98, mid .81. Zone-weighted ground NOT kept (-0.54%, CI to +0.07%, 9/10). Inside-out CONFIRMED: threes after a paint touch +3.2 shot-quality points [2.1, 4.4], nearest defender +0.9 ft; viewer tags inside-out threes (va v5, index v16; va from AX8H/va_viewer.json).
- AX8I (display only, no new test): exact split of the kept value added into getting open, toward the rim, space beyond the arc, spacing, dribbling, passing (AdvantageX_AX8I/va_parts.json). Viewer breakdown panel under the lineup (was a pop-up): click a player's name/value (value chart or lineup); tabs for last second, each advantage window, whole possession. Parts chart; Separation/goal-side/most-open tiles removed; one linked selected attacker across charts, lineup, panel and court dots; lineup shows whole-possession net value, static; advantage-window strip under the game picker replaces the table (index v24): six continuous part rows for a chosen attacker. Validate pass, replay exact (--ax8i).
- AX8J (display only): scoreboard with start-of-possession score, quarter and live SkillCorner game clock; uniform scaling from the 1080 px design width on wider screens. Replay --ax8j.
- AX8B: viewer is a pure analytics tool (positions only); outcome/value results stay in the write-up as research findings, not in the tool.
- Key data rule (DATA_AUDIT.md D1): a defensive stop is possession-level (0 points from this chance on), never chance ptsScored == 0.
- Possession outcome from a single moment is near a coin flip (log loss .691 vs .692 base); realized-points targets are too noisy for ten games.

## 3. Exact next step
Done through AX8J. Viewer https://claude.ai/artifact/M6JT2xQbT49bdgpxHHrKXn (files/index.html v25; datasets plays v6, states v4, va v6): 60 half-court possessions, head-on court with jerseys, MOST OPEN halo, SkillCorner per-frame shot clock, live advantage chart with SkillCorner markings, shot results (toggle), space bar play/pause, and movement + spacing value added per attacker (lineup + chart). Page source AdvantageX_AX8B/viewer/ (make_page.py writes va.json from AdvantageX_AX8H/va_viewer.json).
Repo: local repo /home/user/AdvantageX (ephemeral), branch claude/project-thread-z0wb3i, UNPUSHED local commits. Push decision card open with Fadi. If the container is gone: re-clone the branch, replace checkpoint/ with the restored tree, copy README from /mnt/project-files/AX8H/README_submission.md, add .gitattributes lines (two large npy.gz via LFS; checkpoint/** -text).
NEXT: push only after Fadi's go. Deadline 7 PM ET (00:00 UTC Dec 19).

## 4. How every stage is run (WORKFLOW.md)
PREREG.json written first and hash-locked in build.py; tier-1 screen then tier-2 only for survivors; stop rule; OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; axlib.par.pmap for folds; independent validate.py; byte-exact replay; REPLAY_SPEC + reproduce.py flag; ledger; START_HERE/HANDOFF/CONTINUE prepended; MANIFEST regenerated + verify; small delta zip to /mnt/project-files/<STAGE>/ and its name appended to RESUME/DELTAS.txt; visual report (Data artifact type 7dfcf06e-b15d-4b48-aeaf-1d6edfc6d7a0) per stage.

## 5. Standing rules from Fadi
Hold all GitHub pushes/PR updates until the end (PR #1 on branch claude/project-thread-z0wb3i holds an old checkpoint). Provider documentation is the primary reference for semantics (Provider_Docs/). Always optimize accuracy and compute/storage/time. No external data (Cup rules). Offensive rebounds start a new chance; for action linkage they are not secondary actions. Half-court sets only (no fast breaks) for all measurement.

## 6. Open items
DATA_AUDIT D4 (predError weighting) and D7 candidate factors (closeouts, minutes played, transition, score margin, switches); AX6Q H5 traits (only a lead); before going public: remove the ChatGPT PDF from the repo, confirm Master_Data redistribution, then merge + make public + submit.
