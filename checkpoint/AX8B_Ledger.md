# AX8B Ledger: pure analytics viewer (half-court), 18 Dec 2026

## Decision (Fadi, 18:11 UTC)
Outcome and value layers can't be validated with ten games (AX7X–AX8A). The viewer becomes a pure analytics tool: the offence's advantage and the defence's recovery as a live line chart that draws while the play animates. Half-court only.

## Preregistration
AdvantageX_AX8B/PREREG.json, sha256 df827e15e0a43fbb402162081c779e7f464c72f27af41289433296903eefebb5, written before any possession was looked at.
- Shown: ball handler separation (advantage at >= 9.04 ft, AX7E 90th pct), nearest defender goal-side margin (beaten at <= 0.455 ft, AX7E 10th pct), most open teammate, advantage windows.
- Not shown: near-term EP line, expected separation, possession scores and percentiles, any rating or outcome/value claim.
- Selection: half-court usable chances with >= 25 AX6F states (pool 942); per game, rng(62031): 3 with a separation onset, 2 with a beaten-defender onset, 1 with neither. 60 possessions, all shown.

## Build (build.py, 12 s)
Raw SkillCorner 25 fps tracking sampled every 0.2 s from frontcourt arrival to chance end (max 24 s). Ball handler = attacker within 4 ft of the ball (none while the ball is in the air). Coordinates mirrored so the offence attacks right. Shot clock = provider start shot clock minus elapsed (assumes it runs). Windows: start when a measure is past its line for two samples with the same handler; end when it returns (defence recovered), the handler changes or the ball is loose (ball moved), or the chance ends.
Fix before validation: the first run let a window continue across a change of ball handler; the prereg says it ends when the ball leaves the handler, so the end rule was corrected to match.

## Results (descriptive, these 60 possessions)
3,547 samples; 141 advantage windows. Space windows: 57, 89% closed by the defence, median 0.6 s above the line when closed. Beaten-defender windows: 84, 50% recovered (the rest end with a pass, shot or the possession), median 0.8 s.

## Checks
validate.py 22/22 (19 at first build, plus lineup, shot-result and provider-metric checks): prereg hash; pool size; selection recomputed with separate code; all half-court and usable; no repeats; indices, time, shot clock monotone; offence attacks right; handler rule; separation, goal-side margin and most open teammate recomputed from the rounded positions; windows recomputed; counts. Tracking matches the AX6F state table: handler 628/636 samples, separation exact in 628/628. Validator tolerances: near-ties for the nearest defender within 0.3 ft (positions are rounded to 0.1 ft), and early frames may still be crossing half court (>= 80% of offence positions on the attacking side). Both were set after the first validator run flagged 9 tie cases and one early-crossing play; neither is a data error. Replay byte-identical.

## Viewer
https://claude.ai/artifact/M6JT2xQbT49bdgpxHHrKXn (files/index.html v4; datasets plays v2, states v2; expected and pscores datasets removed). Page source: AdvantageX_AX8B/viewer/ (body.html, draws.js, make_page.py, viewer_page.html).

## Lineups (Fadi request 18:24 UTC)
Each possession carries its ten players' names and jersey numbers from the provider roster (game_data.json, aliases applied); the dots show jersey numbers and a lineup panel sits beside the court, highlighting the current ball handler. SkillCorner does not publish player positions (Provider_Docs game_data.md), so none are shown. Display labels only: no measure changed. Validator now 20/20 (lineup matches roster, jerseys unique per side).

## Layout and shot results (Fadi request 18:31 UTC)
Court and live chart now sit side by side so both are visible at once (stacked on narrow screens). Each shot carries release time, rim time (provider endFrame), made or missed, 2 or 3, fouled, blocked, shot type and shooter (provider shots table). The result appears as a large badge above the court and a rim highlight when the ball reaches the rim, and on the chart as a dotted release line plus a green (made) or red (missed) line at the rim; playback slows to 0.4x from 0.6 s before release to 0.8 s after the rim. Possessions without a shot show how they ended (turnover, out of bounds, foul). Validator 21/21 (shot results match the provider table). Display only: no measure changed.

## Head-on court and SkillCorner metrics (Fadi request 18:38 UTC)
The court is drawn head-on: basket at the top, offence attacking up the screen, attacker's left on screen left (provider convention: attacking -x, left = +y; our 180-degree rotation keeps handedness). SkillCorner's own fields are shown and labelled as theirs: shot quality (0-100), contest level, nearest defender at release, catch-and-shoot, assisted, and a live feed of its action markings (picks with coverage, handoffs, off-ball screens, drives with blow-by and end type, isolations, post-ups, closeouts with distances and the ball handler's action), revealed as the play reaches them. SkillCorner publishes no possession-value/EPV field for basketball (checked in Provider_Docs/docs/data_dictionary), so none is shown. Validator 22/22 (action markings and shot quality carried over exactly).

## On-court shot clock (Fadi request 18:47 UTC)
A shot-clock display sits above the baseline behind the basket (outside the court, so it never covers the rim, the players or a ball in flight). Whole seconds above 5 s, tenths at 5 s and under, red at 5 s and under. Value = provider start shot clock minus elapsed (assumes the clock runs). Display only.

## Whole-possession view, results toggle, space bar (Fadi request 18:54 UTC)
The chart and the SkillCorner markings list now show the whole possession from the start, with a cursor and highlighting that follow the play; the chart carries the action markings as labels along the top and a Shot mark at each release. Shot results stay hidden until the ball reaches the rim unless the viewer ticks "Show shot results from the start". The space bar always plays or pauses (captured at the window, so focused buttons and menus don't consume it). Display only.

## Compact intro and open-teammate marker (Fadi request 19:01 UTC)
The page intro is one line, with the full description behind a "Learn more" toggle. The most open off-ball attacker (largest distance to the nearest defender, the same definition as the chart's line; it matches the shipped value in 3,547 of 3,547 samples) carries a dashed halo and a small two-line MOST OPEN tag on the court. Display only.

## Shot clock source
The shot clock is SkillCorner's per-frame shotClock from the tracking feed (clocks.py), replacing start-clock-minus-elapsed, which was wrong where the clock reset (8 of 60 possessions).

## Decision / next
Submission write-up and repo handoff. Push after Fadi's go.
