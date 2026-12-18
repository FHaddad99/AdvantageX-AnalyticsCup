# AX8I ledger: value-added breakdown (display only)

- Request: Fadi 2026-12-18 20:31 UTC, pop-up breaking a player's value added into its parts.
- PREREG.json sha256 2788c8fafe5459415246dd05948ade15580c89480040c998a63aea0ae2a2f0c0. No new model, fit or test.
- Method: the AX8H build re-run with its source patched only to record each 0.2 s step credit by term: getting open, toward the rim, space beyond the arc, spacing (nearest-teammate distance + arc flag), dribbling, passing.
- Checks: all AX8H outputs (summary, threes, va_viewer) re-created byte-identical; parts sum to step credits (max err 3e-17); rolling sums equal the published values (independent validate.py: max 9e-5 from rounding, 17,435 comparisons, all pass); replay byte-identical. Build 15 s.
- Viewer (index v19, va dataset v6): click a player's name or value in the value chart or lineup for a pop-up. It shows the total, an equation of parts, diverging bars with shares, and tabs for last second (live), each advantage window and whole possession. Picking a window in the table opens the pop-up on it. Arrows step through attackers; Esc closes.
- Not causal, not a rating.

## Decision / next
- Push after Fadi's go.

## Parts chart (Fadi 20:46 UTC), viewer index v20
- New chart under the value chart: pick an attacker; six rows (getting open, toward the rim, space beyond the arc, spacing, dribbling, passing), each the part's rolling last-second value every 0.2 s through the possession, with live values, the leading part highlighted, shot lines, hover and click-to-jump. Rows add up to the player's value-chart row (checked in a headless browser). Clicking a name in the value chart selects that player here too. Uses the same AX8I parts data; no new numbers.

## Inline panel (Fadi 20:51 UTC), viewer index v21
- The breakdown is no longer a pop-up: it is a fixed panel under the lineup, always showing the selected attacker (click a name in the value chart or lineup, or use the arrows). Picking an advantage window in the table switches the panel to it.
- Removed the Separation, Goal-side margin and Most open teammate tiles (definitions stay in Learn more; windows and the MOST OPEN halo unchanged).
- Parts chart and panel now redraw on play change (fix).

## Linked selection (Fadi 20:57 UTC), viewer index v22
- One selected attacker drives everything: value-chart row highlight (in the player's colour), lineup card (outline in their colour), parts chart, breakdown panel and a coloured ring on their court dot. Select by clicking a value-chart name or value, a lineup name, a parts-chart chip, the panel arrows, or an attacker's dot on the court. Persists across playback and possessions (same slot).
- The player adding the most right now is marked with ▲ beside their value; the ball handler is marked by a ring on their jersey number in the lineup (no longer an outline that looked like a selection).

## Lineup net value (Fadi 21:01 UTC), viewer index v23
- Lineup values now show each attacker's net value added over the whole possession (sum of all step credits; equals the panel's Whole possession total), fixed during playback. Bars scaled to the largest of the five (min 0.1).

## Advantage strip (Fadi 21:04 UTC), viewer index v24
- One-line strip under the game picker: each advantage window as a clickable chip (timestamps, kind, how it ended; the current one outlined live; click jumps there and opens the breakdown panel on it), plus how the possession ended (shot result respects the hide-results toggle; turnover, foul or out of bounds otherwise). The old advantage windows table was removed.
