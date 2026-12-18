# P1A — Basketball Provider Knowledge Pack (partial)
2026-12-17. Research direction: Offensive Advantage Creation. Provider-first qualification: accept provider definitions; verify only our joins, eligibility and original measurements. No independent provider scientific audit performed.

## Sources
- https://github.com/SkillCorner/opendata-basketball (tree SHA 4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66)
- https://github.com/SkillCorner/opendata-basketball/blob/main/docs/PRIMER.md
- https://github.com/SkillCorner/opendata-basketball/blob/main/docs/aggregates_columns.md
- https://github.com/SkillCorner/opendata-basketball/tree/main/docs/data_dictionary
- https://skillcorner.crunch.help/en (not retrieved)
- https://www.skillcorner.com/articles/basketball-shot-quality-reframing-shots-through-tracking (reference to review)

## Restore provider originals
Run `python3 retrieve_provider.py` on an internet-connected computer. The script fetches the immutable tree's documentation, README, license, match list and alias map, verifies Git blob identities and writes a SHA-256 manifest. It has not been network-tested here because container DNS is unavailable. The originals are not yet bundled except the supplied KNOWN_ISSUES.md and alias CSV. General help-centre retrieval remains open. No claim of complete field-definition mapping.

## Provider conventions (paraphrased from primer and aggregate reference)
25 Hz; coordinates and distances in feet; speeds in feet/s; court-centred origin. Event coordinates use negative x toward attacking basket and positive y toward attacking left. Do not assume fixed tracking orientation without consulting tracking dictionary. Align event frame references to tracking frameIdx. Wall clock is milliseconds of video time; game clock counts remaining period seconds. Offensive rebounds start new chances within the same possession. Season aggregates cover 293 of 327 games, not just the 10 provided raw games. Player-team rows and all-team totals must not be double counted. Direct picks only in pick aggregates; missed fouled shots excluded from official FGA counts.

## Local inventory
35 substantive files. observed_fields.csv contains all observed top-level keys of every dynamic event record, game metadata keys, CSV headers, and top-level tracking keys from the first 1000 frames per match. It is not a nested schema or a provider definition dictionary. event_counts.csv contains full dynamic event counts. source_inventory.csv records archive member sizes and CRC32, not cryptographic source authentication. shotQuality is present in the shots table; scale and semantics must be confirmed in shots.md before use.

## Research relevance (proposed, not frozen)
- Tracking, possessions, chances, chance_players, matchups: opportunity state and eligibility.
- Touches, dribbles, passes: ball control and transfer; check recipient semantics in KNOWN_ISSUES.
- Picks, handoffs, off_ball_screens, drives, posts, isolations: contextual action labels, not causal credit.
- Closeouts: defensive response context.
- Shots: terminal opportunity benchmark; never use future shot quality as an input to contemporaneous advantage estimates.
- Rebounds, fouls, free throws, turnovers: outcome and boundary context.
- Aggregates: descriptive profiles; not independent frame-level evaluation.

Next: retrieve original documentation, map exact semantics of tracking and shot fields, establish minimal reproducible possession reconstruction, then define original advantage metric and held-game validation. No model fitted or metric frozen.
