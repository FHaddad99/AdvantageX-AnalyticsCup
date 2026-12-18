# AX6P - Secondary-action suppression after a stifled primary action
Date 2026-12-18. PREREG.json hash-locked (e04aa6e3...) at 06:41 UTC before any result. No model refit. Inputs authenticated: AX6K selected triggers (O0), AX6J held causal triggers, AX6M HLGS forward and held predictions, AX5B states and targets, chance team ids from the immutable master data.

## Measure
Primary action = first recognised action in a chance. Stifled = expected points (HLGS) 2 s later are no higher than at the action. Suppression residual u = expected minus realised near-term value at the stifle state (positive = defence concedes less than the model expects). Secondary = a different pair or action type within 3 s after the stifle window.

## Results
| Analysis | Primaries | Resolved in window | Stifled | Mean u after stifle [95% CI] | Secondary rate stifled / gaining | Secondary gain stifled / gaining | Team test p (T2) | Specificity p (T3) | Between-team-game SD [95% CI] |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| Forward, 7 games (primary) | 790 | 146 | 136 | -.010 [-.073, .053] | .669 / .610 | .112 / .159 | .835 | .890 | .000 [.000, .067] |
| Held, 10 games (sens A) | 1237 | 224 | 226 | .006 [-.020, .036] | .823 / .742 | .047 / .144 | .478 | .603 | .000 [.000, .048] |
| Forward, 1 s window (sens B) | 790 | 109 | 170 | -.068 [-.119, -.019] | .629 / .507 | .056 / .103 | .347 | .609 | .000 [.000, .080] |
| Forward, lowest tercile (sens C) | 790 | 146 | 215 | -.009 [-.063, .045] | .726 / .571 | .098 / .183 | .764 | .948 | .038 [.000, .068] |
Forward vs held team-game means (14 shared team-games): Spearman .10.

## Decision
Not qualified under the preregistered rule (T2 p .835 forward, .478 held). The stop rule applies: no team-level suppression rating is claimed, and no new definitions were tried. With about 10 stifled primaries per team-game, team-game differences larger than roughly .05 to .07 expected points per 3 s window would likely have been detected; smaller ones cannot be ruled out. Most teams appear in only one or two games, so team (not team-game) ratings are not estimable from this data.

## Population-level findings
1. The value model stays calibrated after a stifle in the primary and held analyses (u intervals include 0); with a 1 s window the defence concedes slightly more than expected (-.068).
2. Exploratory, not preregistered as a test: after a stifled primary the offence goes to a secondary action at least as often (all four analyses), but that secondary action gains less expected points (.112 vs .159 forward; .047 vs .144 held; same direction in all four analyses). This is the population signature of secondary-action suppression and is the hypothesis for a preregistered paired test in AX6Q.

## Acceptance
Independent validator: PASS, 10,225 checks (primaries, resolved and stifle flags, residuals, T1 means, T2 statistics, permutation p-values reproduced by an independent random stream within .03, team-game counts, decision rule). Build 16 s; rebuild byte-identical.

## Next AX6Q
Preregistered whole-game paired test of the secondary-gain reduction after stifled versus gaining primaries (forward primary, held confirmation), with controls for shot clock, time already used in the chance and primary action type, plus the AX6Q robustness checks (detector threshold, carrier definition, shot-clock gating).
