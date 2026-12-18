"""Two-tier evaluation.

Tier 1 (screen): held-out games only, per-game paired error difference against the reference, no
bootstrap. A candidate passes if its pooled difference is below zero and it improves at least
`min_games` games. Screen results are logged as exploratory and can never promote anything.

Tier 2 (qualify): the full standard - held-out and forward folds, 10,000-draw paired game-cluster
bootstrap (seed 62031) and the stage's preregistered promotion rule. Only tier 2 can promote.
"""
import numpy as np

SEED, DRAWS = 62031, 10000

def per_game(diff, weight, games, sel):
    gg = sorted(set(games[sel].tolist()))
    ds = np.array([(diff * weight)[sel & (games == g)].sum() for g in gg])
    ns = np.array([weight[sel & (games == g)].sum() for g in gg])
    return gg, ds, ns

def boot(ds, ns, seed=SEED, draws=DRAWS):
    rng = np.random.default_rng(seed); ix = rng.integers(0, len(ds), (draws, len(ds)))
    return np.quantile(ds[ix].sum(1) / ns[ix].sum(1), [.025, .975]).tolist()

def screen(diff, games, sel, weight=None, min_games=6):
    weight = np.ones(len(diff)) if weight is None else weight
    gg, ds, ns = per_game(diff, weight, games, sel)
    delta = float(ds.sum() / ns.sum()); improved = int((ds < 0).sum())
    return dict(tier=1, delta=delta, games_improved=improved, games=len(gg),
                passed=bool(delta < 0 and improved >= min(min_games, len(gg))),
                note='exploratory screen; cannot promote')

def qualify(diff, games, sel, weight=None):
    weight = np.ones(len(diff)) if weight is None else weight
    gg, ds, ns = per_game(diff, weight, games, sel)
    return dict(tier=2, delta=float(ds.sum() / ns.sum()), games_improved=int((ds < 0).sum()),
                games=len(gg), ci95=boot(ds, ns))
