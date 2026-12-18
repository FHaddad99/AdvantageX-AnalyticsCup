"""AX7X expected advantage / capitalization baselines, per-play scores and gated individual values. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg, par
import numpy as np
from scipy.stats import chi2
from sklearn.ensemble import HistGradientBoostingRegressor
PRE = prereg.check(root / 'AdvantageX_AX7X/PREREG.json', 'f88a5ff8fb2fd7c16c14d9720d40b0f92b87f1ab23bd0531473bb878b8b967ca')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci'])
EP = (lambda a: (a[:, 1:4] * a[:, 4:]).sum(1))(store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'))
xr = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz')['xrest'].astype(float)
gs = np.array([int(s[0]) for s in st]); chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st]); per = np.array([int(s[1].split('-')[2]) for s in st])
GAMES = sorted(set(gs.tolist())); key = {(gs[i], chn[i], fr[i]): i for i in range(N)}
car = ids[np.arange(N), ci]; d = np.linalg.norm(xy[:, 5:] - xy[np.arange(N), ci][:, None], axis=-1); dfd = ids[np.arange(N), 5 + d.argmin(1)]
nx = np.array([key.get((gs[i], chn[i], fr[i] + 25), -1) for i in range(N)]); has = nx >= 0
F = np.column_stack([X, EP]); SEP = X[:, 11]
M = {'DEF': dict(mask=has & (car[np.maximum(nx, 0)] == car) & np.isfinite(EP), y=np.where(has, SEP[np.maximum(nx, 0)] - SEP, np.nan), who=dfd, sign=-1.0),
     'OFF': dict(mask=has & np.isfinite(EP) & np.isfinite(EP[np.maximum(nx, 0)]), y=np.where(has, EP[np.maximum(nx, 0)] - EP, np.nan), who=car, sign=1.0),
     'CAP': dict(mask=np.isfinite(EP) & np.isfinite(xr), y=xr, who=car, sign=1.0)}
def ols_fit(A, b): A1 = np.column_stack([np.ones(len(A)), A]); return np.linalg.lstsq(A1, b, rcond=None)[0]
def job(a):
    m, g = a; S = M[m]; tr = S['mask'] & (gs != g); te = S['mask'] & (gs == g)
    h = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0).fit(F[tr], S['y'][tr])
    w = ols_fit(F[tr], S['y'][tr])
    return (m, g, h.predict(F[te]), np.column_stack([np.ones(te.sum()), F[te]]) @ w, float(S['y'][tr].mean()))
R = par.pmap(job, [(m, g) for m in M for g in GAMES])
OUT = {}; IND = {}; PLAY = {}
for m, S in M.items():
    ph = np.full(N, np.nan); po = np.full(N, np.nan); pm = np.full(N, np.nan); pg = []
    for mm, g, a, b, mu in R:
        if mm != m: continue
        te = S['mask'] & (gs == g); ph[te] = a; po[te] = b; pm[te] = mu
        yy = S['y'][te]; pg.append(dict(game=g, n=int(te.sum()), mse_hgb=float(((yy - a) ** 2).mean()), mse_ols=float(((yy - b) ** 2).mean()), mse_mean=float(((yy - mu) ** 2).mean())))
    use = 'HGB' if sum(p['mse_hgb'] < p['mse_ols'] for p in pg) >= 7 else 'OLS'; pred = ph if use == 'HGB' else po
    k = S['mask']; y = S['y']; r = S['sign'] * (y - pred); r2 = 1 - np.nansum((y[k] - pred[k]) ** 2) / np.nansum((y[k] - pm[k]) ** 2)
    # league baseline: expected vs actual by bins of the current state
    if m == 'DEF': bins, var, lab = [0, 3, 5, 7, 9, 12, 99], SEP, 'separation_ft'
    else: bins, var, lab = [-1, .1, .2, .3, .5, .8, 9], EP, 'ep'
    tab = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = k & (var >= lo) & (var < hi)
        if b.sum(): tab.append(dict(lo=lo, hi=hi, n=int(b.sum()), actual=float(y[b].mean()), expected=float(pred[b].mean())))
    # individuals
    who = S['who']; P = collections.defaultdict(list)
    for i in np.flatnonzero(k): P[int(who[i])].append(i)
    rows = []
    for p, ii in P.items():
        ii = np.array(ii); v = r[ii]; mu = v.mean(); n = len(ii)
        cl = collections.defaultdict(float)
        for i, x in zip(ii, v - mu): cl[chn[i]] += x
        C = len(cl); se2 = sum(s * s for s in cl.values()) / n ** 2 * (C / (C - 1)) if C > 1 else np.inf
        h1 = v[per[ii] <= 2]; h2 = v[per[ii] >= 3]
        rows.append(dict(player=p, n=n, chances=C, games=len(set(gs[ii].tolist())), mean=float(mu), se=float(np.sqrt(se2)), h1=float(h1.mean()) if len(h1) else None, h2=float(h2.mean()) if len(h2) else None, n1=int(len(h1)), n2=int(len(h2))))
    E = [q for q in rows if q['n'] >= 150 and np.isfinite(q['se']) and q['se'] > 0]
    w = np.array([1 / q['se'] ** 2 for q in E]); mm_ = np.array([q['mean'] for q in E]); mbar = (w * mm_).sum() / w.sum()
    Q = float((w * (mm_ - mbar) ** 2).sum()); kk = len(E); tau2 = max(0., (Q - (kk - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    for q in E:
        s = tau2 / (tau2 + q['se'] ** 2) if tau2 > 0 else 0.; q['shrunk'] = float(mbar + s * (q['mean'] - mbar)); q['shrink_weight'] = float(s)
        sd = np.sqrt(s) * q['se']; q['lo'] = q['shrunk'] - 1.96 * sd; q['hi'] = q['shrunk'] + 1.96 * sd
    Hh = [q for q in rows if q['n1'] >= 75 and q['n2'] >= 75]; a1 = np.array([q['h1'] for q in Hh]); a2 = np.array([q['h2'] for q in Hh])
    rr = float(np.corrcoef(a1, a2)[0, 1]); rng = np.random.default_rng(62031)
    null = np.array([np.corrcoef(a1, rng.permutation(a2))[0, 1] for _ in range(10000)]); pp = float(((null >= rr - 1e-12).sum() + 1) / 10001); sb = 2 * rr / (1 + rr)
    qp = float(chi2.sf(Q, kk - 1)); publish = bool(qp < .05 and pp < .05 and sb >= .5)
    # per play
    pl = collections.defaultdict(list)
    for i in np.flatnonzero(k): pl[chn[i]].append(r[i])
    PLAY[m] = {c: float(np.mean(v)) for c, v in sorted(pl.items())}
    OUT[m] = dict(model=use, games_hgb_better=sum(p['mse_hgb'] < p['mse_ols'] for p in pg), heldout_r2=float(r2), states=int(k.sum()), per_game=pg, baseline=tab,
                  league_mean_value=float(np.nanmean(r[k])), heterogeneity=dict(players=kk, Q=Q, p=qp, tau2=tau2, tau=float(np.sqrt(tau2)), weighted_mean=float(mbar)),
                  reliability=dict(players=len(Hh), r=rr, perm_p=pp, spearman_brown=float(sb)), publish=publish)
    IND[m] = sorted(E, key=lambda q: -q['shrunk']) if publish else []
    np.save(out / f'expected_{m}.npy', np.where(k, pred, np.nan).astype(np.float32))
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX7X/PREREG.json'), games=GAMES, measures=OUT, individuals=IND))
dump('play_scores.json', PLAY)
for m, o in OUT.items(): print(m, o['model'], 'hgb better', o['games_hgb_better'], 'R2', round(o['heldout_r2'], 4), 'Q p', round(o['heterogeneity']['p'], 4), 'tau', round(o['heterogeneity']['tau'], 4), 'k', o['heterogeneity']['players'], 'rel', {k_: round(v, 3) for k_, v in o['reliability'].items()}, 'publish', o['publish']); print(' baseline', [(b['lo'], b['n'], round(b['actual'], 3), round(b['expected'], 3)) for b in o['baseline']])
