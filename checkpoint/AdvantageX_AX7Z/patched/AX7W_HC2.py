"""AX7W clean secondary-action suppression test + transition check of the advantage line. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, zipfile, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg, par
import numpy as np
sys.path.insert(0, str(root / 'AdvantageX_AX7Z')); import scope as _scope; _SC = 'HC2'  # AX7Z scope patch
PRE = prereg.check(root / 'AdvantageX_AX7W/PREREG.json', 'f3038748feb103b7509390a147148917574453f86ba9dda94674115d4f7ede19')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')
_q = (root / 'AdvantageX_AX6Q/build.py').read_text(); _q = _q[:_q.index('def analysis(job):')]
assert hashlib.sha256(_q.encode()).hexdigest() == '8b038c6e6bff5ddfe3d605cac6f72f1f01bfa20d8c51bd53c3c008b1eca6aadd'
Q = {'__name__': 'AX6Q_prefix'}; sys.argv = ['AX6Q', str(base), str(root), str(out)]
exec(compile(_q, 'AX6Q_authenticated_prefix', 'exec'), Q)
for p in [out / '_scratch']:
    if p.exists() and not any(p.iterdir()): p.rmdir()
V = Q['V']; EPS = Q['EPS']; TRIG = Q['TRIG']; pos = Q['pos']; FORD = Q['FORD']; CI = Q['chance_info']; ols = Q['ols']
st = V['state']; N = len(st); X = np.asarray(V['X'], float); y = np.asarray(V['y'], float)
xr = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz')['xrest'].astype(float)
SEP_T, BEAT_T = 9.0, 0.45; SEED = 62031; DRAWS = 10000
def rows_for(kind, trig, W):
    ep = EPS[kind]; by = collections.defaultdict(list)
    for q in TRIG[trig]: by[q['chance']].append(q)
    R = []
    for ch in sorted(by):
        qs = sorted(by[ch], key=lambda q: (q['frame'], FORD[q['family']], q['target'], q['screener'])); g = qs[0]['game']
        prim = next((q for q in qs if (g, ch, q['frame']) in pos and np.isfinite(ep[pos[g, ch, q['frame']]])), None)
        if prim is None: continue
        f0 = prim['frame']; i0 = pos[g, ch, f0]; iW = pos.get((g, ch, f0 + W))
        if iW is None or not np.isfinite(ep[iW]): continue
        win = [pos[g, ch, f] for f in range(f0, f0 + W + 1, 5) if (g, ch, f) in pos]
        s_ep = bool(ep[iW] - ep[i0] <= 0)
        s_geo = bool(all(X[i, 11] < SEP_T and X[i, 13] > BEAT_T for i in win))
        for q in qs:
            fS = q['frame']
            if not (f0 + W <= fS <= f0 + W + 75): continue
            if (q['target'], q['screener']) == (prim['target'], prim['screener']) and q['family'] == prim['family']: continue
            s0 = pos.get((g, ch, fS)); s1 = pos.get((g, ch, fS + 50))
            if s0 is None or s1 is None or not (np.isfinite(ep[s0]) and np.isfinite(ep[s1])): continue
            R.append(dict(game=g, chance=ch, f0=f0, fS=fS, S_EP=s_ep, S_GEO=s_geo, O1=float(ep[s1] - ep[s0]), O2=float(xr[s0]), lvl=float(ep[s0]),
                          clock=float(X[s0, 0]), t=(fS - CI[ch]['start']) / 25, fam=q['family']))
    return R
def fit(R, stifle, outcome, draws=DRAWS):
    Xm = np.column_stack([np.ones(len(R)), [r[stifle] for r in R], [r['clock'] for r in R], [r['t'] for r in R], [r['fam'] == 'picks' for r in R], [r['fam'] == 'handoffs' for r in R], [r['lvl'] for r in R]]).astype(float)
    yv = np.array([r[outcome] for r in R]); gm = np.array([r['game'] for r in R]); gg = np.unique(gm); gi = [np.flatnonzero(gm == g) for g in gg]
    rng = np.random.default_rng(SEED); b = np.empty(draws)
    for k in range(draws):
        ix = np.concatenate([gi[j] for j in rng.integers(0, len(gg), len(gg))]); b[k] = ols(Xm[ix], yv[ix])[1]
    est = float(ols(Xm, yv)[1]); se = float(b.std(ddof=1))
    return dict(estimate=est, ci95=np.quantile(b, [.025, .975]).tolist(), se=se, mde=2.8 * se, p_two_sided=float(min(1., 2 * min((b <= 0).sum() + 1, (b >= 0).sum() + 1) / (draws + 1))),
                n=len(R), stifled_n=int(sum(r[stifle] for r in R)), chances=len({r['chance'] for r in R}), games=len(gg),
                raw_gap=float(np.mean([r[outcome] for r in R if r[stifle]]) - np.mean([r[outcome] for r in R if not r[stifle]])) if 0 < sum(r[stifle] for r in R) < len(R) else None)
ROWS = {(k, W): rows_for(k, t, W) for k, t in [('forward', 'O0'), ('held', 'A')] for W in (25, 50)}
ROWS = {kw: [r for r in R if _scope.keep(base, _SC, r['chance'], X[pos[r['game'], r['chance'], r['f0']], 0])] for kw, R in ROWS.items()}  # AX7Z scope patch
for (k, W), R in ROWS.items(): assert all(r['fS'] >= r['f0'] + W for r in R)  # no shared frames by construction
jobs = [(k, W, s, o) for k in ('forward', 'held') for W in (25, 50) for s in ('S_EP', 'S_GEO') for o in ('O1', 'O2')]
def job(a): k, W, s, o = a; return (f'{k}|W{W // 25}s|{s}|{o}', fit(ROWS[k, W], s, o))
CELLS = dict(par.pmap(job, jobs))
P = {s: (CELLS[f'held|W1s|{s}|O1'], CELLS[f'forward|W1s|{s}|O1']) for s in ('S_EP', 'S_GEO')}
supported = all(h['ci95'][1] < 0 and f['estimate'] < 0 for h, f in P.values())
absent = all(h['ci95'][0] <= 0 <= h['ci95'][1] and h['mde'] <= .05 for h, f in P.values())
decision = 'supported' if supported else 'absent' if absent else 'inconclusive'
# agreement between stifle definitions
agree = {k: float(np.mean([r['S_EP'] == r['S_GEO'] for r in ROWS[k, 25]])) for k in ('forward', 'held')}
# ---------- transition check ----------
ch_ids = [s[1] for s in st]; gs = np.array([int(s[0]) for s in st]); GAMES = sorted(set(gs.tolist()))
z = zipfile.ZipFile(base); TR = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        TR.update({c['id']: bool(c['transition']) for c in json.loads(z.read(n))['chances']})
tr = np.array([TR[c] for c in ch_ids]); EP = EPS['held']; ok = np.isfinite(EP) & np.isfinite(y)
corr = EP.copy(); per = []
for g in GAMES:
    m = tr & ok & (gs == g); o = tr & ok & (gs != g)
    if not m.any(): continue
    off = float((y[o] - EP[o]).mean()); corr[m] = EP[m] + off
    per.append(dict(game=g, n=int(m.sum()), offset=off, mse_before=float(((y[m] - EP[m]) ** 2).mean()), mse_after=float(((y[m] - corr[m]) ** 2).mean())))
gi_ = np.searchsorted(GAMES, gs); rng = np.random.default_rng(SEED); m = tr & ok
def bias(v, w): ww = w[gi_] * m; return float((ww * (y - v)).sum() / ww.sum())
B = np.array([[bias(EP, w), bias(corr, w)] for w in (np.bincount(rng.integers(0, len(GAMES), len(GAMES)), minlength=len(GAMES)).astype(float) for _ in range(2000))])
better = sum(p['mse_after'] < p['mse_before'] for p in per)
TC = dict(states=int(m.sum()), games_with_transition=len(per), bias_before=bias(EP, np.ones(len(GAMES))), bias_before_ci95=np.quantile(B[:, 0], [.025, .975]).tolist(),
          bias_after=bias(corr, np.ones(len(GAMES))), bias_after_ci95=np.quantile(B[:, 1], [.025, .975]).tolist(), games_better=better, per_game=per)
TC['fixed'] = bool(-.02 <= TC['bias_after_ci95'][0] and TC['bias_after_ci95'][1] <= .02 and better >= 7)
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX7W/PREREG.json'), cells=CELLS, decision=decision, stifle_agreement_W1s=agree,
     rows={f'{k}|W{W // 25}s': dict(pairs=len(R), chances=len({r['chance'] for r in R})) for (k, W), R in ROWS.items()}, transition=TC))
for k, v in CELLS.items(): print(k, 'n', v['n'], 'stf', v['stifled_n'], 'est', round(v['estimate'], 4), [round(x, 4) for x in v['ci95']], 'MDE', round(v['mde'], 4))
print('decision', decision, 'agree', agree); print({k: v for k, v in TC.items() if k != 'per_game'})
