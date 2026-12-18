"""AX7A bend-but-not-break curve: universal defensive optimum and breakpoint. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, zipfile
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg, par
import numpy as np
from sklearn.preprocessing import SplineTransformer
PRE = prereg.check(root / 'AdvantageX_AX7A/PREREG.json', '3299dcfd34ee9cc4d8956bff050fd586cb51a49c696bc706034de5824f326783')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
sc_ = out / '_scratch'
if sc_.exists() and not any(sc_.iterdir()): sc_.rmdir()
z = zipfile.ZipFile(base); CH = {}; dates = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        for c in json.loads(z.read(n))['chances']: CH[c['id']] = (c['ptsScored'], c['endFrame'])
    if n.endswith('_game_data.json') and not n.startswith('__'):
        d = json.loads(z.read(n)); dates[d['gameId']] = d['date']
st = V['state']; N = len(st)
gs = np.array([int(s[0]) for s in st]); fr = np.array([int(s[2]) for s in st])
stop = np.array([CH[str(s[1])][0] == 0 for s in st], float); endf = np.array([CH[str(s[1])][1] for s in st])
clock = V['X'][:, 0]
def EP(kind):
    a = store.prediction(root, 'AdvantageX_AX6M', kind, 'HLGS'); return (a[:, 1:4] * a[:, 4:]).sum(1)
A = {'held': EP('held'), 'forward': EP('forward')}
GAMES = sorted(set(gs.tolist())); CHRON = sorted(GAMES, key=dates.get)
SEED = 62031; NB = 200

def cells(a, mask):
    """per-game, per-bin sufficient statistics: n, stops, sum of a"""
    m = mask & np.isfinite(a); edges = np.quantile(a[m], np.linspace(0, 1, NB + 1)); b = np.clip(np.searchsorted(edges, a, 'right') - 1, 0, NB - 1)
    gi = {g: j for j, g in enumerate(GAMES)}; C = np.zeros((len(GAMES), NB, 3))
    np.add.at(C, (np.array([gi[g] for g in gs[m]]), b[m]), np.column_stack([np.ones(m.sum()), stop[m], a[m]]))
    return C, edges
def agg(C, w):
    T = np.tensordot(w, C, 1); ok = T[:, 0] > 0
    return T[ok, 2] / T[ok, 0], T[ok, 0], T[ok, 1]
def irls(X, n, s, ridge=0.):
    b = np.zeros(X.shape[1]); R = np.eye(X.shape[1]) * ridge; R[0, 0] = 0
    for _ in range(50):
        eta = X @ b; p = 1 / (1 + np.exp(-eta)); W = n * p * (1 - p) + 1e-12
        g = X.T @ (s - n * p) - R @ b; H = (X * W[:, None]).T @ X + R; step = np.linalg.solve(H, g); b += step
        if np.max(np.abs(step)) < 1e-10: break
    return b
def ll(X, b, n, s):
    p = np.clip(1 / (1 + np.exp(-(X @ b))), 1e-12, 1 - 1e-12); return float(-(s * np.log(p) + (n - s) * np.log(1 - p)).sum())
def X1(x, k1, k2): return np.column_stack([np.ones_like(x), x, np.maximum(0, x - k1), np.maximum(0, x - k2)])
def X0(x): return np.column_stack([np.ones_like(x), x])
def grid_of(edges):
    pct = np.arange(5, 95.01, 2.5); g = edges[np.round(pct / 100 * NB).astype(int)]
    return [(i, j) for i in range(len(pct)) for j in range(len(pct)) if pct[j] - pct[i] >= 10], g, pct
def fit_m1(x, n, s, edges):
    pairs, g, pct = grid_of(edges); best = None
    for i, j in pairs:
        X = X1(x, g[i], g[j]); b = irls(X, n, s); L = ll(X, b, n, s)
        if best is None or L < best[0] - 1e-9: best = (L, g[i], g[j], b, pct[i], pct[j])
    return dict(k1=float(best[1]), k2=float(best[2]), beta=best[3].tolist(), pct1=float(best[4]), pct2=float(best[5]), nll=best[0])
def spline(x, n):
    return SplineTransformer(n_knots=4, degree=3, knots='quantile').fit(x[:, None], sample_weight=n)
def fit_m2(x, n, s):
    sp = spline(x, n); B = np.column_stack([np.ones_like(x), sp.transform(x[:, None])]); return sp, irls(B, n, s, ridge=1.)
def m2X(sp, x): return np.column_stack([np.ones_like(x), sp.transform(x[:, None])])

def evaluate(C, edges, train_w, test_w):
    x, n, s = agg(C, train_w); xt, nt, stt = agg(C, test_w)
    b0 = irls(X0(x), n, s); m1 = fit_m1(x, n, s, edges); sp, b2 = fit_m2(x, n, s)
    L0 = ll(X0(xt), b0, nt, stt) / nt.sum(); L1 = ll(X1(xt, m1['k1'], m1['k2']), np.array(m1['beta']), nt, stt) / nt.sum(); L2 = ll(m2X(sp, xt), b2, nt, stt) / nt.sum()
    return dict(n=float(nt.sum()), L0=L0, L1=L1, L2=L2, k1=m1['k1'], k2=m1['k2'])

def boot_diff(per, key_a, key_b, draws=10000):
    d = np.array([p[key_a] - p[key_b] for p in per]); w = np.array([p['n'] for p in per]); rng = np.random.default_rng(SEED); ix = rng.integers(0, len(d), (draws, len(d)))
    return dict(delta=float((d * w).sum() / w.sum()), ci95=np.quantile((d[ix] * w[ix]).sum(1) / w[ix].sum(1), [.025, .975]).tolist(), games_better=int((d < 0).sum()), games=len(d))

def boot_knots_job(seed_block):
    C, edges, seeds = seed_block; out_ = []
    for sd in seeds:
        rng = np.random.default_rng(sd); w = np.bincount(rng.integers(0, len(GAMES), len(GAMES)), minlength=len(GAMES)).astype(float)
        x, n, s = agg(C, w); m = fit_m1(x, n, s, edges); out_.append((m['k1'], m['k2']))
    return out_

def full_analysis(name, kind, mask, logo=True, boot=True):
    a = A[kind]; C, edges = cells(a, mask); allw = np.array([1. if g in set(gs[mask & np.isfinite(a)]) else 0. for g in GAMES])
    x, n, s = agg(C, allw); m1 = fit_m1(x, n, s, edges); b = m1['beta']; sp, b2 = fit_m2(x, n, s)
    p = lambda v: float(1 / (1 + np.exp(-(X1(np.array([v]), m1['k1'], m1['k2']) @ np.array(b))[0])))
    R = dict(analysis=name, ep=kind, states=int(n.sum()), base_stop_rate=float(s.sum() / n.sum()), M1=m1,
             slopes=[b[1], b[1] + b[2], b[1] + b[2] + b[3]], p_stop_at_optimum=p(m1['k1']), p_stop_at_breakpoint=p(m1['k2']))
    R['shape_ok'] = bool(R['slopes'][1] < R['slopes'][0] and R['slopes'][1] < R['slopes'][2])
    xs = np.linspace(np.quantile(x, .005), np.quantile(x, .995), 120)
    R['curve'] = dict(a=xs.tolist(), m1=(1 / (1 + np.exp(-(X1(xs, m1['k1'], m1['k2']) @ np.array(b))))).tolist(), m2=(1 / (1 + np.exp(-(m2X(sp, xs) @ b2)))).tolist())
    eb = [(float(x[k]), float(s[k] / n[k]), float(n[k])) for k in range(len(x))]; R['empirical_bins'] = eb
    if logo:
        tested = [g for g in GAMES if allw[GAMES.index(g)] > 0]
        if kind == 'held':
            per = [dict(game=g, **evaluate(C, edges, allw * (np.array(GAMES) != g), (np.array(GAMES) == g).astype(float))) for g in tested]
        else:
            per = []
            for g in [g for g in CHRON if g in tested]:
                prior = [h for h in CHRON if dates[h] < dates[g] and h in tested]
                if len(prior) < 3: continue
                per.append(dict(game=g, **evaluate(C, edges, np.isin(GAMES, prior).astype(float), (np.array(GAMES) == g).astype(float))))
        R['validation'] = dict(per_game=per, M1_vs_M0=boot_diff(per, 'L1', 'L0'), M1_vs_M2=boot_diff(per, 'L1', 'L2'), M2_vs_M0=boot_diff(per, 'L2', 'L0'),
                               knots_range=[[min(p_['k1'] for p_ in per), max(p_['k1'] for p_ in per)], [min(p_['k2'] for p_ in per), max(p_['k2'] for p_ in per)]])
    if boot:
        seeds = [SEED * 1000 + i for i in range(2000)]; blocks = [(C, edges, seeds[i::4]) for i in range(4)]
        kk = np.array([k for blk in par.pmap(boot_knots_job, blocks) for k in blk])
        R['knot_bootstrap'] = dict(draws=len(kk), k1_ci95=np.quantile(kk[:, 0], [.025, .975]).tolist(), k2_ci95=np.quantile(kk[:, 1], [.025, .975]).tolist())
    return R

near_end = (endf - fr) <= 25
R = {}
R['primary'] = full_analysis('primary_held_all_states', 'held', np.ones(N, bool))
R['S1_exclude_last_second'] = full_analysis('S1_exclude_last_second', 'held', ~near_end)
R['S3_forward'] = full_analysis('S3_forward', 'forward', np.isfinite(A['forward']), boot=False)
bands = {'clock_le8': clock <= 8, 'clock_8_16': (clock > 8) & (clock <= 16), 'clock_gt16': clock > 16}
R['S2_clock_bands'] = {k: {kk: v for kk, v in full_analysis(k, 'held', m, logo=False, boot=False).items() if kk not in ('curve', 'empirical_bins')} for k, m in bands.items()}
P = R['primary']; kb = P['knot_bootstrap']; V1 = P['validation']
rule = dict(i_beats_linear=bool(V1['M1_vs_M0']['ci95'][1] < 0), ii_not_worse_than_smooth=bool(V1['M1_vs_M2']['ci95'][1] < .001),
            iii_knots_separate=bool(kb['k1_ci95'][1] < kb['k2_ci95'][0]), iv_shape=P['shape_ok'],
            forward_same_sign=bool(R['S3_forward']['validation']['M1_vs_M0']['delta'] < 0))
rule['supported'] = bool(all(rule.values()))
for k, v in R['S2_clock_bands'].items():
    v['k1_inside_pooled_ci'] = bool(kb['k1_ci95'][0] <= v['M1']['k1'] <= kb['k1_ci95'][1]); v['k2_inside_pooled_ci'] = bool(kb['k2_ci95'][0] <= v['M1']['k2'] <= kb['k2_ci95'][1])
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX7A/PREREG.json'), analyses=R, rule=rule, games=GAMES))
print(json.dumps(rule, indent=1)); print('k', P['M1']['k1'], P['M1']['k2'], kb, 'p', P['p_stop_at_optimum'], P['p_stop_at_breakpoint'], 'slopes', P['slopes'], 'base', P['base_stop_rate'])
print('val', {k: (round(v['delta'], 5), [round(x, 5) for x in v['ci95']], v['games_better']) for k, v in V1.items() if k.startswith('M')})
