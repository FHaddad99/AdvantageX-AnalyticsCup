"""AX7B possession-horizon advantage curve and physical breakpoints. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, zipfile, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg, par
import numpy as np
from sklearn.preprocessing import SplineTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
PRE = prereg.check(root / 'AdvantageX_AX7B/PREREG.json', 'a2a837e4d5747820645729e07e96ba4fbe59c0215c391e606eb059bb7d0f2f0e')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
sc_ = out / '_scratch'
if sc_.exists() and not any(sc_.iterdir()): sc_.rmdir()
SEED = 62031; NB = 200
z = zipfile.ZipFile(base); CH = {}; dates = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        cs = json.loads(z.read(n))['chances']; byp = collections.defaultdict(list)
        for c in cs: byp[c['possessionId']].append(c)
        for p, L in byp.items():
            L.sort(key=lambda c: c['startFrame'])
            for i, c in enumerate(L): CH[c['id']] = dict(rem=sum(x['ptsScored'] for x in L[i:]), chpts=c['ptsScored'], start=c['startFrame'], end=c['endFrame'], st=c['startType'])
    if n.endswith('_game_data.json') and not n.startswith('__'):
        d = json.loads(z.read(n)); dates[d['gameId']] = d['date']
st = V['state']; N = len(st); X19 = np.asarray(V['X'], float); assert X19.shape == (N, 19), X19.shape
gs = np.array([int(s[0]) for s in st]); fr = np.array([int(s[2]) for s in st]); info = [CH[str(s[1])] for s in st]
stop = np.array([c['rem'] == 0 for c in info], float); stop_chance = np.array([c['chpts'] == 0 for c in info], float)
elapsed = np.array([(f - c['start']) / 25 for f, c in zip(fr, info)]); near_end = np.array([c['end'] - f <= 25 for f, c in zip(fr, info)])
STYPES = ['DEFOB', 'FGDRB', 'FGORB', 'FTDRB', 'FTORB', 'JMP', 'TO', 'FTM', 'FGM']
ST = np.array([[c['st'] == t for t in STYPES] for c in info], float)
FEAT = np.column_stack([X19, elapsed, ST])
a6 = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); EP = (a6[:, 1:4] * a6[:, 4:]).sum(1)
GAMES = sorted(set(gs.tolist())); CHRON = sorted(GAMES, key=dates.get)
def lg(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def nll_rows(y, p): p = np.clip(p, 1e-12, 1 - 1e-12); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
def irls(X, n, s, ridge=0.):
    b = np.zeros(X.shape[1]); R = np.eye(X.shape[1]) * ridge; R[0, 0] = 0
    for _ in range(60):
        p = 1 / (1 + np.exp(-(X @ b))); W = n * p * (1 - p) + 1e-12
        step = np.linalg.solve((X * W[:, None]).T @ X + R, X.T @ (s - n * p) - R @ b); b += step
        if np.max(np.abs(step)) < 1e-10: break
    return b
# ---------- Part A: possession-horizon advantage ----------
def fold(job):
    kind, g, train = job; tr = np.isin(gs, train); te = gs == g; ys = 1 - stop  # predict scoring
    p0 = np.full(te.sum(), ys[tr].mean())
    b1 = irls(np.column_stack([np.ones(tr.sum()), EP[tr]]), np.ones(tr.sum()), ys[tr]); p1 = 1 / (1 + np.exp(-(b1[0] + b1[1] * EP[te])))
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, early_stopping=False, random_state=SEED).fit(FEAT[tr], ys[tr])
    p2 = m.predict_proba(FEAT[te])[:, 1]
    return kind, g, np.where(te)[0], p0, p1, p2
jobs = [('held', g, [h for h in GAMES if h != g]) for g in GAMES]
jobs += [('forward', g, [h for h in CHRON if dates[h] < dates[g]]) for g in CHRON if sum(dates[h] < dates[g] for h in CHRON) >= 3]
res = par.pmap(fold, jobs)
PA = {k: {m: np.full(N, np.nan) for m in ('B0', 'B1', 'B2')} for k in ('held', 'forward')}
for kind, g, idx, p0, p1, p2 in res:
    PA[kind]['B0'][idx] = p0; PA[kind]['B1'][idx] = p1; PA[kind]['B2'][idx] = p2
def boot(per, draws=10000):
    d = np.array([x[0] for x in per]); w = np.array([x[1] for x in per], float); rng = np.random.default_rng(SEED); ix = rng.integers(0, len(d), (draws, len(d)))
    return dict(delta=float((d * w).sum() / w.sum()), ci95=np.quantile((d[ix] * w[ix]).sum(1) / w[ix].sum(1), [.025, .975]).tolist(), games_better=int((d < 0).sum()), games=len(d))
partA = {}
for kind in ('held', 'forward'):
    ok = np.isfinite(PA[kind]['B2']); ys = 1 - stop; gl = [g for g in GAMES if (ok & (gs == g)).any()]
    L = {m: {g: float(nll_rows(ys[ok & (gs == g)], PA[kind][m][ok & (gs == g)]).mean()) for g in gl} for m in PA[kind]}
    n = {g: int((ok & (gs == g)).sum()) for g in gl}
    cal = irls(np.column_stack([np.ones(ok.sum()), lg(PA[kind]['B2'][ok])]), np.ones(ok.sum()), ys[ok])
    dec = np.quantile(PA[kind]['B2'][ok], np.linspace(0, 1, 11)); db = np.clip(np.searchsorted(dec, PA[kind]['B2'][ok], 'right') - 1, 0, 9)
    partA[kind] = dict(states=int(ok.sum()), games=len(gl), logloss={m: float(nll_rows(ys[ok], PA[kind][m][ok]).mean()) for m in PA[kind]},
        B2_vs_B1=boot([(L['B2'][g] - L['B1'][g], n[g]) for g in gl]), B1_vs_B0=boot([(L['B1'][g] - L['B0'][g], n[g]) for g in gl]), B2_vs_B0=boot([(L['B2'][g] - L['B0'][g], n[g]) for g in gl]),
        per_game=[dict(game=g, n=n[g], **{m: L[m][g] for m in L}) for g in gl], calibration_intercept=float(cal[0]), calibration_slope=float(cal[1]),
        reliability=[dict(pred=float(PA[kind]['B2'][ok][db == k].mean()), obs=float(ys[ok][db == k].mean()), n=int((db == k).sum())) for k in range(10)])
H = partA['held']; F = partA['forward']
tier1A = H['B2_vs_B1']['games_better'] >= 7
promoteA = bool(tier1A and H['B2_vs_B1']['ci95'][1] < 0 and F['B2_vs_B1']['delta'] < 0 and 0.8 <= H['calibration_slope'] <= 1.2)
partA['decision'] = dict(tier1=bool(tier1A), promoted=promoteA, curve_model='B2' if promoteA else 'B1')
# ---------- Part B: physical breakpoints (AX7A machinery, outcome = possession stop) ----------
def cells(a, y, mask):
    m = mask & np.isfinite(a); edges = np.quantile(a[m], np.linspace(0, 1, NB + 1)); b = np.clip(np.searchsorted(edges, a, 'right') - 1, 0, NB - 1)
    gi = {g: j for j, g in enumerate(GAMES)}; C = np.zeros((len(GAMES), NB, 3))
    np.add.at(C, (np.array([gi[g] for g in gs[m]]), b[m]), np.column_stack([np.ones(m.sum()), y[m], a[m]])); return C, edges
def agg(C, w):
    T = np.tensordot(w, C, 1); ok = T[:, 0] > 0; return T[ok, 2] / T[ok, 0], T[ok, 0], T[ok, 1]
def ll(X, b, n, s):
    p = np.clip(1 / (1 + np.exp(-(X @ b))), 1e-12, 1 - 1e-12); return float(-(s * np.log(p) + (n - s) * np.log(1 - p)).sum())
def X1(x, k1, k2): return np.column_stack([np.ones_like(x), x, np.maximum(0, x - k1), np.maximum(0, x - k2)])
def X0(x): return np.column_stack([np.ones_like(x), x])
def fit_m1(x, n, s, edges):
    pct = np.arange(5, 95.01, 2.5); g = edges[np.round(pct / 100 * NB).astype(int)]; best = None
    for i in range(len(pct)):
        for j in range(len(pct)):
            if pct[j] - pct[i] < 10: continue
            X = X1(x, g[i], g[j]); b = irls(X, n, s); L = ll(X, b, n, s)
            if best is None or L < best[0] - 1e-9: best = (L, g[i], g[j], b, pct[i], pct[j])
    return dict(k1=float(best[1]), k2=float(best[2]), beta=best[3].tolist(), pct1=float(best[4]), pct2=float(best[5]), nll=best[0])
def fit_m2(x, n, s):
    sp = SplineTransformer(n_knots=4, degree=3, knots='quantile').fit(x[:, None], sample_weight=n); return sp, irls(np.column_stack([np.ones_like(x), sp.transform(x[:, None])]), n, s, ridge=1.)
def m2X(sp, x): return np.column_stack([np.ones_like(x), sp.transform(x[:, None])])
def evaluate(C, edges, trw, tew):
    x, n, s = agg(C, trw); xt, nt, stt = agg(C, tew); b0 = irls(X0(x), n, s); m1 = fit_m1(x, n, s, edges); sp, b2 = fit_m2(x, n, s); T = nt.sum()
    return dict(n=float(T), L0=ll(X0(xt), b0, nt, stt) / T, L1=ll(X1(xt, m1['k1'], m1['k2']), np.array(m1['beta']), nt, stt) / T, L2=ll(m2X(sp, xt), b2, nt, stt) / T, k1=m1['k1'], k2=m1['k2'])
def bd(per, a, b): return boot([(p[a] - p[b], p['n']) for p in per])
def knot_job(blk):
    C, edges, seeds = blk; o = []
    for sd in seeds:
        rng = np.random.default_rng(sd); w = np.bincount(rng.integers(0, len(GAMES), len(GAMES)), minlength=len(GAMES)).astype(float); x, n, s = agg(C, w); m = fit_m1(x, n, s, edges); o.append((m['k1'], m['k2']))
    return o
def logo_job(job):
    C, edges, g = job; return dict(game=g, **evaluate(C, edges, (np.array(GAMES) != g).astype(float), (np.array(GAMES) == g).astype(float)))
def fwd_job(job):
    C, edges, g, prior = job; return dict(game=g, **evaluate(C, edges, np.isin(GAMES, prior).astype(float), (np.array(GAMES) == g).astype(float)))
def analysis(name, a, y, mask):
    C, edges = cells(a, y, mask); allw = np.ones(len(GAMES)); x, n, s = agg(C, allw); m1 = fit_m1(x, n, s, edges); b = m1['beta']; sp, b2 = fit_m2(x, n, s)
    R = dict(analysis=name, states=int(n.sum()), base_stop_rate=float(s.sum() / n.sum()), M1=m1, slopes=[b[1], b[1] + b[2], b[1] + b[2] + b[3]])
    R['shape_ok'] = bool(R['slopes'][1] < R['slopes'][0] and R['slopes'][1] < R['slopes'][2])
    xs = np.linspace(np.quantile(x, .005), np.quantile(x, .995), 120)
    R['curve'] = dict(a=xs.tolist(), m1=(1 / (1 + np.exp(-(X1(xs, m1['k1'], m1['k2']) @ np.array(b))))).tolist(), m2=(1 / (1 + np.exp(-(m2X(sp, xs) @ b2)))).tolist())
    R['empirical_bins'] = [(float(x[k]), float(s[k] / n[k]), float(n[k])) for k in range(len(x))]
    per = par.pmap(logo_job, [(C, edges, g) for g in GAMES])
    R['held'] = dict(per_game=per, M1_vs_M0=bd(per, 'L1', 'L0'), M1_vs_M2=bd(per, 'L1', 'L2'), M2_vs_M0=bd(per, 'L2', 'L0'))
    R['tier1'] = dict(i=bool(R['held']['M1_vs_M0']['ci95'][1] < 0), ii=bool(R['held']['M1_vs_M2']['ci95'][1] < .001), iv=R['shape_ok']); R['tier1']['pass'] = all(R['tier1'].values())
    if R['tier1']['pass']:
        seeds = [SEED * 1000 + i for i in range(2000)]; kk = np.array([k for blk in par.pmap(knot_job, [(C, edges, seeds[i::4]) for i in range(4)]) for k in blk])
        fj = [(C, edges, g, [h for h in CHRON if dates[h] < dates[g]]) for g in CHRON if sum(dates[h] < dates[g] for h in CHRON) >= 3]
        fp = par.pmap(fwd_job, fj)
        R['tier2'] = dict(k1_ci95=np.quantile(kk[:, 0], [.025, .975]).tolist(), k2_ci95=np.quantile(kk[:, 1], [.025, .975]).tolist(), forward=bd(fp, 'L1', 'L0'))
        R['tier2']['iii'] = bool(R['tier2']['k1_ci95'][1] < R['tier2']['k2_ci95'][0]); R['tier2']['forward_ok'] = bool(R['tier2']['forward']['delta'] < 0)
        R['supported'] = bool(R['tier2']['iii'] and R['tier2']['forward_ok'])
    else: R['supported'] = False
    return R
DIMS = {'P1_separation': X19[:, 11], 'P2_goalside_margin': -X19[:, 13], 'P3_open_teammate': X19[:, 16]}
allm = np.ones(N, bool)
partB = {k: analysis(k, v, stop, allm) for k, v in DIMS.items()}
sens = {'S1_EP_ruler_possession_outcome': analysis('S1', EP, stop, allm)}
sens.update({f'S2_{k}_drop_last_second': {kk: vv for kk, vv in analysis(k, v, stop, ~near_end).items() if kk not in ('curve', 'empirical_bins')} for k, v in DIMS.items()})
decision = dict(partA=partA['decision'], thresholds_supported={k: v['supported'] for k, v in partB.items()})
decision['any_threshold'] = any(decision['thresholds_supported'].values())
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX7B/PREREG.json'), games=GAMES, label_audit=dict(states=N, stop_possession=float(stop.mean()), stop_chance=float(stop_chance.mean()), relabelled=int(((stop_chance == 1) & (stop == 0)).sum())),
     partA={k: v for k, v in partA.items()}, partB=partB, sensitivities=sens, decision=decision))
# compact per-state curve for the viewer (rounded, held-out B1/B2)
np.savez_compressed(out / 'advantage_held.npz', B1=np.round(PA['held']['B1'], 4).astype(np.float32), B2=np.round(PA['held']['B2'], 4).astype(np.float32))
print(json.dumps(decision, indent=1)); print('A held', {k: round(v, 5) for k, v in H['logloss'].items()}, H['B2_vs_B1'], 'cal', H['calibration_slope'])
for k, v in partB.items(): print(k, v['tier1'], round(v['M1']['k1'], 2), round(v['M1']['k2'], 2), [round(s, 3) for s in v['slopes']], v['held']['M1_vs_M0']['ci95'])
