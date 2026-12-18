"""AX7C continuous possession advantage curve with a luck-free target. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, zipfile, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg, par
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
PRE = prereg.check(root / 'AdvantageX_AX7C/PREREG.json', 'b1cc745454356dc5eeb3a006708880c21a5e6b006cd70f5f7822d636957ec67f')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
SEED = 62031
z = zipfile.ZipFile(base); EV = {}; dates = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'): EV[n] = json.loads(z.read(n))
    if n.endswith('_game_data.json') and not n.startswith('__'):
        d = json.loads(z.read(n)); dates[d['gameId']] = d['date']
shots = [s for d in EV.values() for s in d['shots']]; fts = [f for d in EV.values() for f in d['free_throws']]
mk = {t: np.mean([s['outcome'] for s in shots if s['three'] == t]) for t in (False, True)}; ftp = float(np.mean([f['outcome'] for f in fts]))
CH = {}
for d in EV.values():
    xs = collections.defaultdict(float); rs = collections.defaultdict(float)
    for s in d['shots']: xs[s['chanceId']] += (s['shotQuality'] / 100 if s['shotQuality'] is not None else mk[s['three']]) * (3 if s['three'] else 2)
    for f in d['free_throws']: xs[f['chanceId']] += ftp
    byp = collections.defaultdict(list)
    for c in d['chances']: byp[c['possessionId']].append(c)
    for L in byp.values():
        L.sort(key=lambda c: c['startFrame'])
        for i, c in enumerate(L): CH[c['id']] = dict(x=sum(xs[k['id']] for k in L[i:]), r=sum(k['ptsScored'] for k in L[i:]), start=c['startFrame'], st=c['startType'])
st = V['state']; N = len(st); X19 = np.asarray(V['X'], float); assert X19.shape == (N, 19)
gs = np.array([int(s[0]) for s in st]); fr = np.array([int(s[2]) for s in st]); info = [CH[str(s[1])] for s in st]
xr = np.array([c['x'] for c in info]); rr = np.array([c['r'] for c in info], float)
STYPES = ['DEFOB', 'FGDRB', 'FGORB', 'FTDRB', 'FTORB', 'JMP', 'TO', 'FTM', 'FGM']
FEAT = np.column_stack([X19, (fr - np.array([c['start'] for c in info])) / 25, np.array([[c['st'] == t for t in STYPES] for c in info], float)])
a6 = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); EP = (a6[:, 1:4] * a6[:, 4:]).sum(1)
GAMES = sorted(set(gs.tolist())); CHRON = sorted(GAMES, key=dates.get)
def fold(job):
    kind, g, train = job; tr = np.isin(gs, train); te = gs == g
    A = np.column_stack([np.ones(tr.sum()), EP[tr]]); b = np.linalg.lstsq(A, xr[tr], rcond=None)[0]; p1 = b[0] + b[1] * EP[te]
    p2 = HistGradientBoostingRegressor(loss='squared_error', max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=500, l2_regularization=1.0, early_stopping=False, random_state=SEED).fit(FEAT[tr], xr[tr]).predict(FEAT[te])
    sc = StandardScaler().fit(FEAT[tr]); p3 = Ridge(alpha=10).fit(sc.transform(FEAT[tr]), xr[tr]).predict(sc.transform(FEAT[te]))
    return kind, g, np.where(te)[0], p1, p2, p3
jobs = [('held', g, [h for h in GAMES if h != g]) for g in GAMES] + [('forward', g, [h for h in CHRON if dates[h] < dates[g]]) for g in CHRON if sum(dates[h] < dates[g] for h in CHRON) >= 3]
P = {k: {m: np.full(N, np.nan) for m in ('R1', 'R2', 'R3')} for k in ('held', 'forward')}
for kind, g, idx, p1, p2, p3 in par.pmap(fold, jobs):
    P[kind]['R1'][idx] = p1; P[kind]['R2'][idx] = p2; P[kind]['R3'][idx] = p3
def boot(per, draws=10000):
    d = np.array([x[0] for x in per]); w = np.array([x[1] for x in per], float); rng = np.random.default_rng(SEED); ix = rng.integers(0, len(d), (draws, len(d)))
    return dict(delta=float((d * w).sum() / w.sum()), ci95=np.quantile((d[ix] * w[ix]).sum(1) / w[ix].sum(1), [.025, .975]).tolist(), games_better=int((d < 0).sum()), games=len(d))
R = {}
for kind in ('held', 'forward'):
    ok = np.isfinite(P[kind]['R1']); gl = [g for g in GAMES if (ok & (gs == g)).any()]; n = {g: int((ok & (gs == g)).sum()) for g in gl}
    mse = lambda m, y, g: float(((P[kind][m] - y)[ok & (gs == g)] ** 2).mean())
    E = {m: {g: mse(m, xr, g) for g in gl} for m in P[kind]}; Er = {m: {g: mse(m, rr, g) for g in gl} for m in P[kind]}
    var_x = float(xr[ok].var()); var_r = float(rr[ok].var())
    R[kind] = dict(states=int(ok.sum()), games=len(gl), mse_x={m: float(((P[kind][m] - xr)[ok] ** 2).mean()) for m in P[kind]}, mse_r={m: float(((P[kind][m] - rr)[ok] ** 2).mean()) for m in P[kind]},
        var_x=var_x, var_r=var_r, per_game=[dict(game=g, n=n[g], **{m + '_x': E[m][g] for m in E}, **{m + '_r': Er[m][g] for m in Er}) for g in gl],
        vs_R1={m: dict(x=boot([(E[m][g] - E['R1'][g], n[g]) for g in gl]), r=boot([(Er[m][g] - Er['R1'][g], n[g]) for g in gl])) for m in ('R2', 'R3')},
        R1_vs_mean_x=float(1 - ((P[kind]['R1'] - xr)[ok] ** 2).mean() / var_x))
    R[kind]['r2_x'] = {m: float(1 - R[kind]['mse_x'][m] / var_x) for m in P[kind]}; R[kind]['r2_r'] = {m: float(1 - R[kind]['mse_r'][m] / var_r) for m in P[kind]}
dec = {}
for m in ('R2', 'R3'):
    h = R['held']['vs_R1'][m]; f = R['forward']['vs_R1'][m]
    t1 = h['x']['games_better'] >= 7; prom = bool(t1 and h['x']['ci95'][1] < 0 and f['x']['delta'] < 0 and h['r']['delta'] <= 0)
    dec[m] = dict(tier1=bool(t1), promoted=prom)
cands = [m for m in ('R2', 'R3') if dec[m]['promoted']]
line = min(cands, key=lambda m: R['held']['mse_x'][m]) if cands else 'R1'
dec['line_model'] = line
noise = dict(target_var_expected=float(xr.var()), target_var_realized=float(rr.var()), corr_expected_realized=float(np.corrcoef(xr, rr)[0, 1]), ft_pct_pooled=ftp, make_rate={'two': float(mk[False]), 'three': float(mk[True])}, null_quality_shots=int(sum(s['shotQuality'] is None for s in shots)))
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX7C/PREREG.json'), games=GAMES, target=noise, results=R, decision=dec))
np.savez_compressed(out / 'curve_predictions.npz', **{f'{k}_{m}': P[k][m].astype(np.float32) for k in P for m in P[k]}, xrest=xr.astype(np.float32), rrest=rr.astype(np.float32))
print(json.dumps(dec)); print(noise)
for k in R: print(k, {m: round(v, 4) for m, v in R[k]['r2_x'].items()}, {m: round(v, 4) for m, v in R[k]['r2_r'].items()}, {m: (v['x']['games_better'], [round(c, 4) for c in v['x']['ci95']]) for m, v in R[k]['vs_R1'].items()})
