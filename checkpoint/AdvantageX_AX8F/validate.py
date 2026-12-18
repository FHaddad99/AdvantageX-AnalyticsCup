"""AX8F independent checks. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, zipfile, hashlib, math, random
base, root, out = map(pathlib.Path, sys.argv[1:])
import numpy as np
from sklearn.linear_model import LinearRegression
R = []
def chk(name, ok, detail=''): R.append(dict(check=name, ok=bool(ok), detail=str(detail)[:300])); print(('PASS' if ok else 'FAIL'), name, detail)
S = json.loads((out / 'summary.json').read_text())
chk('prereg hash', hashlib.sha256((root / 'AdvantageX_AX8F/PREREG.json').read_bytes()).hexdigest() == S['prereg_sha256'] == '3c457ffba808291e20735399124481d63180f809cb3518ddf2db0e7ed59ccd19')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vscratch')]; exec(compile(_v, 'p', 'exec'), V)
st = V['state']; xy = np.asarray(V['xy'], float); rim = np.asarray(V['rim'], float); X = np.asarray(V['X'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci'])
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'AdvantageX_AX7Z'))
from axlib import store
import scope
P = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); EP = np.array([sum(P[i, 1 + k] * P[i, 4 + k] for k in range(3)) for i in range(len(P))])
def sp(i, a):
    best = 1e9
    for b in range(5):
        if b != a: best = min(best, math.hypot(xy[i, a, 0] - xy[i, b, 0], xy[i, a, 1] - xy[i, b, 1]))
    return min(best, 25.0)
def own(i, a): return min(math.hypot(xy[i, a, 0] - xy[i, d, 0], xy[i, a, 1] - xy[i, d, 1]) for d in range(5, 10))
def arc(i, a): return 1.0 if math.hypot(xy[i, a, 0] - rim[i, 0], xy[i, a, 1] - rim[i, 1]) > 22.15 else 0.0
# rebuild part-A design with loops
idx = {(int(s[0]), s[1], int(s[2])): i for i, s in enumerate(st)}
rows = []
for i, s in enumerate(st):
    j = idx.get((int(s[0]), s[1], int(s[2]) + 25))
    if j is None or not scope.keep(base, 'HC', s[1], X[i, 0]) or not (np.isfinite(EP[i]) and np.isfinite(EP[j])): continue
    rows.append((i, j))
chk('unit count', len(rows) == S['n_units'])
def feats(i, j):
    h = int(ci[i]); f = []
    for role in (True, False):
        A = [a for a in range(5) if (a == h) == role]
        dr = lambda q, a: -math.hypot(xy[q, a, 0] - rim[q, 0], xy[q, a, 1] - rim[q, 1])
        f += [sum(own(j, a) - own(i, a) for a in A), sum(dr(j, a) - dr(i, a) for a in A),
              sum(own(j, a) * arc(j, a) - own(i, a) * arc(i, a) for a in A)]
    sp_ = [sum(sp(j, a) - sp(i, a) for a in range(5) if (a == h) == role) for role in (True, False)]
    ar_ = [sum(arc(j, a) - arc(i, a) for a in range(5) if (a == h) == role) for role in (True, False)]
    return f, sp_ + ar_
F1, F2, y, g = [], [], [], []
for i, j in rows:
    a, b = feats(i, j); F1.append(list(X[i]) + [EP[i]] + a); F2.append(list(X[i]) + [EP[i]] + a + b); y.append(EP[j] - EP[i]); g.append(int(st[i][0]))
F1, F2, y, g = map(np.array, (F1, F2, y, g))
def held(F):
    p = np.zeros(len(y))
    for G in sorted(set(g)):
        te = g == G; p[te] = LinearRegression().fit(F[~te], y[~te]).predict(F[te])
    return p
e1, e2 = ((held(F1) - y) ** 2).sum(), ((held(F2) - y) ** 2).sum()
# passes rebuilt independently: iterate passes, then the units they fall into
z = zipfile.ZipFile(base); canf = V['can']; units = {i: k for k, (i, j) in enumerate(rows)}
byc = {}
for i, s in enumerate(st): byc.setdefault((int(s[0]), s[1]), []).append(i)
PF = np.zeros((len(rows), 4))
def nearest(L, f):
    q = min(L, key=lambda q: abs(int(st[q][2]) - f)); return q if abs(int(st[q][2]) - f) <= 5 else None
for nm in sorted(z.namelist()):
    if not nm.endswith('_dynamic_events.json') or nm.startswith('__'): continue
    for e in json.loads(z.read(nm))['passes']:
        if not e.get('complete') or e.get('inbounds') or e.get('startFrame') is None or not e.get('chanceId'): continue
        L = byc.get((int(e['gameId']), e['chanceId']), [])
        if not L: continue
        a = nearest(L, e['startFrame']); c = nearest(L, e['endFrame']) if e.get('endFrame') is not None else None
        geo = None
        if a is not None and c is not None:
            pa, rc = canf(e['passerId']), (canf(e['receiverId']) if e.get('receiverId') is not None else None)
            if pa in list(ids[a, :5]) and rc in list(ids[c, :5]):
                p_, r_ = list(ids[a, :5]).index(pa), list(ids[c, :5]).index(rc)
                dr = lambda q, k: math.hypot(xy[q, k, 0] - rim[q, 0], xy[q, k, 1] - rim[q, 1])
                geo = [own(c, r_) - own(a, p_), -dr(c, r_) + dr(a, p_), own(c, r_) * arc(c, r_) - own(a, p_) * arc(a, p_)]
        for i in L:
            f = int(st[i][2])
            if i in units and f <= e['startFrame'] < f + 25:
                PF[units[i], 0] += 1
                if geo: PF[units[i], 1:] += geo
F3 = np.column_stack([F2, PF])
e3 = ((held(F3) - y) ** 2).sum(); rel3 = e3 / e2 - 1
chk('M3 relative MSE vs M2_move (independent passes, sklearn)', abs(rel3 - S['test']['rel_mse']) < 5e-4, (rel3, S['test']['rel_mse']))
pg3 = [((held(F3) - y)[g == G] ** 2).mean() < ((held(F2) - y)[g == G] ** 2).mean() for G in sorted(set(g))]
chk('M3 games better', sum(pg3) == S['test']['games_better'], sum(pg3))
chk('keep decision follows rule', S['kept'] == (S['test']['ci'][1] < 0 and S['test']['games_better'] >= 7))
VA = json.loads((out / 'va_viewer.json').read_text()); C = S['pass_coefficients']
VD = json.loads((root / 'AdvantageX_AX8B/viewer_data.json').read_text()); RR = {}
for r in VD['states']: RR.setdefault(r['play'], {})[r['t']] = r
PL = {p['play']: p for p in VD['plays']}; CHX = {}; PSX = {}
for nm in z.namelist():
    if nm.endswith('_dynamic_events.json') and not nm.startswith('__'):
        d = json.loads(z.read(nm))
        for c in d['chances']: CHX[c['id']] = c
        for e in d['passes']:
            if e.get('complete') and not e.get('inbounds') and e.get('endFrame') is not None: PSX.setdefault(e['chanceId'], []).append(e)
bad = 0
def sv3(r, a):
    x, yy = r[f'x{a}'], r[f'y{a}']; d = min(math.hypot(x - r[f'x{q}'], yy - r[f'y{q}']) for q in range(5, 10)); dr_ = math.hypot(x - 41.75, yy)
    return [d, -dr_, d if dr_ > 22.15 else 0.0]
for pv in VA['passes'][:60]:
    if pv['t'] not in RR[pv['play']]: bad += 1; continue
    rs = RR[pv['play']]; ts = sorted(rs); kr = ts.index(pv['t'])
    # catch step: first holder after release that differs from passer
    pl = PL[pv['play']]; ch = CHX[pl['chance']]; t0f = max(ch['startFrame'], ch['frontcourtFrame'] or ch['startFrame'])
    ef = next(e['endFrame'] for e in PSX[pl['chance']] if round((e['startFrame'] - t0f) / 5) == kr)
    k0 = int(round((ef - t0f) / 5)); kc = next(k for k in range(k0, len(ts)) if rs[ts[k]]['h'] == pv['receiver'])
    a_, b_ = sv3(rs[ts[kr]], pv['passer']), sv3(rs[ts[k0]], pv['receiver'])
    val = C['per_pass'] + C['own_space'] * (b_[0] - a_[0]) + C['toward_rim'] * (b_[1] - a_[1]) + C['space_beyond_arc'] * (b_[2] - a_[2])
    if abs(val - pv['value']) > 2e-3:
        bad += 1
        if bad <= 3: print('DBG', pv, kr, kc, k0, round(val, 4), a_, b_)
chk('viewer pass values consistent with coefficients (60 passes)', bad == 0, bad)
(out / 'validation.json').write_text(json.dumps(dict(checks=R, passed=sum(r['ok'] for r in R), total=len(R)), indent=1) + '\n')
print(f"{sum(r['ok'] for r in R)}/{len(R)}")
