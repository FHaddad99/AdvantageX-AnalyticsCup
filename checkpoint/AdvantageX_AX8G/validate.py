"""AX8G independent checks. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, zipfile, hashlib, math, random
base, root, out = map(pathlib.Path, sys.argv[1:])
import numpy as np
from sklearn.linear_model import LinearRegression
R = []
def chk(name, ok, detail=''): R.append(dict(check=name, ok=bool(ok), detail=str(detail)[:300])); print(('PASS' if ok else 'FAIL'), name, detail)
S = json.loads((out / 'summary.json').read_text())
chk('prereg hash', hashlib.sha256((root / 'AdvantageX_AX8G/PREREG.json').read_bytes()).hexdigest() == S['prereg_sha256'] == 'a01a2deaaf6430c169645772c7c09d90b9c0c534bb1e06d9fa9926a1b97aa67c')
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
# dribbles rebuilt independently: iterate dribbles, then units
DFv = np.zeros((len(rows), 3)); DRS = []; TCH = {}
for nm in sorted(z.namelist()):
    if not nm.endswith('_dynamic_events.json') or nm.startswith('__'): continue
    d = json.loads(z.read(nm)); DRS += [e for e in d['dribbles'] if e.get('chanceId') and e.get('frame') is not None]
    for t in d['touches']: TCH[t['id']] = t
cnt = {}
for e in DRS:
    for i in byc.get((int(e['gameId']), e['chanceId']), []):
        f = int(st[i][2])
        if i in units and f <= e['frame'] < f + 25 and canf(e['ballhandlerId']) == ids[i, ci[i]]: cnt[units[i]] = cnt.get(units[i], 0) + 1
for k, nd in cnt.items():
    i, j = rows[k]; h = int(ci[i]); dr = lambda q: -math.hypot(xy[q, h, 0] - rim[q, 0], xy[q, h, 1] - rim[q, 1])
    DFv[k] = [nd, nd * (own(j, h) - own(i, h)), nd * (dr(j) - dr(i))]
chk('dribble windows', int((DFv[:, 0] > 0).sum()) == S['windows_with_dribble'], int((DFv[:, 0] > 0).sum()))
F4 = np.column_stack([F3, DFv])
h3, h4 = held(F3), held(F4); rel4 = ((h4 - y) ** 2).sum() / ((h3 - y) ** 2).sum() - 1
chk('M4 relative MSE vs M3 (independent dribbles, sklearn)', abs(rel4 - S['test']['rel_mse']) < 5e-4, (rel4, S['test']['rel_mse']))
pg4 = [((h4 - y)[g == G] ** 2).mean() < ((h3 - y)[g == G] ** 2).mean() for G in sorted(set(g))]
chk('M4 games better', sum(pg4) == S['test']['games_better'], sum(pg4))
chk('keep decision follows rule', S['kept'] == (S['test']['ci'][1] < 0 and S['test']['games_better'] >= 7))
# P2: dribble numbering and bin means from the stored per-dribble values; numbering recomputed
DV = json.loads((out / 'dribble_values.json').read_text())
chk('P2 unit count', len(DV) == S['P2_units'])
bt = {}
for e in DRS: bt.setdefault(e.get('touchId'), []).append(e)
mx = {t: len(L) for t, L in bt.items()}
chk('dribble numbers within touch range', all(1 <= u['num'] <= max(mx.values()) for u in DV))
for nm, lo, hi in (('1-2', 1, 2), ('3-5', 3, 5), ('6-9', 6, 9), ('10+', 10, 10 ** 6)):
    vals = [u['value'] for u in DV if lo <= u['num'] <= hi]
    chk(f'P2 bin {nm} mean', abs(sum(vals) / len(vals) - S['P2'][nm]['mean']) < 1e-4 and len(vals) == S['P2'][nm]['n'])
random.seed(9); HCv = S['handler_coefficients']; badd = 0
def s5(q, a):
    d = own(q, a); dr_ = math.hypot(xy[q, a, 0] - rim[q, 0], xy[q, a, 1] - rim[q, 1])
    t = min(min(math.hypot(xy[q, a, 0] - xy[q, b, 0], xy[q, a, 1] - xy[q, b, 1]) for b in range(5) if b != a), 25.0)
    return [d, -dr_, d if dr_ > 22.15 else 0.0, t, 1.0 if dr_ > 22.15 else 0.0]
dmap = {e['id']: e for e in DRS}
for u in random.sample(DV, 60):
    e = dmap[u['id']]; h = canf(e['ballhandlerId']); a, b = u['a'], u['b']
    qa, qb = list(ids[a, :5]).index(h), list(ids[b, :5]).index(h)
    val = sum(c * (x2 - x1) for c, x1, x2 in zip(HCv, s5(a, qa), s5(b, qb)))
    if abs(val - u['value']) > 2e-4 or abs(int(st[b][2]) - e['frame']) > 5: badd += 1
chk('per-dribble values recomputed from positions (60)', badd == 0, badd)
chk('display rule', S['display'] == (S['kept'] or S['diminishing']['diminishing'] or any(b['cost'] for b in S['P2'].values())))
(out / 'validation.json').write_text(json.dumps(dict(checks=R, passed=sum(r['ok'] for r in R), total=len(R)), indent=1) + '\n')
print(f"{sum(r['ok'] for r in R)}/{len(R)}")
