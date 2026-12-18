"""AX8H independent checks. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, zipfile, hashlib, math, random
base, root, out = map(pathlib.Path, sys.argv[1:])
import numpy as np
from sklearn.linear_model import LinearRegression
R = []
def chk(name, ok, detail=''): R.append(dict(check=name, ok=bool(ok), detail=str(detail)[:300])); print(('PASS' if ok else 'FAIL'), name, detail)
S = json.loads((out / 'summary.json').read_text())
chk('prereg hash', hashlib.sha256((root / 'AdvantageX_AX8H/PREREG.json').read_bytes()).hexdigest() == S['prereg_sha256'] == '5e7500c0a91959337ffd9752763de02611bb2a83d470340bc5370eefe81b0b94')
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
F4 = np.column_stack([F3, DFv])
ZV = dict(RA=1.353, PAINT=0.982, MID=0.809, C3=1.131, AB3=1.052)
def zn(u, yy):
    dr_ = math.hypot(u, yy)
    if dr_ <= 4.1: return 'RA'
    if abs(yy) <= 8.0 and u <= 15.0: return 'PAINT'
    if u < 4.6 and abs(yy) >= 21.65: return 'C3'
    if u >= 4.6 and dr_ > 23.0: return 'AB3'
    return 'MID'
def zst(q, a): sg = 1 if rim[q, 0] > 0 else -1; return ZV[zn((rim[q, 0] - xy[q, a, 0]) * sg, xy[q, a, 1] - rim[q, 1])]
# provider-region agreement
M_ = {'ra':'RA','key':'PAINT','left corner three':'C3','right corner three':'C3','left wing three':'AB3','right wing three':'AB3','middle three':'AB3','left corner two':'MID','right corner two':'MID','left wing two':'MID','right wing two':'MID','middle two':'MID'}
agr = []; SH3 = {}; TC = {}
for nm in sorted(z.namelist()):
    if not nm.endswith('_dynamic_events.json') or nm.startswith('__'): continue
    d = json.loads(z.read(nm))
    agr += [zn(e['passerLoc'][0] + 41.75, e['passerLoc'][1]) == M_[e['passerRegion']] for e in d['passes'] if e.get('passerRegion') in M_ and e.get('passerLoc')]
    agr += [zn(e['location'][0] + 41.75, e['location'][1]) == M_[e['region']] for e in d['shots'] if e.get('region') in M_ and e.get('location')]
    for e in d['shots']: SH3[e['id']] = e
    for t in d['touches']: TC.setdefault(t.get('chanceId'), []).append(t)
chk('zone classifier agrees with provider regions', sum(agr) / len(agr) > 0.965, sum(agr) / len(agr))
import csv, io
rows_ = list(csv.DictReader(io.TextIOWrapper(z.open('acb_shotsaggregates_20252026.csv'))))
zz = {'RA': 'restricted_area', 'PAINT': 'paint_non_ra', 'MID': 'mid_range', 'C3': 'corner_3', 'AB3': 'above_break_3'}
chk('zone values from season aggregates', all(abs(sum(float(x[f'zone_{c}_total_points'] or 0) for x in rows_) / sum(float(x[f'zone_{c}_attempts'] or 0) for x in rows_) - ZV[k]) < 6e-4 for k, c in zz.items()))
ZFv = np.zeros((len(rows), 3))
for k, (i, j) in enumerate(rows):
    h = int(ci[i]); dz = [zst(j, a) - zst(i, a) for a in range(5)]; ZFv[k, 0] = dz[h]; ZFv[k, 1] = sum(dz) - dz[h]
for nm in sorted(z.namelist()):
    if not nm.endswith('_dynamic_events.json') or nm.startswith('__'): continue
    for e in json.loads(z.read(nm))['passes']:
        if not e.get('complete') or e.get('inbounds') or e.get('startFrame') is None or not e.get('chanceId') or e.get('endFrame') is None: continue
        L = byc.get((int(e['gameId']), e['chanceId']), [])
        if not L: continue
        a = nearest(L, e['startFrame']); c = nearest(L, e['endFrame'])
        if a is None or c is None: continue
        pa, rc = canf(e['passerId']), (canf(e['receiverId']) if e.get('receiverId') is not None else None)
        if pa not in list(ids[a, :5]) or rc not in list(ids[c, :5]): continue
        val = zst(c, list(ids[c, :5]).index(rc)) - zst(a, list(ids[a, :5]).index(pa))
        for i in L:
            if i in units and int(st[i][2]) <= e['startFrame'] < int(st[i][2]) + 25: ZFv[units[i], 2] += val
F5 = np.column_stack([F4, ZFv]); h4, h5 = held(F4), held(F5)
rel5 = ((h5 - y) ** 2).sum() / ((h4 - y) ** 2).sum() - 1
chk('M5 relative MSE vs M4 (independent zones, sklearn)', abs(rel5 - S['H1']['rel_mse']) < 5e-4, (rel5, S['H1']['rel_mse']))
pg5 = [((h5 - y)[g == G] ** 2).mean() < ((h4 - y)[g == G] ** 2).mean() for G in sorted(set(g))]
chk('M5 games better', sum(pg5) == S['H1']['games_better'], sum(pg5))
chk('H1 decision follows rule', S['H1_kept'] == (S['H1']['ci'][1] < 0 and S['H1']['games_better'] >= 7))
TH = json.loads((out / 'threes.json').read_text())
Xh = np.array([[u['paint'], u['corner'], u['cns'], u['clock']] for u in TH], float); yh = np.array([u['q'] for u in TH])
bh = LinearRegression().fit(Xh, yh).coef_[0]
chk('H2 coefficient (sklearn)', abs(bh - S['H2']['coef_quality_points']) < 1e-6, bh)
random.seed(11); badp = 0
for u in random.sample(TH, 80):
    e = SH3[u['id']]; own_t = e.get('touchId'); T_ = TC.get(e['chanceId'], [])
    os_ = next((t['startFrame'] for t in T_ if t['id'] == own_t), e['startFrame'])
    pt = any(e['startFrame'] - 150 <= t['startFrame'] < os_ and any(l and zn(l[0] + 41.75, l[1]) in ('RA', 'PAINT') for l in (t.get('location'), t.get('endLoc'))) for t in T_)
    if pt != u['paint'] or abs(e['shotQuality'] - u['q']) > 1e-9 or not e.get('three'): badp += 1
chk('paint-touch flag recomputed (80 threes)', badp == 0, badp)
chk('H2 significance follows rule', S['H2']['significant'] == (S['H2']['ci'][0] > 0 or S['H2']['ci'][1] < 0))
VA8 = json.loads((out / 'va_viewer.json').read_text()); VG = json.loads((root / 'AdvantageX_AX8G/va_viewer.json').read_text())
same = all(a_[f'v{q}'] == b_[f'v{q}'] for a_, b_ in zip(VA8['rows'], VG['rows']) for q in range(5)) and len(VA8['rows']) == len(VG['rows'])
chk('viewer value added unchanged from AX8G when H1 fails', (not S['H1_kept']) == same)
(out / 'validation.json').write_text(json.dumps(dict(checks=R, passed=sum(r['ok'] for r in R), total=len(R)), indent=1) + '\n')
print(f"{sum(r['ok'] for r in R)}/{len(R)}")
