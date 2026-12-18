"""AX8D independent checks. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, zipfile, hashlib, math, random
base, root, out = map(pathlib.Path, sys.argv[1:])
import numpy as np
from sklearn.linear_model import LinearRegression
R = []
def chk(name, ok, detail=''): R.append(dict(check=name, ok=bool(ok), detail=str(detail)[:300])); print(('PASS' if ok else 'FAIL'), name, detail)
S = json.loads((out / 'summary.json').read_text()); SC = json.loads((out / 'screens.json').read_text())
chk('prereg hash', hashlib.sha256((root / 'AdvantageX_AX8D/PREREG.json').read_bytes()).hexdigest() == S['prereg_sha256'] == '60f4792f5ae1a034241857578b3eb2db397f9e909ed68b375b216a34a7feff17')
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
chk('part A unit count', len(rows) == S['part_A']['n_units'], (len(rows), S['part_A']['n_units']))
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
rel = e2 / e1 - 1; chk('M2_move relative MSE (sklearn, unstandardised)', abs(rel - S['part_A']['tests']['M2_move']['rel_mse']) < 2e-4, (rel, S['part_A']['tests']['M2_move']['rel_mse']))
pg = [((held(F2) - y)[g == G] ** 2).mean() < ((held(F1) - y)[g == G] ** 2).mean() for G in sorted(set(g))]
chk('M2_move games better', sum(pg) == S['part_A']['tests']['M2_move']['games_better'], sum(pg))
chk('keep decisions follow rule', all(t['kept'] == (t['ci'][1] < 0 and t['games_better'] >= 7) for t in list(S['part_A']['tests'].values()) + [S['part_B']['H_S1'], S['part_B']['H_S2']]))
# part B: events re-read independently
z = zipfile.ZipFile(base); n = 0; byid = {}
for nm in z.namelist():
    if nm.endswith('_dynamic_events.json') and not nm.startswith('__'):
        d = json.loads(z.read(nm))
        for k in ('picks', 'off_ball_screens', 'handoffs'):
            for e in d.get(k, []): n += 1; byid[e['id']] = (k, e)
chk('screen events total', n == S['part_B']['n_events_total'], n)
chk('used + dropped = total', S['part_B']['n_used'] + sum(S['part_B']['dropped'].values()) == n)
random.seed(8); sm = random.sample(SC, 60); bad = 0
for r in sm:
    k, e = byid[r['id']]
    gm = int(e['gameId']); cands = [i for (G, c, f), i in idx.items() if G == gm and c == e['chanceId']]
    i = min(cands, key=lambda q: abs(int(st[q][2]) - e['frame']))
    o = [V['can'](p) for p in []]
    ul = list(ids[i, :5]); u = ul.index(r['user'])
    j = next(idx[(gm, e['chanceId'], int(st[i][2]) + 50 + d)] for d in (0, -5, 5, -1, 1, -2, 2, -3, 3, -4, 4) if (gm, e['chanceId'], int(st[i][2]) + 50 + d) in idx)
    if abs((own(j, u) - own(i, u)) - r['gain']) > 1e-3: bad += 1
chk('space gain recomputed (60 events)', bad == 0, bad)
eff = np.array([r['eff'] for r in SC]); chk('effectiveness = gain - expected', max(abs(r['gain'] - r['expected_gain'] - r['eff']) for r in SC) < 1e-3)
chk('contact distances plausible', all(0 <= r['contact'] < 60 for r in SC))
# viewer VA: recompute one play by loops from M2 coefficients
VA = json.loads((out / 'va_viewer.json').read_text()); VD = json.loads((root / 'AdvantageX_AX8B/viewer_data.json').read_text())
C = S['part_A']['coefficients_M2_move']; order = ['own_space', 'toward_rim', 'space_beyond_arc', 'spacing', 'beyond_arc']
p0 = VD['plays'][3]['play']; Rr = sorted([r for r in VD['states'] if r['play'] == p0], key=lambda r: r['i'])
def sv(r, a):
    x, yy = r[f'x{a}'], r[f'y{a}']; d = min(math.hypot(x - r[f'x{q}'], yy - r[f'y{q}']) for q in range(5, 10)); dr = math.hypot(x - 41.75, yy)
    t = min(min(math.hypot(x - r[f'x{q}'], yy - r[f'y{q}']) for q in range(5) if q != a), 25.0)
    return [d, -dr, d if dr > 22.15 else 0.0, t, 1.0 if dr > 22.15 else 0.0]
step = [[0.0] * 5]
for k in range(1, len(Rr)):
    step.append([sum((C['handler' if q == Rr[k - 1]['h'] else 'off_ball'][order[m]]) * (sv(Rr[k], q)[m] - sv(Rr[k - 1], q)[m]) for m in range(5)) for q in range(5)])
mine = [[sum(step[t][q] for t in range(max(1, k - 4), k + 1)) if k else 0.0 for q in range(5)] for k in range(len(Rr))]
theirs = [[r[f'v{q}'] for q in range(5)] for r in sorted([r for r in VA['rows'] if r['play'] == p0], key=lambda r: r['i'])]
chk('viewer value added recomputed (one play)', len(mine) == len(theirs) and max(abs(a - b) for x, w in zip(mine, theirs) for a, b in zip(x, w)) < 2e-4)
chk('viewer model matches keep decision', VA['model'] == ('M2_move' if S['part_A']['spacing_move_kept'] else 'M1'))
(out / 'validation.json').write_text(json.dumps(dict(checks=R, passed=sum(r['ok'] for r in R), total=len(R)), indent=1) + '\n')
print(f"{sum(r['ok'] for r in R)}/{len(R)}")
