"""AX8E independent checks. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, hashlib, math, random
base, root, out = map(pathlib.Path, sys.argv[1:])
import numpy as np
from sklearn.linear_model import LinearRegression
R = []
def chk(name, ok, detail=''): R.append(dict(check=name, ok=bool(ok), detail=str(detail)[:300])); print(('PASS' if ok else 'FAIL'), name, detail)
S = json.loads((out / 'summary.json').read_text()); U = json.loads((out / 'possessions.json').read_text())
chk('prereg hash', hashlib.sha256((root / 'AdvantageX_AX8E/PREREG.json').read_bytes()).hexdigest() == S['prereg_sha256'])
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vscratch')]; exec(compile(_v, 'p', 'exec'), V)
st = V['state']; xy = np.asarray(V['xy'], float); rim = np.asarray(V['rim'], float); ci = np.asarray(V['ci'])
xr = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz')['xrest']
byc = {}
for i, s in enumerate(st): byc.setdefault((int(s[0]), s[1]), []).append(i)
def area(P):  # shoelace on the hull by gift wrapping
    pts = sorted(map(tuple, P)); 
    def cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    h = lo[:-1] + up[:-1]; return abs(sum(h[k][0]*h[(k+1)%len(h)][1] - h[(k+1)%len(h)][0]*h[k][1] for k in range(len(h)))) / 2
random.seed(5); bad = 0
for u in random.sample(U, 40):
    L = sorted(byc[(u['game'], u['chance'])], key=lambda q: int(st[q][2])); last = int(st[L[-1]][2])
    W = [q for q in L if int(st[q][2]) <= last - 25]
    f1 = f2 = f3 = 0.0
    for q in W:
        off = [a for a in range(5) if a != ci[q]]
        f1 += sum(min(min(math.dist(xy[q, a], xy[q, b]) for b in range(5) if b != a), 25.0) for a in off) / 4
        f2 += sum(math.dist(xy[q, a], rim[q]) > 22.15 for a in off); f3 += area(xy[q, :5])
    f1, f2, f3 = f1 / len(W), f2 / len(W), f3 / len(W)
    if max(abs(f1 - u['f1']), abs(f2 - u['f2']), abs(f3 - u['f3']) / 100) > 1e-3 or abs(float(xr[L[0]]) - u['y']) > 1e-3: bad += 1
chk('spacing features and outcome recomputed (40 possessions)', bad == 0, bad)
chk('possession count', len(U) == S['n_possessions'])
starts = S['start_types']; y = np.array([u['y'] for u in U])
B = np.column_stack([[u['clock'] for u in U], [[1.0 if u['start'] == s else 0.0 for s in starts[1:]] for u in U], [u['secs'] for u in U]])
SP = np.array([[u['f1'], u['f2'], u['f3']] for u in U]); comp = ((SP - SP.mean(0)) / SP.std(0)).mean(1); cz = comp / comp.std()
b = LinearRegression().fit(np.column_stack([B, cz]), y).coef_[-1]
chk('P2 coefficient (sklearn)', abs(b - S['P2']['ep_per_sd']) < 1e-3, (b, S['P2']['ep_per_sd']))
g = np.array([u['game'] for u in U]); p0 = np.zeros(len(y)); p1 = np.zeros(len(y))
for G in sorted(set(g)):
    te = g == G; p0[te] = LinearRegression().fit(B[~te], y[~te]).predict(B[te]); p1[te] = LinearRegression().fit(np.column_stack([B, SP])[~te], y[~te]).predict(np.column_stack([B, SP])[te])
rel = ((p1 - y) ** 2).sum() / ((p0 - y) ** 2).sum() - 1
chk('P1 relative MSE (sklearn)', abs(rel - S['P1']['rel_mse']) < 2e-4, (rel, S['P1']['rel_mse']))
chk('decisions follow rules', S['P1']['kept'] == (S['P1']['ci'][1] < 0 and S['P1']['games_better'] >= 7) and S['P2']['significant'] == (S['P2']['ci'][0] > 0 or S['P2']['ci'][1] < 0) and S['display'] == (S['P1']['kept'] or S['P2']['significant']))
(out / 'validation.json').write_text(json.dumps(dict(checks=R, passed=sum(r['ok'] for r in R), total=len(R)), indent=1) + '\n')
print(f"{sum(r['ok'] for r in R)}/{len(R)}")
