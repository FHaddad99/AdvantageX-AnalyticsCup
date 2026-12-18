"""AX8C independent validation. Usage: python validate.py MASTER ROOT OUTDIR"""
import sys, pathlib, json, hashlib
import numpy as np
from sklearn.linear_model import LinearRegression
base, root, out = map(pathlib.Path, sys.argv[1:]); sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'AdvantageX_AX7Z'))
from axlib import store
import scope
S = json.loads((out / 'summary.json').read_text()); VA = json.loads((out / 'va_viewer.json').read_text()); R = []
def chk(n, ok, info=''): R.append(dict(check=n, ok=bool(ok), info=str(info)))
chk('prereg hash', hashlib.sha256((pathlib.Path(__file__).resolve().parent / 'PREREG.json').read_bytes()).hexdigest() == S['prereg_sha256'] == '9e4abaefe03fdabcb17fbca75dfa1db766f44a945a4f7a905f6ab6553beee30d')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), '/tmp/_ax8c_val_scratch']
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); ci = np.asarray(V['ci']); rim = np.asarray(V['rim'], float)
EP = (lambda a: (a[:, 1:4] * a[:, 4:]).sum(1))(store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'))
look = {}
for i, s in enumerate(st): look[(s[0], s[1], int(s[2]))] = i
I, J = [], []
for i, s in enumerate(st):
    j = look.get((s[0], s[1], int(s[2]) + 25))
    if j is not None and scope.keep(base, 'HC', s[1], X[i, 0]) and np.isfinite(EP[i]) and np.isfinite(EP[j]): I.append(i); J.append(j)
I, J = np.array(I), np.array(J); chk('units', len(I) == S['n_units'], len(I))
def feats(k):
    out_ = np.zeros((len(k), 5, 3))
    for q in range(5):
        dd = np.min([np.hypot(*(xy[k, q] - xy[k, 5 + d]).T) for d in range(5)], 0); dr = np.hypot(*(xy[k, q] - rim[k]).T)
        out_[:, q] = np.column_stack([dd, -dr, dd * (dr > 22.15)])
    return out_
d = feats(J) - feats(I); H = np.eye(5, dtype=bool)[ci[I]]
MV = np.column_stack([(d * H[..., None]).sum(1), (d * ~H[..., None]).sum(1)]); y = EP[J] - EP[I]; g = np.array([int(st[i][0]) for i in I])
B = np.column_stack([X[I], EP[I]]); out_mse = {}
for name, A in (('M0', B), ('M1', np.column_stack([B, MV])), ('M1_off', np.column_stack([B, MV[:, 3:]]))):
    p = np.empty(len(y))
    for gg in sorted(set(g)):
        te = g == gg; p[te] = LinearRegression().fit(A[~te], y[~te]).predict(A[te])
    out_mse[name] = ((p - y) ** 2).sum()
for m in ('M1', 'M1_off'):
    chk(f'{m} held-out MSE change recomputed', abs(out_mse[m] / out_mse['M0'] - 1 - S['tests'][m]['rel_mse']) < 1e-6, out_mse[m] / out_mse['M0'] - 1)
chk('keep decision follows the rule', S['movement_kept'] == (S['tests']['M1']['ci'][1] < 0 and S['tests']['M1']['games_better'] >= 7))
c = LinearRegression().fit(np.column_stack([B, MV]), y).coef_[-6:]
mine = [S['coefficients']['handler'][k] for k in ('own_space', 'toward_rim', 'space_beyond_arc')] + [S['coefficients']['off_ball'][k] for k in ('own_space', 'toward_rim', 'space_beyond_arc')]
chk('coefficients recomputed', np.allclose(c, mine, rtol=1e-6, atol=1e-9), np.round(c, 5).tolist())
# viewer values recomputed and telescoping
VD = json.loads((root / 'AdvantageX_AX8B/viewer_data.json').read_text()); rows = {}
for r in VD['states']: rows.setdefault(r['play'], []).append(r)
got = {(r['play'], r['i']): r for r in VA['rows']}; bad = 0; n = 0
for p, Rr in rows.items():
    Rr.sort(key=lambda r: r['i']); prev = None; steps = []
    for r in Rr:
        P = np.array([[r[f'x{q}'], r[f'y{q}']] for q in range(10)])
        dd = np.array([min(np.hypot(*(P[q] - P[5 + k])) for k in range(5)) for q in range(5)]); dr = np.hypot(*(P[:5] - [41.75, 0]).T)
        s = np.column_stack([dd, -dr, dd * (dr > 22.15)])
        stp = np.zeros(5)
        if prev is not None:
            for q in range(5): stp[q] = (s[q] - prev[0][q]) @ (np.array(mine[:3]) if q == prev[1] else np.array(mine[3:]))
        steps.append(stp); cum = np.sum(steps[-5:], 0) if len(steps) > 1 else np.zeros(5)
        prev = (s, r['h']); n += 1
        bad += int(any(abs(cum[q] - got[(p, r['i'])][f'v{q}']) > 6e-4 for q in range(5)))
chk('viewer value added recomputed', bad == 0, f'{bad} of {n}')
chk('viewer rows complete', len(VA['rows']) == len(VD['states']))
n_ok = sum(r['ok'] for r in R); (out / 'validation.json').write_text(json.dumps(dict(passed=n_ok, total=len(R), checks=R), indent=1) + '\n')
for r in R:
    if not r['ok']: print('FAIL', r)
print(f'{n_ok}/{len(R)} checks pass')
