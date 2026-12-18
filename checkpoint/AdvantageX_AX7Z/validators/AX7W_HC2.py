"""AX7W independent validation: rebuilds primary/secondary pairs with its own loops, refits with np.linalg.lstsq,
recomputes the leave-one-game-out transition offsets and every decision. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, zipfile, hashlib, collections
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(root))
from axlib import store, prereg
import numpy as np
_SC = 'HC2'
_zz = zipfile.ZipFile(base); _TRS = {}
for _n in _zz.namelist():
    if _n.endswith('_dynamic_events.json') and not _n.startswith('__'):
        for _c in json.loads(_zz.read(_n))['chances']: _TRS[_c['id']] = (_c['transition'] is True, _c['startType'] in ('FGDRB', 'FTDRB', 'TO'))
def _keep(ch, clock):
    t, live = _TRS[ch]
    return (not t) and not (_SC == 'HC2' and live and clock >= 18)
S = json.loads((out / 'summary.json').read_text()); ok, fails = [], []
def chk(n, c): (ok if c else fails).append(n)
chk('prereg', prereg.digest(root / 'AdvantageX_AX7W/PREREG.json') == 'f3038748feb103b7509390a147148917574453f86ba9dda94674115d4f7ede19' == S['prereg_sha256'])
_q = (root / 'AdvantageX_AX6Q/build.py').read_text(); _q = _q[:_q.index('def analysis(job):')]
assert hashlib.sha256(_q.encode()).hexdigest() == '8b038c6e6bff5ddfe3d605cac6f72f1f01bfa20d8c51bd53c3c008b1eca6aadd'
Q = {'__name__': 'q'}; sys.argv = ['q', str(base), str(root), str(out / '_vs')]; exec(compile(_q, 'q', 'exec'), Q)
if (out / '_vs').exists() and not any((out / '_vs').iterdir()): (out / '_vs').rmdir()
V = Q['V']; st = V['state']; X = np.asarray(V['X'], float); y = np.asarray(V['y'], float); pos = Q['pos']; CI = Q['chance_info']
xr = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz')['xrest'].astype(float)
order = {'picks': 0, 'handoffs': 1}
for kind, trig in [('forward', 'O0'), ('held', 'A')]:
    a = store.prediction(root, 'AdvantageX_AX6M', kind, 'HLGS'); ep = np.einsum('ij,ij->i', a[:, 1:4], a[:, 4:])
    chk(f'ep_{kind}', np.allclose(ep, Q['EPS'][kind], equal_nan=True))
    by = collections.defaultdict(list)
    for q in Q['TRIG'][trig]: by[q['chance']].append(q)
    for W in (25, 50):
        R = []
        for ch, qs in sorted(by.items()):
            qs = sorted(qs, key=lambda q: (q['frame'], Q['FORD'][q['family']], q['target'], q['screener'])); g = qs[0]['game']
            pr = [q for q in qs if (g, ch, q['frame']) in pos and np.isfinite(ep[pos[g, ch, q['frame']]])]
            if not pr: continue
            if not _keep(ch, X[pos[g, ch, pr[0]['frame']], 0]): continue
            p = pr[0]; f0 = p['frame']; iW = pos.get((g, ch, f0 + W))
            if iW is None or np.isnan(ep[iW]): continue
            dep = ep[iW] - ep[pos[g, ch, f0]]
            idx = [pos[g, ch, f] for f in range(f0, f0 + W + 1, 5) if (g, ch, f) in pos]
            geo = bool(np.all(X[idx, 11] < 9.0) and np.all(X[idx, 13] > .45))
            for q in qs:
                if q['frame'] < f0 + W or q['frame'] > f0 + W + 75 or (q['family'] == p['family'] and q['target'] == p['target'] and q['screener'] == p['screener']): continue
                s0, s1 = pos.get((g, ch, q['frame'])), pos.get((g, ch, q['frame'] + 50))
                if s0 is None or s1 is None or np.isnan(ep[s0]) or np.isnan(ep[s1]): continue
                R.append((g, dep <= 0, geo, ep[s1] - ep[s0], xr[s0], X[s0, 0], (q['frame'] - CI[ch]['start']) / 25, q['family'] == 'picks', q['family'] == 'handoffs', ep[s0]))
        R = np.array(R, float)
        chk(f'pairs_{kind}_{W}', len(R) == S['rows'][f'{kind}|W{W // 25}s']['pairs'])
        for si, s in [(1, 'S_EP'), (2, 'S_GEO')]:
            for oi, o in [(3, 'O1'), (4, 'O2')]:
                A = np.column_stack([np.ones(len(R)), R[:, si], R[:, 5], R[:, 6], R[:, 7], R[:, 8], R[:, 9]])
                b = np.linalg.lstsq(A, R[:, oi], rcond=None)[0][1]; c = S['cells'][f'{kind}|W{W // 25}s|{s}|{o}']
                chk(f'est_{kind}_{W}_{s}_{o}', abs(b - c['estimate']) < 1e-9); chk(f'stf_{kind}_{W}_{s}', int(R[:, si].sum()) == c['stifled_n'])
                chk(f'mde_{kind}_{W}_{s}_{o}', abs(c['mde'] - 2.8 * c['se']) < 1e-12)
C = S['cells']; P = {s: (C[f'held|W1s|{s}|O1'], C[f'forward|W1s|{s}|O1']) for s in ('S_EP', 'S_GEO')}
sup = all(h['ci95'][1] < 0 and f['estimate'] < 0 for h, f in P.values()); ab = all(h['ci95'][0] <= 0 <= h['ci95'][1] and h['mde'] <= .05 for h, f in P.values())
chk('decision', S['decision'] == ('supported' if sup else 'absent' if ab else 'inconclusive'))
# transition offsets
z = zipfile.ZipFile(base); TR = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'): TR.update({c['id']: c['transition'] for c in json.loads(z.read(n))['chances']})
tr = np.array([bool(TR[s[1]]) for s in st]); gs = np.array([int(s[0]) for s in st]); ep = Q['EPS']['held']; okm = tr & np.isfinite(ep) & np.isfinite(y)
for p in S['transition']['per_game']:
    m = okm & (gs == p['game']); o = okm & (gs != p['game']); off = np.mean(y[o] - ep[o])
    chk(f'offset_{p["game"]}', abs(off - p['offset']) < 1e-12); chk(f'mse_after_{p["game"]}', abs(np.mean((y[m] - ep[m] - off) ** 2) - p['mse_after']) < 1e-12)
T = S['transition']; chk('bias_before', abs(np.mean(y[okm] - ep[okm]) - T['bias_before']) < 1e-12)
chk('fixed', T['fixed'] == bool(-.02 <= T['bias_after_ci95'][0] and T['bias_after_ci95'][1] <= .02 and T['games_better'] >= 7))
res = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL')
(out / 'validation.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(res)
