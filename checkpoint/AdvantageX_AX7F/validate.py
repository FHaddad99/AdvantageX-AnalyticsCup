"""AX7F independent validation: re-derives the selection with vectorised onset detection and checks every exported state against the source arrays. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, hashlib
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(root))
from axlib import store, prereg
import numpy as np
D = json.loads((out / 'viewer_data.json').read_text()); ok, fails = [], []
def chk(n, c): (ok if c else fails).append(n)
chk('prereg', prereg.digest(root / 'AdvantageX_AX7F/PREREG.json') == 'c02fd37660a8c8bded73390b5f93275d7c79e9a3def63d6fa3d4ea7d980ab472' == D['prereg_sha256'])
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vs')]; exec(compile(_v, 'p', 'exec'), V)
if (out / '_vs').exists() and not any((out / '_vs').iterdir()): (out / '_vs').rmdir()
st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); rim = np.asarray(V['rim'], float); ci = np.asarray(V['ci']); ids = np.asarray(V['ids'])
a = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); ep = np.einsum('ij,ij->i', a[:, 1:4], a[:, 4:])
chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st]); car = ids[np.arange(N), ci]
u, first, cnt = np.unique(chn, return_index=True, return_counts=True)
fin = {c: np.isfinite(ep[chn == c]).all() for c in u[cnt >= 25]}
pool = sorted(c for c in fin if fin[c]); chk('pool', len(pool) == D['reference']['pool'])
same = np.r_[False, (chn[1:] == chn[:-1]) & (np.diff(fr) == 5) & (car[1:] == car[:-1])]
nxt = np.r_[same[1:], False]; inpool = np.isin(chn, pool)
for name, above, kind, k, key in [('sep', X[:, 11] >= 9.0, 'Separation advantage', 3, lambda i: -X[i, 11]), ('beat', X[:, 13] <= .45, 'Defender beaten', 2, lambda i: X[i, 13])]:
    on = np.flatnonzero(inpool & same & nxt & above & np.r_[above[1:], False] & ~np.r_[False, above[:-1]])
    chk(f'{name}_candidates', len(on) == D['reference'][f'{name}_candidates'])
    got = [p['chance'] for p in D['plays'] if p['kind'] == kind]; chk(f'{name}_count', len(got) == k)
    best = {}
    for i in on:
        g = chn[i].split('-')[1]
        if chn[i] in [p['chance'] for p in D['plays'] if p['kind'] != kind and p['play'] < min(q['play'] for q in D['plays'] if q['kind'] == kind)]: continue
        if g not in best or (key(i), chn[i]) < best[g]: best[g] = (key(i), chn[i])
    chk(f'{name}_selection', sorted(got) == sorted(c for _, c in sorted(best.values())[:k]))
P = {p['play']: p for p in D['plays']}; bad = 0
for r in D['states']:
    c = P[r['play']]['chance']; ii = np.flatnonzero(chn == c); i = ii[r['i']]; f = -1.0 if rim[ii[0], 0] < 0 else 1.0
    bad += abs(r['ep'] - ep[i]) > 6e-5 or abs(r['sep'] - X[i, 11]) > .006 or abs(r['gm'] - X[i, 13]) > .006 or r['c'] != ci[i] or any(abs(r[f'x{p}'] - f * xy[i, p, 0]) > .06 or abs(r[f'y{p}'] - f * xy[i, p, 1]) > .06 for p in range(10))
chk('states_match_source', bad == 0); chk('state_count', len(D['states']) == sum(int((chn == p['chance']).sum()) for p in D['plays']))
res = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL')
(out / 'validation.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(res)
