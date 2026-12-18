"""AX7E independent validation: onsets re-detected with vectorised masks, curve and T50 recomputed, help share and decision. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, hashlib
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(root))
from axlib import prereg
import numpy as np
S = json.loads((out / 'summary.json').read_text())['results']; ok, fails = [], []
def chk(n, c): (ok if c else fails).append(n)
chk('prereg', prereg.digest(root / 'AdvantageX_AX7E/PREREG.json') == 'b81366a63c026dbcfc906db7536e3dc4b6696dc0bb8ab9a2f3c7eafc219ff07f' == json.loads((out / 'summary.json').read_text())['prereg_sha256'])
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vs')]; exec(compile(_v, 'p', 'exec'), V)
if (out / '_vs').exists() and not any((out / '_vs').iterdir()): (out / '_vs').rmdir()
st = V['state']; N = len(st); X = np.asarray(V['X'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci']); xy = np.asarray(V['xy'], float)
chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st]); car = ids[np.arange(N), ci]
ok_step = np.r_[(chn[1:] == chn[:-1]) & (np.diff(fr) == 5) & (car[1:] == car[:-1]), False]
for k, col, high in [('SEP', 11, True), ('BEAT', 13, False)]:
    v = X[:, col]; q = np.quantile(v, [.1, .5, .9]); adv = v >= q[2] if high else v <= q[0]
    on = np.zeros(N, bool); on[1:-1] = ok_step[:-2] & ok_step[1:-1] & adv[1:-1] & adv[2:] & ~adv[:-2]
    starts = np.where(on)[0] + 1; chk(f'{k}_episodes', len(starts) == S[k]['episodes'])
    ex = np.full((len(starts), 26), np.nan)
    for i, s0 in enumerate(starts):
        j = s0; l = 0
        while True:
            ex[i, l] = (v[j] - q[1]) * (1 if high else -1)
            if l == 25 or not ok_step[j]: break
            j += 1; l += 1
    m = np.nanmean(ex, 0); R = m / m[0]; chk(f'{k}_R', np.allclose(R, S[k]['R'], atol=1e-9))
    t = np.where(R <= .5)[0]; chk(f'{k}_T50', abs(t[0] * .2 - S[k]['T50_s']) < 1e-9)
    chk(f'{k}_running', np.allclose(np.isfinite(ex).mean(0), S[k]['running_share'], atol=1e-12))
    if k == 'SEP':
        E1 = [s0 for i, s0 in enumerate(starts) if np.isfinite(ex[i, 5])]
        d = lambda r: np.linalg.norm(xy[r, 5:, :] - xy[r, ci[r]][None, :], axis=1)
        h = np.mean([np.argmin(d(s0)) != np.argmin(d(s0 + 5)) for s0 in E1]); chk('help_share', abs(h - S['SEP_1s']['help_share']) < 1e-12); chk('n1s', len(E1) == S['SEP_1s']['episodes_running_1s'])
T = S['SEP_1s']['defender_test']; chk('defender_rule', (T['perm_p'] < .05) == (len(S['SEP_1s']['defender_ranges']) > 0) or T['perm_p'] >= .05)
res = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL')
(out / 'validation.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(res)
