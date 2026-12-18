"""AX7A independent validation. Recomputes labels, bins, fits and rule with different code paths (scipy optimiser, per-state data).
Usage: python validate.py MASTER ROOT OUT(with summary.json)"""
import sys, pathlib, json, zipfile, hashlib
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(root))
from axlib import store, prereg
import numpy as np
from scipy.optimize import minimize
S = json.loads((out / 'summary.json').read_text()); P = S['analyses']['primary']; ok = []; fails = []
def chk(name, cond):
    (ok if cond else fails).append(name)
chk('prereg_sha', prereg.digest(root / 'AdvantageX_AX7A/PREREG.json') == '3299dcfd34ee9cc4d8956bff050fd586cb51a49c696bc706034de5824f326783' == S['prereg_sha256'])
# labels straight from the raw events, keyed by game/chance from the AX6F state index (read through the stored prediction rows)
z = zipfile.ZipFile(base); pts = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        for c in json.loads(z.read(n))['chances']: pts[str(c['id'])] = c['ptsScored']
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vscratch')]; exec(compile(_v, 'p', 'exec'), V)
sc = out / '_vscratch'
if sc.exists() and not any(sc.iterdir()): sc.rmdir()
st = V['state']; g = np.array([int(s[0]) for s in st]); y = np.array([pts[str(s[1])] == 0 for s in st], float)
a = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); a = np.einsum('ij,ij->i', a[:, 1:4], a[:, 4:])
chk('states', len(y) == P['states'] == 55013); chk('base_rate', abs(y.mean() - P['base_stop_rate']) < 1e-12)
# empirical bins: rank-based reconstruction
e = np.quantile(a, np.linspace(0, 1, 201)); b = np.clip(np.searchsorted(e, a, 'right') - 1, 0, 199)
emp = np.array(P['empirical_bins']); nb = np.bincount(b, minlength=200); sb = np.bincount(b, y, 200); xb = np.bincount(b, a, 200) / nb
chk('bins_n', np.array_equal(nb, emp[:, 2])); chk('bins_rate', np.allclose(sb / nb, emp[:, 1], atol=1e-12)); chk('bins_x', np.allclose(xb, emp[:, 0], atol=1e-12))
# M1 at reported knots: refit with BFGS on the cell likelihood and compare NLL
def nll(beta, X, n, s):
    eta = X @ beta; return float((n * np.logaddexp(0, eta) - s * eta).sum())
def H(x, k1, k2): return np.column_stack([np.ones_like(x), x, np.maximum(0, x - k1), np.maximum(0, x - k2)])
M = P['M1']; r = minimize(nll, np.zeros(4), (H(xb, M['k1'], M['k2']), nb, sb), method='BFGS', options=dict(gtol=1e-9))
chk('m1_nll', abs(r.fun - M['nll']) < 1e-4 * abs(M['nll'])); chk('m1_beta', np.allclose(r.x, M['beta'], atol=1e-3))
# independent grid search for the best knot pair (coarse check that the reported pair is optimal on the preregistered grid)
pct = np.arange(5, 95.01, 2.5); kg = e[np.round(pct / 100 * 200).astype(int)]; best = (np.inf, None)
for i in range(len(pct)):
    for j in range(len(pct)):
        if pct[j] - pct[i] < 10: continue
        f = minimize(nll, np.zeros(4), (H(xb, kg[i], kg[j]), nb, sb), method='BFGS').fun
        if f < best[0] - 1e-6: best = (f, (kg[i], kg[j]))
chk('knot_optimum', abs(best[0] - M['nll']) < 1e-3 * abs(M['nll']) + 1e-6)
# LOGO linear model log loss recomputed per state, compared with the summary
for pg in P['validation']['per_game']:
    tr = g != pg['game']; te = ~tr
    Xb = np.column_stack([np.ones(200), xb]); ntr = np.bincount(b[tr], minlength=200); s_tr = np.bincount(b[tr], y[tr], 200); xtr = np.bincount(b[tr], a[tr], 200)
    keep = ntr > 0; xtr = xtr[keep] / ntr[keep]
    f = minimize(nll, np.zeros(2), (np.column_stack([np.ones(keep.sum()), xtr]), ntr[keep], s_tr[keep]), method='BFGS', options=dict(gtol=1e-10)).x
    nte = np.bincount(b[te], minlength=200); ste = np.bincount(b[te], y[te], 200); xte = np.bincount(b[te], a[te], 200); k2 = nte > 0
    L0 = nll(f, np.column_stack([np.ones(k2.sum()), xte[k2] / nte[k2]]), nte[k2], ste[k2]) / te.sum()
    chk(f'logo_L0_{pg["game"]}', abs(L0 - pg['L0']) < 1e-5 and pg['n'] == te.sum())
# rule recomputed from the reported intervals
Vv = P['validation']; kb = P['knot_bootstrap']; sl = P['slopes']
rule = dict(i_beats_linear=Vv['M1_vs_M0']['ci95'][1] < 0, ii_not_worse_than_smooth=Vv['M1_vs_M2']['ci95'][1] < .001, iii_knots_separate=kb['k1_ci95'][1] < kb['k2_ci95'][0],
            iv_shape=sl[1] < sl[0] and sl[1] < sl[2], forward_same_sign=S['analyses']['S3_forward']['validation']['M1_vs_M0']['delta'] < 0)
rule['supported'] = all(rule.values()); chk('rule', rule == S['rule']); chk('slopes', np.allclose(sl, [M['beta'][1], M['beta'][1] + M['beta'][2], sum(M['beta'][1:])]))
chk('boot_draws', kb['draws'] == 2000)
res = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL')
(out / 'validation.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(res)
