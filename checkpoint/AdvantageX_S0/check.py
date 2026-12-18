"""S0 acceptance: the fast workflow reproduces AX6M exactly.

Refits the AX6M base models HLG and HLGS on every held-out and forward fold with axlib.par.pmap
(parallel forked workers, one BLAS thread each), then checks every prediction against the stored
AX6M predictions loaded through axlib.store (manifest-authenticated). Also times a serial run of the
same fits and a tier-1 screen of HLGS vs HLG. Usage: python check.py MASTER ROOT OUT
"""
import sys, pathlib, hashlib, time, json, os
base, root, OUT = map(pathlib.Path, sys.argv[1:]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, par, tiers
store.authenticated(root, 'AdvantageX_AX6M/build.py')
_p = (root / 'AdvantageX_AX6M/build.py').read_text().split('\npools={k:', 1)[0]
assert hashlib.sha256(_p.encode()).hexdigest() == '459edfe16fdd9d995007b9faff92a1f30b163800a138bfd76557c27a673a3ac6'
sys.argv = ['AX6M', str(base), str(root), str(OUT / '_scratch')]
T0 = time.time(); exec(compile(_p, 'AX6M_authenticated_prefix', 'exec')); t_features = time.time() - T0

jobs = []
for h in games:
    for kind, tr in [('held', gs != h), ('forward', np.isin(gs, [g for g in games if dates[g] < dates[h]]))]:
        if kind == 'forward' and len(set(gs[tr])) < 3: continue
        for fam in ['HLG', 'HLGS']: jobs.append((h, kind, fam))

def one(job):
    h, kind, fam = job
    tr = gs != h if kind == 'held' else np.isin(gs, [g for g in games if dates[g] < dates[h]])
    te = gs == h; s, vc, vj, q = fit(tr, te, FEATS[fam])
    return bundle(hprob(s, vc), q)

def run(jobs_n):
    t = time.time(); r = par.pmap(one, jobs, jobs=jobs_n); return r, time.time() - t

res_par, t_par = run(None)
res_ser, t_ser = run(1)
assert all(np.array_equal(a, b) for a, b in zip(res_par, res_ser)), 'parallel != serial'
pools = {k: {m: np.full((N, 7), np.nan) for m in ['HLG', 'HLGS']} for k in ['held', 'forward']}
for (h, kind, fam), a in zip(jobs, res_par): pools[kind][fam][gs == h] = a
exact = {}
for kind in pools:
    for fam in pools[kind]:
        ref = store.prediction(root, 'AdvantageX_AX6M', kind, fam)
        exact[f'{kind}/{fam}'] = bool(np.array_equal(np.nan_to_num(pools[kind][fam], nan=-9), np.nan_to_num(ref, nan=-9)))
ep = lambda a: (a[:, 1:4] * a[:, 4:]).sum(1)
d = (ep(pools['held']['HLGS']) - y) ** 2 - (ep(pools['held']['HLG']) - y) ** 2
scr = tiers.screen(d, gs, np.ones(N, bool))
res = dict(status='PASS' if all(exact.values()) else 'FAIL', fits=len(jobs), workers=par.workers(), exact_vs_AX6M=exact,
           parallel_equals_serial=True, seconds=dict(features=round(t_features, 1), fits_parallel=round(t_par, 1), fits_serial=round(t_ser, 1)),
           speedup=round(t_ser / t_par, 2), tier1_screen_HLGS_vs_HLG=scr)
(OUT / 'acceptance.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(json.dumps(res, indent=1))
import shutil; shutil.rmtree(OUT / '_scratch', ignore_errors=True)
if res['status'] != 'PASS': sys.exit(1)
