"""Shared independent check for AX7X / AX7Y: rebuilds measures and attribution with vectorised numpy, recomputes residuals from the stored expected
predictions, player means (np.unique), clustered SEs, DerSimonian-Laird, half-split reliability with its own permutation loop, R2 and every decision."""
import sys, pathlib, json, hashlib, zipfile, collections
import numpy as np
_SC = 'HC2'
from scipy.stats import chi2
def run(stage, expected_hash, base, root, out, extra=None):
    sys.path.insert(0, str(root)); from axlib import store, prereg
    S = json.loads((out / 'summary.json').read_text()); ok, fails = [], []
    def chk(n, c): (ok if c else fails).append(n)
    chk('prereg', prereg.digest(root / f'AdvantageX_{stage}/PREREG.json') == expected_hash == S['prereg_sha256'])
    _v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
    assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
    V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vs')]; exec(compile(_v, 'p', 'exec'), V)
    if (out / '_vs').exists() and not any((out / '_vs').iterdir()): (out / '_vs').rmdir()
    st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci']); A = np.arange(N)
    a = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); ep = np.einsum('ij,ij->i', a[:, 1:4], a[:, 4:]); xr = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz')['xrest'].astype(float)
    gs = np.array([int(s[0]) for s in st]); chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st]); per = np.array([int(s[1].split('-')[2]) for s in st])
    # next state 1 s later via sorting (independent of dict lookup)
    o = np.lexsort((fr, chn, gs)); nx = np.full(N, -1)
    for j in range(len(o)):
        i = o[j]
        for k in range(j + 1, min(j + 8, len(o))):
            q = o[k]
            if chn[q] != chn[i] or gs[q] != gs[i]: break
            if fr[q] == fr[i] + 25: nx[i] = q; break
    has = nx >= 0; n1 = np.maximum(nx, 0); car = ids[A, ci]; dfd = ids[A, 5 + np.argmin(np.linalg.norm(xy[:, 5:] - xy[A, ci][:, None], axis=-1), axis=1)]; sep = X[:, 11]
    Mx = {'DEF': (has & (car[n1] == car) & np.isfinite(ep), np.where(has, sep[n1] - sep, np.nan), dfd, -1.), 'OFF': (has & np.isfinite(ep) & np.isfinite(ep[n1]), np.where(has, ep[n1] - ep, np.nan), car, 1.),
          'CAP': (np.isfinite(ep) & np.isfinite(xr), xr, car, 1.)}
    _zz = zipfile.ZipFile(base); _TRS = {}
    for _n in _zz.namelist():
        if _n.endswith('_dynamic_events.json') and not _n.startswith('__'):
            for _c in json.loads(_zz.read(_n))['chances']: _TRS[_c['id']] = (_c['transition'] is True, _c['startType'] in ('FGDRB', 'FTDRB', 'TO'))
    def _keep(ch, clock):
        t, live = _TRS[ch]
        return (not t) and not (_SC == 'HC2' and live and clock >= 18)
    _IN = np.array([_keep(c, X[i, 0]) for i, c in enumerate(chn)])
    Mx = {m: (v[0] & _IN,) + v[1:] for m, v in Mx.items()}
    for m, (k, y, who, sg) in Mx.items():
        R = S['measures'][m]; pred = np.load(out / f'expected_{m}.npy').astype(float)
        chk(f'{m}_mask', bool(np.array_equal(np.isfinite(pred), k)))
        pm = np.zeros(N)
        for g in S['games']: pm[gs == g] = y[k & (gs != g)].mean()
        r2 = 1 - np.sum((y[k] - pred[k]) ** 2) / np.sum((y[k] - pm[k]) ** 2); chk(f'{m}_r2', abs(r2 - R['heldout_r2']) < 1e-5)
        r = sg * (y - pred); kk = np.flatnonzero(k); P, inv = np.unique(who[kk], return_inverse=True)
        n = np.bincount(inv); mu = np.bincount(inv, r[kk]) / n
        # clustered SE by chance
        dev = r[kk] - mu[inv]; key = np.array([f'{p}|{c}' for p, c in zip(who[kk], chn[kk])]); uk, ki = np.unique(key, return_inverse=True)
        cs = np.bincount(ki, dev); cp = np.array([int(s.split('|')[0]) for s in uk]); _, cpi = np.unique(cp, return_inverse=True)
        C = np.bincount(cpi); ss = np.bincount(cpi, cs ** 2); se = np.sqrt(np.where(C > 1, ss / n ** 2 * C / np.maximum(C - 1, 1), np.inf))
        e = (n >= 150) & np.isfinite(se) & (se > 0); w = 1 / se[e] ** 2; mb = (w * mu[e]).sum() / w.sum(); Q = (w * (mu[e] - mb) ** 2).sum()
        H = R['heterogeneity']; chk(f'{m}_players', int(e.sum()) == H['players']); chk(f'{m}_Q', abs(Q - H['Q']) / Q < 1e-6); chk(f'{m}_Qp', abs(chi2.sf(Q, e.sum() - 1) - H['p']) < 1e-9)
        h1n = np.bincount(inv, per[kk] <= 2, minlength=len(P)); h2n = n - h1n
        h1 = np.bincount(inv, r[kk] * (per[kk] <= 2), minlength=len(P)) / np.maximum(h1n, 1); h2 = np.bincount(inv, r[kk] * (per[kk] >= 3), minlength=len(P)) / np.maximum(h2n, 1)
        sel = (h1n >= 75) & (h2n >= 75); rr = np.corrcoef(h1[sel], h2[sel])[0, 1]; Rl = R['reliability']
        chk(f'{m}_rel_players', int(sel.sum()) == Rl['players']); chk(f'{m}_rel_r', abs(rr - Rl['r']) < 1e-7); chk(f'{m}_sb', abs(2 * rr / (1 + rr) - Rl['spearman_brown']) < 1e-7)
        chk(f'{m}_publish', R['publish'] == bool(H['p'] < .05 and Rl['perm_p'] < .05 and Rl['spearman_brown'] >= .5))
        chk(f'{m}_no_individuals_unless_published', (len(S['individuals'][m]) > 0) == R['publish'])
    if extra: extra(S, chk)
    res = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL')
    (out / 'validation.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(res)
