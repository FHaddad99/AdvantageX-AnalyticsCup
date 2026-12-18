"""Viewer layer from AX7Y: for the 8 AX7F possessions, the league-expected separation 1 s ahead (DEF expected model with defender reaction)
and per-play over/under-expectation scores for DEF and OFF (measures with held-out R2 > 0). Usage: python viewer_layer.py MASTER ROOT OUT (OUT holds AX7Y outputs)"""
import sys, pathlib, json, hashlib
base, root, out = map(pathlib.Path, sys.argv[1:4])
import numpy as np
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vs')]; exec(compile(_v, 'p', 'exec'), V)
if (out / '_vs').exists() and not any((out / '_vs').iterdir()): (out / '_vs').rmdir()
st = V['state']; X = np.asarray(V['X'], float); chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st])
S = json.loads((out / 'summary.json').read_text()); PS = json.loads((out / 'play_scores.json').read_text()); D = json.loads((root / 'AdvantageX_AX7F/viewer_data.json').read_text())
pd_ = np.load(out / 'expected_DEF.npy').astype(float); show = [m for m in ('DEF', 'OFF') if S['measures'][m]['heldout_r2'] > 0]
rows, plays = [], []
for p in D['plays']:
    ii = np.flatnonzero(chn == p['chance']); f0 = fr[ii[0]]; byf = {fr[i]: i for i in ii}
    for a, i in enumerate(ii):
        j = byf.get(fr[i] - 25)
        rows.append(dict(play=p['play'], i=a, exp_sep=round(float(X[j, 11] + pd_[j]), 2) if j is not None and np.isfinite(pd_[j]) else None))
    e = {}
    for m in show:
        if p['chance'] in PS[m]:
            v = PS[m][p['chance']]; allv = np.array(list(PS[m].values())); e[f'{m.lower()}_vs_expected'] = round(v, 4); e[f'{m.lower()}_pct'] = round(float(100 * (allv < v).mean()))
    plays.append(dict(play=p['play'], **e))
(out / 'viewer_layer.json').write_text(json.dumps(dict(states=rows, plays=plays, shown=show), sort_keys=True, indent=1) + '\n')
print(plays)
