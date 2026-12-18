"""AX7D independent validation: tau via the shots table sorted per possession, bin slopes with numpy polyfit, decision logic. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, zipfile, hashlib, bisect, collections
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(root))
from axlib import store, prereg
import numpy as np
S = json.loads((out / 'summary.json').read_text()); ok, fails = [], []
def chk(n, c): (ok if c else fails).append(n)
chk('prereg', prereg.digest(root / 'AdvantageX_AX7D/PREREG.json') == '2cdd13c0f7c6cee3ae1d653a39ecee97c6db957f8cb4df1f1d88a35559c02cfb' == S['prereg_sha256'])
z = zipfile.ZipFile(base); SH = collections.defaultdict(list); CP = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        d = json.loads(z.read(n)); CP.update({c['id']: c['possessionId'] for c in d['chances']})
        for s in d['shots']: SH[s['possessionId']].append(s['startFrame'])
for k in SH: SH[k].sort()
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vs')]; exec(compile(_v, 'p', 'exec'), V)
if (out / '_vs').exists() and not any((out / '_vs').iterdir()): (out / '_vs').rmdir()
st = V['state']; tau = []
for s in st:
    L = SH[CP[str(s[1])]]; i = bisect.bisect_left(L, int(s[2])); tau.append((L[i] - int(s[2])) / 25 if i < len(L) else np.nan)
tau = np.array(tau); ns = np.isnan(tau)
chk('with_later_shot', int((~ns).sum()) == S['states']['with_later_shot']); chk('tau_median', abs(np.median(tau[~ns]) - S['states']['tau_median']) < 1e-9)
a = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); ep = np.einsum('ij,ij->i', a[:, 1:4], a[:, 4:]); xr = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz')['xrest'].astype(float)
masks = [(~ns) & (tau >= lo) & (tau < hi) for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 8), (8, np.inf)]] + [ns]
for m, d in zip(masks, S['descriptive']):
    chk(f'n_{d["bin"]}', int(m.sum()) == d['n']); chk(f'slope_{d["bin"]}', abs(np.polyfit(ep[m], xr[m], 1)[0] - d['slope']) < 1e-6)
H = S['validation']['held']['C1_vs_C0']; F = S['validation']['forward']['C1_vs_C0']
chk('games_better', H['games_better'] == sum(r['C1'] < r['C0'] for r in S['validation']['held']['per_game']))
chk('decision', S['decay_supported'] == bool(H['games_better'] >= 7 and H['ci95'][1] < 0 and F['delta'] < 0))
chk('half_life', abs(S['full_fit']['half_life_s'] - np.log(2) * S['full_fit']['h']) < 1e-12)
res = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL')
(out / 'validation.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(res)
