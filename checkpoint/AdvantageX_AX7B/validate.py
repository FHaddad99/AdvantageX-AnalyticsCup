"""AX7B independent validation: labels from the possessions table, B0/B1 refit with sklearn, decision logic. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, zipfile, hashlib, collections
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(root))
from axlib import store, prereg
import numpy as np
from sklearn.linear_model import LogisticRegression
S = json.loads((out / 'summary.json').read_text()); ok, fails = [], []
def chk(n, c): (ok if c else fails).append(n)
chk('prereg', prereg.digest(root / 'AdvantageX_AX7B/PREREG.json') == 'a2a837e4d5747820645729e07e96ba4fbe59c0215c391e606eb059bb7d0f2f0e' == S['prereg_sha256'])
z = zipfile.ZipFile(base); rem = {}; chpts = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        d = json.loads(z.read(n)); P = {str(p['id']): p['ptsScored'] for p in d['possessions']}; seen = collections.defaultdict(int)
        for c in sorted(d['chances'], key=lambda c: c['startFrame']):   # points still to come = possession total minus points already scored
            k = str(c['possessionId']); rem[str(c['id'])] = P[k] - seen[k]; seen[k] += c['ptsScored']; chpts[str(c['id'])] = c['ptsScored']
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vs')]; exec(compile(_v, 'p', 'exec'), V)
if (out / '_vs').exists() and not any((out / '_vs').iterdir()): (out / '_vs').rmdir()
st = V['state']; g = np.array([int(s[0]) for s in st]); y = np.array([rem[str(s[1])] > 0 for s in st], int); yc = np.array([chpts[str(s[1])] == 0 for s in st])
L = S['label_audit']; chk('stop_rate', abs((1 - y.mean()) - L['stop_possession']) < 1e-12); chk('relabelled', int((yc & (y == 1)).sum()) == L['relabelled'])
a = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); ep = np.einsum('ij,ij->i', a[:, 1:4], a[:, 4:])
H = {r['game']: r for r in S['partA']['held']['per_game']}
for gm in sorted(set(g.tolist())):
    tr, te = g != gm, g == gm
    m = LogisticRegression(C=1e12, tol=1e-12, max_iter=10000).fit(ep[tr, None], y[tr]); p = np.clip(m.predict_proba(ep[te, None])[:, 1], 1e-12, 1 - 1e-12)
    L1 = float(-(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)).mean()); p0 = y[tr].mean(); L0 = float(-(y[te] * np.log(p0) + (1 - y[te]) * np.log(1 - p0)).mean())
    chk(f'B1_{gm}', abs(L1 - H[gm]['B1']) < 2e-6); chk(f'B0_{gm}', abs(L0 - H[gm]['B0']) < 1e-9)
A = S['partA']; t1 = A['held']['B2_vs_B1']['games_better'] >= 7
prom = t1 and A['held']['B2_vs_B1']['ci95'][1] < 0 and A['forward']['B2_vs_B1']['delta'] < 0 and 0.8 <= A['held']['calibration_slope'] <= 1.2
chk('partA_decision', A['decision'] == dict(tier1=t1, promoted=prom, curve_model='B2' if prom else 'B1'))
for k, R in S['partB'].items():
    t = dict(i=R['held']['M1_vs_M0']['ci95'][1] < 0, ii=R['held']['M1_vs_M2']['ci95'][1] < .001, iv=R['slopes'][1] < R['slopes'][0] and R['slopes'][1] < R['slopes'][2]); t['pass'] = all(t.values())
    chk(f'{k}_tier1', t == R['tier1']); chk(f'{k}_supported', R['supported'] == (t['pass'] and R.get('tier2', {}).get('iii', False) and R.get('tier2', {}).get('forward_ok', False)))
    chk(f'{k}_states', R['states'] == len(st))
chk('decision', S['decision']['any_threshold'] == any(v['supported'] for v in S['partB'].values()))
res = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL')
(out / 'validation.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(res)
