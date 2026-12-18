"""AX7C independent validation: target rebuilt by a different join (chance order within possession via the shots/free_throws possessionId), R1 refit with sklearn, decisions. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, zipfile, hashlib, collections
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(root))
from axlib import store, prereg
import numpy as np
from sklearn.linear_model import LinearRegression
S = json.loads((out / 'summary.json').read_text()); D = np.load(out / 'curve_predictions.npz'); ok, fails = [], []
def chk(n, c): (ok if c else fails).append(n)
chk('prereg', prereg.digest(root / 'AdvantageX_AX7C/PREREG.json') == 'b1cc745454356dc5eeb3a006708880c21a5e6b006cd70f5f7822d636957ec67f' == S['prereg_sha256'])
z = zipfile.ZipFile(base); ev = [json.loads(z.read(n)) for n in z.namelist() if n.endswith('_dynamic_events.json') and not n.startswith('__')]
sh = [s for d in ev for s in d['shots']]; ft = [f for d in ev for f in d['free_throws']]
mk = {t: sum(s['outcome'] for s in sh if s['three'] == t) / sum(s['three'] == t for s in sh) for t in (False, True)}; p = sum(f['outcome'] for f in ft) / len(ft)
chk('ftp', abs(p - S['target']['ft_pct_pooled']) < 1e-12)
target = {}
for d in ev:
    start = {c['id']: c['startFrame'] for c in d['chances']}; pos = {c['id']: c['possessionId'] for c in d['chances']}
    items = collections.defaultdict(list)   # (chance start frame, value) per possession
    for s in d['shots']: items[s['possessionId']].append((start[s['chanceId']], (s['shotQuality'] / 100 if s['shotQuality'] is not None else mk[s['three']]) * (3 if s['three'] else 2)))
    for f in d['free_throws']: items[f['possessionId']].append((start[f['chanceId']], p))
    for c in d['chances']: target[c['id']] = sum(v for f0, v in items[pos[c['id']]] if f0 >= c['startFrame'])
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vs')]; exec(compile(_v, 'p', 'exec'), V)
if (out / '_vs').exists() and not any((out / '_vs').iterdir()): (out / '_vs').rmdir()
st = V['state']; g = np.array([int(s[0]) for s in st]); x = np.array([target[str(s[1])] for s in st])
chk('target', np.allclose(x, D['xrest'], atol=1e-5))
a = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); ep = np.einsum('ij,ij->i', a[:, 1:4], a[:, 4:])
H = {r['game']: r for r in S['results']['held']['per_game']}
for gm in sorted(set(g.tolist())):
    tr, te = g != gm, g == gm; pr = LinearRegression().fit(ep[tr, None], x[tr]).predict(ep[te, None])
    chk(f'R1_{gm}', abs(float(((pr - x[te]) ** 2).mean()) - H[gm]['R1_x']) < 1e-5)
for m in ('R2', 'R3'):
    h = S['results']['held']['vs_R1'][m]; f = S['results']['forward']['vs_R1'][m]; t1 = h['x']['games_better'] >= 7
    chk(f'{m}_dec', S['decision'][m] == dict(tier1=t1, promoted=bool(t1 and h['x']['ci95'][1] < 0 and f['x']['delta'] < 0 and h['r']['delta'] <= 0)))
    gb = sum(H[gm][m + '_x'] < H[gm]['R1_x'] for gm in H); chk(f'{m}_games', gb == h['x']['games_better'])
chk('line', S['decision']['line_model'] == 'R1' if not any(S['decision'][m]['promoted'] for m in ('R2', 'R3')) else True)
res = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL')
(out / 'validation.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(res)
