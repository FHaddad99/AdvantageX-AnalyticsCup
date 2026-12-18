"""AX8C movement value added per attacker (preregistered). Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'AdvantageX_AX7Z'))
from axlib import store, prereg
import numpy as np
import scope
PRE = prereg.check(root / 'AdvantageX_AX8C/PREREG.json', '9e4abaefe03fdabcb17fbca75dfa1db766f44a945a4f7a905f6ab6553beee30d')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); ci = np.asarray(V['ci']); rim = np.asarray(V['rim'], float)
EP = (lambda a: (a[:, 1:4] * a[:, 4:]).sum(1))(store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'))
gs = np.array([int(s[0]) for s in st]); chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st])
GAMES = sorted(set(gs.tolist())); key = {(gs[i], chn[i], fr[i]): i for i in range(N)}
nx = np.array([key.get((gs[i], chn[i], fr[i] + 25), -1) for i in range(N)])
hc = np.array([scope.keep(base, 'HC', chn[i], X[i, 0]) for i in range(N)])
R3 = 22.15
def svals(P, R):
    """P: (...,10,2) positions, R: (...,2) rim -> (...,5,3) state functions for the five attackers"""
    d = np.linalg.norm(P[..., :5, None, :] - P[..., None, 5:, :], axis=-1).min(-1)
    dr = np.linalg.norm(P[..., :5, :] - R[..., None, :], axis=-1)
    return np.stack([d, -dr, np.where(dr > R3, d, 0.0)], -1)
S = svals(xy, rim)
use = hc & (nx >= 0) & np.isfinite(EP) & np.isfinite(EP[np.maximum(nx, 0)])
I = np.where(use)[0]; J = nx[I]
y = EP[J] - EP[I]
dS = S[J] - S[I]                                   # (n,5,3)
hand = np.zeros((len(I), 5), bool); hand[np.arange(len(I)), ci[I]] = True
MV = np.concatenate([(dS * hand[..., None]).sum(1), (dS * (~hand)[..., None]).sum(1)], 1)   # handler k1..3, off-ball k1..3
B = np.column_stack([X[I], EP[I]]); g = gs[I]
def ols(A, yy):
    A1 = np.column_stack([np.ones(len(A)), A]); return np.linalg.lstsq(A1, yy, rcond=None)[0]
def pred(A, b): return np.column_stack([np.ones(len(A)), A]) @ b
MODELS = {'M0': B, 'M1': np.column_stack([B, MV]), 'M1_off': np.column_stack([B, MV[:, 3:]])}
HO = {m: np.full(len(I), np.nan) for m in MODELS}
for gg in GAMES:
    te = g == gg; tr = ~te
    for m, A in MODELS.items():
        mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-12
        HO[m][te] = pred((A[te] - mu) / sd, ols((A[tr] - mu) / sd, y[tr]))
se = {m: (HO[m] - y) ** 2 for m in MODELS}
gsum = {m: np.array([se[m][g == gg].sum() for gg in GAMES]) for m in MODELS}; gn = np.array([(g == gg).sum() for gg in GAMES])
rng = np.random.default_rng(62041); draws = rng.integers(0, len(GAMES), (2000, len(GAMES)))
def test(m):
    rel = gsum[m].sum() / gsum['M0'].sum() - 1
    bs = np.array([gsum[m][d].sum() / gsum['M0'][d].sum() - 1 for d in draws]); lo, hi = np.quantile(bs, [.025, .975])
    better = int(((gsum[m] / gn) < (gsum['M0'] / gn)).sum())
    return dict(rel_mse=float(rel), ci=[float(lo), float(hi)], games_better=better, kept=bool(hi < 0 and better >= 7))
T = {m: test(m) for m in ('M1', 'M1_off')}
r2 = {m: float(1 - se[m].sum() / ((y - y.mean()) ** 2).sum()) for m in MODELS}
# final coefficients on all games, in raw units (movement part only, baseline standardized separately)
A = MODELS['M1']; mu, sd = A.mean(0), A.std(0) + 1e-12; b = ols((A - mu) / sd, y)
coef_raw = (b[1:] / sd)[-6:]
COEF = dict(handler=dict(own_space=float(coef_raw[0]), toward_rim=float(coef_raw[1]), space_beyond_arc=float(coef_raw[2])),
            off_ball=dict(own_space=float(coef_raw[3]), toward_rim=float(coef_raw[4]), space_beyond_arc=float(coef_raw[5])))
# bootstrap intervals for the movement coefficients (whole games)
cb = []
for d in draws[:500]:
    m_ = np.concatenate([np.where(g == GAMES[k])[0] for k in d]); Am = A[m_]; mu_, sd_ = Am.mean(0), Am.std(0) + 1e-12
    cb.append((ols((Am - mu_) / sd_, y[m_])[1:] / sd_)[-6:])
cb = np.array(cb); CI = np.quantile(cb, [.025, .975], 0).T.tolist()
# apply to the AX8B viewer possessions every 0.2 s
VD = json.loads((root / 'AdvantageX_AX8B/viewer_data.json').read_text())
rows = {}
for r in VD['states']: rows.setdefault(r['play'], []).append(r)
VA = []
kept = T['M1']['kept']
for p in VD['plays']:
    R = sorted(rows[p['play']], key=lambda r: r['i'])
    P = np.array([[[r[f'x{q}'], r[f'y{q}']] for q in range(10)] for r in R], float); Sv = svals(P, np.array([41.75, 0.0]))
    step = np.zeros((len(R), 5))
    for k in range(1, len(R)):
        dk = Sv[k] - Sv[k - 1]; h = R[k - 1]['h']
        for q in range(5): step[k, q] = float(dk[q] @ (coef_raw[:3] if q == h else coef_raw[3:]))
    for k, r in enumerate(R):   # value added over the last 1 s (5 steps), the window the model was tested on
        w = step[max(1, k - 4):k + 1].sum(0) if k > 0 else np.zeros(5)
        VA.append(dict(play=p['play'], i=r['i'], **{f'v{q}': round(float(w[q]), 4) for q in range(5)}))
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX8C/PREREG.json'), n_units=int(len(I)), n_games=len(GAMES),
     held_r2=r2, tests=T, movement_kept=kept, coefficients=COEF, coefficient_ci=dict(zip(['handler_own_space', 'handler_toward_rim', 'handler_space_beyond_arc', 'off_ball_own_space', 'off_ball_toward_rim', 'off_ball_space_beyond_arc'], CI)),
     y_sd=float(y.std())))
(out / 'va_viewer.json').write_text(json.dumps(dict(kept=kept, rows=VA), sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
print(json.dumps(dict(n=len(I), r2=r2, tests=T, coef=COEF), indent=1))
