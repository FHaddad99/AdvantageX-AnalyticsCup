"""AX8E value of team spacing for half-court possessions (preregistered). Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'AdvantageX_AX7Z'))
from axlib import prereg
import numpy as np
from scipy.spatial import ConvexHull
import scope
PRE = prereg.check(root / 'AdvantageX_AX8E/PREREG.json', '12d9005f50065c2aac67cdaa01f2154cc3122851096147ef6472c0f4ec8eceda')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); ci = np.asarray(V['ci']); rim = np.asarray(V['rim'], float)
CP = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz'); xr = CP['xrest'].astype(float); assert len(xr) == N
gs = np.array([int(s[0]) for s in st]); chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st])
GAMES = sorted(set(gs.tolist())); CH = scope.chances(str(base))
def team_sp(i):
    P = xy[i, :5]; dr = np.linalg.norm(P - rim[i], axis=1); off = [a for a in range(5) if a != ci[i]]
    D = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(5) * 1e9
    f1 = float(np.mean([min(D[a].min(), 25.0) for a in off])); f2 = float(sum(dr[a] > 22.15 for a in off))
    try: f3 = float(ConvexHull(P).volume)
    except Exception: f3 = 0.0
    return f1, f2, f3
byc = collections.defaultdict(list)
for i in range(N): byc[(gs[i], chn[i])].append(i)
U = []
for (g, c), L in sorted(byc.items()):
    L = sorted(L, key=lambda q: fr[q]); i0 = L[0]
    if not scope.keep(base, 'HC', c, X[i0, 0]) or not np.isfinite(xr[i0]): continue
    W = [q for q in L if fr[q] <= fr[L[-1]] - 25]
    if len(W) < 10: continue
    F = np.array([team_sp(q) for q in W]).mean(0)
    U.append(dict(game=int(g), chance=c, y=float(xr[i0]), clock=float(X[i0, 0]), start=CH[c][1] or 'none', secs=float((fr[W[-1]] - fr[W[0]]) / 25 + 0.2),
                  f1=float(F[0]), f2=float(F[1]), f3=float(F[2])))
n = len(U); y = np.array([u['y'] for u in U]); g = np.array([u['game'] for u in U])
starts = sorted({u['start'] for u in U}); ST = np.array([[1.0 if u['start'] == s else 0.0 for s in starts[1:]] for u in U])
BASE = np.column_stack([[u['clock'] for u in U], ST, [u['secs'] for u in U]])
SP = np.array([[u['f1'], u['f2'], u['f3']] for u in U]); Z = (SP - SP.mean(0)) / SP.std(0); comp = Z.mean(1)
def ols(A, yy):
    A1 = np.column_stack([np.ones(len(A)), A]); return np.linalg.lstsq(A1, yy, rcond=None)[0]
def held(A):
    p = np.zeros(n)
    for G in GAMES:
        te = g == G; p[te] = np.column_stack([np.ones(te.sum()), A[te]]) @ ols(A[~te], y[~te])
    return p
e0 = (held(BASE) - y) ** 2; e1 = (held(np.column_stack([BASE, SP])) - y) ** 2
s0 = np.array([e0[g == G].sum() for G in GAMES]); s1 = np.array([e1[g == G].sum() for G in GAMES]); nn = np.array([(g == G).sum() for G in GAMES])
dr = np.random.default_rng(62061).integers(0, len(GAMES), (2000, len(GAMES)))
bs = np.array([s1[d].sum() / s0[d].sum() - 1 for d in dr]); lo, hi = np.quantile(bs, [.025, .975]); better = int((s1 / nn < s0 / nn).sum())
P1 = dict(rel_mse=float(s1.sum() / s0.sum() - 1), ci=[float(lo), float(hi)], games_better=better, kept=bool(hi < 0 and better >= 7))
cz = comp / comp.std()
def coef(idx): return float(ols(np.column_stack([BASE[idx], cz[idx]]), y[idx])[-1])
gidx = {G: np.where(g == G)[0] for G in GAMES}
dr2 = np.random.default_rng(62062).integers(0, len(GAMES), (2000, len(GAMES)))
b_all = coef(np.arange(n)); bb = np.array([coef(np.concatenate([gidx[GAMES[k]] for k in d])) for d in dr2]); blo, bhi = np.quantile(bb, [.025, .975])
t1, t2 = np.quantile(comp, [1 / 3, 2 / 3])
def terc(idx):
    c = comp[idx]; yy = y[idx]; return float(yy[c >= t2].mean() - yy[c <= t1].mean())
tb = np.array([terc(np.concatenate([gidx[GAMES[k]] for k in d])) for d in dr2])
P2 = dict(ep_per_sd=b_all, ci=[float(blo), float(bhi)], significant=bool(blo > 0 or bhi < 0),
          top_minus_bottom_third=terc(np.arange(n)), top_minus_bottom_ci=np.quantile(tb, [.025, .975]).tolist())
single = {}
for k, nm in enumerate(['off_ball_spacing', 'shooters_spaced', 'floor_area']):
    zk = Z[:, k]
    def ck(idx): return float(ols(np.column_stack([BASE[idx], zk[idx]]), y[idx])[-1])
    q = np.array([ck(np.concatenate([gidx[GAMES[j]] for j in d])) for d in dr2[:1000]])
    single[nm] = dict(ep_per_sd=ck(np.arange(n)), ci=np.quantile(q, [.025, .975]).tolist(), sd_raw=float(SP[:, k].std()), mean_raw=float(SP[:, k].mean()))
show = bool(P1['kept'] or P2['significant'])
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX8E/PREREG.json'), n_possessions=n, n_games=len(GAMES), start_types=starts,
     outcome_mean=float(y.mean()), outcome_sd=float(y.std()), P1=P1, P2=P2, single_features_descriptive=single, display=show,
     composite_terciles=[float(t1), float(t2)]))
(out / 'possessions.json').write_text(json.dumps([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in u.items()} for u in U], sort_keys=True, separators=(',', ':')) + '\n')
print(json.dumps(dict(n=n, P1=P1, P2=P2, single=single, show=show), indent=1))
