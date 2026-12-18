"""AX7E recovery in the court geometry. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, zipfile, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import prereg, par
import numpy as np
PRE = prereg.check(root / 'AdvantageX_AX7E/PREREG.json', 'b81366a63c026dbcfc906db7536e3dc4b6696dc0bb8ab9a2f3c7eafc219ff07f')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
SEED = 62031; L = 25
z = zipfile.ZipFile(base); NAME = {}; TEAM = {}
for n in z.namelist():
    if n.endswith('_game_data.json') and not n.startswith('__'):
        d = json.loads(z.read(n))
        for side in ('homeTeam', 'awayTeam'):
            for p in d[side]['players']: NAME[p['playerId']] = f"{p['firstName']} {p['lastName']}".strip(); TEAM[p['playerId']] = d[side]['teamName']
st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci'])
gs = np.array([int(s[0]) for s in st]); ch = [s[1] for s in st]; fr = np.array([int(s[2]) for s in st]); car = ids[np.arange(N), ci]
nxt_ok = np.zeros(N, bool); nxt_ok[:-1] = [(ch[k] == ch[k + 1]) and (fr[k + 1] - fr[k] == 5) and (car[k] == car[k + 1]) for k in range(N - 1)]
dist = np.linalg.norm(xy[:, 5:, :] - xy[np.arange(N), ci][:, None, :], axis=2)   # carrier to each defender
GAMES = sorted(set(gs.tolist()))
def episodes(v, thr, high):
    adv = v >= thr if high else v <= thr; E = []
    for k in range(1, N - 1):
        if nxt_ok[k - 1] and nxt_ok[k] and adv[k] and adv[k + 1] and not adv[k - 1]:
            s0 = k + 1; path = [s0]
            while len(path) <= L and nxt_ok[path[-1]]: path.append(path[-1] + 1)
            E.append(path)
    return E
DIM = {'SEP': (X[:, 11], True), 'BEAT': (X[:, 13], False)}
EP = {}; Q = {}
for k, (v, high) in DIM.items():
    q = np.quantile(v, [.1, .5, .9]); Q[k] = dict(p10=float(q[0]), median=float(q[1]), p90=float(q[2]))
    EP[k] = episodes(v, q[2] if high else q[0], high)
def curve(k, w):
    v, high = DIM[k]; med = Q[k]['median']; sgn = 1 if high else -1; E = EP[k]
    ex = np.full((len(E), L + 1), np.nan); wg = np.array([w[GAMES.index(gs[p[0]])] for p in E])
    for i, p in enumerate(E): ex[i, :len(p)] = sgn * (v[np.array(p)] - med)
    run = np.isfinite(ex); m = np.array([(wg * np.where(run[:, l], ex[:, l], 0)).sum() / max((wg * run[:, l]).sum(), 1e-12) for l in range(L + 1)])
    R = m / m[0]; below = np.where(R <= .5)[0]
    return R, (float(below[0] * .2) if len(below) else None), (wg[:, None] * run).sum(0) / wg.sum()
def boot(seeds):
    o = []
    for sd in seeds:
        rng = np.random.default_rng(sd); w = np.bincount(rng.integers(0, len(GAMES), len(GAMES)), minlength=len(GAMES)).astype(float)
        o.append({k: curve(k, w) for k in DIM})
    return o
B = [x for blk in par.pmap(boot, [list(range(SEED * 7 + i, SEED * 7 + 2000, 4)) for i in range(4)]) for x in blk]
res = {}
for k in DIM:
    R, T, run = curve(k, np.ones(len(GAMES))); RB = np.array([b[k][0] for b in B]); TB = np.array([np.nan if b[k][1] is None else b[k][1] for b in B])
    res[k] = dict(episodes=len(EP[k]), thresholds=Q[k], lag_s=[round(l * .2, 1) for l in range(L + 1)], R=R.tolist(), R_ci95=np.nanquantile(RB, [.025, .975], axis=0).tolist(),
                  running_share=run.tolist(), T50_s=T, T50_ci95=(np.nanquantile(TB, [.025, .975]).tolist() if np.isfinite(TB).any() else None), T50_undefined_draws=int(np.isnan(TB).sum()),
                  onset_excess_ft=float(np.mean([(DIM[k][0][p[0]] - Q[k]['median']) * (1 if DIM[k][1] else -1) for p in EP[k]])))
# help share and defender closing (SEP episodes running at 1 s)
E1 = [p for p in EP['SEP'] if len(p) > 5]
near0 = np.array([np.argmin(dist[p[0]]) for p in E1]); near1 = np.array([np.argmin(dist[p[5]]) for p in E1])
did = np.array([ids[p[0], 5 + j] for p, j in zip(E1, near0)]); close = np.array([(dist[p[0], j] - dist[p[5], j]) / 1.0 for p, j in zip(E1, near0)]); eg = np.array([gs[p[0]] for p in E1])
help_flag = (near0 != near1).astype(float)
def hs(seeds):
    o = []
    for sd in seeds:
        rng = np.random.default_rng(sd); w = np.bincount(rng.integers(0, len(GAMES), len(GAMES)), minlength=len(GAMES)).astype(float); ww = w[np.searchsorted(GAMES, eg)]
        o.append(((ww * help_flag).sum() / ww.sum(), (ww * close).sum() / ww.sum()))
    return o
HB = np.array([x for blk in par.pmap(hs, [list(range(SEED * 9 + i, SEED * 9 + 2000, 4)) for i in range(4)]) for x in blk])
def spread(lbl):
    c = collections.Counter(lbl.tolist()); keep = np.array([c[x] >= 5 for x in lbl.tolist()])
    if keep.sum() == 0: return 0.
    mu = close[keep].mean(); s = 0.
    for x in set(lbl[keep].tolist()):
        m = lbl == x; s += m.sum() * (close[m].mean() - mu) ** 2
    return s / keep.sum()
obs = spread(did)
def perm(seeds):
    o = []
    for sd in seeds:
        rng = np.random.default_rng(sd); lab = did.copy()
        for g in GAMES:
            idx = np.where(eg == g)[0]; lab[idx] = lab[rng.permutation(idx)]
        o.append(spread(lab))
    return o
PS = np.array([x for blk in par.pmap(perm, [list(range(SEED * 11 + i, SEED * 11 + 5000, 4)) for i in range(4)]) for x in blk])
p = float((1 + (PS >= obs).sum()) / (1 + len(PS)))
defenders = []
if p < .05:
    rng = np.random.default_rng(SEED)
    for x, c in collections.Counter(did.tolist()).most_common():
        if c < 10: break
        v = close[did == x]; bb = [rng.choice(v, len(v)).mean() for _ in range(2000)]
        defenders.append(dict(player=int(x), name=NAME.get(int(x), str(x)), team=TEAM.get(int(x), ''), episodes=int(c), closing_ft_s=float(v.mean()), ci95=np.quantile(bb, [.025, .975]).tolist()))
res['SEP_1s'] = dict(episodes_running_1s=len(E1), help_share=float(help_flag.mean()), help_share_ci95=np.quantile(HB[:, 0], [.025, .975]).tolist(),
                     closing_ft_s=float(close.mean()), closing_ci95=np.quantile(HB[:, 1], [.025, .975]).tolist(),
                     defender_test=dict(defenders_ge5=int(sum(c >= 5 for c in collections.Counter(did.tolist()).values())), spread=float(obs), perm_p=p, permutations=len(PS)), defender_ranges=defenders)
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX7E/PREREG.json'), games=GAMES, results=res))
for k in DIM: print(k, res[k]['episodes'], 'T50', res[k]['T50_s'], res[k]['T50_ci95'], 'R@1s', round(res[k]['R'][5], 3), 'R@2s', round(res[k]['R'][10], 3), 'run@1s', round(res[k]['running_share'][5], 3), 'onset', round(res[k]['onset_excess_ft'], 2), Q[k])
print({k: v for k, v in res['SEP_1s'].items() if k != 'defender_ranges'}, len(defenders))
