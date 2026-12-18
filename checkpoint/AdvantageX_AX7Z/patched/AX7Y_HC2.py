"""AX7Y context factors for the AX7X expected-advantage baselines + individual gate re-run. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, collections, zipfile, csv, io
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg, par
import numpy as np
sys.path.insert(0, str(root / 'AdvantageX_AX7Z')); import scope as _scope; _SC = 'HC2'  # AX7Z scope patch
from scipy.stats import chi2
from sklearn.ensemble import HistGradientBoostingRegressor
PRE = prereg.check(root / 'AdvantageX_AX7Y/PREREG.json', '32285e87aed06e675a49c3e941334bfd12a3f81fc0af47a6bd21d353f673a0db')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); vel = np.asarray(V['vel'], float); rim = np.asarray(V['rim'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci'])
EP = (lambda a: (a[:, 1:4] * a[:, 4:]).sum(1))(store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'))
xr = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz')['xrest'].astype(float)
gs = np.array([int(s[0]) for s in st]); chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st]); per = np.array([int(s[1].split('-')[2]) for s in st])
GAMES = sorted(set(gs.tolist())); key = {(gs[i], chn[i], fr[i]): i for i in range(N)}; A = np.arange(N)
z = zipfile.ZipFile(base); CH = {}; HOME = {}; own = collections.defaultdict(lambda: [0, 0])
alias = {int(r['player_id']): int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))}
for n in sorted(z.namelist()):
    if n.startswith('__'): continue
    if n.endswith('_dynamic_events.json'):
        d = json.loads(z.read(n)); CH.update({c['id']: c for c in d['chances']})
        for s in d['shots']:
            if s['three']: k = (s['gameId'], alias.get(s['shooterId'], s['shooterId'])); own[k][0] += 1; own[k][1] += int(bool(s['outcome']))
    if n.endswith('_game_data.json'): d = json.loads(z.read(n)); HOME[d['gameId']] = d['homeTeam']['teamId']
AG = collections.defaultdict(lambda: [0., 0., 0.])
for r in csv.DictReader(io.StringIO(z.read('acb_shotsaggregates_20252026.csv').decode())):
    p = alias.get(int(r['player_id']), int(r['player_id'])); a = AG[p]; a[0] += float(r['games_played']); a[1] += float(r['three_attempts']); a[2] += float(r['three_mades'])
def grav(g, p):
    a = AG.get(int(p));
    if a is None: return 0.
    o = own[(g, int(p))]; gp = max(a[0] - 1, 1.); att = max(a[1] - o[0], 0.); mk = max(a[2] - o[1], 0.)
    return att / gp * (mk + 7) / (att + 20) * 3
car = ids[A, ci]; pc_ = xy[A, ci]; dd = np.linalg.norm(xy[:, 5:] - pc_[:, None], axis=-1); nd = 5 + dd.argmin(1); dfd = ids[A, nd]
off = np.ones((N, 5), bool); off[A, ci] = False; sp = np.linalg.norm(vel, axis=-1)
torim = rim[:, None] - xy[:, :5]; torim /= np.maximum(np.linalg.norm(torim, axis=-1, keepdims=True), 1e-6); vr = (vel[:, :5] * torim).sum(-1)
g1 = np.array([[grav(gs[i], ids[i, j]) for j in range(5) if off[i, j]] for i in range(N)])
G = {}
G['G1_gravity'] = np.column_stack([g1.sum(1), g1.max(1)])
G['G2_offball_motion'] = np.column_stack([(sp[:, :5] * off).sum(1) / 4, ((vr > 6) & off).sum(1)])
u = pc_ - xy[A, nd]; u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-6); clos = ((vel[A, nd] - vel[A, ci]) * u).sum(-1)
G['G3_defender_reaction'] = np.column_stack([clos, sp[:, 5:].mean(1), sp[A, nd]])
pcl = np.array([CH[chn[i]]['startGameClock'] - (fr[i] - CH[chn[i]]['startFrame']) / 25 for i in range(N)])
G['G4_clock_situation'] = np.column_stack([pcl, (pcl > 24) & (pcl <= 44), pcl < 24, np.where(pcl >= 24, X[:, 0] - pcl, 0)])
mar = np.array([(lambda c: (c['homeStartScore'] - c['awayStartScore']) * (1 if c['offTeamId'] == HOME[c['gameId']] else -1))(CH[chn[i]]) for i in range(N)])
G['G5_score'] = np.column_stack([mar, np.abs(mar)])
# G6: online defender capability from strictly earlier chances in the same game
G6 = np.zeros((N, 3)); order = sorted(range(N), key=lambda i: (gs[i], CH[chn[i]]['startFrame'], fr[i]))
pk = collections.defaultdict(list); cl = collections.defaultdict(list); cur = None; buf = []; allsp = []
def stats(p, pool):
    s = pk.get(p, []); m = float(np.mean(pool)) if pool else 0.; q = float(np.quantile(s, .95)) if s else m; n = len(s)
    return (q * n + m * 25) / (n + 25)
for i in order:
    if (gs[i], chn[i]) != cur:
        for j in buf:
            for k in range(5, 10): pk[(gs[j], int(ids[j, k]))].append(sp[j, k])
            cl[(gs[j], int(dfd[j]))].append(clos[j]); allsp.extend(sp[j, 5:].tolist())
        if cur is None or gs[i] != cur[0]: allsp = []
        buf = []; cur = (gs[i], chn[i])
    m = float(np.mean(allsp)) if allsp else 0.
    vals = [stats((gs[i], int(ids[i, k])), allsp) for k in range(5, 10)]; c = cl.get((gs[i], int(dfd[i])), [])
    G6[i] = [np.mean(vals), vals[nd[i] - 5], (sum(c) + 0. * 25) / (len(c) + 25)]
    buf.append(i)
G['G6_defender_capability'] = G6
nx = np.array([key.get((gs[i], chn[i], fr[i] + 25), -1) for i in range(N)]); has = nx >= 0; n1 = np.maximum(nx, 0); SEP = X[:, 11]
M = {'DEF': dict(mask=has & (car[n1] == car) & np.isfinite(EP), y=np.where(has, SEP[n1] - SEP, np.nan), who=dfd, sign=-1.0),
     'OFF': dict(mask=has & np.isfinite(EP) & np.isfinite(EP[n1]), y=np.where(has, EP[n1] - EP, np.nan), who=car, sign=1.0),
     'CAP': dict(mask=np.isfinite(EP) & np.isfinite(xr), y=xr, who=car, sign=1.0)}
_IN = np.array([_scope.keep(base, _SC, chn[i], X[i, 0]) for i in range(N)])  # AX7Z scope patch
for _S in M.values(): _S['mask'] = _S['mask'] & _IN
F0 = np.column_stack([X, EP]); GROUPS = list(G)
def feats(gl): return np.column_stack([F0] + [G[g] for g in gl]).astype(float)
def job(a):
    m, gl, g = a; S = M[m]; Fm = feats(gl); tr = S['mask'] & (gs != g); te = S['mask'] & (gs == g)
    h = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=100, random_state=0).fit(Fm[tr], S['y'][tr])
    p = h.predict(Fm[te]); return (m, tuple(gl), g, p, float(((S['y'][te] - p) ** 2).sum()))
specs = [(m, (), g) for m in M for g in GAMES] + [(m, (gr,), g) for m in M for gr in GROUPS for g in GAMES]
RES = {(m, gl, g): (p, s) for m, gl, g, p, s in par.pmap(job, specs)}
rng = np.random.default_rng(62031); W = [np.bincount(rng.integers(0, len(GAMES), len(GAMES)), minlength=len(GAMES)).astype(float) for _ in range(2000)]
def compare(m, gl, ref=()):
    a = np.array([RES[m, gl, g][1] for g in GAMES]); b = np.array([RES[m, ref, g][1] for g in GAMES])
    rel = float(a.sum() / b.sum() - 1); B = [float((w * a).sum() / (w * b).sum() - 1) for w in W]
    return dict(rel_mse_change=rel, ci95=np.quantile(B, [.025, .975]).tolist(), games_better=int((a < b).sum()))
SCREEN = {m: {gr: compare(m, (gr,)) for gr in GROUPS} for m in M}
KEEP = {m: [gr for gr in GROUPS if SCREEN[m][gr]['games_better'] >= 7 and SCREEN[m][gr]['ci95'][1] < 0] for m in M}
fin = [(m, tuple(KEEP[m]), g) for m in M for g in GAMES if len(KEEP[m]) > 1]
RES.update({(m, gl, g): (p, s) for m, gl, g, p, s in par.pmap(job, fin)})
FINAL = {m: compare(m, tuple(KEEP[m])) if KEEP[m] else None for m in M}
OUT = {}; IND = {}; PLAY = {}
for m, S in M.items():
    k = S['mask']; pred = np.full(N, np.nan); pm = np.full(N, np.nan)
    for g in GAMES:
        te = k & (gs == g); pred[te] = RES[m, tuple(KEEP[m]), g][0]; pm[te] = S['y'][k & (gs != g)].mean()
    y = S['y']; r = S['sign'] * (y - pred); r2 = float(1 - np.sum((y[k] - pred[k]) ** 2) / np.sum((y[k] - pm[k]) ** 2))
    P = collections.defaultdict(list)
    for i in np.flatnonzero(k): P[int(S['who'][i])].append(i)
    rows = []
    for p, ii in P.items():
        ii = np.array(ii); v = r[ii]; mu = v.mean(); n = len(ii); cs = collections.defaultdict(float)
        for i, x in zip(ii, v - mu): cs[chn[i]] += x
        C = len(cs); se2 = sum(s * s for s in cs.values()) / n ** 2 * (C / (C - 1)) if C > 1 else np.inf
        h1 = v[per[ii] <= 2]; h2 = v[per[ii] >= 3]
        rows.append(dict(player=p, n=n, chances=C, mean=float(mu), se=float(np.sqrt(se2)), h1=float(h1.mean()) if len(h1) else None, h2=float(h2.mean()) if len(h2) else None, n1=int(len(h1)), n2=int(len(h2))))
    E = [q for q in rows if q['n'] >= 150 and np.isfinite(q['se']) and q['se'] > 0]
    w = np.array([1 / q['se'] ** 2 for q in E]); mm_ = np.array([q['mean'] for q in E]); mbar = (w * mm_).sum() / w.sum()
    Q = float((w * (mm_ - mbar) ** 2).sum()); kk = len(E); tau2 = max(0., (Q - (kk - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    for q in E:
        s = tau2 / (tau2 + q['se'] ** 2) if tau2 > 0 else 0.; q['shrunk'] = float(mbar + s * (q['mean'] - mbar)); sd = np.sqrt(s) * q['se']; q['lo'] = q['shrunk'] - 1.96 * sd; q['hi'] = q['shrunk'] + 1.96 * sd
    Hh = [q for q in rows if q['n1'] >= 75 and q['n2'] >= 75]; a1 = np.array([q['h1'] for q in Hh]); a2 = np.array([q['h2'] for q in Hh])
    rr = float(np.corrcoef(a1, a2)[0, 1]); rg = np.random.default_rng(62031); null = np.array([np.corrcoef(a1, rg.permutation(a2))[0, 1] for _ in range(10000)])
    pp = float(((null >= rr - 1e-12).sum() + 1) / 10001); sb = 2 * rr / (1 + rr); qp = float(chi2.sf(Q, kk - 1)); publish = bool(qp < .05 and pp < .05 and sb >= .5)
    pl = collections.defaultdict(list)
    for i in np.flatnonzero(k): pl[chn[i]].append(r[i])
    PLAY[m] = {c: float(np.mean(v)) for c, v in sorted(pl.items())}
    OUT[m] = dict(kept=KEEP[m], screen=SCREEN[m], final_vs_base=FINAL[m], heldout_r2=r2, heterogeneity=dict(players=kk, Q=Q, p=qp, tau=float(np.sqrt(tau2))), reliability=dict(players=len(Hh), r=rr, perm_p=pp, spearman_brown=float(sb)), publish=publish)
    IND[m] = sorted(E, key=lambda q: -q['shrunk']) if publish else []
    np.save(out / f'expected_{m}.npy', np.where(k, pred, np.nan).astype(np.float32))
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX7Y/PREREG.json'), games=GAMES, measures=OUT, individuals=IND))
dump('play_scores.json', PLAY)
for m, o in OUT.items():
    print(m, 'kept', o['kept'], 'R2', round(o['heldout_r2'], 4), 'final', o['final_vs_base'], 'rel', {k_: round(v, 3) for k_, v in o['reliability'].items()}, 'Qp', round(o['heterogeneity']['p'], 4), 'publish', o['publish'])
    for gr, c in o['screen'].items(): print('   ', gr, round(100 * c['rel_mse_change'], 2), '%', [round(100 * x, 2) for x in c['ci95']], c['games_better'])
