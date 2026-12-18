"""AX6P secondary-action suppression after a stifled primary action. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, collections, zipfile
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg, tiers
import numpy as np
from scipy.stats import spearmanr
PRE = prereg.check(root / 'AdvantageX_AX6P/PREREG.json', 'e04aa6e35e532138eb002788499379dda71a0b353cd40f781dbf3efcdf2cc5d4')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')

# value states (authenticated AX6F prefix, own namespace; ~9 s)
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
sc_ = out / '_scratch'
if sc_.exists() and not any(sc_.iterdir()): sc_.rmdir()
y = V['y']; N = len(y); pos = {(int(s[0]), str(s[1]), int(s[2])): i for i, s in enumerate(V['state'])}
def EPof(kind):
    a = store.prediction(root, 'AdvantageX_AX6M', kind, 'HLGS'); return (a[:, 1:4] * a[:, 4:]).sum(1)
EPS = {'forward': EPof('forward'), 'held': EPof('held')}
z = zipfile.ZipFile(base); team = {}; names = {}; dates = {}
for n in z.namelist():
    if n.endswith('_game_data.json') and not n.startswith('__'):
        d = json.loads(z.read(n)); dates[d['gameId']] = d['date']
        for side in ('homeTeam', 'awayTeam'): names[d[side]['teamId']] = d[side]['teamName']
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        for c in json.loads(z.read(n))['chances']: team[c['id']] = (c['offTeamId'], c['defTeamId'])
TRIG = {'O0': store.load_json(root, 'AdvantageX_AX6K/triggers.json')['selected'],
        'A': [q for q in store.load_json(root, 'AdvantageX_AX6J/triggers.json') if q['mode'] == 'held' and q['model'] == 'causal']}
FORD = {'off_ball_screens': 0, 'picks': 1, 'handoffs': 2}
SEED, DRAWS = tiers.SEED, tiers.DRAWS

def analyse(trig, ep, W, mode):
    by = collections.defaultdict(list)
    for q in trig: by[q['chance']].append(q)
    rows = []
    for ch in sorted(by):
        qs = sorted(by[ch], key=lambda q: (q['frame'], FORD[q['family']], q['target'], q['screener']))
        g = qs[0]['game']; prim = next((q for q in qs if (g, ch, q['frame']) in pos and np.isfinite(ep[pos[g, ch, q['frame']]])), None)
        if prim is None: continue
        f0 = prim['frame']; i0 = pos[g, ch, f0]; iW = pos.get((g, ch, f0 + W))
        r = dict(game=g, chance=ch, def_team=team[ch][1], off_team=team[ch][0], family=prim['family'], f0=f0, ep0=float(ep[i0]), state0=i0)
        if iW is None or not np.isfinite(ep[iW]): r.update(resolved=True); rows.append(r); continue
        sec = [q for q in qs if f0 < q['frame'] <= f0 + W + 75 and ((q['target'], q['screener']) != (prim['target'], prim['screener']) or q['family'] != prim['family'])]
        sg = None
        if sec:
            s0 = pos.get((g, ch, sec[0]['frame'])); s1 = pos.get((g, ch, sec[0]['frame'] + W))
            if s0 is not None and s1 is not None and np.isfinite(ep[s0]) and np.isfinite(ep[s1]): sg = float(ep[s1] - ep[s0])
        r.update(resolved=False, stateW=iW, epW=float(ep[iW]), yW=float(y[iW]), dEP=float(ep[iW] - ep[i0]), u=float(ep[iW] - y[iW]),
                 secondary=bool(sec), secondary_family=sec[0]['family'] if sec else None, secondary_gain=sg)
        rows.append(r)
    live = [r for r in rows if not r['resolved']]
    cut = 0. if mode == 'zero' else float(np.quantile([r['dEP'] for r in live], 1 / 3))
    for r in live: r['stifled'] = bool(r['dEP'] <= cut)
    return rows, cut

def boot_mean(vals, games):
    gg = sorted(set(games)); s = np.array([sum(v for v, g in zip(vals, games) if g == k) for k in gg]); n = np.array([sum(g == k for g in games) for k in gg])
    rng = np.random.default_rng(SEED); ix = rng.integers(0, len(gg), (DRAWS, len(gg)))
    return dict(mean=float(s.sum() / n.sum()), n=int(n.sum()), games=len(gg), ci95=np.quantile(s[ix].sum(1) / n[ix].sum(1), [.025, .975]).tolist())

def wvar(vals, labels):
    """n-weighted variance of group means."""
    u, inv = np.unique(labels, return_inverse=True); n = np.bincount(inv); m = np.bincount(inv, vals) / n; mu = vals.mean()
    return float((n * (m - mu) ** 2).sum() / n.sum())

def perm_test(vals, labels, games, stat, extra=None):
    """Within-game permutation of chance values between defending teams; one-sided p."""
    obs = stat(vals, labels); rng = np.random.default_rng(SEED); ge = np.unique(games); hits = 0
    idx = [np.flatnonzero(games == g) for g in ge]; perm = np.arange(len(vals))
    for _ in range(DRAWS):
        for ix in idx: perm[ix] = ix[rng.permutation(len(ix))]
        hits += stat(vals[perm], labels) >= obs - 1e-15
    return dict(statistic=obs, p=(hits + 1) / (DRAWS + 1), permutations=DRAWS)

def tau(vals, labels, games):
    """Method-of-moments between-group SD (one-way random effects) with whole-game bootstrap."""
    def est(v, l):
        u, inv = np.unique(l, return_inverse=True); k = len(u); n = np.bincount(inv); N_ = len(v)
        if k < 2 or N_ <= k: return 0.
        m = np.bincount(inv, v) / n; mu = v.mean(); msb = (n * (m - mu) ** 2).sum() / (k - 1); msw = ((v - m[inv]) ** 2).sum() / (N_ - k)
        n0 = (N_ - (n ** 2).sum() / N_) / (k - 1); return float(np.sqrt(max(0., (msb - msw) / n0)))
    gg = np.unique(games); rng = np.random.default_rng(SEED); bs = []
    gi = {g: np.flatnonzero(games == g) for g in gg}
    for _ in range(2000):
        pick = rng.integers(0, len(gg), len(gg)); ix = np.concatenate([gi[gg[p]] for p in pick])
        lab = np.array([f'{k}|{l}' for k, p in enumerate(pick) for l in labels[gi[gg[p]]]])
        bs.append(est(vals[ix], lab))
    return dict(sd=est(vals, labels), ci95=np.quantile(bs, [.025, .975]).tolist(), bootstrap_draws=2000)

def run(name, trig, kind, W, mode):
    ep = EPS[kind]; rows, cut = analyse(trig, ep, W, mode); live = [r for r in rows if not r['resolved']]
    st = [r for r in live if r['stifled']]; ga = [r for r in live if not r['stifled']]
    res = dict(analysis=name, ep=kind, window_frames=W, stifle_mode=mode, stifle_cut=cut, games=sorted({r['game'] for r in rows}),
               primaries=len(rows), resolved=len(rows) - len(live), stifled=len(st), gaining=len(ga),
               by_family={f: dict(primaries=sum(r['family'] == f for r in rows), stifled=sum(r['family'] == f for r in st)) for f in FORD})
    res['T1_stifled'] = boot_mean([r['u'] for r in st], [r['game'] for r in st])
    res['T1_gaining'] = boot_mean([r['u'] for r in ga], [r['game'] for r in ga])
    for lab, grp in [('stifled', st), ('gaining', ga)]:
        res[f'secondary_rate_{lab}'] = boot_mean([float(r['secondary']) for r in grp], [r['game'] for r in grp])
        sg = [r for r in grp if r['secondary_gain'] is not None]
        res[f'secondary_gain_{lab}'] = boot_mean([r['secondary_gain'] for r in sg], [r['game'] for r in sg]) if sg else None
    u = np.array([r['u'] for r in st]); g = np.array([r['game'] for r in st]); tg = np.array([f"{r['game']}|{r['def_team']}" for r in st])
    res['T2_team_difference'] = perm_test(u, tg, g, wvar)
    # T3: post-stifle mean minus that team-game's mean residual at all other states
    gset = set(res['games']); stifle_states = {r['stateW'] for r in st}; other = collections.defaultdict(lambda: [0., 0])
    for i, s in enumerate(V['state']):
        if int(s[0]) in gset and i not in stifle_states and np.isfinite(ep[i]):
            k = f"{int(s[0])}|{team[str(s[1])][1]}"; other[k][0] += ep[i] - y[i]; other[k][1] += 1
    om = {k: v[0] / v[1] for k, v in other.items()}
    def t3(v, l):
        un, inv = np.unique(l, return_inverse=True); n = np.bincount(inv); m = np.bincount(inv, v) / n
        d = m - np.array([om[k] for k in un]); dm = (n * d).sum() / n.sum(); return float((n * (d - dm) ** 2).sum() / n.sum())
    res['T3_specificity'] = perm_test(u, tg, g, t3)
    res['heterogeneity'] = tau(u, tg, g)
    teams = []
    for k in sorted(set(tg)):
        m = tg == k; gm, tm = k.split('|'); rr = [r for r in st if f"{r['game']}|{r['def_team']}" == k]
        teams.append(dict(team_game=k, game=int(gm), date=dates[int(gm)], def_team=int(tm), def_team_name=names.get(int(tm)), n_stifled=int(m.sum()), mean_u=float(u[m].mean()),
                          general_u=om[k], secondary_rate=float(np.mean([r['secondary'] for r in rr]))))
    res['team_games'] = teams
    return res, rows

R = {}; ROWS = {}
for name, trig, kind, W, mode in [('primary_forward', 'O0', 'forward', 50, 'zero'), ('sens_A_held', 'A', 'held', 50, 'zero'),
                                  ('sens_B_window', 'O0', 'forward', 25, 'zero'), ('sens_C_tercile', 'O0', 'forward', 50, 'tercile')]:
    R[name], ROWS[name] = run(name, TRIG[trig], kind, W, mode); print(name, R[name]['stifled'], round(R[name]['T2_team_difference']['p'], 4), flush=True)
fm = {t['team_game']: t['mean_u'] for t in R['primary_forward']['team_games']}; hm = {t['team_game']: t['mean_u'] for t in R['sens_A_held']['team_games']}
shared = sorted(set(fm) & set(hm)); rho = float(spearmanr([fm[k] for k in shared], [hm[k] for k in shared])[0]) if len(shared) > 2 else None
P = R['primary_forward']
qual = bool(P['T2_team_difference']['p'] < .05 and R['sens_A_held']['T2_team_difference']['p'] < .10 and rho is not None and rho > 0)
decision = dict(qualified=qual, specific=bool(qual and P['T3_specificity']['p'] < .05), forward_vs_held_spearman=rho, shared_team_games=len(shared),
                stop_rule_applied=not qual)
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX6P/PREREG.json'), analyses=R, decision=decision,
                          team_names={str(k): v for k, v in sorted(names.items())}))
dump('primaries.json', ROWS)
print(json.dumps(decision, indent=1))
