"""AX6Q controlled suppression test, safety-net creators, net-rating value and defensive traits. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, collections, itertools, csv, io, zipfile
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg, par
import numpy as np
from scipy.stats import spearmanr
PRE = prereg.check(root / 'AdvantageX_AX6Q/PREREG.json', 'c4a1d22e118c3ccb9b43f34c33ea504204d0ef3383c45324f82ca913855d92f3')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')
# AX6P machinery (authenticated prefix): value states, EP, triggers, team ids, analyse()
store.authenticated(root, 'AdvantageX_AX6P/build.py')
_p = (root / 'AdvantageX_AX6P/build.py').read_text(); _p = _p[:_p.index('R = {}; ROWS = {}')]
assert hashlib.sha256(_p.encode()).hexdigest() == '88068c3c1fc21f08371673f8bce156fb41f40d26ced23e408f71226f525d4a09'
P = {'__name__': 'AX6P_prefix'}; sys.argv = ['AX6P', str(base), str(root), str(out)]
exec(compile(_p, 'AX6P_authenticated_prefix', 'exec'), P)
V, EPS, TRIG, team, FORD = P['V'], P['EPS'], P['TRIG'], P['team'], P['FORD']
y, X, xy, vel, ids, ci, rim, pos = V['y'], V['X'], V['xy'], V['vel'], V['ids'], V['ci'], V['rim'], P['pos']
SEED, DRAWS = 62031, 10000
AX6P_ROWS = store.load_json(root, 'AdvantageX_AX6P/primaries.json')

z = zipfile.ZipFile(base)
alias = {int(r['player_id']): int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))}
can = lambda p: alias.get(int(p), int(p))
def agg(name, num, den):
    a = collections.defaultdict(lambda: np.zeros(2))
    for r in csv.DictReader(io.StringIO(z.read(name).decode())):
        a[can(r['player_id'])] += [float(r[num] or 0), float(r[den] or 0)]
    return a
od = agg('acb_shotsaggregates_20252026.csv', 'od_total_points', 'games_played')
iso = collections.defaultdict(lambda: np.zeros(3))
for r in csv.DictReader(io.StringIO(z.read('acb_drivesaggregates_20252026.csv').decode())):
    iso[can(r['player_id'])] += [float(r['category_iso_count'] or 0), float(r['points'] or 0), float(r['total_drives'] or 0)]
def creator(p): a = od.get(can(p)); return float(a[0] / a[1]) if a is not None and a[1] > 0 else 0.
def creator_iso(p):
    a = iso.get(can(p)); g = od.get(can(p))
    if a is None or a[2] <= 0 or g is None or g[1] <= 0: return 0.
    return float(a[0] / g[1] * a[1] / a[2])
chance_info = {}; poss = collections.defaultdict(lambda: [0., 0]); games_all = set(); shots = collections.defaultdict(list)
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        d = json.loads(z.read(n))
        for c in d['chances']: chance_info[c['id']] = dict(start=c['startFrame'], pts=c['ptsScored'], off=c['offTeamId'], dfn=c['defTeamId'])
        for p_ in d['possessions']:
            k = (p_['gameId'], p_['offTeamId']); poss[k][0] += p_['ptsScored']; poss[k][1] += 1; games_all.add(p_['gameId'])
        for s in d['shots']: shots[s['chanceId']].append(s)
def net(g, t):
    opp = [k for k in poss if k[0] == g and k[1] != t][0]
    return 100 * (poss[g, t][0] / poss[g, t][1] - poss[opp][0] / poss[opp][1]), 100 * poss[opp][0] / poss[opp][1]

def build_rows(trig, ep):
    by = collections.defaultdict(list)
    for q in trig: by[q['chance']].append(q)
    rows = []
    for ch in sorted(by):
        qs = sorted(by[ch], key=lambda q: (q['frame'], FORD[q['family']], q['target'], q['screener'])); g = qs[0]['game']
        prim = next((q for q in qs if (g, ch, q['frame']) in pos and np.isfinite(ep[pos[g, ch, q['frame']]])), None)
        if prim is None: continue
        f0 = prim['frame']; i0 = pos[g, ch, f0]; iW = pos.get((g, ch, f0 + 50))
        if iW is None or not np.isfinite(ep[iW]): continue
        sec = [q for q in qs if f0 < q['frame'] <= f0 + 125 and ((q['target'], q['screener']) != (prim['target'], prim['screener']) or q['family'] != prim['family'])]
        r = dict(game=g, chance=ch, off=team[ch][0], dfn=team[ch][1], f0=f0, iW=iW, dEP=float(ep[iW] - ep[i0]), stifled=bool(ep[iW] - ep[i0] <= 0),
                 r=float(y[iW] - ep[iW]), pts=chance_info[ch]['pts'], sg=None)
        if sec:
            fS = sec[0]['frame']; s0 = pos.get((g, ch, fS)); s1 = pos.get((g, ch, fS + 50))
            if s0 is not None and s1 is not None and np.isfinite(ep[s0]) and np.isfinite(ep[s1]):
                r.update(sg=float(ep[s1] - ep[s0]), s0=s0, sfam=sec[0]['family'], clockS=float(X[s0, 0]), tS=(fS - chance_info[ch]['start']) / 25)
        rows.append(r)
    return rows

perms = np.array(list(itertools.permutations(range(5))))
def traits(i):
    o, d = xy[i, :5], xy[i, 5:]; dist = np.linalg.norm(o[:, None] - d[None], axis=-1)
    cost = dist[np.arange(5)[None, :], perms].sum(1); a = perms[np.argmin(cost)]
    return dict(tightness=float(dist[np.arange(5), a].mean()), ball_pressure=float(dist[ci[i]].min()),
                paint=float(np.linalg.norm(d - rim[i], axis=1).mean()), activity=float(np.linalg.norm(vel[i, 5:], axis=1).mean()))

def ols(Xm, yv):
    return np.linalg.lstsq(Xm, yv, rcond=None)[0]
def boot_coef(Xm, yv, games, col):
    gg = np.unique(games); gi = [np.flatnonzero(games == g) for g in gg]; rng = np.random.default_rng(SEED); b = np.empty(DRAWS)
    for k in range(DRAWS):
        ix = np.concatenate([gi[j] for j in rng.integers(0, len(gg), len(gg))]); b[k] = ols(Xm[ix], yv[ix])[col]
    est = float(ols(Xm, yv)[col]); p = float(min(1., 2 * min((b <= 0).sum() + 1, (b >= 0).sum() + 1) / (DRAWS + 1)))
    return dict(estimate=est, ci95=np.quantile(b, [.025, .975]).tolist(), p_two_sided=p, n=len(yv), games=len(gg))
def perm_spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); rho = float(spearmanr(a, b)[0]); rng = np.random.default_rng(SEED)
    null = np.array([spearmanr(a[rng.permutation(len(a))], b)[0] for _ in range(DRAWS)])
    return dict(rho=rho, p_two_sided=float(((np.abs(null) >= abs(rho) - 1e-12).sum() + 1) / (DRAWS + 1)), n=len(a))

def analysis(job):
    name, trig, kind = job; ep = EPS[kind]; rows = build_rows(TRIG[trig], ep)
    ref = {r['chance']: r for r in AX6P_ROWS['primary_forward' if kind == 'forward' else 'sens_A_held'] if not r['resolved']}
    assert {r['chance'] for r in rows} == set(ref) and all(r['stifled'] == ref[r['chance']]['stifled'] and abs(r['dEP'] - ref[r['chance']]['dEP']) < 1e-12 for r in rows)
    R = dict(analysis=name, ep=kind, primaries_live=len(rows), stifled=sum(r['stifled'] for r in rows))
    # H1
    h = [r for r in rows if r['sg'] is not None]; g1 = np.array([r['game'] for r in h])
    Xm = np.column_stack([np.ones(len(h)), [r['stifled'] for r in h], [r['clockS'] for r in h], [r['tS'] for r in h], [r['sfam'] == 'picks' for r in h], [r['sfam'] == 'handoffs' for r in h]]).astype(float)
    R['H1'] = dict(boot_coef(Xm, np.array([r['sg'] for r in h]), g1, 1), raw_gap=float(np.mean([r['sg'] for r in h if r['stifled']]) - np.mean([r['sg'] for r in h if not r['stifled']])),
                   coefficients=dict(zip(['intercept', 'stifled', 'shot_clock_s', 'seconds_in_chance', 'picks', 'handoffs'], ols(Xm, np.array([r['sg'] for r in h])).tolist())))
    # H2
    for r in rows:
        lu = ids[r['iW'], :5]; r['creator'] = max(creator(p) for p in lu); r['creator_iso'] = max(creator_iso(p) for p in lu)
    g2 = np.array([r['game'] for r in rows]); st = np.array([r['stifled'] for r in rows], float); rv = np.array([r['r'] for r in rows])
    for key in ('creator', 'creator_iso'):
        c = np.array([r[key] for r in rows]); cz = (c - c.mean()) / c.std()
        Xm = np.column_stack([np.ones(len(rows)), cz, st, cz * st])
        R['H2' if key == 'creator' else 'H2_sens_iso'] = dict(interaction=boot_coef(Xm, rv, g2, 3), creator_main=boot_coef(Xm, rv, g2, 1), creator_mean=float(c.mean()), creator_sd=float(c.std()))
    # H3
    tg = collections.defaultdict(list)
    for r in rows:
        if r['stifled']: tg[r['game'], r['off']].append(r['r'])
    keys = sorted(tg); eff = [float(np.mean(tg[k])) for k in keys]; nr = [net(*k)[0] for k in keys]
    R['H3'] = dict(perm_spearman(eff, nr), team_games=[dict(game=k[0], team=k[1], efficiency=e, net_rating=n_, n=len(tg[k])) for k, e, n_ in zip(keys, eff, nr)])
    # H4
    m = [r for r in rows if r['stifled'] and r['sg'] is not None]; g4 = np.array([r['game'] for r in m]); mm = np.array([r['sg'] <= 0 for r in m]); pt = np.array([r['pts'] for r in m], float)
    games = sorted({r['game'] for r in rows}); P100 = {g: sum(poss[k][1] for k in poss if k[0] == g) for g in games}
    gi = {g: np.flatnonzero(g4 == g) for g in games}; rng = np.random.default_rng(SEED); bd = []; bt = []
    def stat(sel_games):
        ix = np.concatenate([gi[g] for g in sel_games]); a, b = pt[ix][mm[ix]], pt[ix][~mm[ix]]
        freq = len(ix) / sum(P100[g] for g in sel_games) * 100
        d = a.mean() - b.mean() if len(a) and len(b) else np.nan; return d, .10 * freq * d
    d0, t0 = stat(games)
    for _ in range(DRAWS):
        d, t = stat([games[j] for j in rng.integers(0, len(games), len(games))]); bd.append(d); bt.append(t)
    bd = np.array(bd); bt = np.array(bt); ok_ = np.isfinite(bd)
    tgd = collections.defaultdict(list)
    for r in m: tgd[r['game'], r['dfn']].append(r['sg'] <= 0)
    dk = sorted(tgd)
    R['H4'] = dict(n=len(m), multi_suppressed=int(mm.sum()), points_multi=float(pt[mm].mean()), points_secondary_gained=float(pt[~mm].mean()), difference=d0,
                   ci95=np.quantile(bd[ok_], [.025, .975]).tolist(), p_two_sided=float(min(1., 2 * min((bd[ok_] <= 0).sum() + 1, (bd[ok_] >= 0).sum() + 1) / (ok_.sum() + 1))),
                   per100_for_plus10pp=t0, per100_ci95=np.quantile(bt[ok_], [.025, .975]).tolist(),
                   stifled_with_secondary_per100=len(m) / sum(P100.values()) * 100,
                   team=perm_spearman([np.mean(tgd[k]) for k in dk], [net(k[0], k[1])[1] for k in dk]))
    # H5
    tr = [dict(traits(r['iW']), sg=r['sg'], game=r['game']) for r in m]; g5 = np.array([t['game'] for t in tr]); sgv = np.array([t['sg'] for t in tr]); R['H5'] = {}
    for k in ('tightness', 'ball_pressure', 'paint', 'activity'):
        v = np.array([t[k] for t in tr]); vz = (v - v.mean()) / v.std()
        R['H5'][k] = dict(boot_coef(np.column_stack([np.ones(len(v)), vz]), sgv, g5, 1), mean=float(v.mean()), sd=float(v.std()))
    ps = sorted(R['H5'], key=lambda k: R['H5'][k]['p_two_sided']); run_ = 0.
    for j, k in enumerate(ps):
        run_ = max(run_, min(1., (4 - j) * R['H5'][k]['p_two_sided'])); R['H5'][k]['p_holm'] = run_
    # exploratory: post-stifle shooters
    sh = collections.defaultdict(list)
    for r in rows:
        if r['stifled']:
            for s in sorted(shots[r['chance']], key=lambda s: s['startFrame']):
                if s['startFrame'] > r['f0'] + 50 and s['shotQuality'] is not None:  # first scored-quality shot after the stifle point, same chance (exploratory)
                    sh[can(s['shooterId'])].append((s['shotQuality'] / 100 * (3 if s['three'] else 2), (3 if s['three'] else 2) * bool(s['outcome']))); break
    R['post_stifle_shots'] = sum(len(v) for v in sh.values()); R['post_stifle_shooters'] = len(sh)
    R['exploratory_post_stifle_shooters'] = sorted([dict(player=p, shots=len(v), mean_expected_points=float(np.mean([a for a, b in v])), field_goal_points_per_shot=float(np.mean([b for a, b in v])), season_od_points_per_game=creator(p)) for p, v in sh.items() if len(v) >= 3], key=lambda d: -d['shots'])
    return R

res = par.pmap(analysis, [('forward', 'O0', 'forward'), ('held', 'A', 'held')])
F, H = res
fam = {'H2': F['H2']['interaction']['p_two_sided'], 'H3': F['H3']['p_two_sided'], 'H4': F['H4']['p_two_sided']}
holm = {}; run_ = 0.
for j, k in enumerate(sorted(fam, key=fam.get)):
    run_ = max(run_, min(1., (3 - j) * fam[k])); holm[k] = run_
sgn = lambda a, b: np.sign(a) == np.sign(b)
decision = dict(
    H1_confirmed=bool(F['H1']['ci95'][1] < 0 and H['H1']['ci95'][1] < 0),
    H2_safety_net=bool(F['H2']['interaction']['ci95'][0] > 0 and holm['H2'] < .05 and sgn(F['H2']['interaction']['estimate'], H['H2']['interaction']['estimate'])),
    H3_net_rating=bool(holm['H3'] < .05 and sgn(F['H3']['rho'], H['H3']['rho'])),
    H4_value=bool(F['H4']['ci95'][1] < 0 and holm['H4'] < .05 and sgn(F['H4']['difference'], H['H4']['difference'])),
    H5_traits={k: bool(F['H5'][k]['p_holm'] < .05 and sgn(F['H5'][k]['estimate'], H['H5'][k]['estimate'])) for k in F['H5']},
    holm_H2_H4=holm)
names = {}
for r in csv.DictReader(io.StringIO(z.read('acb_shotsaggregates_20252026.csv').decode())): names[can(r['player_id'])] = r['player_name']
for R in res:
    for d in R['exploratory_post_stifle_shooters']: d['name'] = names.get(d['player'])
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX6Q/PREREG.json'), forward=F, held=H, decision=decision))
print(json.dumps(decision, indent=1, default=str))
