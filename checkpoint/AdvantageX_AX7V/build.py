"""AX7V measurement-validity battery. Usage: python build.py MASTER ROOT OUT  (runs tracking_conf.py into OUT first if needed)"""
import sys, pathlib, hashlib, json, zipfile, collections, subprocess
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg, par
import numpy as np
PRE = prereg.check(root / 'AdvantageX_AX7V/PREREG.json', '4e83084e9479d4bfd5073a27e5e1e45948b2727f3550423534137800af54dcb9')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')
if not (out / 'tracking_conf.npz').exists():
    subprocess.run([sys.executable, '-B', str(root / 'AdvantageX_AX7V/tracking_conf.py'), str(base), str(root), str(out)], check=True)
TC = np.load(out / 'tracking_conf.npz')
# AX6Q authenticated prefix (brings AX6P -> AX6F states, EPS, TRIG, build_rows, boot_coef, pos)
store.authenticated(root, 'AdvantageX_AX6Q/build.py')
_q = (root / 'AdvantageX_AX6Q/build.py').read_text(); _q = _q[:_q.index('def analysis(job):')]
assert hashlib.sha256(_q.encode()).hexdigest() == '8b038c6e6bff5ddfe3d605cac6f72f1f01bfa20d8c51bd53c3c008b1eca6aadd'
Q = {'__name__': 'AX6Q_prefix'}; sys.argv = ['AX6Q', str(base), str(root), str(out)]
exec(compile(_q, 'AX6Q_authenticated_prefix', 'exec'), Q)
for p in [out / '_scratch']:
    if p.exists() and not any(p.iterdir()): p.rmdir()
V = Q['V']; EPS = Q['EPS']; st = V['state']; N = len(st); y = np.asarray(V['y'], float); X = np.asarray(V['X'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci']); xy = np.asarray(V['xy'], float)
EP = (lambda a: (a[:, 1:4] * a[:, 4:]).sum(1))(store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS')); assert np.allclose(EP, EPS['held'], equal_nan=True)
gs = np.array([int(s[0]) for s in st]); chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st]); GAMES = sorted(set(gs.tolist())); GI = np.searchsorted(GAMES, gs)
SEED = 62031; DR = 2000
z = zipfile.ZipFile(base); CH = {}; SH = collections.defaultdict(list); usable = []
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        d = json.loads(z.read(n))
        for c in d['chances']:
            CH[c['id']] = c
            usable.append(dict(usable=c['usable'], transition=c['transition'], pts=c['ptsScored'], st=c['startType']))
        for s in d['shots']: SH[s['possessionId']].append(s['startFrame'])
trans = np.array([bool(CH[c]['transition']) for c in chn]); alldet = TC['det_frac'] == 1; clock = X[:, 0]
xr = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz')['xrest'].astype(float)
def gboot(fn, draws=DR, seed=SEED):
    rng = np.random.default_rng(seed); return [fn(np.bincount(rng.integers(0, len(GAMES), len(GAMES)), minlength=len(GAMES)).astype(float)) for _ in range(draws)]
def wls_slope(xv, yv, w):
    W = w.sum(); mx = (w * xv).sum() / W; my = (w * yv).sum() / W; return float((w * (xv - mx) * (yv - my)).sum() / (w * (xv - mx) ** 2).sum())
# ---------- T1 calibration ----------
def cal(mask, w):
    ww = w[GI] * mask; return wls_slope(EP, y, ww), float((ww * (y - EP)).sum() / ww.sum())
def cal_job(args):
    name, mask = args; est = cal(mask, np.ones(len(GAMES))); B = np.array(gboot(lambda w: cal(mask, w)))
    s_ci = np.nanquantile(B[:, 0], [.025, .975]).tolist(); b_ci = np.nanquantile(B[:, 1], [.025, .975]).tolist()
    flag = bool(s_ci[1] < .8 or s_ci[0] > 1.2 or b_ci[1] < -.02 or b_ci[0] > .02)
    return dict(group=name, n=int(mask.sum()), slope=est[0], slope_ci95=s_ci, bias=est[1], bias_ci95=b_ci, flag=flag)
groups = [('all', np.ones(N, bool)), ('shot clock <=8', clock <= 8), ('shot clock 8-16', (clock > 8) & (clock <= 16)), ('shot clock >16', clock > 16),
          ('transition', trans), ('half-court', ~trans), ('all 10 detected', alldet), ('not all detected', ~alldet)]
T1 = dict(groups=par.pmap(cal_job, groups))
pg = []
for j, g in enumerate(GAMES):
    m = gs == g; cs = np.unique(chn[m]); rng = np.random.default_rng(SEED + j); idx = {c: np.where(m & (chn == c))[0] for c in cs}; bs = []
    for _ in range(DR):
        ii = np.concatenate([idx[c] for c in rng.choice(cs, len(cs))]); bs.append((wls_slope(EP[ii], y[ii], np.ones(len(ii))), float((y[ii] - EP[ii]).mean())))
    bs = np.array(bs); s = wls_slope(EP[m], y[m], np.ones(m.sum())); b = float((y[m] - EP[m]).mean())
    sc = np.quantile(bs[:, 0], [.025, .975]).tolist(); bc = np.quantile(bs[:, 1], [.025, .975]).tolist()
    pg.append(dict(game=g, n=int(m.sum()), slope=s, slope_ci95=sc, bias=b, bias_ci95=bc, flag=bool(sc[1] < .8 or sc[0] > 1.2 or bc[1] < -.02 or bc[0] > .02)))
T1['games'] = pg
# ---------- AX7E machinery ----------
car = ids[np.arange(N), ci]
nxt_ok = np.r_[(chn[1:] == chn[:-1]) & (np.diff(fr) == 5) & (car[1:] == car[:-1]), False]
DIM = {'SEP': (X[:, 11], True), 'BEAT': (X[:, 13], False)}; QQ = {k: np.quantile(v, [.1, .5, .9]) for k, (v, h) in DIM.items()}
def episodes(k, need=2):
    v, high = DIM[k]; q = QQ[k]; adv = v >= q[2] if high else v <= q[0]; E = []
    for i in range(1, N - need + 1):
        if not adv[i - 1] and all(adv[i:i + need]) and all(nxt_ok[i - 1:i + need - 1]):
            s0 = i + need - 1; path = [s0]
            while len(path) <= 25 and nxt_ok[path[-1]]: path.append(path[-1] + 1)
            E.append(path)
    return E
def t50(k, E, w):
    v, high = DIM[k]; med = QQ[k][1]; sg = 1 if high else -1
    if not E: return None, None
    ex = np.full((len(E), 26), np.nan)
    for i, p in enumerate(E): ex[i, :len(p)] = sg * (v[np.array(p)] - med)
    wg = w[GI[[p[0] for p in E]]]; run = np.isfinite(ex)
    m = np.array([(wg * np.where(run[:, l], ex[:, l], 0)).sum() / max((wg * run[:, l]).sum(), 1e-12) for l in range(26)]); R = m / m[0]
    b = np.where(R <= .5)[0]; return (float(b[0] * .2) if len(b) else None), float(R[10])
def t50_job(args):
    name, k, E = args; est = t50(k, E, np.ones(len(GAMES))); B = [t50(k, E, w) for w in gboot(lambda w: w)]
    tb = np.array([np.nan if b[0] is None else b[0] for b in B]); r2 = np.array([b[1] for b in B])
    return dict(variant=name, dim=k, episodes=len(E), T50=est[0], T50_ci95=np.nanquantile(tb, [.025, .975]).tolist() if np.isfinite(tb).any() else None, undefined_draws=int(np.isnan(tb).sum()), R2s=est[1], R2s_ci95=np.quantile(r2, [.025, .975]).tolist())
E2 = {k: episodes(k, 2) for k in DIM}; E3 = {k: episodes(k, 3) for k in DIM}
sub = lambda E, m: [p for p in E if m[p[0]]]
jobs = []
for k in DIM:
    jobs += [('primary', k, E2[k]), ('three-state onset', k, E3[k]), ('all 10 detected at onset', k, sub(E2[k], alldet)),
             ('shot clock <=8 at onset', k, sub(E2[k], clock <= 8)), ('shot clock >8 at onset', k, sub(E2[k], clock > 8)),
             ('transition', k, sub(E2[k], trans)), ('half-court', k, sub(E2[k], ~trans))]
T50R = par.pmap(t50_job, jobs)
# ---------- AX7D carry ----------
POS = {c: CH[c]['possessionId'] for c in CH}; tau = np.full(N, np.nan)
for i in range(N):
    nx = [f for f in SH[POS[chn[i]]] if f >= fr[i]]
    if nx: tau[i] = (min(nx) - fr[i]) / 25
ns = ~np.isfinite(tau)
def carry(mask, w):
    ww = w[GI].astype(float); e = EP - (ww * EP).sum() / ww.sum(); o = []
    for lo, hi in [(0, 1), (1, 2)]:
        m = mask & ~ns & (np.nan_to_num(tau, nan=-1) >= lo) & (np.nan_to_num(tau, nan=-1) < hi); o.append(wls_slope(e, xr, ww * m))
    return o
def carry_job(args):
    name, mask = args; est = carry(mask, np.ones(len(GAMES))); B = np.array(gboot(lambda w: carry(mask, w)))
    return dict(variant=name, carry_0_1=est[0], ci_0_1=np.quantile(B[:, 0], [.025, .975]).tolist(), carry_1_2=est[1], ci_1_2=np.quantile(B[:, 1], [.025, .975]).tolist())
CARRY = par.pmap(carry_job, [('primary', np.ones(N, bool)), ('all 10 detected', alldet), ('shot clock <=8', clock <= 8), ('shot clock >8', clock > 8), ('transition', trans), ('half-court', ~trans)])
# ---------- T6 suppression H1 variants ----------
build_rows, boot_coef, pos, TRIG = Q['build_rows'], Q['boot_coef'], Q['pos'], Q['TRIG']
def h1(kind, trig, variant, drop_game=None, draws=10000):
    rows = [r for r in build_rows(TRIG[trig], EPS[kind]) if r['sg'] is not None and (drop_game is None or r['game'] != drop_game)]
    if variant in ('V1', 'V3'): rows = [r for r in rows if fr[r['s0']] >= r['f0'] + 50]
    stf = lambda r: (r['dEP'] <= -.02) if variant == 'V4' else r['stifled']
    if variant == 'V4': rows = [r for r in rows if r['dEP'] <= -.02 or r['dEP'] > 0]
    cols = [np.ones(len(rows)), [stf(r) for r in rows], [r['clockS'] for r in rows], [r['tS'] for r in rows], [r['sfam'] == 'picks' for r in rows], [r['sfam'] == 'handoffs' for r in rows]]
    if variant in ('V2', 'V3'): cols.append([EPS[kind][r['s0']] for r in rows])
    Xm = np.column_stack(cols).astype(float); g1 = np.array([r['game'] for r in rows])
    Q['DRAWS'] = draws; b = boot_coef(Xm, np.array([r['sg'] for r in rows]), g1, 1); Q['DRAWS'] = 10000
    return dict(b, stifled_n=int(sum(stf(r) for r in rows)))
def h1_job(args): return (args, h1(*args))
hj = [(kind, trig, v) for kind, trig in [('forward', 'O0'), ('held', 'A')] for v in ('V0', 'V1', 'V2', 'V3', 'V4')]
H1 = {f'{a[0]}_{a[2]}': r for a, r in par.pmap(h1_job, hj)}
H1['stands'] = bool(H1['held_V3']['ci95'][1] < 0 and H1['forward_V3']['estimate'] < 0)
assert abs(H1['held_V0']['estimate'] - json.loads((root / 'AdvantageX_AX6Q/summary.json').read_text())['held']['H1']['estimate']) < 1e-12
# ---------- T5 one-game influence ----------
def drop_job(g):
    w = np.ones(len(GAMES)); w[GAMES.index(g)] = 0; r = dict(game=g)
    for k in DIM: r[f'T50_{k}'] = t50(k, E2[k], w)[0]
    c = carry(np.ones(N, bool), w); r['carry_0_1'] = c[0]; r['carry_1_2'] = c[1]
    hh = h1('held', 'A', 'V0', drop_game=g, draws=200); r['H1_held'] = hh['estimate']
    return r
T5 = par.pmap(drop_job, GAMES)
T5ok = all((r['T50_SEP'] is not None and r['T50_SEP'] < 2.5) and (r['T50_BEAT'] is not None and r['T50_BEAT'] < 2.5) and r['carry_0_1'] > 0 and r['H1_held'] < 0 for r in T5)
# ---------- T7 selection ----------
def summ(rows): return dict(chances=len(rows), transition_share=float(np.mean([r['transition'] for r in rows])), pts_per_chance=float(np.mean([r['pts'] for r in rows])), start_types=dict(collections.Counter(r['st'] for r in rows)))
T7 = dict(included=summ([r for r in usable if r['usable']]), excluded=summ([r for r in usable if not r['usable']]))
# ---------- verdicts ----------
prim = {(r['dim']): r for r in T50R if r['variant'] == 'primary'}
def inside(v, ci): return ci is not None and v is not None and ci[0] <= v <= ci[1]
T2 = dict(T50={k: inside(next(r['T50'] for r in T50R if r['dim'] == k and r['variant'] == 'all 10 detected at onset'), prim[k]['T50_ci95']) for k in DIM},
          carry=dict(c01=inside(CARRY[1]['carry_0_1'], CARRY[0]['ci_0_1']), c12=inside(CARRY[1]['carry_1_2'], CARRY[0]['ci_1_2'])),
          calibration=inside(next(g['slope'] for g in T1['groups'] if g['group'] == 'all 10 detected'), next(g['slope_ci95'] for g in T1['groups'] if g['group'] == 'all'))
          or abs(next(g['slope'] for g in T1['groups'] if g['group'] == 'all 10 detected') - next(g['slope'] for g in T1['groups'] if g['group'] == 'all')) < .05)
T3 = {k: {v: bool(r['T50'] is not None and abs(r['T50'] - prim[k]['T50']) <= .4 + 1e-9 and r['R2s'] <= .5) for v in ('three-state onset', 'all 10 detected at onset') for r in T50R if r['dim'] == k and r['variant'] == v} for k in DIM}
T4 = [dict(r, differs=bool(r['T50_ci95'] is not None and not (r['T50_ci95'][0] <= prim[r['dim']]['T50'] <= r['T50_ci95'][1]))) for r in T50R if r['variant'] not in ('primary', 'three-state onset', 'all 10 detected at onset')]
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX7V/PREREG.json'), games=GAMES, tracking=dict(states=N, all10_detected_share=float(alldet.mean()), mean_pred_error_ft=float(TC['err_mean'].mean()), carrier_pred_error_ft=float(TC['err_carrier'].mean())),
     T1=T1, T50=T50R, carry=CARRY, H1=H1, T5=dict(drops=T5, all_hold=T5ok), T7=T7, verdicts=dict(T1_flagged_groups=[g['group'] for g in T1['groups'] if g['flag']], T1_flagged_games=[g['game'] for g in T1['games'] if g['flag']], T2=T2, T3=T3, T4_differs=[(r['dim'], r['variant']) for r in T4 if r['differs']], T5_all_hold=T5ok, H1_stands=H1['stands'])))
print(json.dumps(dict(T1=[(g['group'], round(g['slope'], 3), [round(x, 3) for x in g['slope_ci95']], round(g['bias'], 4), g['flag']) for g in T1['groups']], games=[(g['game'], round(g['slope'], 2), round(g['bias'], 3), g['flag']) for g in T1['games']]), indent=0))
for r in T50R: print(r['dim'], r['variant'], r['episodes'], r['T50'], r['T50_ci95'], round(r['R2s'], 3))
for r in CARRY: print('carry', r['variant'], round(r['carry_0_1'], 3), [round(x, 3) for x in r['ci_0_1']], round(r['carry_1_2'], 3), [round(x, 3) for x in r['ci_1_2']])
for k, v in H1.items():
    if k != 'stands': print('H1', k, round(v['estimate'], 4), [round(x, 4) for x in v['ci95']], v['n'], v['stifled_n'])
print('H1 stands', H1['stands'], 'T5', T5ok, 'T2', T2, 'T3', T3); print(T7)
