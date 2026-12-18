"""AX8D spacing and screen value added (preregistered). Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, zipfile, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'AdvantageX_AX7Z'))
from axlib import store, prereg
import numpy as np
from scipy.spatial import ConvexHull
import scope
PRE = prereg.check(root / 'AdvantageX_AX8D/PREREG.json', '60f4792f5ae1a034241857578b3eb2db397f9e909ed68b375b216a34a7feff17')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); ci = np.asarray(V['ci']); rim = np.asarray(V['rim'], float)
ids = np.asarray(V['ids']); can = V['can']
EP = (lambda a: (a[:, 1:4] * a[:, 4:]).sum(1))(store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'))
gs = np.array([int(s[0]) for s in st]); chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st])
GAMES = sorted(set(gs.tolist())); key = {(gs[i], chn[i], fr[i]): i for i in range(N)}
def ahead(i, d):
    for e in (0, -5, 5, -1, 1, -2, 2, -3, 3, -4, 4):
        j = key.get((gs[i], chn[i], fr[i] + d + e))
        if j is not None: return j
    return -1
nx = np.array([key.get((gs[i], chn[i], fr[i] + 25), -1) for i in range(N)])
hc = np.array([scope.keep(base, 'HC', chn[i], X[i, 0]) for i in range(N)])
R3 = 22.15
def svals(P, R):
    """(...,10,2) positions, (...,2) rim -> (...,5,5): own space, -rim distance, space beyond arc, spacing (capped 25), beyond-arc flag"""
    d = np.linalg.norm(P[..., :5, None, :] - P[..., None, 5:, :], axis=-1).min(-1)
    dr = np.linalg.norm(P[..., :5, :] - R[..., None, :], axis=-1)
    tm = np.linalg.norm(P[..., :5, None, :] - P[..., None, :5, :], axis=-1) + np.eye(5) * 1e9
    return np.stack([d, -dr, np.where(dr > R3, d, 0.0), np.minimum(tm.min(-1), 25.0), (dr > R3).astype(float)], -1)
S = svals(xy, rim)
use = hc & (nx >= 0) & np.isfinite(EP) & np.isfinite(EP[np.maximum(nx, 0)])
I = np.where(use)[0]; J = nx[I]; y = EP[J] - EP[I]
dS = S[J] - S[I]
hand = np.zeros((len(I), 5), bool); hand[np.arange(len(I)), ci[I]] = True
def rolesum(k): return np.column_stack([(dS[..., k] * hand).sum(1), (dS[..., k] * ~hand).sum(1)])
MV = np.column_stack([rolesum(0)[:, 0], rolesum(1)[:, 0], rolesum(2)[:, 0], rolesum(0)[:, 1], rolesum(1)[:, 1], rolesum(2)[:, 1]])
SPm = np.column_stack([rolesum(3), rolesum(4)])            # handler s4, off s4, handler s5, off s5
def hull(P):
    try: return ConvexHull(P).volume
    except Exception: return 0.0
offm = ~hand
lev_sp = np.array([S[i, :, 3][offm[k]].mean() for k, i in enumerate(I)])
lev_arc = np.array([S[i, :, 4][offm[k]].sum() for k, i in enumerate(I)])
lev_hull = np.array([hull(xy[i, :5]) for i in I])
SPl = np.column_stack([lev_sp, lev_arc, lev_hull])
B = np.column_stack([X[I], EP[I]]); g = gs[I]
def ols(A, yy):
    A1 = np.column_stack([np.ones(len(A)), A]); return np.linalg.lstsq(A1, yy, rcond=None)[0]
def pred(A, b): return np.column_stack([np.ones(len(A)), A]) @ b
def logo(MODELS, yy, gg):
    HO = {m: np.full(len(yy), np.nan) for m in MODELS}
    for G in GAMES:
        te = gg == G; tr = ~te
        if te.sum() == 0: continue
        for m, A in MODELS.items():
            if A.shape[1] == 0: HO[m][te] = yy[tr].mean(); continue
            mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-12
            HO[m][te] = pred((A[te] - mu) / sd, ols((A[tr] - mu) / sd, yy[tr]))
    return HO
def test(HO, yy, gg, ref, m, seed):
    G = [G for G in GAMES if (gg == G).any()]
    s = {k: np.array([((HO[k] - yy)[gg == q] ** 2).sum() for q in G]) for k in (ref, m)}; n = np.array([(gg == q).sum() for q in G])
    rel = s[m].sum() / s[ref].sum() - 1
    dr = np.random.default_rng(seed).integers(0, len(G), (2000, len(G)))
    bs = np.array([s[m][d].sum() / s[ref][d].sum() - 1 for d in dr]); lo, hi = np.quantile(bs, [.025, .975])
    better = int(((s[m] / n) < (s[ref] / n)).sum())
    return dict(rel_mse=float(rel), ci=[float(lo), float(hi)], games_better=better, games=len(G), kept=bool(hi < 0 and better >= 7))
MA = {'M1': np.column_stack([B, MV]), 'M2_move': np.column_stack([B, MV, SPm]), 'M2_level': np.column_stack([B, MV, SPl])}
HA = logo(MA, y, g)
TA = {m: test(HA, y, g, 'M1', m, 62051) for m in ('M2_move', 'M2_level')}
# exploratory (not preregistered, reported as such): which half of the spacing-move block carries the gain
MX = {'M1': MA['M1'], 'X_offball_spacing': np.column_stack([B, MV, SPm[:, [1, 3]]]), 'X_handler_spacing': np.column_stack([B, MV, SPm[:, [0, 2]]])}
HX = logo(MX, y, g); TX = {m: test(HX, y, g, 'M1', m, 62051) for m in ('X_offball_spacing', 'X_handler_spacing')}
r2A = {m: float(1 - ((HA[m] - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()) for m in MA}
# coefficients for display
def rawcoef(A):
    mu, sd = A.mean(0), A.std(0) + 1e-12; b = ols((A - mu) / sd, y); return b[1:] / sd
cM2 = rawcoef(MA['M2_move'])[-10:]; cM1 = rawcoef(MA['M1'])[-6:]
COEF2 = dict(handler=dict(own_space=cM2[0], toward_rim=cM2[1], space_beyond_arc=cM2[2], spacing=cM2[6], beyond_arc=cM2[8]),
             off_ball=dict(own_space=cM2[3], toward_rim=cM2[4], space_beyond_arc=cM2[5], spacing=cM2[7], beyond_arc=cM2[9]))
COEF2 = {r: {k: float(v) for k, v in d.items()} for r, d in COEF2.items()}
cL = rawcoef(MA['M2_level'])[-3:]
# ---------------- part B: screens
z = zipfile.ZipFile(base); EVT = []
for n in sorted(z.namelist()):
    if n.startswith('__') or not n.endswith('_dynamic_events.json'): continue
    d = json.loads(z.read(n))
    for kind, uk, sk, dk, ck in (('pick', 'ballhandlerId', 'screenerId', 'ballhandlerDefId', 'bhrDefType'),
                                 ('off_ball_screen', 'cutterId', 'screenerId', 'cutterDefId', 'cutterDefType'),
                                 ('handoff', 'receiverId', 'setterId', 'receiverDefId', 'receiverDefType')):
        for e in d.get(kind + 's' if kind != 'off_ball_screen' else 'off_ball_screens', []):
            EVT.append((kind, e['id'], int(e['gameId']), e['chanceId'], int(e['frame']), can(e[uk]), can(e[sk]), can(e[dk]) if e.get(dk) is not None else None, e.get(ck) or 'none'))
chstates = collections.defaultdict(list)
for i in range(N): chstates[(gs[i], chn[i])].append(i)
SC = []
drop = collections.Counter()
for kind, eid, gm, ch, f, u, s, dd, cov in EVT:
    L = chstates.get((gm, ch))
    if not L: drop['no_chance_states'] += 1; continue
    i = min(L, key=lambda q: abs(fr[q] - f))
    if abs(fr[i] - f) > 5: drop['no_anchor'] += 1; continue
    if not hc[i]: drop['not_half_court'] += 1; continue
    j = ahead(i, 50)
    if j < 0: drop['no_end'] += 1; continue
    o = list(ids[i, :5])
    if u not in o or s not in o or u == s: drop['user_or_screener_missing'] += 1; continue
    if not (np.isfinite(EP[i]) and np.isfinite(EP[j])): drop['ep'] += 1; continue
    ui, si = o.index(u), o.index(s)
    dl = list(ids[i, 5:])
    di = 5 + dl.index(dd) if dd in dl else 5 + int(np.argmin(np.linalg.norm(xy[i, 5:] - xy[i, ui], axis=1)))
    win = [q for q in L if abs(fr[q] - fr[i]) <= 10]
    contact = min(float(np.linalg.norm(xy[q, si] - xy[q, di])) for q in win)
    SC.append(dict(id=eid, kind=kind, game=gm, chance=ch, frame=f, i=i, j=j, user=int(u), screener=int(s), cov=cov,
                   s1t=float(S[i, ui, 0]), rimd=float(-S[i, ui, 1]), clock=float(X[i, 0]), gain=float(S[j, ui, 0] - S[i, ui, 0]),
                   contact=contact, y2=float(EP[j] - EP[i])))
n_sc = len(SC); gB = np.array([r['game'] for r in SC])
covc = collections.Counter(r['cov'] for r in SC); COVS = sorted(c for c, k in covc.items() if k >= 30)
def onehot(vals, cats): return np.array([[1.0 if v == c else 0.0 for c in cats] for v in vals])
TY = onehot([r['kind'] for r in SC], ['pick', 'off_ball_screen', 'handoff'])[:, 1:]
CV = onehot([r['cov'] if r['cov'] in COVS else '_other' for r in SC], COVS + ['_other'])[:, 1:]
EX = np.column_stack([TY, CV, [[r['s1t'], r['rimd'], r['clock']] for r in SC]])
gain = np.array([r['gain'] for r in SC])
Eg = logo({'E': EX}, gain, gB)['E']; eff = gain - Eg
y2 = np.array([r['y2'] for r in SC]); B2 = np.column_stack([X[[r['i'] for r in SC]], EP[[r['i'] for r in SC]]])
HS1 = logo({'S0': B2, 'S1': np.column_stack([B2, eff])}, y2, gB); TS1 = test(HS1, y2, gB, 'S0', 'S1', 62052)
ctc = np.array([r['contact'] for r in SC])
HS2 = logo({'C0': np.zeros((n_sc, 0)), 'C1': ctc[:, None]}, eff, gB); TS2 = test(HS2, eff, gB, 'C0', 'C1', 62053)
A1 = np.column_stack([B2, eff]); mu, sd = A1.mean(0), A1.std(0) + 1e-12; b_eff = float((ols((A1 - mu) / sd, y2)[1:] / sd)[-1])
b_ctc = float(np.polyfit(ctc, eff, 1)[0])
for k, r in enumerate(SC): r.update(expected_gain=float(Eg[k]), eff=float(eff[k]), ep_equiv=float(b_eff * eff[k]))
byk = {kd: dict(n=int(sum(1 for r in SC if r['kind'] == kd)), mean_gain=float(np.mean([r['gain'] for r in SC if r['kind'] == kd])),
                eff_sd=float(np.std([r['eff'] for r in SC if r['kind'] == kd]))) for kd in ('pick', 'off_ball_screen', 'handoff')}
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX8D/PREREG.json'),
     part_A=dict(n_units=int(len(I)), held_r2=r2A, tests=TA, exploratory_split=TX, spacing_move_kept=TA['M2_move']['kept'], spacing_level_kept=TA['M2_level']['kept'],
                 coefficients_M2_move=COEF2, level_coefficients=dict(mean_offball_spacing=float(cL[0]), offball_beyond_arc=float(cL[1]), hull_area=float(cL[2]))),
     part_B=dict(n_events_total=len(EVT), n_used=n_sc, dropped=dict(drop), coverage_categories=COVS, by_kind=byk,
                 expected_gain_r2=float(1 - ((gain - Eg) ** 2).sum() / ((gain - gain.mean()) ** 2).sum()),
                 H_S1=TS1, H_S2=TS2, eff_to_ep=b_eff, contact_slope_ft_per_ft=b_ctc,
                 contact_quantiles=np.quantile(ctc, [.1, .5, .9]).tolist(), eff_sd=float(eff.std()))))
HC_ = np.array([cM2[0], cM2[1], cM2[2], cM2[6], cM2[8]]); OC_ = np.array([cM2[3], cM2[4], cM2[5], cM2[7], cM2[9]])
VD = json.loads((root / 'AdvantageX_AX8B/viewer_data.json').read_text()); rows = {}
for r in VD['states']: rows.setdefault(r['play'], []).append(r)
VA = []; keptA = TA['M2_move']['kept']
for p in VD['plays']:
    R = sorted(rows[p['play']], key=lambda r: r['i'])
    P = np.array([[[r[f'x{q}'], r[f'y{q}']] for q in range(10)] for r in R], float); Sv = svals(P, np.array([41.75, 0.0]))
    step = np.zeros((len(R), 5))
    for k in range(1, len(R)):
        dk = Sv[k] - Sv[k - 1]; h = R[k - 1]['h']
        for q in range(5): step[k, q] = float(dk[q] @ (HC_ if q == h else OC_))
    for k, r in enumerate(R):
        w = step[max(1, k - 4):k + 1].sum(0) if k > 0 else np.zeros(5)
        VA.append(dict(play=p['play'], i=r['i'], **{f'v{q}': round(float(w[q]), 4) for q in range(5)}))
(out / 'va_viewer.json').write_text(json.dumps(dict(kept=keptA, model='M2_move' if keptA else 'M1', rows=VA), sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
(out / 'screens.json').write_text(json.dumps([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ('i', 'j')} for r in SC],
                                  sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
print(json.dumps(dict(A=dict(r2=r2A, tests=TA, coef=COEF2), B=dict(n=n_sc, drop=dict(drop), S1=TS1, S2=TS2, b_eff=b_eff, b_ctc=b_ctc, byk=byk)), indent=1))
