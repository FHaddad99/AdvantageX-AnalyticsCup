"""AX8G value of dribbling (preregistered). Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, zipfile, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'AdvantageX_AX7Z'))
from axlib import store, prereg
import numpy as np
from scipy.spatial import ConvexHull
import scope
PRE = prereg.check(root / 'AdvantageX_AX8G/PREREG.json', 'a01a2deaaf6430c169645772c7c09d90b9c0c534bb1e06d9fa9926a1b97aa67c')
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
# ---------------- passes
z = zipfile.ZipFile(base); PS = collections.defaultdict(list); npass = 0
for n in sorted(z.namelist()):
    if n.startswith('__') or not n.endswith('_dynamic_events.json'): continue
    for e in json.loads(z.read(n))['passes']:
        if e.get('complete') and not e.get('inbounds') and e.get('startFrame') is not None and e.get('chanceId'):
            PS[(int(e['gameId']), e['chanceId'])].append(e); npass += 1
chstates = collections.defaultdict(list)
for i in range(N): chstates[(gs[i], chn[i])].append(i)
def near(L, f):
    if f is None or not L: return -1
    q = min(L, key=lambda q: abs(fr[q] - f)); return q if abs(fr[q] - f) <= 5 else -1
PF = np.zeros((len(I), 4)); used = 0; partial = 0; PASSREC = []
for k, i in enumerate(I):
    L = chstates[(gs[i], chn[i])]
    for e in PS.get((gs[i], chn[i]), []):
        if not (fr[i] <= e['startFrame'] < fr[i] + 25): continue
        PF[k, 0] += 1
        a, c_ = near(L, e['startFrame']), near(L, e['endFrame'])
        pa, rc = can(e['passerId']), can(e['receiverId']) if e.get('receiverId') is not None else None
        if a < 0 or c_ < 0 or pa not in list(ids[a, :5]) or rc not in list(ids[c_, :5]): partial += 1; continue
        pi_, ri_ = list(ids[a, :5]).index(pa), list(ids[c_, :5]).index(rc)
        PF[k, 1:] += S[c_, ri_, :3] - S[a, pi_, :3]; used += 1
# ---------------- dribbles
DR = collections.defaultdict(list); TOUCH = {}; ndr = 0
for n in sorted(z.namelist()):
    if n.startswith('__') or not n.endswith('_dynamic_events.json'): continue
    d = json.loads(z.read(n))
    for t_ in d['touches']: TOUCH[t_['id']] = t_
    for e in d['dribbles']:
        if e.get('chanceId') and e.get('frame') is not None: DR[(int(e['gameId']), e['chanceId'])].append(e); ndr += 1
bytouch = collections.defaultdict(list)
for L_ in DR.values():
    for e in L_: bytouch[e.get('touchId')].append(e)
NUM = {}
for tid, L_ in bytouch.items():
    for k_, e in enumerate(sorted(L_, key=lambda e: (e['frame'], e['id'])), 1): NUM[e['id']] = (k_, tid)
DF = np.zeros((len(I), 3))
for k, i in enumerate(I):
    hid = ids[i, ci[i]]
    nd = sum(1 for e in DR.get((gs[i], chn[i]), []) if fr[i] <= e['frame'] < fr[i] + 25 and can(e['ballhandlerId']) == hid)
    if nd: DF[k] = [nd, nd * dS[k, ci[i], 0], nd * dS[k, ci[i], 1]]
MA = {'M3': np.column_stack([B, MV, SPm, PF]), 'M4': np.column_stack([B, MV, SPm, PF, DF])}
HA = logo(MA, y, g)
T4 = test(HA, y, g, 'M3', 'M4', 62081)
r2A = {m: float(1 - ((HA[m] - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()) for m in MA}
def rawcoef(A):
    mu, sd = A.mean(0), A.std(0) + 1e-12; b = ols((A - mu) / sd, y); return b[1:] / sd
c3 = rawcoef(MA['M3']); cM2 = c3[-14:-4]; cP = c3[-4:]
kept = T4['kept']; c4 = rawcoef(MA['M4']); cD = c4[-3:]
if kept: cM2 = c4[-17:-7]; cP = c4[-7:-3]
# pass values for all used passes (descriptive distribution)
# shot selection (descriptive, provider shot quality minus EP at release)
SHV = []
for n in sorted(z.namelist()):
    if n.startswith('__') or not n.endswith('_dynamic_events.json'): continue
    for e in json.loads(z.read(n))['shots']:
        L = chstates.get((int(e['gameId']), e.get('chanceId')))
        if not L: continue
        a = near(L, e.get('startFrame'))
        if a < 0 or not hc[a] or not np.isfinite(EP[a]) or e.get('shotQuality') is None: continue
        SHV.append(e['shotQuality'] / 100 * (3 if e['three'] else 2) - EP[a])
SHV = np.array(SHV)
HC_ = np.array([cM2[0], cM2[1], cM2[2], cM2[6], cM2[8]]); OC_ = np.array([cM2[3], cM2[4], cM2[5], cM2[7], cM2[9]])
# ---------------- P2: value of each dribble (handler coefficients of the kept model)
P2U = []
for (G_, c_), L_ in DR.items():
    Ls = chstates.get((G_, c_))
    if not Ls: continue
    for e in L_:
        k_, tid = NUM[e['id']]
        if k_ == 1:
            t_ = TOUCH.get(tid); f0 = t_['startFrame'] if t_ else None
        else:
            f0 = sorted(bytouch[tid], key=lambda q: (q['frame'], q['id']))[k_ - 2]['frame']
        a = near(Ls, f0); b = near(Ls, e['frame'])
        if a < 0 or b < 0 or a == b or not (hc[a] and hc[b]): continue
        h_ = can(e['ballhandlerId'])
        if h_ not in list(ids[a, :5]) or h_ not in list(ids[b, :5]): continue
        qa, qb = list(ids[a, :5]).index(h_), list(ids[b, :5]).index(h_)
        P2U.append(dict(id=e['id'], a=int(a), b=int(b), game=int(G_), num=int(k_), value=float((S[b, qb] - S[a, qa]) @ HC_), secs=float((fr[b] - fr[a]) / 25)))
BINS = [(1, 2, '1-2'), (3, 5, '3-5'), (6, 9, '6-9'), (10, 10 ** 6, '10+')]
pg = np.array([u['game'] for u in P2U]); pv_ = np.array([u['value'] for u in P2U]); pn = np.array([u['num'] for u in P2U])
dr2 = np.random.default_rng(62082).integers(0, len(GAMES), (2000, len(GAMES)))
gix = {G: np.where(pg == G)[0] for G in GAMES}
def binmean(idx, lo, hi):
    m = (pn[idx] >= lo) & (pn[idx] <= hi); return float(pv_[idx][m].mean()) if m.any() else float('nan')
P2 = {}
for lo, hi, nm in BINS:
    allm = binmean(np.arange(len(pv_)), lo, hi); bs_ = []
    for d in dr2:
        v_ = binmean(np.concatenate([gix[GAMES[k]] for k in d]), lo, hi)
        if np.isfinite(v_): bs_.append(v_)
    P2[nm] = dict(n=int(((pn >= lo) & (pn <= hi)).sum()), mean=allm, ci=np.quantile(bs_, [.025, .975]).tolist(), cost=bool(np.quantile(bs_, .975) < 0))
dd = []
for d in dr2:
    idx = np.concatenate([gix[GAMES[k]] for k in d]); a_, b_ = binmean(idx, 10, 10 ** 6), binmean(idx, 1, 2)
    if np.isfinite(a_) and np.isfinite(b_): dd.append(a_ - b_)
DIM = dict(diff_10plus_minus_1to2=binmean(np.arange(len(pv_)), 10, 10 ** 6) - binmean(np.arange(len(pv_)), 1, 2), ci=np.quantile(dd, [.025, .975]).tolist())
DIM['diminishing'] = bool(DIM['ci'][1] < 0)
# share of handler value that happens between dribbles (descriptive): handler step value in windows with >=1 dribble vs all
hv = np.array([dS[k, ci[i]] @ HC_ for k, i in enumerate(I)])
share = float(hv[DF[:, 0] > 0].sum() / hv.sum()) if hv.sum() != 0 else float('nan')
showdr = bool(kept or DIM['diminishing'] or any(v['cost'] for v in P2.values()))
VD = json.loads((root / 'AdvantageX_AX8B/viewer_data.json').read_text()); rows = {}
for r in VD['states']: rows.setdefault(r['play'], []).append(r)
VA = []; keptA = True; VPASS = []; VSKIP = [0]; VDRB = []
CHR = {}
for n in sorted(z.namelist()):
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        for c in json.loads(z.read(n))['chances']: CHR[c['id']] = c
for p in VD['plays']:
    R = sorted(rows[p['play']], key=lambda r: r['i'])
    P = np.array([[[r[f'x{q}'], r[f'y{q}']] for q in range(10)] for r in R], float); Sv = svals(P, np.array([41.75, 0.0]))
    step = np.zeros((len(R), 5))
    for k in range(1, len(R)):
        dk = Sv[k] - Sv[k - 1]; h = R[k - 1]['h']
        for q in range(5): step[k, q] = float(dk[q] @ (HC_ if q == h else OC_))
    k0 = CHR[p['chance']]; t0f_ = max(k0['startFrame'], k0['frontcourtFrame'] or k0['startFrame'])
    DMARK = {}
    if showdr:
        for e in DR.get((int(p['game']), p['chance']), []):
            kd = int(round((e['frame'] - t0f_) / 5))
            if e['frame'] < t0f_ or kd >= len(R) or kd < 1: continue
            DMARK[kd] = NUM[e['id']][0]; VDRB.append(dict(play=p['play'], t=R[kd]['t'], num=NUM[e['id']][0]))
            if kept:   # dribble terms of M4, applied to the 1 s after the bounce (display approximation of the window feature)
                hq = next((R[q]['h'] for q in range(kd, max(-1, kd - 6), -1) if R[q]['h'] >= 0), -1)
                if hq < 0: continue
                ke = min(kd + 5, len(R) - 1)
                step[kd, hq] += float(cD[0] + cD[1] * (Sv[ke, hq, 0] - Sv[kd, hq, 0]) + cD[2] * (Sv[ke, hq, 1] - Sv[kd, hq, 1]))
    if True:
        k0 = CHR[p['chance']]; t0f = max(k0['startFrame'], k0['frontcourtFrame'] or k0['startFrame'])
        for e in sorted(PS.get((int(p['game']), p['chance']), []), key=lambda e: e['startFrame']):
            if e['startFrame'] < t0f or e.get('endFrame') is None: continue
            kr, kc = int(round((e['startFrame'] - t0f) / 5)), int(round((e['endFrame'] - t0f) / 5))
            if kr < 1 or kc >= len(R): VSKIP[0] += 1; continue
            pa = next((R[q]['h'] for q in range(kr, max(-1, kr - 6), -1) if R[q]['h'] >= 0), -1)   # last holder up to the release (ball is in flight at release)
            rc = next((R[q]['h'] for q in range(kc, min(len(R), kc + 6)) if R[q]['h'] >= 0 and R[q]['h'] != pa), -1)   # first new holder from the catch
            if pa < 0 or rc < 0 or pa == rc: VSKIP[0] += 1; continue
            val = float(cP[0] + cP[1:] @ (Sv[kc, rc, :3] - Sv[kr, pa, :3])); step[kr, pa] += val; VPASS.append(dict(play=p['play'], t=R[kr]['t'], passer=int(pa), receiver=int(rc), value=round(val, 4)))
    for k, r in enumerate(R):
        w = step[max(1, k - 4):k + 1].sum(0) if k > 0 else np.zeros(5)
        VA.append(dict(play=p['play'], i=r['i'], d=int(DMARK.get(k, 0)), **{f'v{q}': round(float(w[q]), 4) for q in range(5)}))
(out / 'va_viewer.json').write_text(json.dumps(dict(kept=keptA, model='M4' if kept else 'M3', passes=VPASS, dribbles=VDRB, rows=VA), sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX8G/PREREG.json'), n_units=int(len(I)), dribbles_total=ndr,
     windows_with_dribble=int((DF[:, 0] > 0).sum()), held_r2=r2A, test=T4, kept=kept, dribble_coefficients=dict(per_dribble=float(cD[0]), x_own_space=float(cD[1]), x_toward_rim=float(cD[2])),
     P2_units=len(P2U), P2=P2, diminishing=DIM, handler_value_share_in_dribble_windows=share, share_of_windows_with_dribble=float((DF[:, 0] > 0).mean()), display=showdr,
     viewer_passes=len(VPASS), viewer_dribbles=len(VDRB), handler_coefficients=[float(x) for x in HC_]))
(out / 'dribble_values.json').write_text(json.dumps([{k: (round(v, 4) if isinstance(v, float) else v) for k, v in u.items()} for u in P2U], sort_keys=True, separators=(',', ':')) + '\n')
print(json.dumps(dict(r2=r2A, test=T4, cD=cD.tolist(), P2=P2, DIM=DIM, share=share, n2=len(P2U), show=showdr), indent=1))
