"""AX7D recovery speed: carry-over of the near-term edge into possession value by time to the next shot. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, zipfile, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg, par
import numpy as np
PRE = prereg.check(root / 'AdvantageX_AX7D/PREREG.json', '2cdd13c0f7c6cee3ae1d653a39ecee97c6db957f8cb4df1f1d88a35559c02cfb')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
SEED = 62031
assert hashlib.sha256((root / 'AdvantageX_AX7C/curve_predictions.npz').read_bytes()).hexdigest() == json.loads((root / 'REPLAY_SPEC.json').read_text())['replay_expected']['AdvantageX_AX7C']['curve_predictions.npz']
xr = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz')['xrest'].astype(float)
z = zipfile.ZipFile(base); dates = {}; SH = collections.defaultdict(list); POS = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        d = json.loads(z.read(n))
        for c in d['chances']: POS[c['id']] = c['possessionId']
        for s in d['shots']: SH[s['possessionId']].append(s['startFrame'])
    if n.endswith('_game_data.json') and not n.startswith('__'):
        dd = json.loads(z.read(n)); dates[dd['gameId']] = dd['date']
st = V['state']; N = len(st); gs = np.array([int(s[0]) for s in st]); fr = np.array([int(s[2]) for s in st])
tau = np.full(N, np.nan)
for k, s in enumerate(st):
    nxt = [f for f in SH[POS[str(s[1])]] if f >= fr[k]]
    if nxt: tau[k] = (min(nxt) - fr[k]) / 25
ns = ~np.isfinite(tau); tz = np.where(ns, 0., tau)
a6 = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); EP = (a6[:, 1:4] * a6[:, 4:]).sum(1)
GAMES = sorted(set(gs.tolist())); CHRON = sorted(GAMES, key=dates.get)
BINS = [(0, 1), (1, 2), (2, 4), (4, 8), (8, np.inf)]
def bin_slopes(w):
    """game-weighted slopes of xrest on e within tau bins; w = per-game weights (bootstrap counts)"""
    ww = w[np.searchsorted(GAMES, gs)]; e = EP - (ww * EP).sum() / ww.sum(); outv = []
    masks = [(~ns) & (tz >= lo) & (tz < hi) for lo, hi in BINS] + [ns]
    for m in masks:
        W = ww * m; ex = (W * e).sum() / W.sum(); yx = (W * xr).sum() / W.sum()
        outv.append(float((W * (e - ex) * (xr - yx)).sum() / (W * (e - ex) ** 2).sum()))
    return outv
def boot_slopes(seeds):
    o = []
    for sd in seeds:
        rng = np.random.default_rng(sd); o.append(bin_slopes(np.bincount(rng.integers(0, len(GAMES), len(GAMES)), minlength=len(GAMES)).astype(float)))
    return o
full = bin_slopes(np.ones(len(GAMES)))
bs = np.array([r for blk in par.pmap(boot_slopes, [list(range(SEED * 10 + i, SEED * 10 + 10000, 4)) for i in range(4)]) for r in blk])
labels = ['0-1 s', '1-2 s', '2-4 s', '4-8 s', '8+ s', 'no later shot']
counts = [int(((~ns) & (tz >= lo) & (tz < hi)).sum()) for lo, hi in BINS] + [int(ns.sum())]
descriptive = [dict(bin=l, n=c, slope=full[i], ci95=np.quantile(bs[:, i], [.025, .975]).tolist()) for i, (l, c) in enumerate(zip(labels, counts))]
HGRID = np.exp(np.linspace(np.log(.25), np.log(20), 80))
def design(idx, mu, h):
    e = EP[idx] - mu; X = np.column_stack([np.ones(len(idx)), ns[idx].astype(float), np.where(ns[idx], 0, e * np.exp(-tz[idx] / h) if h else e), np.where(ns[idx], e, 0)])
    return X
def fit(train):
    tr = np.where(np.isin(gs, train))[0]; mu = EP[tr].mean()
    X0 = np.column_stack([np.ones(len(tr)), ns[tr].astype(float), EP[tr] - mu]); b0 = np.linalg.lstsq(X0, xr[tr], rcond=None)[0]
    best = None
    for h in HGRID:
        X = design(tr, mu, h); b = np.linalg.lstsq(X, xr[tr], rcond=None)[0]; sse = float(((X @ b - xr[tr]) ** 2).sum())
        if best is None or sse < best[0] - 1e-12: best = (sse, h, b)
    return mu, b0, best[1], best[2]
def fold(job):
    kind, g, train = job; mu, b0, h, b1 = fit(train); te = np.where(gs == g)[0]
    p0 = np.column_stack([np.ones(len(te)), ns[te].astype(float), EP[te] - mu]) @ b0; p1 = design(te, mu, h) @ b1
    return kind, g, len(te), float(((p0 - xr[te]) ** 2).mean()), float(((p1 - xr[te]) ** 2).mean()), float(h)
jobs = [('held', g, [x for x in GAMES if x != g]) for g in GAMES] + [('forward', g, [x for x in CHRON if dates[x] < dates[g]]) for g in CHRON if sum(dates[x] < dates[g] for x in CHRON) >= 3]
res = par.pmap(fold, jobs)
def boot(per, draws=10000):
    d = np.array([x[0] for x in per]); w = np.array([x[1] for x in per], float); rng = np.random.default_rng(SEED); ix = rng.integers(0, len(d), (draws, len(d)))
    return dict(delta=float((d * w).sum() / w.sum()), ci95=np.quantile((d[ix] * w[ix]).sum(1) / w[ix].sum(1), [.025, .975]).tolist(), games_better=int((d < 0).sum()), games=len(d))
V2 = {}
for kind in ('held', 'forward'):
    rr = [r for r in res if r[0] == kind]
    V2[kind] = dict(per_game=[dict(game=r[1], n=r[2], C0=r[3], C1=r[4], h=r[5]) for r in rr], C1_vs_C0=boot([(r[4] - r[3], r[2]) for r in rr]))
H = V2['held']['C1_vs_C0']; supported = bool(H['games_better'] >= 7 and H['ci95'][1] < 0 and V2['forward']['C1_vs_C0']['delta'] < 0)
mu, b0, hfull, b1 = fit(GAMES)
R = dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX7D/PREREG.json'), games=GAMES, descriptive=descriptive, validation=V2, decay_supported=supported,
         full_fit=dict(h=float(hfull), half_life_s=float(np.log(2) * hfull), carry_at_zero=float(b1[2]), carry_no_shot=float(b1[3]), constant_carry=float(b0[2])),
         states=dict(total=N, with_later_shot=int((~ns).sum()), tau_median=float(np.median(tz[~ns]))))
if supported:
    def hb(seeds):
        o = []
        for sd in seeds:
            rng = np.random.default_rng(sd); pick = [GAMES[i] for i in rng.integers(0, len(GAMES), len(GAMES))]
            tr = np.concatenate([np.where(gs == g)[0] for g in pick]); mu_ = EP[tr].mean(); best = None
            for h in HGRID:
                X = design(tr, mu_, h); b = np.linalg.lstsq(X, xr[tr], rcond=None)[0]; sse = float(((X @ b - xr[tr]) ** 2).sum())
                if best is None or sse < best[0] - 1e-12: best = (sse, h)
            o.append(best[1])
        return o
    hh = np.array([x for blk in par.pmap(hb, [list(range(SEED * 100 + i, SEED * 100 + 2000, 4)) for i in range(4)]) for x in blk])
    R['half_life_ci95'] = (np.log(2) * np.quantile(hh, [.025, .975])).tolist()
dump('summary.json', R)
print('supported', supported, H, V2['forward']['C1_vs_C0']); print(R['full_fit'], R.get('half_life_ci95'))
for d in descriptive: print(d['bin'], d['n'], round(d['slope'], 3), [round(x, 3) for x in d['ci95']])
