"""AX6O multi-label action linkage. Usage: python build.py MASTER ROOT OUT (OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1)."""
import sys, pathlib, hashlib, json, collections, itertools
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, par, prereg, tiers
import numpy as np
PRE = prereg.check(root / 'AdvantageX_AX6O/PREREG.json', 'e25b10979cad563ec37a74ed0269fa60dd2df1b35e75a9887fac90ab487c88c3')
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')

# ---- AX6K detection machinery (authenticated prefix, own namespace) ----
for f in ['AdvantageX_AX6K/build.py', 'AdvantageX_AX6K/grid_metrics.json', 'AdvantageX_AX6K/triggers.json', 'AdvantageX_AX6K/selection.json',
          'AdvantageX_AX6J/score.npy.gz', 'AdvantageX_AX6J/events.json', 'AdvantageX_AX6J/summary.json', 'AdvantageX_AX6J/fit_receipts.json', 'AdvantageX_AX6J/triggers.json']:
    store.authenticated(root, f)
_k = (root / 'AdvantageX_AX6K/build.py').read_text(); _k = _k[:_k.index('metrics=[];chosen=[]')]
assert hashlib.sha256(_k.encode()).hexdigest() == '7c47744f0bf7144726e60f2e35cfbd50bb627624195254dddbf3ddfcfdbb3681'
K = {'__name__': 'AX6K_prefix'}; sys.argv = ['AX6K', str(base), str(root), str(out / '_scratch')]
exec(compile(_k, 'AX6K_authenticated_prefix', 'exec'), K)
F, chron, configs, ev = K['F'], K['chron'], K['configs'], K['ev']
cfg_by = {c['name']: c for c in configs}
grid = store.load_json(root, 'AdvantageX_AX6K/grid_metrics.json')
O0 = store.load_json(root, 'AdvantageX_AX6K/triggers.json')['selected']
sel6k = {(q['game'], q['family']): q['config'] for q in store.load_json(root, 'AdvantageX_AX6K/selection.json')}

def f1(tp, p, e): return 2 * tp / (p + e) if p + e else 0.
def odds(p): p = min(max(p, 1e-12), 1 - 1e-12); return p / (1 - p)
def rel(q):
    cfg = cfg_by[q['config']]; t = K['adjust'](K['threshold'][q['game'], q['family']], cfg['mult'])
    return odds(q['score']) / odds(t)

# ---- O1: recall-floor selection from prior games only ----
choice = []
for gi, g in enumerate(chron):
    for f in F:
        if gi == 0: pick = 'baseline'; obj = None
        else:
            def prior(name):
                m = [q for q in grid if q['family'] == f and q['config'] == name and q['game'] in chron[:gi]]
                tp10 = sum(q['tp10'] for q in m); tp25 = sum(q['tp25'] for q in m); p = sum(q['pred'] for q in m); e = sum(q['events'] for q in m); o = sum(q['observable25'] for q in m)
                return (f1(tp10, p, e), f1(tp25, p, e), tp10 / p if p else 0.), (tp25 / o if o else 0.)
            ok = [c for c in configs if prior(c['name'])[1] >= .85]
            pick = max(ok, key=lambda c: prior(c['name'])[0])['name'] if ok else 'baseline'; obj = dict(rank=list(prior(pick)[0]), prior_observable_recall25=prior(pick)[1])
        choice.append(dict(game=g, family=f, config=pick, ax6k_config=sel6k[g, f], objective=obj))

def detect_job(job):
    g, f, name = job; return K['detect'](g, F.index(f), cfg_by[name])
jobs = [(c['game'], c['family'], c['config']) for c in choice]
det = par.pmap(detect_job, jobs)
O1 = []
for (g, f, name), pp in zip(jobs, det):
    for q in pp: q['config'] = name
    O1.extend(pp)
for q in O0: q['config'] = sel6k[q['game'], q['family']]
for q in O0 + O1: q['rel'] = rel(q)

def resolve(trig, conflict):
    keep = []; by = collections.defaultdict(list)
    for q in sorted(trig, key=lambda q: (-q['rel'], q['row'], q['pair'], q['family'])):
        if any(conflict(q, k) for k in by[q['chance']]): continue
        by[q['chance']].append(q); keep.append(q)
    return sorted(keep, key=lambda q: (q['game'], q['row'], q['pair'], q['family']))
O2 = resolve(O1, lambda a, b: a['family'] != b['family'] and {a['target'], a['screener']} == {b['target'], b['screener']} and abs(a['frame'] - b['frame']) <= 10)
O3 = resolve(O1, lambda a, b: a['family'] == b['family'] and a['screener'] == b['screener'] and a['target'] != b['target'] and abs(a['frame'] - b['frame']) <= 10)
CAND = {'O0': sorted(O0, key=lambda q: (q['game'], q['row'], q['pair'], q['family'])), 'O1': sorted(O1, key=lambda q: (q['game'], q['row'], q['pair'], q['family'])), 'O2': O2, 'O3': O3}

# ---- evaluation (AX6K matching, one-to-one per family/chance/participants) ----
tuned = chron[1:]
def counts(trig, g, f):
    p = [q for q in trig if q['game'] == g and q['family'] == f]; e = [v for v in ev if v['game'] == g and v['family'] == f]
    m10 = len(K['match'](p, e, 10)); m25 = len(K['match'](p, e, 25))
    return dict(pred=len(p), events=len(e), tp10=m10, tp25=m25, observable25=sum(v['observable25'] for v in e))
C = {n: {(g, f): counts(t, g, f) for g in chron for f in F} for n, t in CAND.items()}
def pooled(n, games, fams=F):
    s = collections.Counter()
    for g in games:
        for f in fams: s.update(C[n][g, f])
    return dict(s, f1_10=f1(s['tp10'], s['pred'], s['events']), f1_25=f1(s['tp25'], s['pred'], s['events']),
                precision10=s['tp10'] / s['pred'] if s['pred'] else 0., observable_recall25=s['tp25'] / s['observable25'] if s['observable25'] else 0.)
def clusters(trig, lo, hi):
    by = collections.defaultdict(list)
    for i, q in enumerate(trig): by[q['chance']].append(i)
    return [(i, j) for js in by.values() for i, j in itertools.combinations(js, 2)
            if (trig[i]['target'], trig[i]['screener']) != (trig[j]['target'], trig[j]['screener']) and lo <= abs(trig[i]['frame'] - trig[j]['frame']) <= hi]
def pairs_metric(trig, games):
    a = [q for q in trig if q['game'] in games]; b = [v for v in ev if v['game'] in games]; ma = {}
    for f in F:
        ai = [i for i, q in enumerate(a) if q['family'] == f]; bi = [j for j, v in enumerate(b) if v['family'] == f]
        for i, j in K['match']([a[i] for i in ai], [b[j] for j in bi], 25): ma[ai[i]] = bi[j]
    r = {}
    for name, lo, hi in [('concurrent', 0, 25), ('sequential', 26, 75)]:
        pc = clusters(a, lo, hi); src = set(clusters(b, lo, hi))
        joint = [(i, j) for i, j in pc if i in ma and j in ma and tuple(sorted((ma[i], ma[j]))) in src]
        r[name] = dict(pred=len(pc), source=len(src), matched=len(joint), weak_precision=len(joint) / len(pc) if pc else 0., recall=len(joint) / len(src) if src else 0.)
    return r

summary = dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX6O/PREREG.json'), tuned_games=tuned, forward_games=chron, candidates={}, screen={}, qualify={}, decision={})
for n in CAND:
    summary['candidates'][n] = dict(all=pooled(n, tuned), **{f: pooled(n, tuned, [f]) for f in F},
                                    per_game={str(g): pooled(n, [g])['f1_10'] for g in tuned}, pairs=pairs_metric(CAND[n], tuned), triggers_tuned=sum(q['game'] in tuned for q in CAND[n]))
def game_arrays(n):
    return np.array([[sum(C[n][g, f][k] for f in F) for k in ('tp10', 'pred', 'events')] for g in tuned], float)
R = game_arrays('O0')
def dF1(A, B):  # rows: games; columns tp, pred, events
    a = A.sum(0); b = B.sum(0); return f1(*a) - f1(*b)
for n in ['O1', 'O2', 'O3']:
    A = game_arrays(n); per = [f1(*A[i]) - f1(*R[i]) for i in range(len(tuned))]
    d = dF1(A, R); summary['screen'][n] = dict(tier=1, delta_f1=d, games_improved=int(sum(x > 0 for x in per)), games=len(tuned), per_game=per,
                                               passed=bool(d > 0 and sum(x > 0 for x in per) >= 4), note='exploratory screen; cannot promote')
    if summary['screen'][n]['passed']:
        rng = np.random.default_rng(tiers.SEED); ix = rng.integers(0, len(tuned), (tiers.DRAWS, len(tuned)))
        bs = np.array([dF1(A[r], R[r]) for r in ix]); ci = np.quantile(bs, [.025, .975]).tolist()
        c = summary['candidates'][n]; c0 = summary['candidates']['O0']
        guards = dict(ci_above_zero=bool(ci[0] > 0), handoff_observable_recall25=c['handoffs']['observable_recall25'],
                      handoff_ok=bool(c['handoffs']['observable_recall25'] >= .80), family_f1_drop={f: c0[f]['f1_10'] - c[f]['f1_10'] for f in F})
        guards['families_ok'] = bool(all(v <= .02 for v in guards['family_f1_drop'].values()))
        summary['qualify'][n] = dict(tier=2, delta_f1=d, ci95=ci, **guards, promote=bool(guards['ci_above_zero'] and guards['handoff_ok'] and guards['families_ok']))
prom = [n for n, q in summary['qualify'].items() if q['promote']]
policy = max(prom, key=lambda n: summary['qualify'][n]['delta_f1']) if prom else 'O0'
summary['decision'] = dict(promoted=prom, recognition_policy=policy, stop_rule_applied=not prom)

# ---- value linkage for the standing policy (descriptive) ----
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
a = store.prediction(root, 'AdvantageX_AX6M', 'forward', 'HLGS'); EP = (a[:, 1:4] * a[:, 4:]).sum(1)
pos = {(int(s[0]), str(s[1]), int(s[2])): i for i, s in enumerate(V['state'])}
def ep_at(q, dt):
    i = pos.get((q['game'], q['chance'], q['frame'] + dt)); return float(EP[i]) if i is not None and np.isfinite(EP[i]) else None
rows = []; by = collections.defaultdict(list)
for q in CAND[policy]: by[q['chance']].append(q)
for ch, qs in by.items():
    qs.sort(key=lambda q: (q['frame'], q['family'], q['target'], q['screener'])); first = qs[0]['frame']
    for k, q in enumerate(qs):
        prev = [p for p in qs[:k] if 0 < q['frame'] - p['frame'] <= 75 and ((p['target'], p['screener']) != (q['target'], q['screener']) or p['family'] != q['family'])]
        rows.append(dict(game=q['game'], chance=ch, frame=q['frame'], family=q['family'], target=q['target'], screener=q['screener'], rel=q['rel'],
                         order=k, role='secondary' if prev else 'primary', follows=[[p['family'], p['frame']] for p in prev],
                         ep0=ep_at(q, 0), ep25=ep_at(q, 25), ep50=ep_at(q, 50), ep75=ep_at(q, 75)))
lk = [r for r in rows if r['ep0'] is not None]
def mean(v): v = [x for x in v if x is not None]; return float(np.mean(v)) if v else None
summary['linkage'] = dict(policy=policy, triggers=len(rows), linked_to_value_state=len(lk), coverage=len(lk) / len(rows) if rows else 0.,
    chances=len(by), chances_with_secondary=sum(any(r['role'] == 'secondary' and r['chance'] == c for r in rows) for c in by),
    by_role={role: dict(n=sum(r['role'] == role for r in lk), **{k: mean([r[k] for r in lk if r['role'] == role]) for k in ('ep0', 'ep25', 'ep50', 'ep75')}) for role in ('primary', 'secondary')},
    by_family={f: dict(n=sum(r['family'] == f for r in lk), **{k: mean([r[k] for r in lk if r['family'] == f]) for k in ('ep0', 'ep25', 'ep50', 'ep75')}) for f in F},
    note='descriptive; HLGS forward EP at the trigger state and 1/2/3 s later in the same chance; secondary = within 3 s after an earlier action by a different pair or family')
sc_ = out / '_scratch'
if sc_.exists() and not any(sc_.iterdir()): sc_.rmdir()
dump('selection.json', choice); dump('triggers.json', CAND); dump('linkage_rows.json', rows); dump('summary.json', summary)
print(json.dumps(dict(screen={n: (round(s['delta_f1'], 4), s['games_improved'], s['passed']) for n, s in summary['screen'].items()},
                      qualify=summary['qualify'], decision=summary['decision']), indent=1, default=str))
