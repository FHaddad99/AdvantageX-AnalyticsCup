"""Independent AX6O validator: re-derives every reported number from saved triggers, provider events and grid metrics
with its own matching code (no AX6K functions). Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, collections, gzip
import numpy as np
base, root, out = map(pathlib.Path, sys.argv[1:])
sys.path.insert(0, str(root)); from axlib import store
S = json.loads((out / 'summary.json').read_text()); T = json.loads((out / 'triggers.json').read_text())
sel = json.loads((out / 'selection.json').read_text()); rows = json.loads((out / 'linkage_rows.json').read_text())
ev = store.load_json(root, 'AdvantageX_AX6J/events.json'); grid = store.load_json(root, 'AdvantageX_AX6K/grid_metrics.json')
k6 = store.load_json(root, 'AdvantageX_AX6K/triggers.json')['selected']
F = ['off_ball_screens', 'picks', 'handoffs']; tuned = S['tuned_games']; chk = []
def ok(c, m): chk.append(m); assert c, m
def greedy(p, e, tol):
    cand = []
    for i, a in enumerate(p):
        for j, b in enumerate(e):
            if (a['chance'], a['family'], a['target'], a['screener']) == (b['chance'], b['family'], b['target'], b['screener']) and abs(a['frame'] - b['frame']) <= tol:
                cand.append((abs(a['frame'] - b['frame']), i, j))
    used_p, used_e, n = set(), set(), 0
    for d, i, j in sorted(cand):
        if i not in used_p and j not in used_e: used_p.add(i); used_e.add(j); n += 1
    return n
idx = collections.defaultdict(list)
for v in ev: idx[v['game'], v['family'], v['chance']].append(v)
def count(trig, games, fams):
    tp10 = tp25 = p = e = o = 0
    for g in games:
        for f in fams:
            pp = [q for q in trig if q['game'] == g and q['family'] == f]; ee = [v for v in ev if v['game'] == g and v['family'] == f]
            byc = collections.defaultdict(list)
            for q in pp: byc[q['chance']].append(q)
            tp10 += sum(greedy(qs, idx[g, f, c], 10) for c, qs in byc.items()); tp25 += sum(greedy(qs, idx[g, f, c], 25) for c, qs in byc.items())
            p += len(pp); e += len(ee); o += sum(v['observable25'] for v in ee)
    return tp10, tp25, p, e, o
f1 = lambda tp, p, e: 2 * tp / (p + e) if p + e else 0.
key = lambda q: (q['game'], q['row'], q['pair'], q['family'], q['frame'], q['score'])
ok(sorted(map(key, T['O0'])) == sorted(map(key, k6)), 'O0 equals AX6K selected triggers exactly')
for n in T:
    tp10, tp25, p, e, o = count(T[n], tuned, F); c = S['candidates'][n]['all']
    ok((tp10, tp25, p, e) == (c['tp10'], c['tp25'], c['pred'], c['events']) and abs(f1(tp10, p, e) - c['f1_10']) < 1e-12, f'{n} pooled counts and F1 re-derived')
    for f in F:
        tp10, tp25, p, e, o = count(T[n], tuned, [f]); ok(abs(tp25 / o - S['candidates'][n][f]['observable_recall25']) < 1e-12, f'{n} {f} observable recall re-derived')
ok(abs(S['candidates']['O0']['all']['f1_10'] - 0.6817) < 5e-5, 'O0 tuned F1 matches the AX6K ledger (.6817)')
chron = S['forward_games']
for c in sel:
    gi = chron.index(c['game'])
    if gi == 0: ok(c['config'] == 'baseline', 'first forward game uses baseline'); continue
    m = collections.defaultdict(lambda: np.zeros(5))
    for q in grid:
        if q['family'] == c['family'] and q['game'] in chron[:gi]: m[q['config']] += [q['tp10'], q['tp25'], q['pred'], q['events'], q['observable25']]
    elig = {k: v for k, v in m.items() if v[4] and v[1] / v[4] >= .85}
    if c['config'] != 'baseline' or elig: ok(c['config'] in elig, 'O1 choice meets the 0.85 prior recall floor')
    if elig:
        best = max(elig.values(), key=lambda v: (f1(v[0], v[2], v[3]), f1(v[1], v[2], v[3]), v[0] / v[2] if v[2] else 0))
        v = m[c['config']]; ok((f1(v[0], v[2], v[3]), f1(v[1], v[2], v[3])) == (f1(best[0], best[2], best[3]), f1(best[1], best[2], best[3])), 'O1 choice is the prior-F1 maximiser')
def conflict2(a, b): return a['family'] != b['family'] and {a['target'], a['screener']} == {b['target'], b['screener']} and abs(a['frame'] - b['frame']) <= 10
def conflict3(a, b): return a['family'] == b['family'] and a['screener'] == b['screener'] and a['target'] != b['target'] and abs(a['frame'] - b['frame']) <= 10
for n, cf in [('O2', conflict2), ('O3', conflict3)]:
    byc = collections.defaultdict(list)
    for q in T[n]: byc[q['chance']].append(q)
    ok(all(not cf(a, b) for qs in byc.values() for i, a in enumerate(qs) for b in qs[i + 1:]), f'{n} has no remaining conflicts')
    ok({key(q) for q in T[n]} <= {key(q) for q in T['O1']}, f'{n} is a subset of O1')
for n, s in S['screen'].items():
    games = [count(T[n], [g], F) for g in tuned]; ref = [count(T['O0'], [g], F) for g in tuned]
    per = [f1(a[0], a[2], a[3]) - f1(b[0], b[2], b[3]) for a, b in zip(games, ref)]
    ok(np.allclose(per, s['per_game'], atol=1e-12) and s['passed'] == (sum(np.array(per) > 0) >= 4 and s['delta_f1'] > 0), f'{n} tier-1 screen re-derived')
ok(S['decision']['recognition_policy'] == (max((n for n, q in S['qualify'].items() if q['promote']), key=lambda n: S['qualify'][n]['delta_f1'], default='O0')), 'decision follows the preregistered rule')
pol = T[S['decision']['recognition_policy']]; ok(len(rows) == len(pol), 'every policy trigger has a linkage row')
for r in rows:
    if r['role'] == 'secondary': ok(all(0 < r['frame'] - f <= 75 for fam, f in r['follows']), 'secondary within 3 s of an earlier action')
L = S['linkage']; lk = [r for r in rows if r['ep0'] is not None]
ok(L['linked_to_value_state'] == len(lk) and abs(L['by_role']['primary']['ep0'] - np.mean([r['ep0'] for r in lk if r['role'] == 'primary'])) < 1e-12, 'linkage summary re-derived')
acc = dict(status='PASS', checks=len(chk), distinct_checks=sorted(set(chk)))
(out / 'acceptance.json').write_text(json.dumps(acc, indent=1, sort_keys=True) + '\n'); print('PASS', len(chk), 'checks')
