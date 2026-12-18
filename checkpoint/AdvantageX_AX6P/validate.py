"""Independent AX6P validator: re-derives primaries, stifle flags, residuals, population means and team-test
statistics with its own code; checks permutation p-values with an independent random stream. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, hashlib, collections
import numpy as np
base, root, out = map(pathlib.Path, sys.argv[1:]); sys.path.insert(0, str(root)); from axlib import store
S = json.loads((out / 'summary.json').read_text()); ROWS = json.loads((out / 'primaries.json').read_text()); chk = []
def ok(c, m): chk.append(m); assert c, m
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vscratch')]; exec(compile(_v, 'v', 'exec'), V)
import shutil; shutil.rmtree(out / '_vscratch', ignore_errors=True)
y = V['y']; key = {(int(s[0]), str(s[1]), int(s[2])): i for i, s in enumerate(V['state'])}
def ep(kind):
    a = store.prediction(root, 'AdvantageX_AX6M', kind, 'HLGS'); return a[:, 1] * a[:, 4] + a[:, 2] * a[:, 5] + a[:, 3] * a[:, 6]
E = {'forward': ep('forward'), 'held': ep('held')}
trig = {'O0': store.load_json(root, 'AdvantageX_AX6K/triggers.json')['selected'],
        'A': [q for q in store.load_json(root, 'AdvantageX_AX6J/triggers.json') if (q['mode'], q['model']) == ('held', 'causal')]}
src = {'primary_forward': 'O0', 'sens_A_held': 'A', 'sens_B_window': 'O0', 'sens_C_tercile': 'O0'}
order = ['off_ball_screens', 'picks', 'handoffs']
for name, R in S['analyses'].items():
    e = E[R['ep']]; W = R['window_frames']; rows = ROWS[name]; byc = collections.defaultdict(list)
    for q in trig[src[name]]: byc[q['chance']].append(q)
    exp = {}
    for ch, qs in byc.items():
        for q in sorted(qs, key=lambda q: (q['frame'], order.index(q['family']), q['target'], q['screener'])):
            k = (q['game'], ch, q['frame'])
            if k in key and np.isfinite(e[key[k]]): exp[ch] = q; break
    ok(sorted(exp) == sorted(r['chance'] for r in rows), f'{name}: primary set re-derived')
    live = [r for r in rows if not r['resolved']]
    for r in rows:
        q = exp[r['chance']]; ok(r['f0'] == q['frame'] and r['family'] == q['family'], f'{name}: primary is earliest linked action')
        kW = (r['game'], r['chance'], r['f0'] + W); ok(r['resolved'] == (kW not in key or not np.isfinite(e[key[kW]])), f'{name}: resolved flag')
        if not r['resolved']:
            i0, iW = key[(r['game'], r['chance'], r['f0'])], key[kW]
            ok(abs(r['u'] - (e[iW] - y[iW])) < 1e-12 and abs(r['dEP'] - (e[iW] - e[i0])) < 1e-12, f'{name}: residual and EP change')
    d = np.array([r['dEP'] for r in live]); cut = 0. if R['stifle_mode'] == 'zero' else np.sort(d)[0] * 0 + np.quantile(d, 1 / 3)
    ok(all(r['stifled'] == (r['dEP'] <= cut) for r in live), f'{name}: stifle flags')
    st = [r for r in live if r['stifled']]; ok(len(st) == R['stifled'], f'{name}: stifled count')
    ok(abs(np.mean([r['u'] for r in st]) - R['T1_stifled']['mean']) < 1e-12, f'{name}: T1 mean')
    u = np.array([r['u'] for r in st]); lab = [f"{r['game']}|{r['def_team']}" for r in st]
    grp = collections.defaultdict(list)
    for v, l in zip(u, lab): grp[l].append(v)
    stat = sum(len(v) * (np.mean(v) - u.mean()) ** 2 for v in grp.values()) / len(u)
    ok(abs(stat - R['T2_team_difference']['statistic']) < 1e-12, f'{name}: T2 statistic')
    rng = np.random.default_rng(987654321); games = np.array([r['game'] for r in st]); labs = np.array(lab); hits = 0
    for _ in range(10000):
        uu = u.copy()
        for g in np.unique(games):
            ix = np.flatnonzero(games == g); uu[ix] = u[ix][rng.permutation(len(ix))]
        gg = collections.defaultdict(list)
        for v, l in zip(uu, labs): gg[l].append(v)
        hits += sum(len(v) * (np.mean(v) - uu.mean()) ** 2 for v in gg.values()) / len(uu) >= stat - 1e-15
    p = (hits + 1) / 10001; ok(abs(p - R['T2_team_difference']['p']) < .03, f'{name}: T2 p-value reproduced by an independent stream')
    ok(sum(t['n_stifled'] for t in R['team_games']) == len(st), f'{name}: team-game counts')
D = S['decision']; A = S['analyses']
ok(D['qualified'] == (A['primary_forward']['T2_team_difference']['p'] < .05 and A['sens_A_held']['T2_team_difference']['p'] < .10 and (D['forward_vs_held_spearman'] or 0) > 0), 'decision follows the preregistered rule')
(out / 'acceptance.json').write_text(json.dumps(dict(status='PASS', checks=len(chk), distinct_checks=sorted(set(chk))), indent=1, sort_keys=True) + '\n'); print('PASS', len(chk))
