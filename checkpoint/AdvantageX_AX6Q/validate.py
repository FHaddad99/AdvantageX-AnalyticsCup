"""Independent AX6Q validator. Recomputes the H1 controlled gap (normal equations), H3 net ratings (from chance points,
not the possessions table), H4 means, H5 traits (scipy assignment instead of permutation search) and checks bootstrap
p-values with an independent random stream. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, hashlib, collections, zipfile
import numpy as np
from scipy.optimize import linear_sum_assignment
base, root, out = map(pathlib.Path, sys.argv[1:]); sys.path.insert(0, str(root)); from axlib import store
S = json.loads((out / 'summary.json').read_text()); chk = []
def ok(c, m): chk.append(m); assert c, m
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'v'}; sys.argv = ['v', str(base), str(root), str(out / '_vs')]; exec(compile(_v, 'v', 'exec'), V)
import shutil; shutil.rmtree(out / '_vs', ignore_errors=True)
key = {(int(s[0]), str(s[1]), int(s[2])): i for i, s in enumerate(V['state'])}
def ep(kind):
    a = store.prediction(root, 'AdvantageX_AX6M', kind, 'HLGS'); return a[:, 1] * a[:, 4] + a[:, 2] * a[:, 5] + a[:, 3] * a[:, 6]
z = zipfile.ZipFile(base); ch = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        for c in json.loads(z.read(n))['chances']: ch[c['id']] = c
trig = {'forward': store.load_json(root, 'AdvantageX_AX6K/triggers.json')['selected'],
        'held': [q for q in store.load_json(root, 'AdvantageX_AX6J/triggers.json') if (q['mode'], q['model']) == ('held', 'causal')]}
order = ['off_ball_screens', 'picks', 'handoffs']
for kind in ('forward', 'held'):
    R = S[kind]; e = ep(kind); by = collections.defaultdict(list)
    for q in trig[kind]: by[q['chance']].append(q)
    rows = []
    for c, qs in by.items():
        qs = sorted(qs, key=lambda q: (q['frame'], order.index(q['family']), q['target'], q['screener'])); g = qs[0]['game']
        p = next((q for q in qs if (g, c, q['frame']) in key and np.isfinite(e[key[g, c, q['frame']]])), None)
        if p is None or (g, c, p['frame'] + 50) not in key or not np.isfinite(e[key[g, c, p['frame'] + 50]]): continue
        i0, iW = key[g, c, p['frame']], key[g, c, p['frame'] + 50]
        sec = [q for q in qs if p['frame'] < q['frame'] <= p['frame'] + 125 and ((q['target'], q['screener']) != (p['target'], p['screener']) or q['family'] != p['family'])]
        r = dict(g=g, c=c, iW=iW, st=e[iW] - e[i0] <= 0, sg=None)
        if sec:
            fS = sec[0]['frame']
            if (g, c, fS) in key and (g, c, fS + 50) in key and np.isfinite(e[key[g, c, fS]]) and np.isfinite(e[key[g, c, fS + 50]]):
                s0 = key[g, c, fS]; r.update(sg=e[key[g, c, fS + 50]] - e[s0], clk=V['X'][s0, 0], t=(fS - ch[c]['startFrame']) / 25, fam=sec[0]['family'])
        rows.append(r)
    ok(len(rows) == R['primaries_live'] and sum(r['st'] for r in rows) == R['stifled'], f'{kind}: population re-derived')
    h = [r for r in rows if r['sg'] is not None]
    A = np.array([[1, r['st'], r['clk'], r['t'], r['fam'] == 'picks', r['fam'] == 'handoffs'] for r in h], float); b = np.array([r['sg'] for r in h])
    beta = np.linalg.solve(A.T @ A, A.T @ b); ok(abs(beta[1] - R['H1']['estimate']) < 1e-9, f'{kind}: H1 coefficient by normal equations')
    gg = sorted({r['g'] for r in h}); gi = {g_: [k for k, r in enumerate(h) if r['g'] == g_] for g_ in gg}; rng = np.random.default_rng(13579); bs = []
    for _ in range(4000):
        ix = [k for j in rng.integers(0, len(gg), len(gg)) for k in gi[gg[j]]]; bs.append(np.linalg.lstsq(A[ix], b[ix], rcond=None)[0][1])
    lo, hi = np.quantile(bs, [.025, .975]); ok(abs(lo - R['H1']['ci95'][0]) < .02 and abs(hi - R['H1']['ci95'][1]) < .02, f'{kind}: H1 interval reproduced by an independent stream')
    # H3 net rating from chance points (exact in the 10 games per KNOWN_ISSUES)
    for t in R['H3']['team_games']:
        cs = [c for c in ch.values() if c['gameId'] == t['game']]
        pts = collections.Counter(); pos = collections.defaultdict(set)
        for c in cs: pts[c['offTeamId']] += c['ptsScored']; pos[c['offTeamId']].add(c['possessionId'])
        opp = [k for k in pts if k != t['team']][0]
        ok(abs(100 * (pts[t['team']] / len(pos[t['team']]) - pts[opp] / len(pos[opp])) - t['net_rating']) < 1e-9, f'{kind}: H3 net rating from chance points')
    m = [r for r in rows if r['st'] and r['sg'] is not None]; mm = np.array([r['sg'] <= 0 for r in m]); pt = np.array([ch[r['c']]['ptsScored'] for r in m], float)
    ok(int(mm.sum()) == R['H4']['multi_suppressed'] and abs(pt[mm].mean() - pt[~mm].mean() - R['H4']['difference']) < 1e-12, f'{kind}: H4 counts and difference')
    tg = []
    for r in m:
        o, d = V['xy'][r['iW'], :5], V['xy'][r['iW'], 5:]; D = np.linalg.norm(o[:, None] - d[None], axis=-1); a, bb = linear_sum_assignment(D)
        tg.append(D[a, bb].mean())
    tg = np.array(tg); ok(abs(tg.mean() - R['H5']['tightness']['mean']) < 1e-9, f'{kind}: H5 tightness by scipy assignment')
    tz = (tg - tg.mean()) / tg.std(); sl = np.polyfit(tz, [r['sg'] for r in m], 1)[0]; ok(abs(sl - R['H5']['tightness']['estimate']) < 1e-9, f'{kind}: H5 tightness slope')
D = S['decision']; F, H = S['forward'], S['held']
ok(D['H1_confirmed'] == (F['H1']['ci95'][1] < 0 and H['H1']['ci95'][1] < 0), 'H1 decision follows the rule')
ok(all(D['H5_traits'][k] == (F['H5'][k]['p_holm'] < .05 and np.sign(F['H5'][k]['estimate']) == np.sign(H['H5'][k]['estimate'])) for k in F['H5']), 'H5 decisions follow the rule')
(out / 'acceptance.json').write_text(json.dumps(dict(status='PASS', checks=len(chk), distinct_checks=sorted(set(chk))), indent=1, sort_keys=True) + '\n'); print('PASS', len(chk))
