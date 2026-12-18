"""AX8B independent validation. Usage: python validate.py MASTER ROOT OUTDIR  (OUTDIR holds viewer_data.json)"""
import sys, pathlib, json, hashlib, zipfile, collections
import numpy as np
base, root, out = map(pathlib.Path, sys.argv[1:])
sys.path.insert(0, str(root))
D = json.loads((out / 'viewer_data.json').read_text()); R = []
def chk(name, ok, info=''): R.append(dict(check=name, ok=bool(ok), info=str(info)))
pre = hashlib.sha256((pathlib.Path(__file__).resolve().parent / 'PREREG.json').read_bytes()).hexdigest()
chk('prereg hash', pre == 'df827e15e0a43fbb402162081c779e7f464c72f27af41289433296903eefebb5' == D['prereg_sha256'])
# selection recomputed from the AX6F state table with separately written code
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), '/tmp/_ax8b_val_scratch']
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
st = V['state']; X = np.asarray(V['X'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci']); car = ids[np.arange(len(st)), ci]
z = zipfile.ZipFile(base); CH = {}
for n in sorted(z.namelist()):
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        for c in json.loads(z.read(n))['chances']: CH[c['id']] = c
idx = collections.OrderedDict()
for i, s in enumerate(st): idx.setdefault(s[1], []).append(i)
T = D['thresholds']
def has_onset(I, col, thr, above):
    v = X[I, col]; m = v >= thr if above else v <= thr; same = car[I][1:] == car[I][:-1]
    start = m[:-1] & m[1:] & same & np.concatenate([[True], ~m[:-2]]) if len(I) > 2 else m[:-1] & m[1:] & same
    return bool(start.any())
pool = sorted(c for c, I in idx.items() if len(I) >= 25 and CH[c]['transition'] is False and CH[c]['usable'])
chk('pool size', len(pool) == D['pool'], len(pool))
rng = np.random.default_rng(62031); exp = []
for g in sorted({CH[c]['gameId'] for c in CH}):
    P = [c for c in pool if CH[c]['gameId'] == g]
    A = [c for c in P if has_onset(np.array(idx[c]), 11, T['sep'], True)]; B = [c for c in P if has_onset(np.array(idx[c]), 13, T['gm'], False)]
    a = list(rng.choice(A, min(3, len(A)), replace=False)) if A else []
    b0 = [c for c in B if c not in a]; b = list(rng.choice(b0, min(2, len(b0)), replace=False)) if b0 else []
    o0 = [c for c in P if c not in A and c not in B]; o = list(rng.choice(o0, min(1, len(o0)), replace=False)) if o0 else []
    exp += [(c, 'Separation advantage') for c in a] + [(c, 'Beaten defender') for c in b] + [(c, 'No big advantage') for c in o]
got = [(p['chance'], p['kind']) for p in D['plays']]
chk('selection reproduces the preregistered rule', got == [(str(c), k) for c, k in exp], f'{len(got)} plays')
chk('every play is half-court and usable', all(CH[p['chance']]['transition'] is False and CH[p['chance']]['usable'] for p in D['plays']))
chk('no play repeated', len(set(c for c, _ in got)) == len(got))
# state rows
S = collections.defaultdict(list)
for r in D['states']: S[r['play']].append(r)
bad = collections.Counter()
for p in D['plays']:
    rows = sorted(S[p['play']], key=lambda r: r['i'])
    if [r['i'] for r in rows] != list(range(len(rows))): bad['index'] += 1
    t = np.array([r['t'] for r in rows]); bad['time'] += int(not (np.all(np.diff(t) > 0) and abs(t[0]) < 1e-9))
    sc = [r['sc'] for r in rows if r['sc'] is not None]; bad['clock'] += int(any(b > a + 1e-9 and b < 13.9 for a, b in zip(sc, sc[1:])))  # provider clock: only counts down, except resets to 14 or 24
    xs = np.array([[r[f'x{q}'] for q in range(5)] for r in rows]); bad['attacks_right'] += int((xs > 0).mean() < 0.8 or xs.mean() <= 0)  # early frames can still be crossing half court
    for r in rows:
        Pt = np.array([[r[f'x{q}'], r[f'y{q}']] for q in range(10)]); Dd = Pt[5:]
        if r['bx'] is not None:
            dd = np.linalg.norm(Pt[:5] - [r['bx'], r['by']], axis=1)
            if dd.min() < 3.8 and r['h'] != int(np.argmin(dd)) and np.sort(dd)[1] - dd.min() > 0.3: bad['handler'] += 1
            if dd.min() > 4.2 and r['h'] != -1: bad['handler'] += 1
        elif r['h'] != -1: bad['handler'] += 1
        if r['h'] >= 0:
            d = np.linalg.norm(Dd - Pt[r['h']], axis=1); j = int(np.argmin(d))
            bad['sep'] += int(abs(d[j] - r['sep']) > 0.2)
            # positions are rounded to 0.1 ft, so near-ties for the nearest defender are accepted for any defender within 0.3 ft of the minimum
            cand = [np.linalg.norm(Pt[r['h']] - [41.75, 0]) - np.linalg.norm(Dd[q] - [41.75, 0]) for q in range(5) if d[q] - d[j] <= 0.3]
            bad['gm'] += int(min(abs(g - r['gm']) for g in cand) > 0.25)
        elif r['sep'] is not None or r['gm'] is not None: bad['sep'] += 1
        off = [q for q in range(5) if q != r['h']]
        bad['open'] += int(abs(max(np.linalg.norm(Dd - Pt[q], axis=1).min() for q in off) - r['open']) > 0.2)
    # windows recomputed
    W = []
    for name, key, thr, above in (('Separation', 'sep', T['sep'], True), ('Beaten defender', 'gm', T['gm'], False)):
        on = [r[key] is not None and (r[key] >= thr if above else r[key] <= thr) for r in rows]; k = 0
        while k < len(rows) - 1:
            if on[k] and on[k + 1] and (k == 0 or not on[k - 1]) and rows[k]['h'] == rows[k + 1]['h']:
                e = k + 1
                while e + 1 < len(rows) and on[e + 1] and rows[e + 1]['h'] == rows[e]['h']: e += 1
                if e + 1 >= len(rows): how, t1 = 'chance ended', rows[e]['t']
                else: how, t1 = ('ball moved' if rows[e + 1]['h'] != rows[e]['h'] else 'defence recovered'), rows[e + 1]['t']
                W.append((name, rows[k]['t'], t1, how)); k = e + 1
            else: k += 1
    mine = sorted(W); theirs = sorted((w['kind'], w['t0'], w['t1'], w['how']) for w in json.loads(p['windows']))
    bad['windows'] += int(mine != theirs); bad['n_windows'] += int(p['n_windows'] != len(theirs))
    bad['seconds'] += int(abs(p['seconds'] - rows[-1]['t']) > 1e-9)
for k in ['index', 'time', 'clock', 'attacks_right', 'handler', 'sep', 'gm', 'open', 'windows', 'n_windows', 'seconds']:
    chk(f'states/plays: {k}', bad[k] == 0, bad[k])
# lineup labels recomputed from the provider roster (display only)
z2 = zipfile.ZipFile(base); al = {}
import csv, io
for r in csv.DictReader(io.StringIO(z2.read('player_id_aliases.csv').decode())): al[int(r['player_id'])] = int(r['canonical_player_id'])
ros = {}
for n in z2.namelist():
    if n.endswith('_game_data.json') and not n.startswith('__'):
        g = json.loads(z2.read(n))
        for sd in ('homeTeam', 'awayTeam'):
            for q in g[sd]['players']: ros[(g['gameId'], al.get(q['playerId'], q['playerId']))] = (q['firstName'] + ' ' + q['lastName'], q['jersey'])
lbad = 0
for p in D['plays']:
    k = CH[p['chance']]; ids_ = [al.get(i, i) for i in k['offPlayerIds']] + [al.get(i, i) for i in k['defPlayerIds']]; L = json.loads(p['lineup'])
    lbad += int(len(L) != 10 or any((x['name'], x['jersey']) != tuple(map(str, ros[(k['gameId'], pid)])) for x, pid in zip(L, ids_)))
    lbad += int(len({x['jersey'] for x in L[:5]}) < 5 or len({x['jersey'] for x in L[5:]}) < 5)
chk('lineup names and jerseys match the provider roster', lbad == 0, lbad)
# shot outcomes recomputed from the provider shots table (display only)
SHT = collections.defaultdict(list)
for n in z2.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        for q in json.loads(z2.read(n))['shots']: SHT[q['chanceId']].append(q)
sbad = 0
for p in D['plays']:
    k = CH[p['chance']]; t0 = max(k['startFrame'], k['frontcourtFrame'] or k['startFrame'])
    want = sorted(((q['startFrame'] - t0) / 25, q['outcome'], q['three'], q['fouled'], q['blocked']) for q in SHT[p['chance']] if q['startFrame'] >= t0)
    got = sorted((e['t'], e['made'], e['three'], e['fouled'], e['blocked']) for e in json.loads(p['shot_events']))
    sbad += int(len(want) != len(got) or any(abs(w[0] - g[0]) > 0.051 or w[1:] != g[1:] for w, g in zip(want, got)))
chk('shot outcomes match the provider shots table', sbad == 0, sbad)
abad = 0; KINDS = ('picks', 'handoffs', 'off_ball_screens', 'drives', 'isolations', 'posts', 'closeouts')
AC = collections.Counter(); QB = 0
for n in z2.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        dd = json.loads(z2.read(n))
        for kd in KINDS:
            for e in dd.get(kd) or []:
                f = e.get('frame') if kd in ('picks', 'handoffs', 'off_ball_screens') else (e.get('touchFrame') if kd == 'closeouts' else e.get('startFrame'))
                AC[(e['chanceId'], f)] += 1
for p in D['plays']:
    k = CH[p['chance']]; t0 = max(k['startFrame'], k['frontcourtFrame'] or k['startFrame']); A = json.loads(p['actions'])
    last = t0 + 5 * round(max(r['t'] for r in S[p['play']]) * 5)
    want = sum(v for (ch, f), v in AC.items() if ch == p['chance'] and f is not None and t0 <= f <= max(last, t0))
    abad += int(abs(len(A) - want) > 0)
    for e in json.loads(p['shot_events']):
        q = [x for x in SHT[p['chance']] if abs((x['startFrame'] - t0) / 25 - e['t']) < 0.051]
        QB += int(not q or (q[0].get('shotQuality') is None) != (e['quality'] is None) or (e['quality'] is not None and abs(q[0]['shotQuality'] - e['quality']) > 0.051))
chk('provider action markings and shot quality carried over exactly', abad == 0 and QB == 0, f'actions {abad}, quality {QB}')
c = D['checks']; chk('tracking matches the AX6F state table (handler)', c['handler_match'] / c['state_samples'] >= 0.95, c)
chk('separation exact whenever the handler matches', c['sep_exact'] == c['handler_match'], c)
chk('no outcome or value fields shipped', not any(k in r for r in D['states'] for k in ('ep', 'exp_sep', 'xrest')) and not any(k in p for p in D['plays'] for k in ('def_vs_expected', 'off_vs_expected')))
n = sum(r['ok'] for r in R); (out / 'validation.json').write_text(json.dumps(dict(passed=n, total=len(R), checks=R), indent=1) + '\n')
for r in R:
    if not r['ok']: print('FAIL', r)
print(f'{n}/{len(R)} checks pass')
