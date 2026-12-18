"""AX8B analytics viewer data: live advantage and recovery, half-court only. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, json, hashlib, zipfile, collections, io, csv
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'AdvantageX_AX8A')); sys.path.insert(0, str(root / 'AdvantageX_AX8B'))
from axlib import prereg, par
import numpy as np
PRE = prereg.check(root / 'AdvantageX_AX8B/PREREG.json', 'df827e15e0a43fbb402162081c779e7f464c72f27af41289433296903eefebb5')
import tracking
SEP_T, BEAT_T, HOLD_FT, STEP, MAXS = 9.039848779802625, 0.4549958742720865, 4.0, 5, 120
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
st = V['state']; N = len(st); X = np.asarray(V['X'], float); rim = np.asarray(V['rim'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci'])
gs = np.array([int(s[0]) for s in st]); chn = [s[1] for s in st]; fr = np.array([int(s[2]) for s in st]); car = ids[np.arange(N), ci]
z = zipfile.ZipFile(base); EV = {}; TEAM = {}
alias = {int(r['player_id']): int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))}
for n in sorted(z.namelist()):
    if n.startswith('__'): continue
    if n.endswith('_dynamic_events.json'): d = json.loads(z.read(n)); EV[d['chances'][0]['gameId']] = d
    if n.endswith('_game_data.json'):
        d = json.loads(z.read(n)); TEAM.update({d['homeTeam']['teamId']: d['homeTeam']['teamName'], d['awayTeam']['teamId']: d['awayTeam']['teamName']})
CH = {c['id']: c for d in EV.values() for c in d['chances']}
# display labels only (no measurement): roster name and jersey per game; SkillCorner does not publish player position (Provider_Docs game_data.md)
ROSTER = {}
for n in sorted(z.namelist()):
    if n.endswith('_game_data.json') and not n.startswith('__'):
        d = json.loads(z.read(n))
        for side in ('homeTeam', 'awayTeam'):
            for p in d[side]['players']: ROSTER[(d['gameId'], alias.get(p['playerId'], p['playerId']))] = (f"{p['firstName']} {p['lastName']}".strip(), str(p['jersey']))
byc = collections.defaultdict(list)
for i in range(N): byc[chn[i]].append(i)
def onset(v, thr, high, idx):
    a = [(x >= thr) if high else (x <= thr) for x in v[idx]]
    return any(a[k] and a[k + 1] and (k == 0 or not a[k - 1]) and car[idx[k]] == car[idx[k + 1]] for k in range(len(a) - 1))
pool = sorted(c for c, I in byc.items() if len(I) >= 25 and not CH[c]['transition'] and CH[c]['usable'])
SEL = []; rng = np.random.default_rng(62031)
for g in sorted(EV):
    P = [c for c in pool if CH[c]['gameId'] == g]
    sep = [c for c in P if onset(X[:, 11], SEP_T, True, byc[c])]; beat = [c for c in P if onset(X[:, 13], BEAT_T, False, byc[c])]
    a = list(rng.choice(sep, min(3, len(sep)), replace=False)) if sep else []
    b = [c for c in beat if c not in a]; b = list(rng.choice(b, min(2, len(b)), replace=False)) if b else []
    o = [c for c in P if c not in sep and c not in beat]; o = list(rng.choice(o, min(1, len(o)), replace=False)) if o else []
    SEL += [(str(c), 'Separation advantage') for c in a] + [(str(c), 'Beaten defender') for c in b] + [(str(c), 'No big advantage') for c in o]
want = collections.defaultdict(set); SPAN = {}
for c, _ in SEL:
    k = CH[c]; f0 = max(k['startFrame'], k['frontcourtFrame'] or k['startFrame']); f1 = min(k['endFrame'], f0 + STEP * MAXS)
    SPAN[c] = list(range(f0, f1 + 1, STEP)); want[k['gameId']].update(SPAN[c])
TR = tracking.fetch(base, want, par.pmap)
import clocks
SCK = clocks.fetch(base, want, par.pmap)  # provider per-frame shot clock (replaces the earlier start-clock-minus-elapsed estimate)
SH = collections.defaultdict(list); PA = collections.defaultdict(list)
ACT = collections.defaultdict(list)  # provider action markings (display only)
for d in EV.values():
    for kind in ('picks', 'handoffs', 'off_ball_screens', 'drives', 'isolations', 'posts', 'closeouts'):
        for e in d.get(kind) or []: ACT[e['chanceId']].append((kind, e))
def act_frame(kind, e): return e['frame'] if kind in ('picks', 'handoffs', 'off_ball_screens') else (e['touchFrame'] if kind == 'closeouts' else e['startFrame'])
END = dict(kickout='kick-out pass', turnover='turnover', pullout='pulled the ball out', pullup='pull-up jumper', interiorPass='interior pass', shotNearBasket='shot near the basket')
COV = dict(none='no clear coverage', ice='ice', switch='switch', over='over the screen', blitz='blitz', under='under the screen')
def act_text(kind, e, J):
    j = lambda pid: J.get(alias.get(pid, pid), '?') if pid is not None else '?'
    if kind == 'picks': return 'Pick and roll', f"#{j(e['ballhandlerId'])} using #{j(e['screenerId'])}'s screen; coverage: {COV.get(e.get('bhrDefType'), e.get('bhrDefType') or 'not marked')}"
    if kind == 'handoffs': return 'Handoff', f"#{j(e['setterId'])} to #{j(e['receiverId'])}"
    if kind == 'off_ball_screens': return 'Off-ball screen', f"#{j(e['screenerId'])} screens for #{j(e['cutterId'])}"
    if kind == 'drives': return 'Drive', f"#{j(e['ballhandlerId'])}" + (' beat the defender (blow-by)' if e.get('blowby') else ' drove, defender stayed in front') + (f"; ended with a {END.get(e['endType'], e['endType'])}" if e.get('endType') and e['endType'] != 'turnover' else ('; ended in a turnover' if e.get('endType') == 'turnover' else ''))
    if kind == 'isolations': return 'Isolation', f"#{j(e['ballhandlerId'])}"
    if kind == 'posts': return 'Post-up', f"#{j(e['ballhandlerId'])}"
    td = e.get('touchDistance'); ed = e.get('endDistance')
    return 'Closeout', f"on #{j(e['ballhandlerId'])}" + (f": {td:.1f} ft away at the catch" if td is not None else '') + (f", {ed:.1f} ft at the end" if ed is not None else '') + (f"; then {dict(shot='shot', drive='drove', pass_='passed').get(e['bhrAction'], e['bhrAction'] + 'ed' if e['bhrAction'] == 'pass' else e['bhrAction'])}" if e.get('bhrAction') else '')
for d in EV.values():
    for s in d['shots']: SH[s['chanceId']].append(s)
    for p in d['passes']: PA[p['chanceId']].append(p)
plays, states, checks = [], [], collections.Counter()
for pi, (c, kind) in enumerate(SEL, 1):
    k = CH[c]; g = k['gameId']; oid = [alias.get(i, i) for i in k['offPlayerIds']]; did = [alias.get(i, i) for i in k['defPlayerIds']]
    r0 = rim[byc[c][0]]; flip = -1.0 if r0[0] < 0 else 1.0; R = np.array([abs(r0[0]), 0.])
    stmap = {fr[i]: i for i in byc[c]}; rows = []; prev = None
    for j, f in enumerate(SPAN[c]):
        if f not in TR.get(g, {}): continue
        pos, ball = TR[g][f]
        if any(p not in pos for p in oid + did): continue
        P = np.array([pos[p][:2] for p in oid + did], float) * flip; B = np.array(ball[:2]) * flip if ball else None
        h = -1
        if B is not None:
            dd = np.linalg.norm(P[:5] - B, axis=1); h = int(np.argmin(dd)) if dd.min() <= HOLD_FT else -1
        D = P[5:]; row = dict(play=pi, i=len(rows), t=round((f - SPAN[c][0]) / 25, 1), sc=None, h=h)
        for q in range(10): row[f'x{q}'] = round(float(P[q, 0]), 1); row[f'y{q}'] = round(float(P[q, 1]), 1)
        row['bx'] = round(float(B[0]), 1) if B is not None else None; row['by'] = round(float(B[1]), 1) if B is not None else None
        if h >= 0:
            dist = np.linalg.norm(D - P[h], axis=1); jn = int(np.argmin(dist)); sep = float(dist[jn])
            gm = float(np.linalg.norm(P[h] - R) - np.linalg.norm(D[jn] - R))
            row['sep'] = round(sep, 2); row['gm'] = round(gm, 2)
            if f in stmap:
                s = stmap[f]; checks['state_samples'] += 1
                if oid[h] == int(car[s]): checks['handler_match'] += 1; checks['sep_exact'] += int(abs(sep - X[s, 11]) < 1e-3)
        else: row['sep'] = None; row['gm'] = None
        off = [q for q in range(5) if q != h]; row['open'] = round(float(max(np.linalg.norm(D - P[q], axis=1).min() for q in off)), 2)
        rows.append(row)
    for r in rows:
        f_ = SPAN[c][0] + int(round(r['t'] * 25)); v = SCK.get(g, {}).get(f_)
        r['sc'] = round(float(v), 1) if v is not None else None
    # advantage windows
    EPI = []
    for name, key_, thr, high in (('Separation', 'sep', SEP_T, True), ('Beaten defender', 'gm', BEAT_T, False)):
        a = [(r[key_] is not None) and ((r[key_] >= thr) if high else (r[key_] <= thr)) for r in rows]; k_ = 1
        while k_ < len(rows):
            if a[k_ - 1] and a[k_] and (k_ - 2 < 0 or not a[k_ - 2]) and rows[k_ - 1]['h'] == rows[k_]['h']:
                s0 = k_ - 1; e = k_
                while e + 1 < len(rows) and a[e + 1] and rows[e + 1]['h'] == rows[e]['h']: e += 1
                nxt = rows[e + 1] if e + 1 < len(rows) else None
                how = 'chance ended' if nxt is None else ('ball moved' if nxt['h'] != rows[e]['h'] else 'defence recovered')
                EPI.append(dict(kind=name, t0=rows[s0]['t'], t1=(nxt['t'] if nxt is not None else rows[e]['t']), how=how)); k_ = e + 1
            k_ += 1
    for e in EPI: e['dur'] = round(e['t1'] - e['t0'], 1)
    t0f = SPAN[c][0]
    plays.append(dict(play=pi, game=g, chance=c, kind=kind, period=k['period'], offence=TEAM.get(k['offTeamId'], str(k['offTeamId'])), defence=TEAM.get(k['defTeamId'], str(k['defTeamId'])),
                      seconds=rows[-1]['t'] if rows else 0, points=k['ptsScored'], outcome=k['outcome'],
                      shots=';'.join(str(round((s['startFrame'] - t0f) / 25, 1)) for s in sorted(SH[c], key=lambda s: s['startFrame']) if s['startFrame'] >= t0f),
                      passes=';'.join(str(round((p['startFrame'] - t0f) / 25, 1)) for p in sorted(PA[c], key=lambda p: p['startFrame']) if p['startFrame'] is not None and p['startFrame'] >= t0f),
                      windows=json.dumps(EPI, separators=(',', ':')), n_windows=len(EPI),
                      shot_events=json.dumps([dict(t=round((s['startFrame'] - t0f) / 25, 1), t_end=round(((s['endFrame'] or s['startFrame']) - t0f) / 25, 1), made=bool(s['outcome']), three=bool(s['three']),
                                                   fouled=bool(s['fouled']), blocked=bool(s['blocked']), type=s['shotType'], quality=(round(s['shotQuality'], 1) if s.get('shotQuality') is not None else None), contest=s.get('contestLevel'), closest_def=(round(s['closestDefDist'], 1) if s.get('closestDefDist') is not None else None), catch_shoot=bool(s.get('catchAndShoot')), assisted=bool(s.get('assisted')), dist=(round(s['distance'], 1) if s.get('distance') is not None else None), shooter=(oid.index(alias.get(s['shooterId'], s['shooterId'])) if alias.get(s['shooterId'], s['shooterId']) in oid else -1))
                                              for s in sorted(SH[c], key=lambda s: s['startFrame']) if s['startFrame'] >= t0f], separators=(',', ':')),
                      actions=json.dumps(sorted([dict(t=round((act_frame(kd, e) - t0f) / 25, 1), kind=act_text(kd, e, {pid: ROSTER.get((g, pid), ('', ''))[1] for pid in oid + did})[0], text=act_text(kd, e, {pid: ROSTER.get((g, pid), ('', ''))[1] for pid in oid + did})[1])
                                                for kd, e in ACT[c] if act_frame(kd, e) is not None and t0f <= act_frame(kd, e) <= SPAN[c][-1]], key=lambda a: (a['t'], a['kind'], a['text'])), separators=(',', ':')),
                      lineup=json.dumps([dict(slot=q, side='offence' if q < 5 else 'defence', name=ROSTER.get((g, pid), ('Unknown', ''))[0], jersey=ROSTER.get((g, pid), ('', ''))[1]) for q, pid in enumerate(oid + did)], separators=(',', ':'))))
    states += rows
dump('viewer_data.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX8B/PREREG.json'), thresholds=dict(sep=SEP_T, gm=BEAT_T), plays=plays, states=states, checks=dict(checks), pool=len(pool)))
print(len(plays), len(states), dict(checks), len(pool))
