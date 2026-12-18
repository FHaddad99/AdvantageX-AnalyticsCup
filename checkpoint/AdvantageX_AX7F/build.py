"""AX7F play-viewer data: preregistered selection of 8 chances and their 5 Hz states with kept measures only. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json, zipfile, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import store, prereg
import numpy as np
PRE = prereg.check(root / 'AdvantageX_AX7F/PREREG.json', 'c02fd37660a8c8bded73390b5f93275d7c79e9a3def63d6fa3d4ea7d980ab472')
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); rim = np.asarray(V['rim'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci'])
EP = (lambda a: (a[:, 1:4] * a[:, 4:]).sum(1))(store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'))
z = zipfile.ZipFile(base); CH = {}; SH = collections.defaultdict(list); TEAM = {}
for n in sorted(z.namelist()):
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        d = json.loads(z.read(n)); CH.update({c['id']: c for c in d['chances']})
        for s in d['shots']: SH[s['chanceId']].append(s)
    if n.endswith('_game_data.json') and not n.startswith('__'):
        d = json.loads(z.read(n)); TEAM.update({d['homeTeam']['teamId']: d['homeTeam']['teamName'], d['awayTeam']['teamId']: d['awayTeam']['teamName']})
gs = np.array([int(s[0]) for s in st]); chn = np.array([s[1] for s in st]); fr = np.array([int(s[2]) for s in st])
car = ids[np.arange(N), ci]; SEP, MAR = X[:, 11], X[:, 13]
idx = collections.defaultdict(list)
for i in range(N): idx[chn[i]].append(i)
pool = sorted(c for c, ii in idx.items() if len(ii) >= 25 and np.isfinite(EP[ii]).all())
def onsets(ii, above):
    o = []
    for a in range(1, len(ii) - 1):
        p, i, j = ii[a - 1], ii[a], ii[a + 1]
        if car[p] == car[i] == car[j] and fr[i] - fr[p] == 5 and fr[j] - fr[i] == 5 and above(i) and above(j) and not above(p): o.append(i)
    return o
cand_sep = sorted(((SEP[i], c) for c in pool for i in onsets(idx[c], lambda k: SEP[k] >= 9.0)), key=lambda t: (-t[0], t[1]))
cand_beat = sorted(((MAR[i], c) for c in pool for i in onsets(idx[c], lambda k: MAR[k] <= .45)), key=lambda t: (t[0], t[1]))
pick = []; used_g = set()
def take(cands, k, kind):
    got = 0; g_used = set()
    for v, c in cands:
        g = int(c.split('-')[1])
        if got == k: break
        if g in g_used or c in [p[0] for p in pick]: continue
        pick.append((c, kind)); g_used.add(g); got += 1
take(cand_sep, 3, 'Separation advantage'); take(cand_beat, 2, 'Defender beaten')
rest = [c for c in pool if c not in [p[0] for p in pick]]
for c in np.random.default_rng(62031).choice(rest, 3, replace=False).tolist(): pick.append((c, 'Random'))
plays, rows = [], []
for k, (c, kind) in enumerate(pick):
    ii = idx[c]; C = CH[c]; flip = -1.0 if rim[ii[0], 0] < 0 else 1.0
    shots = sorted(SH[c], key=lambda s: s['startFrame'])
    plays.append(dict(play=k + 1, kind=kind, chance=str(c), game=int(C['gameId']), offence=TEAM[C['offTeamId']], defence=TEAM[C['defTeamId']], period=C['period'],
                      states=len(ii), seconds=round(float(fr[ii[-1]] - fr[ii[0]]) / 25, 1), points=C['ptsScored'], transition=bool(C['transition']),
                      shots=';'.join(f"{round(float(s['startFrame'] - fr[ii[0]]) / 25, 1)}" for s in shots if fr[ii[0]] <= s['startFrame'] <= fr[ii[-1]] + 25)))
    for a, i in enumerate(ii):
        r = dict(play=k + 1, i=a, t=round((fr[i] - fr[ii[0]]) / 25, 2), c=int(ci[i]), ep=round(float(EP[i]), 4), sep=round(float(SEP[i]), 2), gm=round(float(MAR[i]), 2), sc=round(float(X[i, 0]), 1), tr=int(bool(C['transition'])))
        for p in range(10): r[f'x{p}'] = round(float(flip * xy[i, p, 0]), 1); r[f'y{p}'] = round(float(flip * xy[i, p, 1]), 1)
        rows.append(r)
dump = lambda n, v: (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False) + '\n')
dump('viewer_data.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX7F/PREREG.json'), plays=plays, states=rows,
     reference=dict(sep_threshold_ft=9.0, beat_threshold_ft=.45, sep_t50_s=1.2, beat_t50_s=1.6, pool=len(pool), sep_candidates=len(cand_sep), beat_candidates=len(cand_beat))))
for p in plays: print(p)
print(len(rows), 'states', len(pool), 'pool')
