"""AX8J display-only game clock and score for the viewer. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, json, zipfile, gzip, re
base, root, out = map(pathlib.Path, sys.argv[1:4]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import prereg, par
prereg.check(root / 'AdvantageX_AX8J/PREREG.json', '313a974e2f92ec56f708eb67c2b1a68da2bef008282c2b94c1c088c283e6daff')
VD = json.loads((root / 'AdvantageX_AX8B/viewer_data.json').read_text())
z = zipfile.ZipFile(base); CH = {}; HOME = {}
for n in sorted(z.namelist()):
    if n.startswith('__'): continue
    if n.endswith('_dynamic_events.json'):
        for c in json.loads(z.read(n))['chances']: CH[c['id']] = c
    elif n.endswith('_game_data.json'):
        d = json.loads(z.read(n)); HOME[int(n.split('_')[0])] = d['homeTeam']['id'] if 'id' in d['homeTeam'] else d['homeTeam'].get('teamId')
rows = {}
for s in VD['states']: rows.setdefault(s['play'], []).append(s)
want = {}; FR = {}
for p in VD['plays']:
    c = CH[p['chance']]; t0f = max(c['startFrame'], c['frontcourtFrame'] or c['startFrame'])
    R = sorted(rows[p['play']], key=lambda r: r['i']); FR[p['play']] = [t0f + int(round(r['t'] * 25)) for r in R]
    want.setdefault(int(p['game']), set()).update(FR[p['play']])
_rx = re.compile(rb'^\{"frameIdx": (\d+),')
def _game(args):
    b, g, frames = args; zz = zipfile.ZipFile(b); o = {}
    with zz.open(f'{g}_tracking_data.jsonl.gz') as fh, gzip.open(fh) as f:
        for line in f:
            m = _rx.match(line)
            if not m or int(m.group(1)) not in frames: continue
            d = json.loads(line); o[int(m.group(1))] = d.get('gameClock')
    return g, o
GC = dict(par.pmap(_game, [(str(base), g, frozenset(fs)) for g, fs in sorted(want.items())]))
PL = []; ST = []; chk = dict(samples=0, with_clock=0, increases=0, start_diff_max=0.0, start_compared=0)
for p in VD['plays']:
    c = CH[p['chance']]; g = int(p['game']); home = c['offTeamId'] == HOME[g]
    PL.append(dict(play=p['play'], period=c['period'], off_score=c['homeStartScore'] if home else c['awayStartScore'], def_score=c['awayStartScore'] if home else c['homeStartScore'], off_home=bool(home), pts=c.get('ptsScored')))
    prev = None
    R = sorted(rows[p['play']], key=lambda r: r['i'])
    for r, f in zip(R, FR[p['play']]):
        v = GC[g].get(f); chk['samples'] += 1
        if v is not None:
            chk['with_clock'] += 1
            if prev is not None and v > prev + 1e-6: chk['increases'] += 1
            prev = v
        ST.append(dict(play=p['play'], i=r['i'], gc=None if v is None else round(float(v), 1)))
    if c['frontcourtFrame'] == c['startFrame'] and GC[g].get(FR[p['play']][0]) is not None:
        chk['start_compared'] += 1; chk['start_diff_max'] = max(chk['start_diff_max'], abs(GC[g][FR[p['play']][0]] - c['startGameClock']))
chk['all_pass'] = chk['increases'] == 0 and chk['start_diff_max'] < 0.5
(out / 'clock_score.json').write_text(json.dumps(dict(plays=PL, states=ST), sort_keys=True, separators=(',', ':')) + '\n')
(out / 'checks.json').write_text(json.dumps(chk, sort_keys=True, indent=1) + '\n'); print(json.dumps(chk))
