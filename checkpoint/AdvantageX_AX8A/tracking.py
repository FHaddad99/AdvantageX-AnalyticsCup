"""Raw 25 fps SkillCorner tracking for requested frames (tracking_data.md). Player ids canonicalised with player_id_aliases.csv."""
import json, zipfile, gzip, io, re, csv
_rx = re.compile(rb'^\{"frameIdx": (\d+),')
def _game(args):
    base, g, frames = args; z = zipfile.ZipFile(base)
    alias = {int(r['player_id']): int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))}
    out = {}
    with z.open(f'{g}_tracking_data.jsonl.gz') as fh, gzip.open(fh) as f:
        for line in f:
            m = _rx.match(line)
            if not m or int(m.group(1)) not in frames: continue
            d = json.loads(line)
            P = {alias.get(p['playerId'], p['playerId']): (p['xyz'][0], p['xyz'][1], p['speed']) for p in d['homePlayers'] + d['awayPlayers']}
            b = d['ball']; out[int(m.group(1))] = (P, (b['xyz'][0], b['xyz'][1], b['xyz'][2]) if b else None)
    return g, out
def fetch(base, want, pmap):
    """want: {game: set(frames)} -> {game: {frame: ({pid: (x, y, speed)}, ball_xyz or None)}}"""
    return dict(pmap(_game, [(str(base), g, frozenset(fs)) for g, fs in sorted(want.items())]))
