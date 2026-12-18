"""Per-frame shot clock from raw SkillCorner tracking (tracking_data.md: shotClock, may be null)."""
import json, zipfile, gzip, re
_rx = re.compile(rb'^\{"frameIdx": (\d+),')
def _game(args):
    base, g, frames = args; z = zipfile.ZipFile(base); out = {}
    with z.open(f'{g}_tracking_data.jsonl.gz') as fh, gzip.open(fh) as f:
        for line in f:
            m = _rx.match(line)
            if not m or int(m.group(1)) not in frames: continue
            d = json.loads(line); out[int(m.group(1))] = d.get('shotClock')
    return g, out
def fetch(base, want, pmap):
    return dict(pmap(_game, [(str(base), g, frozenset(fs)) for g, fs in sorted(want.items())]))
