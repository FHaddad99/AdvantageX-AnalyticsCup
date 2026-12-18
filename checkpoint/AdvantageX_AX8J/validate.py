"""AX8J checks (display only). Usage: python validate.py MASTER ROOT OUT"""
import sys, json, pathlib
_, root, out = map(pathlib.Path, sys.argv[1:4])
c = json.loads((out / 'checks.json').read_text()); d = json.loads((out / 'clock_score.json').read_text())
V = json.loads((root / 'AdvantageX_AX8B/viewer_data.json').read_text())
ok = c['all_pass'] and len(d['states']) == len(V['states']) and len(d['plays']) == len(V['plays']) and all(isinstance(p['off_score'], int) and isinstance(p['def_score'], int) for p in d['plays'])
print(json.dumps(dict(all_pass=bool(ok)))); assert ok
