"""AX7Z scope rules (see PREREG.json). HC: drop chances the provider marks transition. HC2: HC, and also drop
states with shot clock >= 18 s in chances that start from a live ball (FGDRB, FTDRB, TO)."""
import json, zipfile, functools
LIVE = ('FGDRB', 'FTDRB', 'TO')
@functools.lru_cache(None)
def chances(base):
    z = zipfile.ZipFile(base); C = {}
    for n in sorted(z.namelist()):
        if n.startswith('__') or not n.endswith('_dynamic_events.json'): continue
        for c in json.loads(z.read(n))['chances']: C[c['id']] = (bool(c['transition']), c.get('startType'))
    return C
def keep(base, scope, chance, clock):
    tr, stt = chances(str(base))[chance]
    if tr: return False
    return not (scope == 'HC2' and stt in LIVE and clock >= 18)
