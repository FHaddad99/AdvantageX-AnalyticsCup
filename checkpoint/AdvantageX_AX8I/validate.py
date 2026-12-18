"""AX8I independent checks: parts re-add to the published AX8H last-second values. Usage: python validate.py MASTER ROOT OUT"""
import sys, json, pathlib, collections
_, root, out = map(pathlib.Path, sys.argv[1:4]); out.mkdir(parents=True, exist_ok=True)
P = json.loads((out / 'va_parts.json').read_text()); V = json.loads((root / 'AdvantageX_AX8H/va_viewer.json').read_text())
C = collections.defaultdict(dict)
for r in P['rows']: C[r['play']][r['i']] = [int(x) / 1e5 for x in r['c'].split(',')]
res = {}; worst = 0.0; n = 0
VR = collections.defaultdict(dict)
for r in V['rows']: VR[r['play']][r['i']] = r
for pl, M in C.items():
    I = sorted(M)
    for k, i in enumerate(I):
        if k == 0: continue
        for q in range(5):
            s = sum(sum(M[I[j]][q * 6:(q + 1) * 6]) for j in range(max(1, k - 4), k + 1))
            worst = max(worst, abs(s - VR[pl][i][f'v{q}'])); n += 1
res['rows_match'] = len(P['rows']) == len(V['rows']) and all(set(C[p]) == set(VR[p]) for p in VR)
res['parts_per_row'] = all(len(v) == 30 for M in C.values() for v in M.values())
res['rolling_max_abs_err'] = worst; res['rolling_ok'] = worst < 0.0002; res['n_compared'] = n
res['all_pass'] = res['rows_match'] and res['parts_per_row'] and res['rolling_ok']
(out / 'validation.json').write_text(json.dumps(res, sort_keys=True, indent=1) + '\n'); print(json.dumps(res))
