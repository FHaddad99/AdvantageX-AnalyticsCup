"""AX7V independent validation. Usage: python validate.py MASTER ROOT OUT
Rechecks: tracking confidence on a sample of states (full json parse, not regex), T1 slopes/bias via np.polyfit,
carry via bisect tau + polyfit, H1 V0-V4 point estimates via np.linalg.lstsq with an independent non-overlap / strict-stifle filter,
T7 counts, and every verdict from the stored numbers."""
import sys, pathlib, json, zipfile, hashlib, bisect, collections, gzip, csv, io
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(root))
from axlib import store, prereg
import numpy as np
S = json.loads((out / 'summary.json').read_text()); ok, fails = [], []
def chk(n, c): (ok if c else fails).append(n)
chk('prereg', prereg.digest(root / 'AdvantageX_AX7V/PREREG.json') == '4e83084e9479d4bfd5073a27e5e1e45948b2727f3550423534137800af54dcb9' == S['prereg_sha256'])
_q = (root / 'AdvantageX_AX6Q/build.py').read_text(); _q = _q[:_q.index('def analysis(job):')]
assert hashlib.sha256(_q.encode()).hexdigest() == '8b038c6e6bff5ddfe3d605cac6f72f1f01bfa20d8c51bd53c3c008b1eca6aadd'
Q = {'__name__': 'q'}; sys.argv = ['q', str(base), str(root), str(out / '_vs')]; exec(compile(_q, 'q', 'exec'), Q)
if (out / '_vs').exists() and not any((out / '_vs').iterdir()): (out / '_vs').rmdir()
V = Q['V']; st = V['state']; N = len(st); y = np.asarray(V['y'], float); X = np.asarray(V['X'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci'])
a = store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'); ep = np.einsum('ij,ij->i', a[:, 1:4], a[:, 4:])
TC = np.load(out / 'tracking_conf.npz')
# tracking confidence: full parse of every frame for 200 sampled states
z = zipfile.ZipFile(base); alias = {int(r['player_id']): int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))}
rng = np.random.default_rng(7); samp = sorted(rng.choice(N, 200, replace=False).tolist()); byg = collections.defaultdict(dict)
for k in samp: byg[int(st[k][0])][int(st[k][2])] = k
bad = 0
for g, fk in byg.items():
    with z.open(f'{g}_tracking_data.jsonl.gz') as fh, gzip.open(fh) as f:
        for line in f:
            d = json.loads(line)
            if d.get('frameIdx') not in fk: continue
            k = fk[d['frameIdx']]; P = {alias.get(p['playerId'], p['playerId']): p for p in d['homePlayers'] + d['awayPlayers']}
            pl = [P[int(i)] for i in ids[k]]
            bad += abs(np.mean([p['isDetected'] for p in pl]) - TC['det_frac'][k]) > 1e-6 or abs(np.mean([p['predError'] for p in pl]) - TC['err_mean'][k]) > 1e-3
chk('tracking_sample_200', bad == 0); chk('tracking_all_matched', bool(np.isfinite(TC['det_frac']).all()))
chk('all10_share', abs(float((TC['det_frac'] == 1).mean()) - S['tracking']['all10_detected_share']) < 1e-12)
# provider tables
CH = {}; SH = collections.defaultdict(list)
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'):
        d = json.loads(z.read(n)); CH.update({c['id']: c for c in d['chances']})
        for s in d['shots']: SH[s['possessionId']].append(s['startFrame'])
for k in SH: SH[k].sort()
chn = [s[1] for s in st]; trans = np.array([bool(CH[c]['transition']) for c in chn]); alld = TC['det_frac'] == 1; clock = X[:, 0]
G = {g['group']: g for g in S['T1']['groups']}
for name, m in [('all', np.ones(N, bool)), ('transition', trans), ('half-court', ~trans), ('shot clock <=8', clock <= 8), ('all 10 detected', alld)]:
    chk(f'T1_slope_{name}', abs(np.polyfit(ep[m], y[m], 1)[0] - G[name]['slope']) < 1e-8); chk(f'T1_bias_{name}', abs((y[m] - ep[m]).mean() - G[name]['bias']) < 1e-10)
gs = np.array([int(s[0]) for s in st])
for g in S['T1']['games']: chk(f'T1_game_{g["game"]}', abs(np.polyfit(ep[gs == g['game']], y[gs == g['game']], 1)[0] - g['slope']) < 1e-8)
# carry
xr = np.load(root / 'AdvantageX_AX7C/curve_predictions.npz')['xrest'].astype(float); tau = []
for s in st:
    L = SH[CH[s[1]]['possessionId']]; i = bisect.bisect_left(L, int(s[2])); tau.append((L[i] - int(s[2])) / 25 if i < len(L) else np.nan)
tau = np.array(tau)
C = {c['variant']: c for c in S['carry']}
for name, m in [('primary', np.ones(N, bool)), ('all 10 detected', alld), ('transition', trans), ('half-court', ~trans)]:
    for lo, hi, key in [(0, 1, 'carry_0_1'), (1, 2, 'carry_1_2')]:
        mm = m & (tau >= lo) & (tau < hi); chk(f'carry_{name}_{key}', abs(np.polyfit(ep[mm], xr[mm], 1)[0] - C[name][key]) < 1e-6)
# H1 variants: independent filters + lstsq
EPS = Q['EPS']; fr = np.array([int(s[2]) for s in st])
for kind, trig in [('forward', 'O0'), ('held', 'A')]:
    base_rows = [r for r in Q['build_rows'](Q['TRIG'][trig], EPS[kind]) if r['sg'] is not None]
    for v in ('V0', 'V1', 'V2', 'V3', 'V4'):
        R = base_rows
        if v in ('V1', 'V3'): R = [r for r in R if fr[r['s0']] - r['f0'] >= 50]
        if v == 'V4': R = [r for r in R if not (-.02 < r['dEP'] <= 0)]
        s = np.array([(r['dEP'] <= -.02) if v == 'V4' else (r['dEP'] <= 0) for r in R], float)
        A = np.column_stack([np.ones(len(R)), s, [r['clockS'] for r in R], [r['tS'] for r in R], [r['sfam'] == 'picks' for r in R], [r['sfam'] == 'handoffs' for r in R]] + ([[EPS[kind][r['s0']] for r in R]] if v in ('V2', 'V3') else [])).astype(float)
        b = np.linalg.lstsq(A, np.array([r['sg'] for r in R]), rcond=None)[0][1]; H = S['H1'][f'{kind}_{v}']
        chk(f'H1_{kind}_{v}_est', abs(b - H['estimate']) < 1e-9); chk(f'H1_{kind}_{v}_n', len(R) == H['n']); chk(f'H1_{kind}_{v}_stifled', int(s.sum()) == H['stifled_n'])
chk('H1_V0_matches_AX6Q', abs(S['H1']['held_V0']['estimate'] - json.loads((root / 'AdvantageX_AX6Q/summary.json').read_text())['held']['H1']['estimate']) < 1e-12)
# T7
us = [c for c in CH.values()]; chk('T7_counts', sum(c['usable'] for c in us) == S['T7']['included']['chances'] and sum(not c['usable'] for c in us) == S['T7']['excluded']['chances'])
# verdicts
H = S['H1']; vd = S['verdicts']
chk('verdict_H1', vd['H1_stands'] == bool(H['held_V3']['ci95'][1] < 0 and H['forward_V3']['estimate'] < 0))
fl = lambda g: bool(g['slope_ci95'][1] < .8 or g['slope_ci95'][0] > 1.2 or g['bias_ci95'][1] < -.02 or g['bias_ci95'][0] > .02)
chk('verdict_T1_groups', vd['T1_flagged_groups'] == [g['group'] for g in S['T1']['groups'] if fl(g)])
chk('verdict_T1_games', vd['T1_flagged_games'] == [g['game'] for g in S['T1']['games'] if fl(g)])
ins = lambda v, c: c[0] <= v <= c[1]
chk('verdict_T2_carry', vd['T2']['carry'] == dict(c01=ins(C['all 10 detected']['carry_0_1'], C['primary']['ci_0_1']), c12=ins(C['all 10 detected']['carry_1_2'], C['primary']['ci_1_2'])))
P = {(r['dim'], r['variant']): r for r in S['T50']}
for k in ('SEP', 'BEAT'):
    chk(f'T50_primary_matches_AX7E_{k}', abs(P[k, 'primary']['T50'] - json.loads((root / 'AdvantageX_AX7E/summary.json').read_text())['results'][k]['T50_s']) < 1e-9)
    chk(f'verdict_T2_T50_{k}', vd['T2']['T50'][k] == ins(P[k, 'all 10 detected at onset']['T50'], P[k, 'primary']['T50_ci95']))
    for v in ('three-state onset', 'all 10 detected at onset'): chk(f'verdict_T3_{k}_{v}', vd['T3'][k][v] == bool(abs(P[k, v]['T50'] - P[k, 'primary']['T50']) <= .4 + 1e-9 and P[k, v]['R2s'] <= .5))
chk('verdict_T5', vd['T5_all_hold'] == all(r['T50_SEP'] < 2.5 and r['T50_BEAT'] < 2.5 and r['carry_0_1'] > 0 and r['H1_held'] < 0 for r in S['T5']['drops']))
res = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL')
(out / 'validation.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(res)
