"""AX8A independent validation: recomputes outcomes from the provider shots/free throws by possession (own loop), checks switch flags,
onset count, tracking alignment, and re-derives every T1 decision (sklearn LinearRegression + StandardScaler), T3, T4 means and T5 gate
statistics from tables.npz with separate code. Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib, json, zipfile, collections
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(root))
import numpy as np
from axlib import prereg
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
S = json.loads((out / 'summary.json').read_text()); D = np.load(out / 'tables.npz', allow_pickle=False); ok, fails = [], []
def chk(n, c): (ok if c else fails).append(n)
chk('prereg', prereg.digest(root / 'AdvantageX_AX8A/PREREG.json') == '3776b69d9a8317db91f51dd48594862a3843ef31816b2623217a8324c2053a6e' == S['prereg_sha256'])
B = {k[2:]: D[k] for k in D.files if k.startswith('B_')}; C = {k[2:]: D[k] for k in D.files if k.startswith('C_')}
chk('onsets', len(B['game']) == S['tables']['B']['onsets_hc'] == 821 - 0); chk('tracking_aligned', float(np.max(B['fit_err'])) < 1e-3)
# outcomes from the provider tables with an independent loop
z = zipfile.ZipFile(base); ev = {}
for n in z.namelist():
    if n.endswith('_dynamic_events.json') and not n.startswith('__'): ev[n] = json.loads(z.read(n))
allshots = [s for d in ev.values() for s in d['shots']]; allft = [f for d in ev.values() for f in d['free_throws']]
p2 = np.mean([s['outcome'] for s in allshots if not s['three']]); p3 = np.mean([s['outcome'] for s in allshots if s['three']]); pft = np.mean([f['outcome'] for f in allft])
chances = {c['id']: c for d in ev.values() for c in d['chances']}; byposs = collections.defaultdict(list)
for c in chances.values(): byposs[c['possessionId']].append(c)
sh = collections.defaultdict(list); ftn = collections.Counter()
for s in allshots: sh[s['chanceId']].append(s)
for f in allft: ftn[f['chanceId']] += 1
def val(ch, f):
    me = chances[ch]; tot = 0.
    for c in sorted(byposs[me['possessionId']], key=lambda c: c['startFrame']):
        if c['startFrame'] < me['startFrame'] and c['endFrame'] is not None and c['endFrame'] <= f: continue
        for s in sh[c['id']]:
            if s['startFrame'] > f: tot += (s['shotQuality'] / 100 if s['shotQuality'] is not None else (p3 if s['three'] else p2)) * (3 if s['three'] else 2)
        if ftn[c['id']] and (c['endFrame'] or 0) > f: tot += ftn[c['id']] * pft
    return tot
yv = np.array([val(c, f) for c, f in zip(B['chance'], B['f0'])]); chk('y_full', np.allclose(yv, B['y_full'], atol=1e-9))
ya = np.array([val(c, f + 30) if np.isfinite(y) else np.nan for c, f, y in zip(B['chance'], B['f0'], B['y_after'])]); chk('y_after', np.allclose(ya, B['y_after'], atol=1e-9, equal_nan=True))
co = {c['id']: c for d in ev.values() for c in d['closeouts']}
chk('y_co', np.allclose([val(co[i]['chanceId'], co[i]['touchFrame']) for i in C['id']], C['y_co'], atol=1e-9))
chk('closeout_scope', all(not chances[co[i]['chanceId']]['transition'] for i in C['id']) and all(not chances[c]['transition'] for c in B['chance']))
# switch flags (own scan)
swf = collections.defaultdict(list)
for d in ev.values():
    for k in ('picks', 'handoffs', 'off_ball_screens'):
        for e in d[k]:
            if 'switch' in [v for kk, v in e.items() if 'DefType' in kk]: swf[e['chanceId']].append(e['frame'] if 'frame' in e else e['startFrame'])
chk('switch', np.array_equal(B['switch'], np.array([int(any(f - 50 <= x <= f + 25 for x in swf[c])) for c, f in zip(B['chance'], B['f0'])])))
# T1 with sklearn
CTRL = ['sep', 'margin_near', 'rim_dist', 'lateral', 'speed_to_rim', 'clock', 'ep0', 'win_len', 'drive_pick', 'provider_blowby', 'spacing_out', 'spacing_mean', 'help_avail', 'paint_defs', 'open0']
B['reassign_any'] = (B['reassign'] > 0).astype(float); B['scramble'] = ((B['reassign'] > 0) | (B['ground_max_rate'] >= 10)).astype(float)
RESP = ['help', 'ground_rate', 'ground_max_rate', 'reassign_any', 'rim_protect', 'primary_recover_rate', 'open_end', 'open_change']
cl = np.where(np.isfinite(C['clock']), C['clock'], np.nanmedian(C['clock'])); C['clock'] = cl; C['arrive_speed2'] = C['arrive_speed'] ** 2
CC = ['touch_dist', 'three_loc', 'clock', 'shooter_3pa_pg', 'shooter_3p']; CR = ['end_dist', 'arrive_speed', 'arrive_speed2', 'close_rate']
def lo(T, cols, y, m):
    X = np.column_stack([T[c][m].astype(float) for c in cols]); g = T['game'][m]; p = np.empty(m.sum())
    for h in np.unique(g): p[g == h] = make_pipeline(StandardScaler(), LinearRegression()).fit(X[g != h], y[g != h]).predict(X[g == h])
    return p, g
def t1(T, c, r, ycol, m, key):
    y = T[ycol][m].astype(float); pb, g = lo(T, c, y, m); pf, _ = lo(T, c + r, y, m)
    eb = np.array([((y - pb)[g == h] ** 2).sum() for h in np.unique(g)]); ef = np.array([((y - pf)[g == h] ** 2).sum() for h in np.unique(g)])
    R = S['T1'][key]; chk(f'{key}_rel', abs(ef.sum() / eb.sum() - 1 - R['rel_mse_change']) < 1e-8); chk(f'{key}_games', int((ef < eb).sum()) == R['games_better'])
    chk(f'{key}_kept', R['kept'] == bool(R['ci95'][1] < 0 and R['games_better'] >= 7)); return pb
mB = B['switch'] == 0; mA = mB & np.isfinite(B['y_after']); mC = np.ones(len(C['game']), bool)
pb = t1(B, CTRL, RESP, 'y_full', mB, 'B_y_full'); t1(B, CTRL, RESP, 'y_after', mA, 'B_after_y_after'); pbc = t1(C, CC, CR, 'y_co', mC, 'C_y_co'); t1(C, CC, CR, 'attacked', mC, 'C_attacked')
chk('n', S['n']['B'] == int(mB.sum()) and S['n']['B_after'] == int(mA.sum()) and S['n']['C'] == int(mC.sum()))
# T3 point estimate (full-data OLS, standardised)
X = np.column_stack([B[c][mB].astype(float) for c in CTRL + ['scramble']]); Xs = (X - X.mean(0)) / X.std(0)
b = LinearRegression().fit(Xs, B['y_full'][mB]).coef_[-1]; chk('T3_est', abs(b - S['T3']['effect']['estimate_per_sd']) < 1e-8); chk('T3_rate', abs(B['scramble'][mB].mean() - S['T3']['rate']) < 1e-12)
# T4 means
res = B['y_full'][mB] - pb; s = res < 0
for c in RESP + ['scramble', 'ball_moved']:
    v = B[c][mB].astype(float); chk(f'T4_{c}', abs(np.nanmean(v[s]) - S['T4'][c]['success']) < 1e-9 and abs(np.nanmean(v[~s]) - S['T4'][c]['failure']) < 1e-9)
# T5 team-game reliability (own loop)
half = np.where(B['period'][mB] <= 2, 1, 2); tg = np.array([f'{g}|{t}' for g, t in zip(B['game'][mB], B['def_team'][mB])]); a, bb = [], []
for u in sorted(set(tg)):
    x1 = res[(tg == u) & (half == 1)]; x2 = res[(tg == u) & (half == 2)]
    if len(x1) >= 15 and len(x2) >= 15: a.append(x1.mean()); bb.append(x2.mean())
G = S['T5']['team_game_response_residual']; r = np.corrcoef(a, bb)[0, 1]
chk('T5_units', len(a) == G['units_split']); chk('T5_r', abs(r - G['r']) < 1e-9); chk('T5_sb', abs(2 * r / (1 + r) - G['spearman_brown']) < 1e-9)
for k, v in S['T5'].items(): chk(f'T5_{k}_publish_rule', v['publish'] == bool(v.get('Q_p', 1) < .05 and v.get('perm_p', 1) < .05 and v.get('spearman_brown', 0) >= .5))
chk('decision', S['decision'] == dict(rotation_score=S['T1']['B_y_full']['kept'] or S['T1']['B_after_y_after']['kept'], closeout_score=S['T1']['C_y_co']['kept'] or S['T1']['C_attacked']['kept']))
res_ = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL')
(out / 'validation.json').write_text(json.dumps(res_, indent=1, sort_keys=True) + '\n'); print(res_)
