"""AX7Z comparison table: all chances (AX7V/AX7W/AX7Y) vs half-court HC (new default) vs HC2. Usage: python collect.py ROOT OUT"""
import sys, pathlib, json
root, out = map(pathlib.Path, sys.argv[1:3]); J = lambda p: json.loads(pathlib.Path(p).read_text())
def W(S): return dict(decision=S['decision'], **{k.replace('|W1s|', '_').replace('|O1', ''): {q: S['cells'][k][q] for q in ('estimate', 'ci95', 'mde', 'n', 'stifled_n')} for k in S['cells'] if '|W1s|' in k and k.endswith('|O1')})
def Y(S): return {m: dict(heldout_r2=d['heldout_r2'], kept=d['kept'], final_rel_mse_change=(d['final_vs_base'] or {}).get('rel_mse_change'), final_ci95=(d['final_vs_base'] or {}).get('ci95'),
                          games_better=(d['final_vs_base'] or {}).get('games_better'), reliability_sb=d['reliability']['spearman_brown'], reliability_r=d['reliability']['r'], reliability_players=d['reliability']['players'],
                          heterogeneity_p=d['heterogeneity']['p'], publish=d['publish'], screen={g: dict(rel=c['rel_mse_change'], ci95=c['ci95'], games_better=c['games_better']) for g, c in d['screen'].items()}) for m, d in S['measures'].items()}
V = J(root / 'AdvantageX_AX7V/summary.json')
pick = lambda L, dim, var: next(r for r in L if r.get('dim') == dim and r['variant'] == var)
cal = {g['group']: {k: g[k] for k in ('bias', 'bias_ci95', 'slope', 'slope_ci95', 'n', 'flag')} for g in V['T1']['groups'] if g['group'] in ('all', 'half-court', 'transition')}
rec = {f'{d}_{v}': {k: pick(V['T50'], d, v)[k] for k in ('T50', 'T50_ci95', 'episodes')} for d in ('SEP', 'BEAT') for v in ('primary', 'half-court', 'transition')}
car = {r['variant']: {k: r[k] for k in ('carry_0_1', 'ci_0_1', 'carry_1_2', 'ci_1_2')} for r in V['carry'] if r['variant'] in ('primary', 'half-court', 'transition')}
R = dict(scope_states=dict(all=55013, HC=None, HC2=None), line_calibration=cal, recovery_T50=rec, edge_carry=car,
         suppression=dict(all=W(J(root / 'AdvantageX_AX7W/summary.json')), HC=W(J(out / 'HC/AX7W/summary.json')), HC2=W(J(out / 'HC2/AX7W/summary.json'))),
         expected=dict(all=Y(J(root / 'AdvantageX_AX7Y/summary.json')), HC=Y(J(out / 'HC/AX7Y/summary.json')), HC2=Y(J(out / 'HC2/AX7Y/summary.json'))))
sys.path.insert(0, str(root / 'AdvantageX_AX7Z')); import numpy as np
for sc in ('HC', 'HC2'): R['scope_states'][sc] = int(np.isfinite(np.load(out / sc / 'AX7Y/expected_CAP.npy')).sum())
R['scope_states']['all_CAP_mask'] = int(np.isfinite(np.load(root / 'AdvantageX_AX7Y/expected_CAP.npy')).sum())
(out / 'summary.json').write_text(json.dumps(R, sort_keys=True, indent=1, allow_nan=False) + '\n'); print(json.dumps(R['scope_states']))
