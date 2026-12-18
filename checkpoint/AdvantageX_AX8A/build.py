"""AX8A blow-by recovery and rotation quality (half-court). Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, json, hashlib
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / 'AdvantageX_AX8A'))
from axlib import prereg, par
import numpy as np
PRE = prereg.check(root / 'AdvantageX_AX8A/PREREG.json', '3776b69d9a8317db91f51dd48594862a3843ef31816b2623217a8324c2053a6e')
import episodes, tracking
def dump(n, v): (out / n).write_text(json.dumps(v, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item()) + '\n')
SEED = 62031; DRAWS = 10000
L = episodes.load(base, root, out / '_scratch'); fetch = lambda want: tracking.fetch(base, want, par.pmap)
B, MB = episodes.blowby_table(L, fetch); C, MC = episodes.closeout_table(L, fetch)
np.savez_compressed(out / 'tables.npz', **{f'B_{k}': v for k, v in B.items()}, **{f'C_{k}': v for k, v in C.items()})
CTRL = ['sep', 'margin_near', 'rim_dist', 'lateral', 'speed_to_rim', 'clock', 'ep0', 'win_len', 'drive_pick', 'provider_blowby', 'spacing_out', 'spacing_mean', 'help_avail', 'paint_defs', 'open0']
RESP = ['help', 'ground_rate', 'ground_max_rate', 'reassign_any', 'rim_protect', 'primary_recover_rate', 'open_end', 'open_change']
B['reassign_any'] = (B['reassign'] > 0).astype(float)
B['scramble'] = ((B['reassign'] > 0) | (B['ground_max_rate'] >= 10)).astype(float)
CCTL = ['touch_dist', 'three_loc', 'clock', 'shooter_3pa_pg', 'shooter_3p']; C['clock'] = np.where(np.isfinite(C['clock']), C['clock'], np.nanmedian(C['clock']))
C['arrive_speed2'] = C['arrive_speed'] ** 2; CRESP = ['end_dist', 'arrive_speed', 'arrive_speed2', 'close_rate']
GAMES = sorted(set(B['game'].tolist()))
def M(T, cols, mask): return np.column_stack([T[c][mask].astype(float) for c in cols])
def ols_fit(Xt, yt):
    mu, sd = Xt.mean(0), Xt.std(0); sd[sd == 0] = 1
    Z = np.column_stack([np.ones(len(Xt)), (Xt - mu) / sd]); b = np.linalg.lstsq(Z, yt, rcond=None)[0]
    return lambda Xn: np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd]) @ b
def logo(Xa, y, g, model='ols'):
    p = np.full(len(y), np.nan)
    for h in sorted(set(g.tolist())):
        tr, te = g != h, g == h
        if model == 'ols': p[te] = ols_fit(Xa[tr], y[tr])(Xa[te])
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            p[te] = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0).fit(Xa[tr], y[tr]).predict(Xa[te])
    return p
def boot_ratio(se_b, se_f, g, seed):
    gg = sorted(set(g.tolist())); sb = np.array([se_b[g == h].sum() for h in gg]); sf = np.array([se_f[g == h].sum() for h in gg])
    rng = np.random.default_rng(seed); ix = rng.integers(0, len(gg), (DRAWS, len(gg)))
    r = sf[ix].sum(1) / sb[ix].sum(1) - 1
    return dict(rel_mse_change=float(sf.sum() / sb.sum() - 1), ci95=np.quantile(r, [.025, .975]).tolist(), games_better=int((sf < sb).sum()), games=len(gg))
def T1(T, ctrl, resp, ycol, mask, model='ols', seed=SEED):
    y = T[ycol][mask].astype(float); g = T['game'][mask]
    pb = logo(M(T, ctrl, mask), y, g, model); pf = logo(M(T, ctrl + resp, mask), y, g, model)
    r = boot_ratio((y - pb) ** 2, (y - pf) ** 2, g, seed); r['kept'] = bool(r['ci95'][1] < 0 and r['games_better'] >= 7); r['n'] = int(mask.sum())
    r['r2_base'] = float(1 - ((y - pb) ** 2).sum() / ((y - y.mean()) ** 2).sum()); r['r2_full'] = float(1 - ((y - pf) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return r, pb, pf
mB = (B['switch'] == 0); mA = mB & np.isfinite(B['y_after']); mC = np.ones(len(C['game']), bool)
R1 = {}
R1['B_y_full'], pbB, pfB = T1(B, CTRL, RESP, 'y_full', mB)
R1['B_after_y_after'], _, _ = T1(B, CTRL, RESP, 'y_after', mA)
R1['C_y_co'], pbC, _ = T1(C, CCTL, CRESP, 'y_co', mC)
R1['C_attacked'], _, _ = T1(C, CCTL, CRESP, 'attacked', mC)
sys.path.insert(0, str(root / 'AdvantageX_AX7Z')); import scope
hc2 = mB & np.array([scope.keep(str(base), 'HC2', c, k) for c, k in zip(B['chance'], B['clock'])])
ROB = {'HC2_y_full': T1(B, CTRL, RESP, 'y_full', hc2)[0], 'provider_blowby_only_y_full': T1(B, [c for c in CTRL if c != 'provider_blowby'], RESP, 'y_full', mB & (B['provider_blowby'] == 1))[0],
       'primary_from_matchups_y_full': T1(B, CTRL, RESP, 'y_full', mB & (B['primary_from_matchups'] == 1))[0], 'HGB_y_full': T1(B, CTRL, RESP, 'y_full', mB, 'hgb')[0]}
# T2 / T3 coefficient profiles with whole-game bootstrap
_CB = {}
def _cb_chunk(s):
    Z, y, gi, k = _CB['Z'], _CB['y'], _CB['gi'], _CB['k']; rng = np.random.default_rng(s); o = []
    for _ in range(DRAWS // 4):
        ix = np.concatenate([gi[j] for j in rng.integers(0, len(gi), len(gi))]); o.append(np.linalg.lstsq(Z[ix], y[ix], rcond=None)[0][k:])
    return o
def coef_boot(T, ctrl, test, ycol, mask, seed):
    Xa = M(T, ctrl + test, mask); y = T[ycol][mask].astype(float); g = T['game'][mask]; mu, sd = Xa.mean(0), Xa.std(0); sd[sd == 0] = 1
    Z = np.column_stack([np.ones(len(y)), (Xa - mu) / sd]); k = len(ctrl) + 1
    est = np.linalg.lstsq(Z, y, rcond=None)[0][k:]
    gg = sorted(set(g.tolist())); _CB.update(Z=Z, y=y, gi=[np.flatnonzero(g == h) for h in gg], k=k)
    bs = np.array([x for blk in par.pmap(_cb_chunk, [seed + i for i in range(4)]) for x in blk])
    se = bs.std(0, ddof=1); ci = np.quantile(bs, [.025, .975], axis=0)
    return {c: dict(estimate_per_sd=float(est[i]), ci95=ci[:, i].tolist(), se=float(se[i]), mde=float(2.8 * se[i]), sd_units=float(sd[len(ctrl) + i])) for i, c in enumerate(test)}
T2 = {'B_y_full': coef_boot(B, CTRL, RESP, 'y_full', mB, SEED), 'B_after_y_after': coef_boot(B, CTRL, RESP, 'y_after', mA, SEED + 10),
      'C_y_co': coef_boot(C, CCTL, CRESP, 'y_co', mC, SEED + 20), 'C_attacked': coef_boot(C, CCTL, CRESP, 'attacked', mC, SEED + 30)}
T3 = dict(rate=float(B['scramble'][mB].mean()), n=int(mB.sum()), effect=coef_boot(B, CTRL, ['scramble'], 'y_full', mB, SEED + 40)['scramble'])
# T4 success profile
yB = B['y_full'][mB]; res = yB - pbB; succ = res < 0; gB = B['game'][mB]
def diff_boot(v, seed):
    gg = sorted(set(gB.tolist())); rng = np.random.default_rng(seed); d = []
    for _ in range(2000):
        ix = np.concatenate([np.flatnonzero(gB == gg[j]) for j in rng.integers(0, len(gg), len(gg))])
        d.append(np.nanmean(v[ix][succ[ix]]) - np.nanmean(v[ix][~succ[ix]]))
    return np.quantile(d, [.025, .975]).tolist()
T4 = {c: dict(success=float(np.nanmean(B[c][mB][succ])), failure=float(np.nanmean(B[c][mB][~succ])), diff_ci95=diff_boot(B[c][mB].astype(float), SEED + 50 + i)) for i, c in enumerate(RESP + ['scramble', 'help_time', 'ball_moved'])}
T4['n'] = dict(success=int(succ.sum()), failure=int((~succ).sum()))
# T5 gate: team-games and players
def gate(unit, val, half, minh=15, seed=SEED + 60):
    U = sorted(set(unit.tolist())); h1 = {}; h2 = {}; Q = 0.; w_all = []; m_all = []
    for u in U:
        a = val[(unit == u) & (half == 1)]; b = val[(unit == u) & (half == 2)]
        if len(a) >= minh and len(b) >= minh: h1[u] = a.mean(); h2[u] = b.mean()
        v = val[unit == u]
        if len(v) >= 2 * minh: w_all.append(len(v) / max(v.var(ddof=1), 1e-9)); m_all.append(v.mean())
    out = dict(units_split=len(h1), units_q=len(m_all))
    if len(m_all) >= 3:
        w = np.array(w_all); m = np.array(m_all); mb = (w * m).sum() / w.sum(); Qs = float((w * (m - mb) ** 2).sum())
        from scipy.stats import chi2
        out.update(Q=Qs, Q_p=float(chi2.sf(Qs, len(m) - 1)))
    if len(h1) >= 5:
        a = np.array([h1[u] for u in h1]); b = np.array([h2[u] for u in h1]); r = float(np.corrcoef(a, b)[0, 1]); rng = np.random.default_rng(seed)
        perm = np.array([np.corrcoef(a, rng.permutation(b))[0, 1] for _ in range(DRAWS)]); out.update(r=r, perm_p=float((1 + (perm >= r).sum()) / (DRAWS + 1)), spearman_brown=float(2 * r / (1 + r)))
    out['publish'] = bool(out.get('Q_p', 1) < .05 and out.get('perm_p', 1) < .05 and out.get('spearman_brown', 0) >= .5)
    return out
halfB = np.where(B['period'][mB] <= 2, 1, 2); halfC = np.where(C['period'] <= 2, 1, 2)
tg = np.array([f'{g}|{t}' for g, t in zip(B['game'][mB], B['def_team'][mB])])
prB = B['primary_recover_rate'][mB].astype(float); prX = M(B, CTRL, mB); prE = logo(prX, prB, gB)
T5 = {'team_game_response_residual': gate(tg, res, halfB), 'team_game_scramble_rate': gate(tg, B['scramble'][mB], halfB),
      'player_primary_recovery_residual': gate(B['primary'][mB], prB - prE, halfB), 'player_closeout_residual': gate(C['defender'], C['y_co'] - pbC, halfC)}
kept_B = R1['B_y_full']['kept'] or R1['B_after_y_after']['kept']; kept_C = R1['C_y_co']['kept'] or R1['C_attacked']['kept']
dump('summary.json', dict(prereg_sha256=prereg.digest(root / 'AdvantageX_AX8A/PREREG.json'), tables=dict(B=MB, C=MC), n=dict(B=int(mB.sum()), B_after=int(mA.sum()), C=int(mC.sum()), switch_excluded=int((B['switch'] == 1).sum())),
                          T1=R1, robustness=ROB, T2=T2, T3=T3, T4=T4, T5=T5, decision=dict(rotation_score=kept_B, closeout_score=kept_C)))
np.savez_compressed(out / 'expectations.npz', B_pred_base=pbB, B_pred_full=pfB, C_pred_base=pbC)
print(json.dumps({k: (v['rel_mse_change'], v['ci95'], v['games_better'], v['kept']) for k, v in R1.items()}))
print(json.dumps({k: (v['rel_mse_change'], v['ci95'], v['games_better'], v['kept']) for k, v in ROB.items()}))
