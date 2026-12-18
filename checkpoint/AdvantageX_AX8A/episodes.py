"""AX8A tables built from the inputs only (no outcome-driven choices).
blowby_table: half-court beaten-defender onsets (AX7E BEAT rule) with the triggering advantage at onset, the defence's response
over the next 1 s from raw 25 fps tracking (truncated 0.2 s before any shot release), provider matchup reassignments, switch flags,
and luck-free outcomes (provider shotQuality x points, free throws at the league FT%, as in AX7C).
closeout_table: half-court provider closeouts with arrival geometry from tracking and luck-free outcomes."""
import sys, json, zipfile, hashlib, collections, pathlib, io, csv
import numpy as np
W = 25; GAP = 5; STEP = 5; HELP_FT = 6.0; LANE_FT = 4.0; SWITCH_LOOK = 50
BEAT_P10 = 0.4549958742720865  # AX7E BEAT threshold

def margin(c, r, d): return np.linalg.norm(c - r, axis=-1) - np.linalg.norm(d - r, axis=-1)
def seg_dist(p, a, b):
    ab = b - a; t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1); return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)

def load(base, root, scratch):
    base, root = pathlib.Path(base), pathlib.Path(root)
    for p in (str(root), str(root / 'AdvantageX_AX7Z'), str(root / 'AdvantageX_AX8A')):
        if p not in sys.path: sys.path.insert(0, p)
    from axlib import store
    import scope
    _v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
    assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
    V = {'__name__': 'AX6F_prefix'}; argv = sys.argv; sys.argv = ['AX6F', str(base), str(root), str(scratch)]
    exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V); sys.argv = argv
    if pathlib.Path(scratch).exists() and not any(pathlib.Path(scratch).iterdir()): pathlib.Path(scratch).rmdir()
    z = zipfile.ZipFile(base); EVd = {}
    for n in sorted(z.namelist()):
        if n.endswith('_dynamic_events.json') and not n.startswith('__'): d = json.loads(z.read(n)); EVd[d['chances'][0]['gameId']] = d
    alias = {int(r['player_id']): int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))}
    agg = {}
    for r in csv.DictReader(io.StringIO(z.read('acb_shotsaggregates_20252026.csv').decode())):
        pid = alias.get(int(r['player_id']), int(r['player_id'])); a = agg.setdefault(pid, [0., 0., 0.])
        a[0] += float(r['three_attempts'] or 0); a[1] += float(r['three_mades'] or 0); a[2] += float(r['games_played'] or 0)
    shots = [s for d in EVd.values() for s in d['shots']]; fts = [f for d in EVd.values() for f in d['free_throws']]
    mk = {t: float(np.mean([s['outcome'] for s in shots if s['three'] == t])) for t in (False, True)}; ftp = float(np.mean([f['outcome'] for f in fts]))
    CH = {}; POSS = collections.defaultdict(list); SHC = collections.defaultdict(list); FTC = collections.Counter()
    for d in EVd.values():
        for c in d['chances']: CH[c['id']] = c; POSS[c['possessionId']].append(c['id'])
        for s in d['shots']: SHC[s['chanceId']].append((s['startFrame'], (s['shotQuality'] / 100 if s['shotQuality'] is not None else mk[s['three']]) * (3 if s['three'] else 2)))
        for f in d['free_throws']: FTC[f['chanceId']] += 1
    for p in POSS: POSS[p].sort(key=lambda c: CH[c]['startFrame'])
    def value_after(chance, f):
        """luck-free value of the possession from frame f on: shots released after f, free throws of chances that end after f."""
        p = CH[chance]['possessionId']; v = 0.
        for c in POSS[p]:
            if CH[c]['endFrame'] is not None and CH[c]['endFrame'] <= f and CH[c]['startFrame'] < CH[chance]['startFrame']: continue
            v += sum(q for sf, q in SHC.get(c, ()) if sf > f)
            if FTC[c] and (CH[c]['endFrame'] or 0) > f: v += FTC[c] * ftp
        return v
    def shot_frames(chance): return sorted(sf for sf, _ in SHC.get(chance, ()))
    EP = (lambda a: (a[:, 1:4] * a[:, 4:]).sum(1))(store.prediction(root, 'AdvantageX_AX6M', 'held', 'HLGS'))
    return dict(V=V, EV=EVd, CH=CH, agg=agg, value_after=value_after, shot_frames=shot_frames, EP=EP, scope=scope, store=store, base=base, root=root)

def blowby_table(L, fetch):
    V = L['V']; CH = L['CH']; base = L['base']; scope = L['scope']; EP = L['EP']
    st = V['state']; N = len(st); X = np.asarray(V['X'], float); xy = np.asarray(V['xy'], float); vel = np.asarray(V['vel'], float)
    rim = np.asarray(V['rim'], float); ids = np.asarray(V['ids']); ci = np.asarray(V['ci']); A = np.arange(N)
    gs = np.array([int(s[0]) for s in st]); chn = [s[1] for s in st]; fr = np.array([int(s[2]) for s in st]); car = ids[A, ci]
    MU = collections.defaultdict(list); SW = collections.defaultdict(list); DR = collections.defaultdict(list)
    for d in L['EV'].values():
        for m in d['matchups']: MU[m['chanceId']].append((m['startFrame'], m['endFrame'], m['defPlayerId'], m['offPlayerId']))
        for k in ('picks', 'handoffs', 'off_ball_screens'):
            for e in d[k]:
                if any(v == 'switch' for kk, v in e.items() if kk.endswith('DefType')): SW[e['chanceId']].append(e.get('frame', e.get('startFrame')))
        for e in d['drives']: DR[e['chanceId']].append((e['startFrame'], e['endFrame'], e['blowby'], e['category']))
    def amap(chance, f): return {dp: op for a, b, dp, op in MU.get(chance, ()) if a <= f <= b}
    nxt_ok = np.zeros(N, bool); nxt_ok[:-1] = [(chn[k] == chn[k + 1]) and (fr[k + 1] - fr[k] == 5) and (car[k] == car[k + 1]) for k in range(N - 1)]
    adv = X[:, 13] <= BEAT_P10
    on = [k + 1 for k in range(1, N - 1) if nxt_ok[k - 1] and nxt_ok[k] and adv[k] and adv[k + 1] and not adv[k - 1]]
    on = [s for s in on if scope.keep(str(base), 'HC', chn[s], X[s, 0])]
    want = collections.defaultdict(set)
    for s in on: want[gs[s]].update(range(fr[s], fr[s] + W + 1, STEP))
    TR = fetch(want)
    R = collections.defaultdict(list); drop = collections.Counter()
    for s0 in on:
        g, chance, f0 = int(gs[s0]), chn[s0], int(fr[s0]); att = int(car[s0]); oid = [int(i) for i in ids[s0, :5]]; did = [int(i) for i in ids[s0, 5:]]
        c0 = xy[s0, ci[s0]]; r0 = rim[s0]; d0 = xy[s0, 5:]
        m0 = amap(chance, f0); prim = next((dp for dp, op in m0.items() if op == att and dp in did), None)
        jn = int(np.argmin(np.linalg.norm(d0 - c0, axis=1))); pj = did.index(prim) if prim is not None else jn
        # response window from tracking, truncated 0.2 s before a release
        end = f0 + W
        sh = L['shot_frames'](chance)
        first_rel = min([sf for sf in sh if f0 < sf <= f0 + W + GAP], default=None)
        if first_rel is not None: end = max(f0, min(end, first_rel - GAP) - (min(end, first_rel - GAP) - f0) % STEP)
        frames = list(range(f0, end + 1, STEP)); fx = TR.get(g, {})
        if any(f not in fx for f in frames): drop['tracking_missing'] += 1; continue
        P = []; ok = True
        for f in frames:
            pos, ball = fx[f]
            if any(p not in pos for p in oid + did): ok = False; break
            P.append([pos[p][:2] for p in oid + did])
        if not ok: drop['player_missing'] += 1; continue
        P = np.array(P, float)
        # orient raw coordinates to the state frame (sign of x and y chosen by fit at onset)
        best = min(((sx, sy) for sx in (1, -1) for sy in (1, -1)), key=lambda q: np.abs(P[0] * np.array(q) - xy[s0]).sum())
        P = P * np.array(best); fit_err = float(np.abs(P[0] - xy[s0]).mean())
        ai = oid.index(att); atk = P[:, ai]; Dp = P[:, 5:]; others = [j for j in range(5) if j != pj]; secs = max((end - f0) / 25, .2)
        arr = [k for k in range(1, len(frames)) if any(np.linalg.norm(Dp[k, j] - atk[k]) <= HELP_FT and margin(atk[k], r0, Dp[k, j]) > 0 for j in others)]
        steps = np.linalg.norm(np.diff(Dp, axis=0), axis=2) if len(frames) > 1 else np.zeros((1, 5))
        ball = fx[frames[-1]][1]; bxy = np.array(ball[:2]) * np.array(best) if ball else atk[-1]
        hold = int(np.argmin(np.linalg.norm(P[-1, :5] - bxy, axis=1))); cE = P[-1, hold]; DE = P[-1, 5:]
        m1 = amap(chance, end); sw = any(f0 - SWITCH_LOOK <= f <= f0 + W for f in SW.get(chance, ()))
        open_at = lambda k, h: max(np.linalg.norm(P[k, 5:] - P[k, j], axis=1).min() for j in range(5) if j != h)
        row = dict(game=g, chance=chance, f0=f0, period=int(chance.split('-')[2]), attacker=att, primary=did[pj], def_team=int(CH[chance]['defTeamId']),
                   primary_from_matchups=int(prim is not None), primary_is_nearest=int(pj == jn), switch=int(sw), fit_err=fit_err,
                   immediate=int(first_rel is not None), win_len=(end - f0) / 25,
                   sep=X[s0, 11], margin_near=X[s0, 13], rim_dist=float(np.linalg.norm(c0 - r0)), lateral=float(abs(c0[1] - r0[1])),
                   speed_to_rim=float(vel[s0, ci[s0]] @ ((r0 - c0) / max(np.linalg.norm(r0 - c0), 1e-9))), clock=X[s0, 0], ep0=EP[s0],
                   spacing_out=int(sum(np.linalg.norm(xy[s0, j] - r0) >= 22 for j in range(5) if j != ci[s0])),
                   spacing_mean=float(np.mean([np.linalg.norm(xy[s0, j] - r0) for j in range(5) if j != ci[s0]])),
                   help_avail=float(min(seg_dist(d0[j], c0, r0) for j in others)), paint_defs=int(sum((abs(d0[j, 0] - r0[0]) <= 19) and (abs(d0[j, 1]) <= 8) for j in range(5))),
                   drive_pick=int(any(a - 25 <= f0 <= b and cat == 'pick' for a, b, bb, cat in DR.get(chance, ()))),
                   provider_blowby=int(any(a - 25 <= f0 <= b and bb for a, b, bb, cat in DR.get(chance, ()))),
                   open0=float(open_at(0, ai)),
                   help=int(bool(arr)), help_time=arr[0] * .2 if arr else np.nan,
                   ground_rate=float(steps[:, others].sum() / secs), ground_max_rate=float(steps[:, others].sum(0).max() / secs),
                   reassign=int(sum(1 for j in others if did[j] in m0 and did[j] in m1 and m0[did[j]] != m1[did[j]])),
                   rim_protect=int(any(margin(cE, r0, DE[j]) > 0 and seg_dist(DE[j], cE, r0) <= LANE_FT for j in range(5))),
                   primary_recover_rate=float((margin(atk[-1], r0, Dp[-1, pj]) - margin(atk[0], r0, Dp[0, pj])) / secs),
                   open_end=float(open_at(-1, hold)), ball_moved=int(hold != ai),
                   y_full=L['value_after'](chance, f0), y_after=(L['value_after'](chance, f0 + W + GAP) if first_rel is None else np.nan))
        row['open_change'] = row['open_end'] - row['open0']
        for k, v in row.items(): R[k].append(v)
    return {k: np.array(v) for k, v in R.items()}, dict(onsets_hc=len(on), dropped=dict(drop))

def closeout_table(L, fetch):
    """half-court provider closeouts: arrival geometry (provider distances + tracking speed at the end of the closeout) and outcomes."""
    CH = L['CH']; base = L['base']; scope = L['scope']; agg = L['agg']
    TOUCH = {}; DRV = collections.defaultdict(list); rows = []
    for d in L['EV'].values():
        for t in d['touches']: TOUCH[t['id']] = t
        for e in d['drives']: DRV[e['chanceId']].append((e['startFrame'], e['ballhandlerId'], e['blowby']))
    lg3 = sum(a[1] for a in agg.values()) / max(sum(a[0] for a in agg.values()), 1)
    COS = [c for d in L['EV'].values() for c in d['closeouts']]
    def clk(c):
        t = TOUCH.get(c['touchId']); return t['shotClock'] if t and t['shotClock'] is not None else np.nan
    COS = [c for c in COS if not CH[c['chanceId']]['transition']]
    want = collections.defaultdict(set)
    for c in COS: want[c['gameId']].update((c['endFrame'] - 5, c['endFrame']))
    TR = fetch(want); R = collections.defaultdict(list); drop = collections.Counter()
    for c in sorted(COS, key=lambda c: c['id']):
        g = c['gameId']; fx = TR.get(g, {}); dp = c['ballhandlerDefId']; bp = c['ballhandlerId']
        if c['endFrame'] not in fx or c['endFrame'] - 5 not in fx: drop['tracking_missing'] += 1; continue
        P1 = fx[c['endFrame']][0]; P0 = fx[c['endFrame'] - 5][0]
        if any(p not in P for P in (P0, P1) for p in (dp, bp)): drop['player_missing'] += 1; continue
        d1 = np.hypot(P1[dp][0] - P1[bp][0], P1[dp][1] - P1[bp][1]); d0 = np.hypot(P0[dp][0] - P0[bp][0], P0[dp][1] - P0[bp][1])
        a = agg.get(bp, [0., 0., 0.]); dur = max((c['endFrame'] - c['touchFrame']) / 25, .04)
        if c['touchDistance'] is None or c['endDistance'] is None: drop['distance_missing'] += 1; continue
        row = dict(game=g, id=c['id'], chance=c['chanceId'], defender=dp, receiver=bp, def_team=int(c['defTeamId']), period=int(c['period']),
                   touch_dist=c['touchDistance'], start_dist=(c['startDistance'] if c['startDistance'] is not None else np.nan), three_loc=int('three' in (c['region'] or '')), clock=clk(c),
                   shooter_3pa_pg=a[0] / max(a[2], 1), shooter_3p=(a[1] + lg3 * 20) / (a[0] + 20),
                   end_dist=c['endDistance'], close_rate=(c['touchDistance'] - c['endDistance']) / dur, arrive_speed=float(P1[dp][2]), arrive_closing=float((d0 - d1) / .2),
                   attacked=int(c['bhrAction'] == 'drive'),
                   beaten=int(any(c['touchFrame'] <= f <= c['endFrame'] + 50 and h == bp and bb for f, h, bb in DRV.get(c['chanceId'], ()))),
                   y_co=L['value_after'](c['chanceId'], c['touchFrame']))
        for k, v in row.items(): R[k].append(v)
    return {k: np.array(v) for k, v in R.items()}, dict(closeouts_hc=len(COS), dropped=dict(drop))
