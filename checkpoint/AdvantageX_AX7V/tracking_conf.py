"""Per-state tracking confidence from the provider's isDetected / predError (tracking_data.md). Usage: python tracking_conf.py MASTER ROOT OUT
Writes tracking_conf.npz aligned with the AX6F state order: det_frac (share of the 10 on-court players detected), err_mean (mean predError ft of the 10),
err_carrier (predError of the ball carrier), ball_det (ball detected), n_found (state players present in the tracking frame, ids canonicalised with player_id_aliases.csv as in AX3C), frame_found."""
import sys, pathlib, hashlib, json, zipfile, gzip, io, re, collections
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
import numpy as np
_v = (root / 'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n', 1)[0]
assert hashlib.sha256(_v.encode()).hexdigest() == 'ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
V = {'__name__': 'AX6F_prefix'}; sys.argv = ['AX6F', str(base), str(root), str(out / '_scratch')]
exec(compile(_v, 'AX6F_authenticated_prefix', 'exec'), V)
if (out / '_scratch').exists() and not any((out / '_scratch').iterdir()): (out / '_scratch').rmdir()
st = V['state']; N = len(st); ids = np.asarray(V['ids']); ci = np.asarray(V['ci'])
want = collections.defaultdict(dict)
for k, s in enumerate(st): want[int(s[0])][int(s[2])] = k
nfound = np.zeros(N, np.int8); infr = np.zeros(N, bool); det = np.full(N, np.nan); err = np.full(N, np.nan); errc = np.full(N, np.nan); bdet = np.full(N, np.nan)
z = zipfile.ZipFile(base); import csv
alias = {int(r['player_id']): int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))}
rx = re.compile(rb'^\{"frameIdx": (\d+),')
for g, fk in sorted(want.items()):
    with z.open(f'{g}_tracking_data.jsonl.gz') as fh, gzip.open(fh) as f:
        for line in f:
            m = rx.match(line)
            if not m or int(m.group(1)) not in fk: continue
            d = json.loads(line); k = fk[int(m.group(1))]; P = {alias.get(p['playerId'], p['playerId']): p for p in d['homePlayers'] + d['awayPlayers']}
            pl = [P.get(int(i)) for i in ids[k]]; infr[k] = True; nfound[k] = sum(p is not None for p in pl)
            if any(p is None for p in pl): continue
            det[k] = np.mean([p['isDetected'] for p in pl]); err[k] = np.mean([p['predError'] for p in pl]); errc[k] = pl[ci[k]]['predError']
            bdet[k] = float(d['ball'].get('isDetected', np.nan)) if d['ball'] else np.nan
np.savez_compressed(out / 'tracking_conf.npz', det_frac=det.astype(np.float32), err_mean=err.astype(np.float32), err_carrier=errc.astype(np.float32), ball_det=bdet.astype(np.float32), n_found=nfound, frame_found=infr)
print('matched', int(np.isfinite(det).sum()), 'of', N, 'det_frac mean', np.nanmean(det), 'err mean', np.nanmean(err), 'all10 detected', np.nanmean(det == 1), 'frame found', infr.mean(), 'n_found dist', np.bincount(nfound[infr], minlength=11).tolist())
