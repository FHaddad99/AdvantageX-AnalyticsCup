"""AX7Z half-court reruns of AX7W (suppression) and AX7Y (expected baselines, individual gate). Usage: python build.py MASTER ROOT OUT
The AX7W and AX7Y sources are hash-checked, a one-line scope patch is inserted, the patched sources are written
to OUT/patched/ and run as separate processes into OUT/<scope>/<stage>."""
import sys, os, pathlib, hashlib, json, subprocess
base, root, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import prereg
PRE = prereg.check(root / 'AdvantageX_AX7Z/PREREG.json', 'df34f59ccb01df7e6817ebb44a718c0c58916bed75550d48f7d8c8fd179908b1')
SRC = {'AX7W': ('4a89cdf826a32828a1e58826ed9eb4cf842901c44c8b6008f61e1cc859fbd71c',
                "ROWS = {(k, W): rows_for(k, t, W) for k, t in [('forward', 'O0'), ('held', 'A')] for W in (25, 50)}\n",
                "ROWS = {kw: [r for r in R if _scope.keep(base, _SC, r['chance'], X[pos[r['game'], r['chance'], r['f0']], 0])] for kw, R in ROWS.items()}  # AX7Z scope patch\n"),
       'AX7Y': ('5bb4cded15d09804f49a479c5160e328e2259f4632eb431f560dc86914bf0166',
                "     'CAP': dict(mask=np.isfinite(EP) & np.isfinite(xr), y=xr, who=car, sign=1.0)}\n",
                "_IN = np.array([_scope.keep(base, _SC, chn[i], X[i, 0]) for i in range(N)])  # AX7Z scope patch\nfor _S in M.values(): _S['mask'] = _S['mask'] & _IN\n")}
(out / 'patched').mkdir(exist_ok=True); env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'); REC = {}
for scope in ('HC', 'HC2'):
    for st, (h, anchor, patch) in SRC.items():
        s = (root / f'AdvantageX_{st}/build.py').read_text(); assert hashlib.sha256(s.encode()).hexdigest() == h and s.count(anchor) == 1
        s = s.replace(anchor, anchor + patch).replace('import numpy as np\n', f"import numpy as np\nsys.path.insert(0, str(root / 'AdvantageX_AX7Z')); import scope as _scope; _SC = {scope!r}  # AX7Z scope patch\n", 1)
        p = out / 'patched' / f'{st}_{scope}.py'; p.write_text(s)
        o = out / scope / st; o.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, '-B', str(p), str(base), str(root), str(o)], check=True, env=env)
        REC[f'{scope}/{st}'] = hashlib.sha256(s.encode()).hexdigest()
        print(scope, st, 'done', flush=True)
(out / 'patched_sources.json').write_text(json.dumps(REC, sort_keys=True, indent=1) + '\n')
