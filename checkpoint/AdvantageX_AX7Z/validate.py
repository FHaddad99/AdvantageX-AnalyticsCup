"""AX7Z independent validation. The AX7W and AX7Y validators (hash-checked) are re-run on each scope's outputs with an
independently written scope filter (own Master_Data reader, not scope.py), plus checks that each patched build source
differs from the original only by the documented patch lines. Usage: python validate.py MASTER ROOT OUT"""
import sys, os, pathlib, hashlib, json, subprocess, difflib
base, root, out = map(pathlib.Path, sys.argv[1:4]); env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
ok, fails = [], []
def chk(n, c): (ok if c else fails).append(n)
def h(s): return hashlib.sha256(s.encode()).hexdigest()
KEEP = ("_zz = zipfile.ZipFile(base); _TRS = {}\n"
        "for _n in _zz.namelist():\n"
        "    if _n.endswith('_dynamic_events.json') and not _n.startswith('__'):\n"
        "        for _c in json.loads(_zz.read(_n))['chances']: _TRS[_c['id']] = (_c['transition'] is True, _c['startType'] in ('FGDRB', 'FTDRB', 'TO'))\n"
        "def _keep(ch, clock):\n    t, live = _TRS[ch]\n    return (not t) and not (_SC == 'HC2' and live and clock >= 18)\n")
def ind(s, k): return ''.join(k * ' ' + l if l.strip() else l for l in s.splitlines(True))
VW = (root / 'AdvantageX_AX7W/validate.py').read_text(); VC = (root / 'AdvantageX_AX7Y/validate_common.py').read_text()
assert h(VW) == 'ffb3f2b6963b45eb3a0b1ca46469de008a5333845903c921039ae1a204110afb' and h(VC) == 'dba3ce263545d55d70f874646e7f2ffe66b9e27e1a3eb2d1a5df958267bec848'
REC = json.loads((out / 'patched_sources.json').read_text()); vd = out / 'validators'; vd.mkdir(exist_ok=True); RES = {}
for sc in ('HC', 'HC2'):
    for st in ('AX7W', 'AX7Y'):
        p = (out / 'patched' / f'{st}_{sc}.py').read_text(); o = (root / f'AdvantageX_{st}/build.py').read_text()
        chk(f'{sc}_{st}_patched_hash', h(p) == REC[f'{sc}/{st}'])
        added = [l for l in difflib.ndiff(o.splitlines(), p.splitlines()) if l.startswith(('+ ', '- '))]
        chk(f'{sc}_{st}_patch_only', all(l.startswith('+ ') and ('AX7Z scope patch' in l or l == "+ for _S in M.values(): _S['mask'] = _S['mask'] & _IN") for l in added) and len(added) in (2, 3))
    a = "            if not pr: continue\n"; assert VW.count(a) == 1
    w = VW.replace(a, a + "            if not _keep(ch, X[pos[g, ch, pr[0]['frame']], 0]): continue\n").replace("import numpy as np\n", "import numpy as np\n_SC = %r\n" % sc + KEEP, 1)
    a2 = "          'CAP': (np.isfinite(ep) & np.isfinite(xr), xr, car, 1.)}\n"; assert VC.count(a2) == 1
    c = VC.replace(a2, a2 + ind(KEEP, 4) + "    _IN = np.array([_keep(c, X[i, 0]) for i, c in enumerate(chn)])\n    Mx = {m: (v[0] & _IN,) + v[1:] for m, v in Mx.items()}\n").replace("import numpy as np\n", "import numpy as np\n_SC = %r\n" % sc, 1)
    (vd / f'AX7W_{sc}.py').write_text(w); (vd / f'validate_common_{sc}.py').write_text(c)
    (vd / f'AX7Y_{sc}.py').write_text((root / 'AdvantageX_AX7Y/validate.py').read_text().replace("str(root / 'AdvantageX_AX7Y')", "str(pathlib.Path(__file__).resolve().parent)").replace('from validate_common import run', f'from validate_common_{sc} import run'))
    for st in ('AX7W', 'AX7Y'):
        subprocess.run([sys.executable, '-B', str(vd / f'{st}_{sc}.py'), str(base), str(root), str(out / sc / st)], check=True, env=env, stdout=subprocess.DEVNULL)
        v = json.loads((out / sc / st / 'validation.json').read_text()); RES[f'{sc}/{st}'] = v; chk(f'{sc}_{st}_validator', v['status'] == 'PASS')
res = dict(checks=len(ok) + len(fails), passed=len(ok), failed=fails, status='PASS' if not fails else 'FAIL', stage_validators=RES)
(out / 'validation.json').write_text(json.dumps(res, indent=1, sort_keys=True) + '\n'); print(res['status'], res['passed'], '/', res['checks'], {k: (v['passed'], v['checks']) for k, v in RES.items()})
