"""AX8I display-only component split of AX8H value added. Usage: python build.py MASTER ROOT OUT"""
import sys, pathlib, hashlib, json
base, root, out = map(pathlib.Path, sys.argv[1:4]); out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
from axlib import prereg
prereg.check(root / 'AdvantageX_AX8I/PREREG.json', '2788c8fafe5459415246dd05948ade15580c89480040c998a63aea0ae2a2f0c0')
src = (root / 'AdvantageX_AX8H/build.py').read_text()
def sub(a, b):
    global src
    assert src.count(a) == 1, a[:60]; src = src.replace(a, b)
sub("    step = np.zeros((len(R), 5))\n", "    step = np.zeros((len(R), 5)); comp = np.zeros((len(R), 5, 6))\n")
sub("        for q in range(5): step[k, q] = float(dk[q] @ (HC_ if q == h else OC_)) + float((cZ[0] if q == h else cZ[1]) * dzv[q])\n",
    "        for q in range(5): step[k, q] = float(dk[q] @ (HC_ if q == h else OC_)) + float((cZ[0] if q == h else cZ[1]) * dzv[q])\n"
    "        for q in range(5):\n"
    "            cc = dk[q] * (HC_ if q == h else OC_); comp[k, q, :3] += cc[:3]; comp[k, q, 3] += cc[3] + cc[4] + (cZ[0] if q == h else cZ[1]) * dzv[q]\n")
L = [l for l in src.split('\n') if 'step[kd, hq] += float(' in l]; assert len(L) == 1
sub(L[0], L[0].replace('step[kd, hq] += float(', '_dv = float(') + '; step[kd, hq] += _dv; comp[kd, hq, 4] += _dv')
sub("step[kr, pa] += val;", "step[kr, pa] += val; comp[kr, pa, 5] += val;")
sub("VA = []; keptA = True;", "PARTS = []; CHK = [0.0, 0.0]; VA = []; keptA = True;")
L = [l for l in src.split('\n') if l.startswith('        VA.append(dict(play=p[') ]; assert len(L) == 1
sub(L[0], L[0] + "\n        CHK[0] = max(CHK[0], float(abs(comp[k].sum(1) - step[k]).max())); CHK[1] = max(CHK[1], float(abs(comp[max(1, k - 4):k + 1].sum(0).sum(1) - w).max()) if k > 0 else 0.0)"
    "\n        PARTS.append(dict(play=p['play'], i=r['i'], c=','.join(str(int(round(float(x) * 1e5))) for x in comp[k].ravel())))")
src += ("\n(out / 'va_parts.json').write_text(json.dumps(dict(units='expected points x 1e5, per 0.2 s step credit; c = 5 attackers x 6 parts, row-major',"
        " parts=['getting open', 'toward the rim', 'space beyond the arc', 'spacing', 'dribbling', 'passing'], rows=PARTS), sort_keys=True, separators=(',', ':')) + '\\n')"
        "\n(out / 'parts_check.json').write_text(json.dumps(dict(max_step_err=CHK[0], max_rolling_err=CHK[1]), sort_keys=True, indent=1) + '\\n')\n")
sys.argv = ['AX8H', str(base), str(root), str(out)]
exec(compile(src, 'AX8H_patched_for_parts', 'exec'), {'__name__': '__main__'})
