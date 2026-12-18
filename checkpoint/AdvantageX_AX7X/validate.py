"""AX7X independent validation (shared checker in AdvantageX_AX7Y/validate_common.py). Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(root / 'AdvantageX_AX7Y'))
from validate_common import run
def extra(S, chk):
    for m, o in S['measures'].items(): chk(f'{m}_model_rule', o['model'] == ('HGB' if sum(p['mse_hgb'] < p['mse_ols'] for p in o['per_game']) >= 7 else 'OLS'))
run('AX7X', 'f88a5ff8fb2fd7c16c14d9720d40b0f92b87f1ab23bd0531473bb878b8b967ca', base, root, out, extra)
