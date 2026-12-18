"""AX7Y independent validation (shared checker validate_common.py + keep-rule logic). Usage: python validate.py MASTER ROOT OUT"""
import sys, pathlib
base, root, out = map(pathlib.Path, sys.argv[1:4]); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from validate_common_HC2 import run
def extra(S, chk):
    for m, o in S['measures'].items():
        chk(f'{m}_keep_rule', o['kept'] == [g for g, c in o['screen'].items() if c['games_better'] >= 7 and c['ci95'][1] < 0])
run('AX7Y', '32285e87aed06e675a49c3e941334bfd12a3f81fc0af47a6bd21d353f673a0db', base, root, out, extra)
