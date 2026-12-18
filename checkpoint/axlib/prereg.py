"""Preregistration lock.

A stage writes its PREREG.json (hypotheses, candidates, promotion rule, stop rule) and commits it to
git before any result exists. build.py then calls check() with the hash it was written against, so a
rule edited after seeing results fails loudly. Git history gives the timestamp.
"""
import json, hashlib, pathlib

def digest(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def check(p, expected):
    d = digest(p)
    if d != expected:
        raise SystemExit(f'PREREG changed after lock: {d} != {expected}')
    return json.loads(pathlib.Path(p).read_text())
