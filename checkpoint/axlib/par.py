"""Deterministic parallel map.

Folds are independent, so they run as separate forked processes. Each worker keeps a single BLAS
thread (set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 before starting Python), so every fold's
arithmetic is identical to a serial run and outputs stay byte-identical. Results come back in input order.
"""
import os, multiprocessing as mp

def workers(n=None):
    """Explicit n wins; otherwise AX_JOBS; otherwise all cores."""
    if n: return max(1, int(n))
    env = os.environ.get('AX_JOBS')
    return max(1, int(env) if env else (os.cpu_count() or 1))

def pmap(fn, items, jobs=None):
    items = list(items); j = min(workers(jobs), len(items))
    if j <= 1:
        return [fn(x) for x in items]
    for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        if os.environ.get(v) != '1':
            raise RuntimeError(f'{v}=1 is required for byte-exact parallel runs')
    with mp.get_context('fork').Pool(j) as pool:
        return pool.map(fn, items, chunksize=1)
