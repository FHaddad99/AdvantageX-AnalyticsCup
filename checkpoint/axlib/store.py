"""Authenticated reuse of stage outputs and a content-addressed cache.

Stage outputs listed in MANIFEST.json are the feature store of record: a later stage loads them by
manifest hash instead of recomputing them. New expensive intermediates go through cached(), keyed by
the hash of the source data, the code that builds them and the library versions, so a stale cache can
never be read. The cache directory is disposable; deleting it only costs time.
"""
import hashlib, json, gzip, io, pathlib, os
import numpy as np

def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()

def manifest(root):
    return {x['path']: x['sha256'] for x in json.loads((pathlib.Path(root) / 'MANIFEST.json').read_text())}

def authenticated(root, rel):
    """Return the path of a checkpoint file after checking it against MANIFEST.json."""
    root = pathlib.Path(root); m = manifest(root)
    if rel not in m:
        raise KeyError(f'{rel} is not in MANIFEST.json')
    if sha256_file(root / rel) != m[rel]:
        raise ValueError(f'{rel} does not match MANIFEST.json')
    return root / rel

def load_array(root, rel):
    with gzip.open(authenticated(root, rel), 'rb') as f:
        return np.load(f, allow_pickle=False)

def load_json(root, rel):
    return json.loads(authenticated(root, rel).read_text())

def prediction(root, stage, kind, model):
    """One model's 7-column prediction pool (no shot, 3PA, RA 2PA, other 2PA probs; 3 type qualities)."""
    s = load_json(root, f'{stage}/summary.json'); a = load_array(root, f'{stage}/predictions.npy.gz')
    return a[:, s['prediction_layout'][kind][model]]

def _versions():
    import numpy, scipy, sklearn, sys
    return f'{sys.version.split()[0]}|{numpy.__version__}|{scipy.__version__}|{sklearn.__version__}'

def key(*parts):
    h = hashlib.sha256(_versions().encode())
    for p in parts:
        h.update(b'\0'); h.update(p if isinstance(p, bytes) else str(p).encode())
    return h.hexdigest()

def cached(cache_dir, k, build):
    """Return dict of arrays for key k, building and saving them on a miss. Writes are atomic."""
    cache_dir = pathlib.Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f'{k}.npz'
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            return {n: z[n] for n in z.files}, True
    arrays = build()
    tmp = p.with_suffix(f'.tmp{os.getpid()}.npz')
    np.savez(tmp, **arrays); os.replace(tmp, p)
    return arrays, False
