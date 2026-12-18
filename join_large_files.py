"""Rejoin files split to stay under GitHub's 100 MB limit. Run once after cloning: python join_large_files.py"""
import hashlib, pathlib
FILES = {"checkpoint/AdvantageX_AX6J/score.npy.gz": "0d916b36e94334bae0d81d438adc86ed81ce6245f200d2aeff50007652f90304"}
root = pathlib.Path(__file__).resolve().parent
for rel, sha in FILES.items():
    out = root / rel
    parts = sorted(out.parent.glob(out.name + ".part*"))
    if not parts and out.exists():
        continue
    data = b"".join(p.read_bytes() for p in parts)
    assert hashlib.sha256(data).hexdigest() == sha, f"hash mismatch for {rel}"
    out.write_bytes(data)
    for p in parts:
        p.unlink()
    print("rejoined", rel)
