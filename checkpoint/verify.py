import argparse, hashlib, json, pathlib
root=pathlib.Path(__file__).resolve().parent
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def verify(base):
 manifest=json.loads((root/'MANIFEST.json').read_text())
 for item in manifest:
  p=root/item['path']
  if not p.is_file() or p.stat().st_size!=item['bytes'] or digest(p)!=item['sha256']:raise ValueError('Checkpoint mismatch: '+str(p))
 source=json.loads((root/'REPLAY_SPEC.json').read_text())['source']
 if base.stat().st_size!=source['bytes'] or digest(base)!=source['sha256']:raise ValueError('Immutable source mismatch')
 print(f'PASS: {len(manifest)} checkpoint files and immutable source authenticated')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('base',type=pathlib.Path);verify(a.parse_args().base)
