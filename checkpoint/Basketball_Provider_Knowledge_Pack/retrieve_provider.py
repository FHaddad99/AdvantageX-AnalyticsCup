"""Run on internet-connected computer; fetch exact Git blobs and verify SHA-1."""
import urllib.request,json,base64,hashlib,pathlib
root=pathlib.Path(__file__).resolve().parent
api='https://api.github.com/repos/SkillCorner/opendata-basketball'
def get(url):
 with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Basketball-Research'}),timeout=60) as r: return r.read()
tree=json.loads(get(api+'/git/trees/4bbed2e35e8fdd2cf083e8c8b280b3e5381a2c66?recursive=1'))
assert not tree['truncated']
manifest=[]
for e in tree['tree']:
 p=e['path']
 if e['type']!='blob' or not (p.startswith('docs/') or p in ('README.md','LICENSE','data/player_id_aliases.csv','data/matches.json')): continue
 b=base64.b64decode(json.loads(get(e['url']))['content'])
 assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==e['sha'],p
 dest=root/'provider_originals'/p; dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(b)
 manifest.append({'path':p,'git_blob':e['sha'],'sha256':hashlib.sha256(b).hexdigest(),'source':e['url']})
(root/'provider_manifest.json').write_text(json.dumps(manifest,indent=2))
print(f'Verified {len(manifest)} provider files')
