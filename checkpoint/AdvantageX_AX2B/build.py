import sys,pathlib,json,zipfile,csv,itertools,collections
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
z=zipfile.ZipFile(base); aliases={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())};canon=lambda p:aliases.get(p,p)
def load(p):return [json.loads(l) for l in p.open()]
ds={r['chance']:r for r in load(root/'PlayOptix_R3/decisions.jsonl')};anchors=load(root/'PlayOptix_R4F/candidates.jsonl');perm=np.array(list(itertools.permutations(range(5))));rows=[]
for game in sorted({a['game'] for a in anchors}):
 by=collections.defaultdict(list)
 for m in json.loads(z.read(f'{game}_dynamic_events.json'))['matchups']:by[m['chanceId']].append(m)
 for a in anchors:
  if a['game']!=game:continue
  d=ds[a['chance']];f=a['frame'];o=sorted(map(int,d['off']));de=sorted(map(int,d['defense']));p=np.array([d['off'][str(i)][:2] for i in o]);q=np.array([d['defense'][str(i)][:2] for i in de]);dist=np.linalg.norm(p[:,None]-q[None,:],axis=-1)
  pairs={(canon(m['offPlayerId']),canon(m['defPlayerId'])) for m in by[a['chance']] if m['startFrame']<=f<m['endFrame'] and canon(m['offPlayerId']) in o and canon(m['defPlayerId']) in de};bij=len(pairs)==5 and len({x for x,y in pairs})==len({y for x,y in pairs})==5
  pi=[next(de.index(y) for x,y in pairs if x==i) for i in o] if bij else None
  row=dict(game=game,chance=a['chance'],frame=f,detected=d['detected'],clock=d['shot_clock'],period_clock=d['game_clock'],off=o,defense=de,carrier=a['carrier'],off_xy=p.tolist(),def_xy=q.tolist(),ball_xy=d['ball'][:2],matchup=pi,cells={})
  for r in (3,4,6,8):
   for t in (0,.4,.8,1.):
    # speed-only optimistic displacement bound; fixed current target, no reaction or obstacles
    g=dist<=r+25*t;ind=int(g.any(axis=1).sum());matched=int(g[np.arange(5)[None,:],perm].sum(axis=1).max());row['cells'][f'{r}:{t}']=[ind,matched,ind-matched,int(g[np.arange(5),pi].sum()) if bij else None]
  rows.append(row)
summary=dict(n=len(rows),direct=sum(r['detected']==10 for r in rows),bijective=sum(r['matchup'] is not None for r in rows),clock_known=sum(r['clock'] is not None for r in rows),cells={})
for k in rows[0]['cells']:
 cs=[r['cells'][k] for r in rows];b=[c for c in cs if c[3] is not None];summary['cells'][k]=dict(conflicts=sum(c[2]>0 for c in cs),full=sum(c[1]==5 for c in cs),assignment_n=len(b),alternative_gain=sum(c[1]>c[3] for c in b),mean_matched=float(np.mean([c[1] for c in cs])))
(out/'rows.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows));(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2))
