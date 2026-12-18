import sys,pathlib,json,zipfile,gzip,csv,itertools,collections,statistics
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
z=zipfile.ZipFile(base); aliases={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())}
def load(p):return [json.loads(l) for l in p.open()]
ch={r['chance']:r for r in load(root/'PlayOptix_R1/chances.jsonl')};ds={r['chance']:r for r in load(root/'PlayOptix_R3/decisions.jsonl')};anchors=load(root/'PlayOptix_R4F/candidates.jsonl');games=sorted({r['game'] for r in anchors});perm=np.array(list(itertools.permutations(range(5))));rows=[];excluded=collections.Counter()
def cap(x,m):return x*np.minimum(1,m/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12))
def distances(p):return np.linalg.norm(p[:5,None,:]-p[None,5:,:],axis=-1)
def graph(dist,r):
 g=dist<=r; independent=int(g.any(axis=1).sum());matched=int(g[np.arange(5)[None,:],perm].sum(axis=1).max());return [independent,matched,independent-matched]
for game in games:
 cases=[a for a in anchors if a['game']==game];wanted={a['frame']+h for a in cases for h in [-10,-5,0,10,20,25]};frames={}
 with gzip.GzipFile(fileobj=z.open(f'{game}_tracking_data.jsonl.gz')) as stream:
  for l in stream:
   f=int(l.split(b',',1)[0].split(b':',1)[1]);
   if f in wanted:frames[f]=json.loads(l)
 for a in cases:
  d=ds[a['chance']];f=a['frame'];ids=list(map(int,sorted(d['off'])))+list(map(int,sorted(d['defense'])));ts=[f-10,f-5,f,f+10,f+20,f+25]
  if ts[0]<ch[a['chance']]['start_frame'] or ts[-1]>ch[a['chance']]['end_frame']:excluded['boundary']+=1;continue
  if any(t not in frames or frames[t].get('gameClockStopped') or frames[t]['period']!=d['period'] for t in ts):excluded['frame']+=1;continue
  ps=[];quality=True
  for t in ts:
   pp=frames[t]['homePlayers']+frames[t]['awayPlayers'];ppids=[aliases.get(p['playerId'],p['playerId']) for p in pp];p={i:x for i,x in zip(ppids,pp) if ppids.count(i)==1 and x.get('xyz')}
   if set(p)!=set(ids) or (t>=f and not all(p[i].get('isDetected') for i in ids)):break
   quality=quality and all(p[i].get('isDetected') for i in ids);ps.append(np.array([p[i]['xyz'][:2] for i in ids]))
  if len(ps)!=6:excluded['identity_detection']+=1;continue
  old,prev,now,*future=ps;v=(now-prev)*5;acc=cap((v-(prev-old)*5)*5,30);vel=cap(v,25);pos=now.copy();preds={}
  for h in range(1,26):
   vel=cap(vel+acc*.04,25);pos=pos+vel*.04
   if h in (10,20,25):preds[h]=pos.copy()
  for h,actual in zip((10,20,25),future):
   dist={k:distances(p) for k,p in [('static',now),('linear',now+v*h/25),('accel',preds[h]),('actual',actual)]}
   for r in (3,4,6,8):
    g={k:graph(x,r) for k,x in dist.items()};rows.append(dict(game=game,chance=a['chance'],frame=f,h=h,r=r,direct=bool(quality),clock=d['shot_clock'],**g))
 print(game,len(rows),flush=True)
def metrics(rs):
 return {'n':len(rs),'observed_conflict':sum(x['actual'][2]>0 for x in rs),'current_conflict':sum(x['static'][2]>0 for x in rs),'models':{k:{'matched_mae':statistics.mean(abs(x[k][1]-x['actual'][1]) for x in rs),'conflict_mae':statistics.mean(abs(x[k][2]-x['actual'][2]) for x in rs),'conflict_tp':sum(x[k][2]>0 and x['actual'][2]>0 for x in rs),'conflict_fp':sum(x[k][2]>0 and x['actual'][2]==0 for x in rs),'conflict_fn':sum(x[k][2]==0 and x['actual'][2]>0 for x in rs)} for k in ('static','linear','accel')}}
summary={'excluded':dict(excluded),'states':len(rows)//12,'cells':{f'{h}:{r}':metrics([x for x in rows if x['h']==h and x['r']==r]) for h in (10,20,25) for r in (3,4,6,8)}}
(out/'rows.jsonl').write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in rows));(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
