import sys,zipfile,gzip,json,csv,collections as C,pathlib,math,statistics as S
base,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(base); aliases={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())};canon=lambda p:aliases.get(p,p)
games=sorted(int(n.split('_')[0]) for n in z.namelist() if n[0].isdigit() and n.endswith('_dynamic_events.json'))
H=[5,10,20,25];rows=[];excluded=C.Counter();counts={};models=['static','linear','bounded','accel']; norm=lambda p:math.hypot(*p); sub=lambda a,b:[x-y for x,y in zip(a,b)]; mul=lambda a,b:[x*b for x in a]; add=lambda a,b:[x+y for x,y in zip(a,b)]; cap=lambda a,m:mul(a,min(1,m/max(norm(a),1e-12)))
for game in games:
 e=json.loads(z.read(f'{game}_dynamic_events.json'));close=e['closeouts'];counts[game]=len(close);wanted={a['startFrame']+h for a in close for h in [-10,-5,0]+H};frames={}
 with gzip.GzipFile(fileobj=z.open(f'{game}_tracking_data.jsonl.gz')) as f:
  for l in f:
   i=int(l.split(b",",1)[0].split(b":",1)[1]);
   if i in wanted:frames[i]=json.loads(l)
 def players(f):
  if f not in frames:return {}
  r=frames[f];p=r['homePlayers']+r['awayPlayers'];ids=[canon(x['playerId']) for x in p];return {canon(x['playerId']):x for x in p if ids.count(canon(x['playerId']))==1 and x.get('xyz') and len(x['xyz'])>=2}
 for a in close:
  f=a['startFrame'];ids=[canon(a['ballhandlerId']),canon(a['ballhandlerDefId'])]
  for h in H:
   ts=[f-10,f-5,f,f+h];ps=[players(t) for t in ts]
   if f+h>a['endFrame']:excluded[h,'short_event']+=1;continue
   if any(not all(i in p for i in ids) for p in ps):excluded[h,'missing']+=1;continue
   if any(frames[t].get('gameClockStopped') or frames[t]['period']!=a['period'] for t in ts):excluded[h,'clock_period']+=1;continue
   if not all(ps[-1][i].get('isDetected') for i in ids):excluded[h,'target_extrapolated']+=1;continue
   quality='direct' if all(p[i].get('isDetected') for p in ps[:-1] for i in ids) else 'mixed'
   old,prev,now,future=[[p[i]['xyz'][:2] for i in ids] for p in ps];pred={k:[] for k in models};dt=h/25
   for o,p,n in zip(old,prev,now):
    v=mul(sub(n,p),5);vp=mul(sub(p,o),5);vb=cap(v,25);acc=cap(mul(sub(v,vp),5),30);pos=n[:];vel=vb[:]
    for _ in range(h):vel=cap(add(vel,mul(acc,.04)),25);pos=add(pos,mul(vel,.04))
    for k,x in zip(models,[n,add(n,mul(v,dt)),add(n,mul(vb,dt)),pos]):pred[k].append(x)
   target=math.dist(*future);rows.append(dict(game=game,id=a['id'],frame=f,h=h,quality=quality,actual=target,**{k:math.dist(*v) for k,v in pred.items()}))
 print(game,len(close),len(rows),flush=True)
def metrics(rs):
 return {'n':len(rs),'mae':{k:S.mean(abs(r[k]-r['actual']) for r in rs) for k in models},'rmse':{k:math.sqrt(S.mean((r[k]-r['actual'])**2 for r in rs)) for k in models}} if rs else {'n':0}
sumry={'games':counts,'excluded':{f'{h}:{k}':v for (h,k),v in sorted(excluded.items())},'horizons':{str(h):{'all':metrics([r for r in rows if r['h']==h]),'direct':metrics([r for r in rows if r['h']==h and r['quality']=='direct']),'mixed':metrics([r for r in rows if r['h']==h and r['quality']=='mixed']),'by_game':{str(g):metrics([r for r in rows if r['h']==h and r['game']==g]) for g in games}} for h in H},'limits':{'speed_ft_s':25,'acceleration_ft_s2':30}}
(out/'rows.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows));(out/'summary.json').write_text(json.dumps(sumry,indent=2,sort_keys=True)+'\n')
