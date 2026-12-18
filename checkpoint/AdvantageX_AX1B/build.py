import sys,zipfile,gzip,json,csv,collections as C,pathlib,math,statistics as S
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(base); aliases={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())};canon=lambda p:aliases.get(p,p)
def load(p):return [json.loads(l) for l in p.open()]
ch={r['chance']:r for r in load(root/'PlayOptix_R1/chances.jsonl')};d={r['chance']:r for r in load(root/'PlayOptix_R3/decisions.jsonl')};anchors=load(root/'PlayOptix_R4F/candidates.jsonl');games=sorted({r['game'] for r in anchors});rows=[];excluded=C.Counter();models=['static','linear','accel']; norm=lambda p:math.hypot(*p); sub=lambda a,b:[x-y for x,y in zip(a,b)]; mul=lambda a,b:[x*b for x in a]; add=lambda a,b:[x+y for x,y in zip(a,b)]; cap=lambda a,m:mul(a,min(1,m/max(norm(a),1e-12)))
for game in games:
 e=json.loads(z.read(f'{game}_dynamic_events.json'));cases=[]
 for a in e['closeouts']:
  cases.append(('closeout',a['id'],a['startFrame'],a['period'],[canon(a['ballhandlerId']),canon(a['ballhandlerDefId'])],min(a['endFrame'],ch[a['chanceId']]['end_frame']) if a['chanceId'] in ch else a['endFrame']))
 for a in anchors:
  if a['game']!=game:continue
  r=d[a['chance']];p=str(a['carrier']);q=min(r['defense'],key=lambda k:math.dist(r['off'][p][:2],r['defense'][k][:2]));cases.append(('anchor',a['chance'],a['frame'],r['period'],[int(p),int(q)],ch[a['chance']]['end_frame']))
 wanted={f+h for _,_,f,_,_,end in cases if end>=f+25 for h in [-10,-5]+list(range(26))};frames={}
 with gzip.GzipFile(fileobj=z.open(f'{game}_tracking_data.jsonl.gz')) as f:
  for l in f:
   i=int(l.split(b',',1)[0].split(b':',1)[1]);
   if i in wanted:frames[i]=json.loads(l)
 def players(f):
  if f not in frames:return {}
  p=frames[f]['homePlayers']+frames[f]['awayPlayers'];ids=[canon(x['playerId']) for x in p];return {canon(x['playerId']):x for x in p if ids.count(canon(x['playerId']))==1 and x.get('xyz') and len(x['xyz'])>=2}
 for cohort,id,f,period,ids,end in cases:
  if end<f+25:excluded[cohort,'short']+=1;continue
  ts=[f-10,f-5]+list(range(f,f+26));ps=[players(t) for t in ts]
  if any(not all(i in p for i in ids) for p in ps):excluded[cohort,'missing']+=1;continue
  if any(frames[t].get('gameClockStopped') or frames[t]['period']!=period for t in ts):excluded[cohort,'clock_period']+=1;continue
  if not all(p[i].get('isDetected') for p in ps[2:] for i in ids):excluded[cohort,'target_extrapolated']+=1;continue
  quality='direct' if all(p[i].get('isDetected') for p in ps[:2] for i in ids) else 'mixed'
  old,prev,now,*future=[[p[i]['xyz'][:2] for i in ids] for p in ps];pred={k:[] for k in models};actual=[math.dist(*now)]+[math.dist(*x) for x in future]
  for o,p,n in zip(old,prev,now):
   v=mul(sub(n,p),5);vp=mul(sub(p,o),5);vel=cap(v,25);acc=cap(mul(sub(v,vp),5),30);pos=n[:];traj=[pos]
   for h in range(25):vel=cap(add(vel,mul(acc,.04)),25);pos=add(pos,mul(vel,.04));traj.append(pos)
   for k,x in zip(models,[[n]*26,[add(n,mul(v,h/25)) for h in range(26)],traj]):pred[k].append(x)
  curves={k:[math.dist(a,b) for a,b in zip(*v)] for k,v in pred.items()}
  for threshold in [3,4,6]:
   if actual[0]<=threshold:excluded[cohort,f'already_{threshold}']+=1;continue
   cross=lambda c:next((i for i,x in enumerate(c) if x<=threshold),None)
   rows.append(dict(game=game,cohort=cohort,id=id,frame=f,threshold=threshold,quality=quality,initial=actual[0],actual=cross(actual),**{k:cross(v) for k,v in curves.items()}))
 print(game,len(rows),flush=True)
def metrics(rs):
 result={'n':len(rs),'hits':sum(r['actual'] is not None for r in rs)}
 if not rs:return result
 for k in models:
  tp=sum(r[k] is not None and r['actual'] is not None for r in rs);fp=sum(r[k] is not None and r['actual'] is None for r in rs);fn=sum(r[k] is None and r['actual'] is not None for r in rs);both=[abs(r[k]-r['actual'])/25 for r in rs if r[k] is not None and r['actual'] is not None];restricted=S.mean(abs((r[k] if r[k] is not None else 25)-(r['actual'] if r['actual'] is not None else 25))/25 for r in rs)
  result[k]={'tp':tp,'fp':fp,'fn':fn,'tn':len(rs)-tp-fp-fn,'accuracy':1-(fp+fn)/len(rs),'restricted_mae_s':restricted,'both_hit_mae_s':S.mean(both) if both else None}
 return result
summary={'excluded':{':'.join(k):v for k,v in sorted(excluded.items())},'cohorts':{c:{str(t):{'all':metrics([r for r in rows if r['cohort']==c and r['threshold']==t]),'by_game':{str(g):metrics([r for r in rows if r['cohort']==c and r['threshold']==t and r['game']==g]) for g in games}} for t in [3,4,6]} for c in ['anchor','closeout']}}
(out/'rows.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows));(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
