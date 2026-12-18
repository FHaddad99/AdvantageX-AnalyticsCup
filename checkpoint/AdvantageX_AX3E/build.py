import sys,pathlib,json,zipfile,gzip,csv,collections
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,brier_score_loss,log_loss
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(base); aliases={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())};canon=lambda x:aliases.get(x,x)
rows=[];ex=collections.Counter();passaudit=collections.Counter();passrows=[]
for g in sorted(int(n.split('_')[0]) for n in z.namelist() if n.endswith('_dynamic_events.json') and not n.startswith('__')):
 e=json.loads(z.read(f'{g}_dynamic_events.json'));ch={c['id']:c for c in e['chances']};poss={p['id']:p for p in e['possessions']};wanted=set()
 for s in e['shots']:
  for h in [0,5,10,15,20,25,30]:wanted.add(s['startFrame']-h)
 for p in e['passes']:
  if not p.get('inbounds') and not p.get('backcourt'):wanted.update(p['startFrame']-h for h in [1,6])
 frames={}
 with gzip.GzipFile(fileobj=z.open(f'{g}_tracking_data.jsonl.gz')) as f:
  for l in f:
   i=int(l.split(b',',1)[0].split(b':',1)[1]);
   if i in wanted:frames[i]=json.loads(l)
 def extract(t,ids,c):
  f=frames.get(t)
  if not f or f.get('gameClockStopped') or f['period']!=c['period'] or not c['startFrame']<=t<=c['endFrame']:return None
  p=[(canon(x['playerId']),x) for x in f['homePlayers']+f['awayPlayers']];d={i:x for i,x in p if sum(j==i for j,_ in p)==1 and x.get('xyz') and x.get('isDetected')}
  if any(i not in d for i in ids):return None
  return np.array([d[i]['xyz'][:2] for i in ids])
 for s in e['shots']:
  c=ch[s['chanceId']];ids=[canon(s['shooterId'])]+list(map(canon,c['defPlayerIds']));f=s['startFrame'];p=poss[s['possessionId']];
  if s.get('contestLevel') is None or len(set(ids))!=6 or not isinstance(p.get('leftHoop'),bool):ex['shot_metadata']+=1;continue
  for h in [5,10,20,25]:
   a=extract(f-h,ids,c);b=extract(f-h-5,ids,c)
   if a is None or b is None:ex[f'shot_input_{h}']+=1;continue
   sign=1 if p['leftHoop'] else -1;a*=sign;b*=sign;v=(a-b)*5;v*=np.minimum(1,25/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9));r=a[1:]-a[0];d=np.linalg.norm(r,axis=1);j=int(d.argmin());rv=v[1:]-v[0];closing=-np.sum(r*rv,axis=1)/np.maximum(d,1e-9);t=h/25;projected=np.linalg.norm(r+rv*t,axis=1);u=np.array([-41.75,0])-a[0];u/=max(np.linalg.norm(u),1e-9);goal=r@u
   rows.append(dict(game=g,event=s['id'],chance=s['chanceId'],h=h,contested=int(s['contested']),level=s['contestLevel'],shot_type=s['shotType'],catch=s.get('catchAndShoot'),quality=s.get('shotQuality'),distance=float(d[j]),rim_distance=float(np.linalg.norm(np.array([-41.75,0])-a[0])),closing=float(closing[j]),projected=float(projected.min()),goal=float(goal[j]),count6=int((d<=6).sum())))
 for p in e['passes']:
  if p.get('inbounds') or p.get('backcourt'):continue
  label='complete' if p['complete'] else 'incomplete';passaudit[label+'_all']+=1;target=p.get('receiverId') if p['complete'] else p.get('toReceiverId');c=ch[p['chanceId']];ids=[canon(p['passerId']),canon(target)]+list(map(canon,c['defPlayerIds']));f=p['startFrame'];
  if target is None or len(set(ids))!=7 or ids[1] not in list(map(canon,c['offPlayerIds'])):passaudit[label+'_no_target']+=1;continue
  a=extract(f-1,ids,c);b=extract(f-6,ids,c)
  if a is None or b is None:passaudit[label+'_input']+=1;continue
  v=(a-b)*5;d=float(np.linalg.norm(a[1]-a[0]));seg=a[1]-a[0];u=np.clip((a[2:]-a[0])@seg/max(d*d,1e-9),0,1);gap=float(np.linalg.norm(a[2:]-a[0]-u[:,None]*seg,axis=1).min());passrows.append(dict(game=g,event=p['id'],complete=bool(p['complete']),gap=gap,distance=d));passaudit[label+'_qualified']+=1
 print(g,len(rows),len(passrows),flush=True)
metrics=lambda y,p:dict(n=len(y),positive=int(sum(y)),auc=float(roc_auc_score(y,p)) if len(set(y))>1 else None,brier=float(brier_score_loss(y,p)),logloss=float(log_loss(y,p,labels=[0,1])))
summary={'exclusions':dict(ex),'pass_audit':dict(passaudit),'shots':{}};predrows=[]
for h in [5,10,20,25]:
 rr=[r for r in rows if r['h']==h];y=np.array([r['contested'] for r in rr]);games=np.array([r['game'] for r in rr]);res={};pred={};spec={'distance':['distance'],'context':['distance','rim_distance'],'direction':['distance','rim_distance','closing','projected','goal','count6']}
 for k,fs in spec.items():
  x=np.array([[r[f] for f in fs] for r in rr]);p=np.zeros(len(rr));
  for g in sorted(set(games)):
   tr=games!=g;te=~tr;sc=StandardScaler().fit(x[tr]);m=LogisticRegression(C=1,max_iter=1000).fit(sc.transform(x[tr]),y[tr]);p[te]=m.predict_proba(sc.transform(x[te]))[:,1]
  pred[k]=p;res[k]=metrics(y,p)
 res['direction_improved_games']=sum(brier_score_loss(y[games==g],pred['direction'][games==g])<brier_score_loss(y[games==g],pred['context'][games==g]) for g in sorted(set(games)))
 res['subgroups']={}
 for k in ['jumper','layup']:
  m=np.array([r['shot_type']==k for r in rr]);res['subgroups'][k]={s:metrics(y[m],p[m]) for s,p in pred.items()}
 summary['shots'][str(h/25)]=res
 for i,r in enumerate(rr):predrows.append(dict(event=r['event'],h=h,game=r['game'],probabilities={k:float(p[i]) for k,p in pred.items()}))
for name,data in [('shots',rows),('passes',passrows),('predictions',predrows)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in data))
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
