import sys,json,pathlib,collections as C,numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
read=lambda p:[json.loads(l) for l in (root/p).open()]
rows=read('PlayOptix_R4F/candidates.jsonl'); states={(r['game'],r['chance']):r for r in read('PlayOptix_R3/decisions.jsonl')}; acts=C.defaultdict(list)
for a in read('PlayOptix_R1/actions.jsonl'):
 if a['eligible_context']:acts[a['game'],a['chance']].append(a)
classes=['picks','off_ball_screens','handoffs','drives','isolations','post_ups','none','simultaneous']
print(C.Counter(a['family'] for v in acts.values() for a in v))
# use actual vocabulary, no action label from future as feature
classes=sorted({a['family'] for v in acts.values() for a in v})+['none','simultaneous']
X=[];Y=[];G=[];T=[];keys=[]
for r in rows:
 s=states[r['game'],r['chance']];f=r['frame'];future=[a for a in acts[r['game'],r['chance']] if f<a['frame']<=f+100]; fs={a['family'] for a in future if a['frame']==min(b['frame'] for b in future)} if future else set(); label=next(iter(fs)) if len(fs)==1 else 'simultaneous' if fs else 'none'
 p=np.array(list(s['off'].values()))[:,:2];d=np.array(list(s['defense'].values()))[:,:2];ball=s['ball'];X.append([r['clock'] if r['clock'] is not None else 14,int(r['clock'] is None),ball[0],ball[1],np.ptp(p[:,0]),np.ptp(p[:,1]),np.min(r['distances']),np.mean(r['distances']),np.mean(np.min(np.linalg.norm(p[:,None,:]-d[None,:,:],axis=2),axis=1))]);Y.append(classes.index(label));G.append(r['game']);T.append([r['targets'][h] if r['targets'][h] is not None else np.nan for h in ['4','6']]);keys.append(r['chance'])
X=np.array(X);Y=np.array(Y);G=np.array(G);T=np.array(T);K=len(classes);N=len(Y);E=np.eye(K);I=np.arange(N);games=sorted(set(G));A=[10,100,1000,10000];rng=np.random.default_rng(20261217)
prior=read('PlayOptix_R4G/predictions.jsonl');assert [(r['game'],r['chance'],r['label']) for r in prior]==[(int(G[i]),keys[i],classes[Y[i]]) for i in I]
sup=(np.array([r['p'] for r in prior])>=.1)&(np.array([r['counts'] for r in prior])>=30);sup[:,-2:]=False
chrono={(r['game'],r['chance']):r for r in read('PlayOptix_R3B/chronological_profiles.jsonl')};res={(r['table'],r['player'],r['team']):r['candidate_residual'] for r in json.loads((root/'PlayOptix_R3B/candidate_residuals.json').read_text())};P=[];A=[]
for r in rows:
 s=states[r['game'],r['chance']];c=chrono[r['game'],r['chance']]['players'];p=str(r['carrier']);others=list(map(str,r['screeners']));near=others[int(np.argmin(r['distances']))];de=min(s['defense'],key=lambda d:np.linalg.norm(np.array(s['defense'][d])[:2]-np.array(s['off'][p])[:2]))
 def v(p):
  h=C.Counter(c[p]['prior_completed_chance_counts']);return [(h['shot2.made']+10)/(h['shot2.outcome_known']+20),(h['shot3.made']+7)/(h['shot3.outcome_known']+20),np.log1p(h['pick.handler.n']),np.log1p(h['pick.screener.n']),(h['drive.off.blowby']+4)/(h['drive.off.known']+20),(h['drive.def.blowby']+4)/(h['drive.def.known']+20),(h['pick.handler_def.coverage.over']+13)/(h['pick.handler_def.n']+20)]
 P.append(np.r_[v(p)[:5],v(near)[1:4],np.mean([v(x)[:5] for x in others],axis=0),v(de)[5:]])
 def a(p):
  sh=C.Counter(res.get(('shots',int(p),s['off_team']),{}));pi=C.Counter(res.get(('picks',int(p),s['off_team']),{}));dr=C.Counter(res.get(('drives',int(p),s['off_team']),{}));return [(sh['two_mades']+10)/(sh['two_attempts']+20),(sh['three_mades']+7)/(sh['three_attempts']+20),np.log1p(pi['handler_total_picks']),np.log1p(pi['screener_total_picks']),(dr['blowby_count']+4)/(dr['total_drives']+20)]
 A.append(np.r_[a(p),a(near),np.mean([a(x) for x in others],axis=0)])
P=np.array(P);A=np.array(A);names=['additive','geometry_interaction','personnel_additive','personnel_interaction','aggregate_interaction'];features=[X,X,np.c_[X,P],np.c_[X,P],np.c_[X,P,A]];penalties=[10,100,1000,10000]
def designs(tr,te,j,all_actions=False):
 x=features[j];sc=StandardScaler().fit(x[tr]);z=sc.transform(x[tr]);zt=sc.transform(x[te]);a=E[Y[te]]
 if all_actions:zt=np.repeat(zt,K,axis=0);a=np.tile(E,(len(te),1))
 def d(z,a):
  base=np.c_[z,a];return np.c_[base,.3*(z[:,:,None]*a[:,None,:]).reshape(len(z),-1)] if j in (1,3,4) else base
 return d(z,E[Y[tr]]),d(zt,a)
def fit(d,dt,v,alpha,b):
 if not b:return np.maximum(0,Ridge(alpha=alpha).fit(d,v).predict(dt))
 pos=v>0
 if not pos.any():return np.zeros(len(dt))
 prob=LogisticRegression(C=1/alpha,max_iter=500).fit(d,pos).predict_proba(dt)[:,1] if not pos.all() else np.ones(len(dt));return prob*np.maximum(0,Ridge(alpha=alpha).fit(d[pos],v[pos]).predict(dt))
summary={'classes':classes,'specifications':names,'interaction_scale':.3,'horizons':{}};records=[dict(game=int(G[i]),chance=keys[i],label=classes[Y[i]],horizons={}) for i in I]
for h,sec in enumerate(['4','6']):
 ok=np.isfinite(T[:,h]);pred=np.zeros((N,5,1));matched=np.zeros_like(pred);q=np.zeros((N,5,1,K));selected=[]
 for g in games:
  tr=I[(G!=g)&ok];te=I[G==g];scores=np.zeros((5,1,4))
  for inner in games:
   if inner==g:continue
   it=tr[G[tr]!=inner];iv=tr[G[tr]==inner]
   for j in range(5):
    d,dt=designs(it,iv,j)
    for b in range(1):
     for k,al in enumerate(penalties):scores[j,b,k]+=np.sum((fit(d,dt,T[it,h],al,b)-T[iv,h])**2)
  ch=scores.argmin(2);selected.append({'game':int(g),'penalties':{n:[penalties[k] for k in ch[j]] for j,n in enumerate(names)}})
  for j in range(5):
   d,dt=designs(tr,te,j,True)
   for b in range(1):
    vals=fit(d,dt,T[tr,h],penalties[ch[j,b]],b).reshape(len(te),K);q[te,j,b]=vals;pred[te,j,b]=vals[np.arange(len(te)),Y[te]];matched[te,j,b]=fit(d,dt,T[tr,h],penalties[ch[0,b]],b).reshape(len(te),K)[np.arange(len(te)),Y[te]]
  print(sec,g,flush=True)
 rm=lambda p:float(np.sqrt(np.mean((p[ok]-T[ok,h])**2)));eligible=ok&(sup.sum(1)>=2);ranks=np.argmax(np.where(sup[:,None,None,:],q,-np.inf),axis=3)
 summary['horizons'][sec]={'n':int(ok.sum()),'rankable':int(eligible.sum()),'nested':{n:{t:rm(pred[:,j,b]) for b,t in enumerate(['direct'])} for j,n in enumerate(names)},'matched':{n:{t:rm(matched[:,j,b]) for b,t in enumerate(['direct'])} for j,n in enumerate(names)},'selected':selected,'rankings':{n:{t:{'counts':dict(C.Counter(classes[x] for x in ranks[eligible,j,b])),'changed_from_additive':int((ranks[eligible,j,b]!=ranks[eligible,0,b]).sum()),'games_better_than_additive':int(sum(np.mean((pred[(G==g)&ok,j,b]-T[(G==g)&ok,h])**2)<np.mean((pred[(G==g)&ok,0,b]-T[(G==g)&ok,h])**2) for g in games))} for b,t in enumerate(['direct'])} for j,n in enumerate(names)}}
 for i in I:records[i]['horizons'][sec]={'target':float(T[i,h]) if ok[i] else None,'pred':pred[i].tolist(),'matched':matched[i].tolist(),'q':q[i].tolist(),'supported':sup[i].tolist()}
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');(out/'predictions.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in records))
