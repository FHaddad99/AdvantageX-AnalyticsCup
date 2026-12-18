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
names=['context_direct','action_direct','context_hurdle','action_hurdle']; specs=[(False,False),(True,False),(False,True),(True,True)]
def predict(tr,te,h,alpha,a,b,all_actions=False):
 tr=tr[np.isfinite(T[tr,h])];sc=StandardScaler().fit(X[tr]);z=sc.transform(X[tr]);zt=sc.transform(X[te]);v=T[tr,h];d=np.c_[z,E[Y[tr]]] if a else z
 dt=np.c_[np.repeat(zt,K,axis=0),np.tile(E,(len(te),1))] if all_actions else np.c_[zt,E[Y[te]]] if a else zt
 if b:
  pos=v>0;prob=LogisticRegression(C=1/alpha,max_iter=300).fit(d,pos).predict_proba(dt)[:,1] if pos.any() and not pos.all() else np.full(len(dt),pos.mean());q=prob*np.maximum(0,Ridge(alpha=alpha).fit(d[pos],v[pos]).predict(dt)) if pos.any() else np.zeros(len(dt))
 else:q=np.maximum(0,Ridge(alpha=alpha).fit(d,v).predict(dt))
 return q.reshape(len(te),K) if all_actions else q
summary={'classes':classes,'bootstrap_replicates':200,'horizons':{}};records=[dict(game=int(G[i]),chance=keys[i],label=classes[Y[i]],horizons={}) for i in I]
for h,sec in enumerate(['4','6']):
 ok=np.isfinite(T[:,h]);fixed=np.zeros((N,4,4));nested=np.zeros((N,4));matched=np.zeros((N,2));baseline=np.zeros(N);selected=[];q=np.zeros((N,K));lo=np.full(N,np.nan);hi=lo.copy();wins=lo.copy();top=np.full(N,-1);runner=top.copy()
 for g in games:
  tr=I[G!=g];te=I[G==g];baseline[te]=np.nanmean(T[tr,h]);scores=np.zeros((4,4))
  for inner in games:
   if inner==g:continue
   it=tr[G[tr]!=inner];iv=tr[(G[tr]==inner)&ok[tr]]
   for j,(a,b) in enumerate(specs):
    for k,alpha in enumerate(A):scores[j,k]+=np.sum((predict(it,iv,h,alpha,a,b)-T[iv,h])**2)
  ch=np.argmin(scores,axis=1);selected.append(dict(game=int(g),penalties=dict(zip(names,[A[k] for k in ch]))))
  for j,(a,b) in enumerate(specs):
   for k,alpha in enumerate(A):fixed[te,j,k]=predict(tr,te,h,alpha,a,b)
   nested[te,j]=fixed[te,j,ch[j]]
  matched[te,0]=fixed[te,1,ch[0]];matched[te,1]=fixed[te,3,ch[2]];alpha=A[ch[0]];q[te]=predict(tr,te,h,alpha,True,False,True)
  elig=te[(sup[te].sum(1)>=2)&ok[te]];rank=np.argsort(np.where(sup[elig],q[elig],-np.inf),axis=1);top[elig]=rank[:,-1];runner[elig]=rank[:,-2]
  if len(elig):
   draws=[];allwins=[];tg=[x for x in games if x!=g];blocks={x:tr[G[tr]==x] for x in tg};mask=sup[elig].copy();mask[np.arange(len(elig)),top[elig]]=False
   for _ in range(200):
    bt=np.concatenate([blocks[x] for x in rng.choice(tg,len(tg),replace=True)]);bq=predict(bt,elig,h,alpha,True,False,True);best=bq[np.arange(len(elig)),top[elig]];second=bq[np.arange(len(elig)),runner[elig]];draws.append(best-second);allwins.append(best>np.max(np.where(mask,bq,-np.inf),axis=1))
   lo[elig],hi[elig]=np.quantile(np.array(draws),[.025,.975],axis=0);wins[elig]=np.mean(allwins,axis=0)
 rmse=lambda a:float(np.sqrt(np.mean((a[ok]-T[ok,h])**2)));rankable=top>=0;stable=rankable&(lo>0)&(wins>=.95)
 summary['horizons'][sec]=dict(n=int(ok.sum()),baseline=rmse(baseline),fixed={name:{str(alpha):rmse(fixed[:,j,k]) for k,alpha in enumerate(A)} for j,name in enumerate(names)},nested={name:rmse(nested[:,j]) for j,name in enumerate(names)},matched_action_direct=rmse(matched[:,0]),matched_action_hurdle=rmse(matched[:,1]),selected=selected,rankable=int(rankable.sum()),positive_lower=int((rankable&(lo>0)).sum()),stable=int(stable.sum()),mean_top_gap=float(np.mean(q[I[rankable],top[rankable]]-q[I[rankable],runner[rankable]])),median_win_probability=float(np.median(wins[rankable])),games_matched_direct_better=int(sum(np.mean((matched[(G==g)&ok,0]-T[(G==g)&ok,h])**2)<np.mean((nested[(G==g)&ok,0]-T[(G==g)&ok,h])**2) for g in games)))
 for i in I:records[i]['horizons'][sec]=dict(target=float(T[i,h]) if ok[i] else None,baseline=float(baseline[i]),nested=dict(zip(names,nested[i].tolist())),matched_action=matched[i].tolist(),q=q[i].tolist(),supported=sup[i].tolist(),top=classes[top[i]] if rankable[i] else None,runner=classes[runner[i]] if rankable[i] else None,interval=[float(lo[i]),float(hi[i])] if rankable[i] else None,win_probability=float(wins[i]) if rankable[i] else None,stable=bool(stable[i]))
 print(sec,json.dumps(summary['horizons'][sec]),flush=True)
(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');(out/'predictions.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in records))
