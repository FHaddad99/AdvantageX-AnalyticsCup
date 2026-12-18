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
X=np.array(X);Y=np.array(Y);G=np.array(G);T=np.array(T);K=len(classes);P=np.zeros((len(Y),K));Q=np.zeros((len(Y),K,2));B=np.zeros((len(Y),2));counts=np.zeros((len(Y),K),int)
for g in sorted(set(G)):
 tr=G!=g;te=~tr;sc=StandardScaler().fit(X[tr]);z=sc.transform(X);clf=LogisticRegression(C=.05,max_iter=500).fit(z[tr],Y[tr]);P[np.ix_(te,clf.classes_)]=clf.predict_proba(z[te]);counts[te]=np.bincount(Y[tr],minlength=K)
 for h in range(2):
  ok=tr&np.isfinite(T[:,h]);base=Ridge(alpha=1000).fit(z[ok],T[ok,h]);B[te,h]=np.maximum(0,base.predict(z[te])); design=np.column_stack([z,np.eye(K)[Y]]);m=Ridge(alpha=100).fit(design[ok],T[ok,h]);
  for a in range(K):Q[te,a,h]=np.maximum(0,m.predict(np.column_stack([z[te],np.tile(np.eye(K)[a],(te.sum(),1))])))
summary={'classes':classes,'counts':dict(zip(classes,np.bincount(Y,minlength=K).tolist())),'n':len(Y),'logloss':float(-np.log(np.maximum(P[np.arange(len(Y)),Y],1e-12)).mean()),'baseline_logloss':float(-np.log((counts[np.arange(len(Y)),Y]+1)/(counts.sum(1)+K)).mean()),'support':{},'scoring':{}}
# residual categories never recommended; diagnostic ranking only. Thresholds chosen provisionally.
for threshold in [.05,.1,.2]:
 supported=(P>=threshold)&(counts>=30);supported[:,classes.index('none')]=False;supported[:,classes.index('simultaneous')]=False
 summary['support'][str(threshold)]={'states_at_least_two':int((supported.sum(1)>=2).sum()),'states_zero':int((supported.sum(1)==0).sum()),'pairs':int(supported.sum()),'observed_supported':int(supported[np.arange(len(Y)),Y].sum())}
for h,sec in enumerate(['4','6']):
 ok=np.isfinite(T[:,h]);factual=Q[np.arange(len(Y)),Y,h];sup=(P>=.1)&(counts>=30);sup[:,classes.index('none')]=False;sup[:,classes.index('simultaneous')]=False;eligible=sup.sum(1)>=2;rank=np.where(sup,Q[:,:,h],-np.inf);best=rank.argmax(1);match=eligible&ok&(best==Y);summary['scoring'][sec]={'n':int(ok.sum()),'context_rmse':float(np.sqrt(np.mean((B[ok,h]-T[ok,h])**2))),'action_rmse':float(np.sqrt(np.mean((factual[ok]-T[ok,h])**2))),'rankable':int(eligible.sum()),'observed_top_match':int(match.sum()),'mean_predicted_spread':float(np.mean([np.ptp(Q[i,sup[i],h]) for i in np.flatnonzero(eligible)]))}
(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');(out/'predictions.jsonl').write_text(''.join(json.dumps(dict(game=int(G[i]),chance=keys[i],label=classes[Y[i]],p=P[i].tolist(),q=Q[i].tolist(),counts=counts[i].tolist(),context=B[i].tolist()),sort_keys=True)+'\n' for i in range(len(Y))));print(json.dumps(summary,indent=2))
