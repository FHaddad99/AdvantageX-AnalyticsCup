import sys,json,pathlib,numpy as np,collections as C
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
read=lambda p:[json.loads(l) for l in (root/p).open()]
rows=[r for r in read('PlayOptix_R4F/candidates.jsonl') if r['label']>0]; states={(r['game'],r['chance']):r for r in read('PlayOptix_R3/decisions.jsonl')};chrono={(r['game'],r['chance']):r['players'] for r in read('PlayOptix_R3B/chronological_profiles.jsonl')};choice={(r['game'],r['chance']):r['p'] for r in read('PlayOptix_R4F/predictions.jsonl') if r['model']=='adaptive'}
X=[];P=[];G=[];T=[];L=[];S=[]
for r in rows:
 k=r['game'],r['chance'];s=states[k];c=chrono[k];h=str(r['carrier']);p=np.array(list(s['off'].values()))[:,:2];d=np.array(list(s['defense'].values()))[:,:2];near=lambda a:min(s['defense'],key=lambda j:np.linalg.norm(np.array(s['defense'][j])[:2]-np.array(s['off'][a])[:2]));
 def v(a):
  z=C.Counter(c[a]['prior_completed_chance_counts']);return [(z['shot2.made']+10)/(z['shot2.outcome_known']+20),(z['shot3.made']+7)/(z['shot3.outcome_known']+20),np.log1p(z['pick.handler.n']),np.log1p(z['pick.screener.n']),(z['drive.off.blowby']+4)/(z['drive.off.known']+20),(z['drive.def.blowby']+4)/(z['drive.def.known']+20),(z['pick.handler_def.coverage.over']+13)/(z['pick.handler_def.n']+20)]
 x=[r['clock'] if r['clock'] is not None else 14,int(r['clock'] is None),*s['ball'][:2],*np.ptp(p,axis=0),np.mean(r['distances']),np.mean(r['defender_distances'])];xx=[];pp=[]
 for j,a in enumerate(map(str,r['screeners'])):
  xx.append(x+[r['distances'][j],r['defender_distances'][j],*s['off'][a][:2],r['error_sums'][j]]);pp.append(v(h)[:5]+v(a)[:5]+v(near(h))[5:]+v(near(a))[5:])
 X.append(xx);P.append(pp);G.append(r['game']);T.append([r['targets'][str(h)] for h in (4,6)]);L.append(r['label']-1);q=np.array(choice[k][1:]);S.append(q/q.sum()>=.1)
X=np.array(X);P=np.array(P);G=np.array(G);T=np.array(T,dtype=float);L=np.array(L);S=np.array(S);I=np.arange(len(rows));games=sorted(set(G));features=[X[:,:,:8],X,np.concatenate([X,P],axis=2)];names=['state','candidate_geometry','candidate_personnel'];alphas=[10,100,1000,10000];summary={};records=[]
for h,sec in enumerate(['4','6']):
 ok=np.isfinite(T[:,h]);pred=np.zeros((len(I),3,4));matched=pred.copy();base=np.zeros(len(I));stable=np.zeros(len(I),bool);selected=[]
 def fit(tr,te,j,alpha):
  a=features[j];x=a[tr,L[tr]];sc=StandardScaler().fit(x);return np.maximum(0,Ridge(alpha=alpha).fit(sc.transform(x),T[tr,h]).predict(sc.transform(a[te].reshape(-1,a.shape[-1])))).reshape(len(te),4)
 for g in games:
  tr=I[(G!=g)&ok];te=I[(G==g)&ok];score=np.zeros((3,4));base[te]=T[tr,h].mean()
  for inner in games:
   if inner==g:continue
   it=tr[G[tr]!=inner];iv=tr[G[tr]==inner]
   for j in range(3):
    for k,a in enumerate(alphas):score[j,k]+=np.sum((fit(it,iv,j,a)[np.arange(len(iv)),L[iv]]-T[iv,h])**2)
  best=score.argmin(1);selected.append([int(g),*[alphas[k] for k in best]])
  for j in range(3):pred[te,j]=fit(tr,te,j,alphas[best[j]]);matched[te,j]=fit(tr,te,j,alphas[best[0]])
  eligible=te[S[te].sum(1)>=2];q=np.where(S[eligible],pred[eligible,2],-np.inf);top=q.argmax(1);wins=np.zeros(len(eligible));rng=np.random.default_rng(20261217+int(g)+h)
  train_games=[x for x in games if x!=g]
  for _ in range(100):
   b=np.concatenate([tr[G[tr]==x] for x in rng.choice(train_games,len(train_games))]);p=fit(b,eligible,2,alphas[best[2]]);p=np.where(S[eligible],p,-np.inf);topv=p[np.arange(len(p)),top];p[np.arange(len(p)),top]=-np.inf;wins+=topv>p.max(1)
  stable[eligible]=wins>=95
 rm=lambda a:float(np.sqrt(np.mean((a[ok]-T[ok,h])**2)));rankable=ok&(S.sum(1)>=2);ranks=np.argmax(np.where(S[:,None,:],pred,-np.inf),axis=2)
 summary[sec]={'n':int(ok.sum()),'positive':int((T[ok,h]>0).sum()),'mean':rm(base),'nested':{n:rm(pred[I,j,L]) for j,n in enumerate(names)},'matched':{n:rm(matched[I,j,L]) for j,n in enumerate(names)},'selected':selected,'rankable':int(rankable.sum()),'stable_personnel':int(stable.sum()),'changed_vs_geometry':int((ranks[rankable,1]!=ranks[rankable,2]).sum()),'games_personnel_beats_geometry':int(sum(np.mean((pred[I,2,L][(G==g)&ok]-T[(G==g)&ok,h])**2)<np.mean((pred[I,1,L][(G==g)&ok]-T[(G==g)&ok,h])**2) for g in games))}
 for i in I[ok]:records.append(dict(game=int(G[i]),chance=rows[i]['chance'],horizon=sec,carrier=rows[i]['carrier'],screeners=rows[i]['screeners'],observed=int(L[i]),target=float(T[i,h]),supported=S[i].tolist(),pred=pred[i].tolist(),matched=matched[i].tolist(),stable=bool(stable[i])))
 (out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');(out/'predictions.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in records))
 print(sec,summary[sec],flush=True)
