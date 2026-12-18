import sys,json,pathlib,collections as C,numpy as np
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
read=lambda p:[json.loads(l) for l in (root/p).open()]
ch=read('PlayOptix_R1/chances.jsonl'); cand={r['chance']:r for r in read('PlayOptix_R4F/candidates.jsonl')}; labs={r['chance']:r for r in read('PlayOptix_R4G/predictions.jsonl')}; states={r['chance']:r for r in read('PlayOptix_R3/decisions.jsonl')}; acts=C.defaultdict(list)
for a in read('PlayOptix_R1/actions.jsonl'):
 if a['eligible_context'] and a['family']=='picks':acts[a['chance']].append(a)
classes=json.loads((root/'PlayOptix_R4G/summary.json').read_text())['classes']; K=len(classes); one=np.eye(K); rows=[]; coverage=[]; groups=C.defaultdict(list)
for c in ch:groups[c['game'],c['period'],c['off_team']].append(c)
for group in groups.values():
 group.sort(key=lambda c:c['start_frame'])
 for p,c in zip(group,group[1:]):
  k,j=c['chance'],p['chance']
  if k not in cand or j not in cand or p['possession']==c['possession'] or p['end_frame']>=cand[k]['frame']:continue
  a,b=labs[k]['label'],labs[j]['label']; r=cand[k]; s=states[k]; xy=np.array(list(s['off'].values()))[:,:2]; d=np.array(list(s['defense'].values()))[:,:2]; ball=s['ball']; x=[r['clock'] if r['clock'] is not None else 14,int(r['clock'] is None),ball[0],ball[1],np.ptp(xy[:,0]),np.ptp(xy[:,1]),min(r['distances']),np.mean(r['distances']),np.mean(np.min(np.linalg.norm(xy[:,None,:]-d[None,:,:],axis=2),axis=1))]; overlap=len(set(p['off_lineup'])&set(c['off_lineup'])); defo=len(set(p['def_lineup'])&set(c['def_lineup'])); rows.append(dict(game=c['game'],chance=k,previous=j,a=a,b=b,x=list(map(float,x)),overlap=overlap,def_overlap=defo,targets=r['targets']))
  if acts[j] and acts[k]:
   prev=max(acts[j],key=lambda z:z['frame']); cur=min(acts[k],key=lambda z:z['frame']); pc=prev['coverage']; cc=cur['coverage']; cv=lambda z: str(z.get('bhrDefType'))+'+'+str(z.get('scrDefType')); roles=['ballhandlerId','screenerId']; same=all(prev['roles'].get(t)==cur['roles'].get(t) for t in roles); coverage.append(dict(game=c['game'],chance=k,previous=j,prev=cv(pc),cur=cv(cc),same_pair=same,off_overlap=overlap,def_overlap=defo))
G=np.array([r['game'] for r in rows]); X=np.array([r['x'] for r in rows]); A=np.array([classes.index(r['a']) for r in rows]); B=np.array([classes.index(r['b']) for r in rows]); Z=np.column_stack([one[B],(A==B).astype(float),np.array([r['overlap'] for r in rows])/5,np.array([r['def_overlap'] for r in rows])/5,(one[A]*one[B])]); summary={'n':len(rows),'games':len(set(G)),'transitions':dict(C.Counter(r['b']+' -> '+r['a'] for r in rows)),'scoring':{},'repeat':{},'coverage':{}}
for h in ['4','6']:
 y=np.array([r['targets'][h] if r['targets'][h] is not None else np.nan for r in rows]); pred=np.zeros((len(y),3)); ok=np.isfinite(y)
 for g in sorted(set(G)):
  tr=(G!=g)&ok; te=(G==g)&ok; sc=StandardScaler().fit(X[tr]); base=np.column_stack([sc.transform(X),one[A]]); ext=np.column_stack([base,Z]);pred[te,0]=y[tr].mean()
  for i,design in enumerate([base,ext],1):pred[te,i]=np.maximum(0,Ridge(alpha=100).fit(design[tr],y[tr]).predict(design[te]))
 summary['scoring'][h]={'n':int(ok.sum()),'rmse':np.sqrt(np.mean((pred[ok]-y[ok,None])**2,axis=0)).tolist(),'games_sequence_beats_base':int(sum(np.mean((pred[(G==g)&ok,2]-y[(G==g)&ok])**2)<np.mean((pred[(G==g)&ok,1]-y[(G==g)&ok])**2) for g in sorted(set(G))))}
 for i,r in enumerate(rows):r.setdefault('pred',{})[h]=pred[i].tolist() if ok[i] else None
 for a in ['picks','off_ball_screens','handoffs','drives']:
  summary['repeat'].setdefault(a,{})[h]={str(rep):{'n':int(m.sum()),'mean':float(y[m].mean()) if m.any() else None} for rep in [True,False] for m in [ok&(A==classes.index(a))&((A==B)==rep)]}
# coverage persistence vs fold frequency baseline; smoothed transition estimates with fixed 20 pseudo-observations
covclasses=sorted(set(r['cur'] for r in coverage)|set(r['prev'] for r in coverage)); errs=[]
for r in coverage:
 train=[t for t in coverage if t['game']!=r['game']]; cnt=C.Counter(t['cur'] for t in train); prior=np.array([(cnt[k]+1)/(len(train)+len(covclasses)) for k in covclasses]); sub=[t for t in train if t['prev']==r['prev']]; sc=C.Counter(t['cur'] for t in sub); post=(np.array([sc[k] for k in covclasses])+20*prior)/(len(sub)+20); idx=covclasses.index(r['cur']); errs.append([-np.log(prior[idx]),-np.log(post[idx])]);r['p_base']=prior.tolist();r['p_transition']=post.tolist()
summary['coverage']={'n':len(coverage),'same_pair_n':sum(r['same_pair'] for r in coverage),'same_coverage':sum(r['prev']==r['cur'] for r in coverage),'logloss':np.mean(errs,axis=0).tolist(),'classes':covclasses,'by_pair':{str(s):{'n':sum(r['same_pair']==s for r in coverage),'same':sum(r['same_pair']==s and r['prev']==r['cur'] for r in coverage)} for s in [True,False]}}
for name,data in [('sequence_rows',rows),('coverage_rows',coverage)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in data))
(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2))
