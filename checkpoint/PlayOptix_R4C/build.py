import json,sys,pathlib,collections as C, numpy as np
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
read=lambda p:[json.loads(l) for l in p.open()]
ch={(x['game'],x['chance']):x for x in read(root/'PlayOptix_R1/chances.jsonl')}
acts=[a for a in read(root/'PlayOptix_R1/actions.jsonl') if a['eligible_context'] and ch[a['game'],a['chance']]['usable'] and ch[a['game'],a['chance']]['valid_lineup_interval']]
res={(x['table'],x['team'],x['player']):x['candidate_residual'] for x in json.loads((root/'PlayOptix_R3B/candidate_residuals.json').read_text())}
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss,brier_score_loss
spec=[('pick_direct','picks',lambda a:a['direct']),('pick_over','picks',lambda a:a['coverage'].get('bhrDefType')=='over'),('pick_soft','picks',lambda a:a['coverage'].get('scrDefType')=='soft'),('drive_blowby','drives',lambda a:a['source'].get('blowby')),('offscreen_touch','off_ball_screens',lambda a:a['source'].get('ledToTouch'))]
summary={};pred=[]
for name,fam,target in spec:
 rows=[a for a in acts if a['family']==fam and isinstance(target(a),bool)]; games=sorted({a['game'] for a in rows}); roles=sorted(set().union(*(a['roles'] for a in rows))); y=np.array([int(target(a)) for a in rows]); g=np.array([a['game'] for a in rows]);cats=sorted({str(a['region']) for a in rows});locs=sorted({str(a['location_type']) for a in rows});
 def features(train_games, own_exclude):
  counts=C.defaultdict(lambda:[0,0]); per=C.defaultdict(lambda:[0,0]);
  for a,t in zip(rows,y):
   if a['game'] not in train_games:continue
   for r,p in a['roles'].items():
    for k,d in [((r,p),counts),((a['game'],r,p),per)]:d[k][0]+=int(t);d[k][1]+=1
  prior=float(np.mean(y[np.isin(g,list(train_games))])); X=[]
  for a in rows:
   c=ch[a['game'],a['chance']];s=a['source']; clock=s.get('shotClock'); xy=s.get('location') or [0,0];base=[float(clock if clock is not None else 14),float(clock is None),*xy[:2],*[float(str(a['region'])==k) for k in cats],*[float(str(a['location_type'])==k) for k in locs]];hist=[];agg=[]
   for role in roles:
    p=a['roles'].get(role);n,d=counts[role,p];u,v=per[a['game'],role,p] if own_exclude else (0,0);n-=u;d-=v
    # earlier completed chances only, not other events in current chance
    en,ed=early[a['source']['id'],role];hist += [(n+20*prior)/(d+20),np.log1p(d),(n+en+20*prior)/(d+ed+20),np.log1p(ed)]
    if 'Def' not in role:
     sr=res.get(('shots',c['off_team'],p),{});dr=res.get(('drives',c['off_team'],p),{});pr=res.get(('picks',c['off_team'],p),{});agg += [(sr.get('three_mades',0)+7)/(sr.get('three_attempts',0)+20),(sr.get('two_mades',0)+10)/(sr.get('two_attempts',0)+20),np.log1p(dr.get('total_drives',0)),np.log1p(pr.get('handler_total_picks',0)),np.log1p(pr.get('screener_total_picks',0))]
   X.append([*base,*hist,*agg])
  return np.array(X),len(base),len(hist)
 bygame={k:[a for a in rows if a['game']==k] for k in games}; cache={};early={}
 for a in rows:
  for role in roles:
   p=a['roles'].get(role); es=[b for b in bygame[a['game']] if p is not None and b['roles'].get(role)==p and ch[b['game'],b['chance']]['end_frame']<ch[a['game'],a['chance']]['start_frame']];early[a['source']['id'],role]=(sum(int(target(b)) for b in es),len(es))
 # nested folds with feature training histories excluding both validation and row's own game
 def design(excluded):
  k=tuple(sorted(excluded))
  if k not in cache:cache[k]=features(set(games)-set(k),True)
  return cache[k]
 def fit(tr,te,X,cols,Cval):
  sc=StandardScaler();xt=sc.fit_transform(X[tr,:cols]);xe=sc.transform(X[te,:cols]);m=LogisticRegression(C=Cval,max_iter=300,solver='lbfgs');m.fit(xt,y[tr]);return m.predict_proba(xe)[:,1]
 for held in games:
  tr=g!=held;te=g==held;X,b,h=design([held]); p0=(y[tr].sum()+1)/(tr.sum()+2)
  for label,cols in [('baseline',0),('geometry',b),('roles_adaptive',b+h),('aggregate_sensitivity',X.shape[1])]:
   if not cols: p=np.repeat(p0,te.sum());chosen=None
   else:
    scores=[]
    for cv in [.001,.01,.1,1]:
     loss=[]
     for v in games:
      if v==held:continue
      T=(g!=held)&(g!=v);V=g==v;Z,_,_=design([held,v]);q=fit(T,V,Z,cols,cv);loss.extend((q-y[V])**2)
     scores.append(np.mean(loss))
    chosen=[.001,.01,.1,1][int(np.argmin(scores))];p=fit(tr,te,X,cols,chosen)
   for i,q in zip(np.flatnonzero(te),p):pred.append(dict(target=name,model=label,game=int(held),id=rows[i]['source']['id'],y=int(y[i]),p=float(q),C=chosen))
 summary[name]={'n':len(rows),'positives':int(y.sum()),'models':{}}
 for label in ['baseline','geometry','roles_adaptive','aggregate_sensitivity']:
  rr=[r for r in pred if r['target']==name and r['model']==label]; yy=[r['y'] for r in rr];pp=[r['p'] for r in rr];summary[name]['models'][label]={'brier':brier_score_loss(yy,pp),'logloss':log_loss(yy,pp),'games_better':sum(np.mean([(r['p']-r['y'])**2 for r in rr if r['game']==gg]) < np.mean([(r['p']-r['y'])**2 for r in pred if r['target']==name and r['model']=='baseline' and r['game']==gg]) for gg in games)}
 print(name,summary[name],flush=True)
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2,default=int)+'\n');(out/'predictions.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in pred))
