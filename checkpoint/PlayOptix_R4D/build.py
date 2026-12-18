import json, pathlib, sys, collections as C, math
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
read=lambda p:[json.loads(l) for l in p.open()]
ch={(a['game'],a['chance']):a for a in read(root/'PlayOptix_R1/chances.jsonl')}
acts=[a for a in read(root/'PlayOptix_R1/actions.jsonl') if a['family']=='picks' and a['eligible_context'] and ch[a['game'],a['chance']]['usable'] and ch[a['game'],a['chance']]['valid_lineup_interval']]
classes=['over|show','over|soft','switch|switch','under|soft','under|show','other']
def label(a):
 k='|'.join(str(a['coverage'].get(r)) for r in ('bhrDefType','scrDefType'));return classes.index(k) if k in classes else 5
idx={(a['game'],a['chance'],a['frame']):a for a in acts}; rows=[]
for r in read(root/'PlayOptix_R2B/spatial.jsonl'):
 if r['family']!='picks':continue
 a=idx.get((r['game'],r['chance'],r['decision_frame']));s=r['snapshots']['pre_action'];c=ch[r['game'],r['chance']]
 if a is None or s['status']!='ok':continue
 O=s['off'];D=s['defense']; h=str(a['roles']['ballhandlerId']);sc=str(a['roles']['screenerId']);
 if h not in O or sc not in O:continue
 # Nearest defender proxy using pre-action coordinates, not observed coverage participants.
 dist=lambda p,q: math.dist(p[:2],q[:2]); hd=min(D,key=lambda k:dist(O[h],D[k]));sd=min(D,key=lambda k:dist(O[sc],D[k]));clock=s['shot_clock'];
 x=[*O[h][:2],*O[sc][:2],dist(O[h],O[sc]),dist(O[h],D[hd]),dist(O[sc],D[sd]),dist(O[h],s['ball']),dist(O[sc],s['ball']),s['width'],s['depth'],s['mean_spacing'],float(clock if clock is not None else 14),float(clock is None),float(hd==sd)]
 rows.append(dict(game=a['game'],id=a['source']['id'],chance=a['chance'],frame=s['frame'],x=x,roles=[int(h),int(sc),int(hd),int(sd)],y=label(a),direct=int(a['direct']),fg=c['expected_fg_points'],missing=c['missing_shot_quality']))
g=np.array([r['game'] for r in rows]);y=np.array([r['y'] for r in rows]);games=sorted(set(g));K=len(classes);X=np.array([r['x'] for r in rows]); cache={}
roles=['ballhandlerId','screenerId','ballhandlerDefId','screenerDefId']
def design(ex):
 key=tuple(sorted(ex));
 if key in cache:return cache[key]
 prior=np.ones(K);hist=C.defaultdict(lambda:np.zeros(K));own=C.defaultdict(lambda:np.zeros(K));by=C.defaultdict(list)
 for a in acts:
  k=label(a);by[a['game']].append(a)
  if a['game'] in ex:continue
  prior[k]+=1
  for j,role in enumerate(roles):
   p=a['roles'].get(role);hist[j,p][k]+=1;own[a['game'],j,p][k]+=1
 out=[]
 for r in rows:
  pr=prior.copy() # pooled prior excludes row's game, including aggregate counts
  if r['game'] not in ex:
   for a in by[r['game']]:pr[label(a)]-=1
  pr/=pr.sum();z=[]
  for j,p in enumerate(r['roles']):
   n=hist[j,p]-own[r['game'],j,p];e=np.zeros(K)
   for a in by[r['game']]:
    if a['roles'].get(roles[j])==p and ch[a['game'],a['chance']]['end_frame']<r['frame']:e[label(a)]+=1
   z.extend((n+e+20*pr)/(n.sum()+e.sum()+20));z.extend([np.log1p(n.sum()),np.log1p(e.sum())])
  out.append(z)
 cache[key]=np.column_stack([X,np.array(out)]);return cache[key]
def fit(tr,te,Z,c):
 sc=StandardScaler();a=sc.fit_transform(Z[tr]);b=sc.transform(Z[te]);m=LogisticRegression(C=c,max_iter=500).fit(a,y[tr]);p=np.zeros((te.sum(),K));p[:,m.classes_]=m.predict_proba(b);return p
one=np.eye(K)[y];pred=[]
for h in games:
 tr=g!=h;te=g==h;prior=(np.bincount(y[tr],minlength=K)+1)/(tr.sum()+K)
 for name in ['baseline','geometry','adaptive']:
  if name=='baseline':p=np.tile(prior,(te.sum(),1));cv=None
  else:
   cs=[.001,.01,.1,1];scores=[]
   for c in cs:
    losses=[]
    for v in games:
     if v==h:continue
     T=(g!=h)&(g!=v);V=g==v;Z=X if name=='geometry' else design([h,v]);q=fit(T,V,Z,c);losses.extend(np.sum((q-one[V])**2,axis=1))
    scores.append(np.mean(losses))
   cv=cs[int(np.argmin(scores))];p=fit(tr,te,X if name=='geometry' else design([h]),cv)
  # conditional direct outcome: shrink class-specific rate toward training mean
  direct=np.array([r['direct'] for r in rows]);mu=direct[tr].mean();rates=np.array([(direct[tr&(y==k)].sum()+20*mu)/((tr&(y==k)).sum()+20) for k in range(K)])
  for i,q in zip(np.flatnonzero(te),p):pred.append(dict(game=int(h),id=rows[i]['id'],model=name,y=int(y[i]),p=q.tolist(),C=cv,direct=int(direct[i]),direct_pred=float(q@rates),direct_baseline=float(mu)))
summary={'n':len(rows),'classes':classes,'counts':np.bincount(y,minlength=K).tolist(),'models':{}}
for name in ['baseline','geometry','adaptive']:
 r=[x for x in pred if x['model']==name];p=np.array([x['p'] for x in r]);t=np.array([x['y'] for x in r]);err=np.sum((p-np.eye(K)[t])**2,axis=1);gg=np.array([x['game'] for x in r]);d=np.array([x['direct'] for x in r]);dp=np.array([x['direct_pred'] for x in r]);db=np.array([x['direct_baseline'] for x in r]);summary['models'][name]={'brier_sum':float(err.mean()),'logloss':float(-np.log(np.maximum(p[np.arange(len(t)),t],1e-15)).mean()),'accuracy':float((p.argmax(1)==t).mean()),'per_game':{str(k):float(err[gg==k].mean()) for k in games},'direct_brier':float(np.mean((d-dp)**2)),'direct_baseline':float(np.mean((d-db)**2)),'mean_prob':p.mean(0).tolist()}
(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');(out/'predictions.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in pred));print(json.dumps(summary,indent=2))
