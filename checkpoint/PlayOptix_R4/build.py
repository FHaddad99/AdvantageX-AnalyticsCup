import sys,json,pathlib,collections as C,math
import numpy as np
root,out=map(pathlib.Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
def rows(p):return [json.loads(l) for l in (root/p).open()]
D=rows('PlayOptix_R3B/model_candidates.jsonl'); G=json.loads((root/'PlayOptix_R3/profiles_by_game.json').read_text()); L={(r['game'],r['chance']):r['players'] for r in rows('PlayOptix_R3B/chronological_profiles.jsonl')}; games=sorted(G); labels=sorted({r['action_label'] for r in D}); y=np.array([r['expected_fg_points'] for r in D]); gids=np.array([str(r['game']) for r in D]); actions=np.array([labels.index(r['action_label']) for r in D]); A=np.eye(len(labels))[actions]
# Pool only games outside the outer test and the row's own game. Never use saved smoothed rates.
metrics=[('shot2.made','shot2.outcome_known','shot2.made','shot2.outcome_known'),('shot3.made','shot3.outcome_known','shot3.made','shot3.outcome_known'),('pass.complete','pass.complete_known','pass.complete','pass.complete_known'),('drives.ballhandlerId.blowby','drives.ballhandlerId.blowby_known','drive.off.blowby','drive.off.known'),('drives.ballhandlerDefId.blowby','drives.ballhandlerDefId.blowby_known','drive.def.blowby','drive.def.known')]
def pools(excluded):
 p=C.defaultdict(C.Counter); total=C.Counter()
 for g in games:
  if g in excluded:continue
  for k,v in G[g].items():p[k].update(v);total.update(v)
 return p,total
cache={}
def features(r,outer,live):
 key=tuple(sorted({outer,str(r['game'])}));
 if key not in cache:cache[key]=pools(key)
 p,t=cache[key]; prior=L[r['game'],r['chance']]; f=[]
 for side in ['off','defense']:
  vals=[]
  for k in sorted(r[side]):
   h=p.get(k,{}); l=prior[k]['prior_completed_chance_counts'] if live else {}; v=[]
   for n,d,ln,ld in metrics:
    mu=t[n]/t[d] if t[d] else .5; count=h.get(d,0)+l.get(ld,0); v.extend([(h.get(n,0)+l.get(ln,0)+20*mu)/(count+20),math.log1p(count)])
   vals.append(v)
  f.extend(np.mean(vals,axis=0)); f.extend(np.max(vals,axis=0)[::2])
 return f
X=[]
for r in D:
 o=np.array(list(r['off'].values()))[:,:2]; d=np.array(list(r['defense'].values()))[:,:2]; b=np.array(r['ball'])[:2]; dist=np.linalg.norm(o[:,None]-d[None,:],axis=2).min(axis=1)
 X.append([r['shot_clock'] if r['shot_clock'] is not None else 14,r['game_clock'],r['period'],*b,*np.ptp(o,axis=0),*np.ptp(d,axis=0),dist.mean(),dist.max(),np.linalg.norm(o-b,axis=1).min(),r['detected']])
X=np.array(X,float); assert np.isfinite(X).all()
def fit(train,test,base,action,interact=False):
 if base.shape[1]:
  mu=base[train].mean(0);sd=base[train].std(0);sd[sd<1e-9]=1;z=(base-mu)/sd
 else:z=base
 x=np.column_stack([z,A] if action else [z]);
 if interact:x=np.column_stack([x,(z[:,:,None]*A[:,None,:]).reshape(len(D),-1)])
 x=np.column_stack([np.ones(len(D)),x]); reg=np.eye(x.shape[1])*100;reg[0,0]=0
 w=np.linalg.solve(x[train].T@x[train]+reg,x[train].T@y[train]);return np.clip(x[test]@w,0,None)
pred={k:np.zeros(len(D)) for k in ['mean','M0_action','C_context','M1_context_action','M1_interactions','M2_other_profiles','M3_live_profiles']}
for g in games:
 tr=gids!=g;te=~tr; p=np.array([features(r,g,False) for r in D]);l=np.array([features(r,g,True) for r in D]);pred['mean'][te]=y[tr].mean()
 for name,base,a,i in [('M0_action',X[:,:0],True,False),('C_context',X,False,False),('M1_context_action',X,True,False),('M1_interactions',X,True,True),('M2_other_profiles',np.column_stack([X,p]),True,True),('M3_live_profiles',np.column_stack([X,l]),True,True)]:pred[name][te]=fit(tr,te,base,a,i)
def score(v,mask):
 e=v[mask]-y[mask];return {'n':int(mask.sum()),'rmse':round(float(np.sqrt(np.mean(e**2))),8),'mae':round(float(np.mean(abs(e))),8),'bias':round(float(e.mean()),8)}
s={'n':len(D),'labels':labels,'target':'expected field goal points per chance; excludes free throws','alpha':100,'models':{k:{'overall':score(v,np.ones(len(D),bool)),'games':{g:score(v,gids==g) for g in games}} for k,v in pred.items()}}
(out/'summary.json').write_text(json.dumps(s,sort_keys=True,indent=2)+'\n')
with (out/'predictions.jsonl').open('w') as f:
 for i,r in enumerate(D):f.write(json.dumps({'game':r['game'],'chance':r['chance'],'target':y[i],'action':r['action_label'],'predictions':{k:round(float(v[i]),8) for k,v in pred.items()}},sort_keys=True)+'\n')
print(json.dumps({k:v['overall'] for k,v in s['models'].items()},indent=2))
