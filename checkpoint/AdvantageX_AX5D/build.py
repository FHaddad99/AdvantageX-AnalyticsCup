import sys,json,gzip,pathlib,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
def read(p):return [json.loads(l) for l in (gzip.open(root/p,'rt') if p.endswith('.gz') else open(root/p))]
a=read('AdvantageX_AX5B/rows.jsonl.gz'); b=read('AdvantageX_AX5C/rows.jsonl'); events={(r['game'],r['event']):r for r in read('AdvantageX_AX4B/events.jsonl.gz')}; lookup={(r['game'],r['chance'],r['frame']):i for i,r in enumerate(a)}
g=np.array([r['game'] for r in a]); y=np.array([r['y'] for r in a]); h=np.array([r['game'] for r in b]); s=np.array([r['shot'] for r in b]); q=np.array([r['y'] for r in b]); games=sorted(set(g)); X=[np.array([sum([r[k] for k in keys],[]) for r in a]) for keys in [('context','offense'),('context','offense','mechanical','access')]]
idx=[np.array([lookup[r['game'],r['chance'],f] for f in range(events[r['game'],r['event']]['seq'][0][0],r['frame']+1,5)]) for r in b]
def upstream(excluded,target):
 tr=~np.isin(g,excluded); te=g==target; result=[]
 for x in X:
  sc=StandardScaler().fit(x[tr]); result.append(np.clip(Ridge(alpha=20).fit(sc.transform(x[tr]),y[tr]).predict(sc.transform(x[te])),0,3))
 v=np.zeros((len(a),2));v[te]=np.array(result).T;return v
# Cache ordered pairs; fit only once for each excluded set would be possible but not needed.
cache={}; records=[];pred={k:np.zeros((len(b),2)) for k in ['context','offense','residual']}; recovery=[]
for outer in games:
 F=np.zeros((len(b),6))
 for target in games:
  excluded=tuple(sorted({outer,target})); key=(excluded,target)
  if key not in cache:cache[key]=upstream(excluded,target)
  v=cache[key]
  for i in np.where(h==target)[0]:
   z=v[idx[i]];r=z[:,1]-z[:,0];base=r[:2].mean();d=r[2:]-base;F[i]=[b[i]['clock'],b[i]['geo'],z[-1,0],base,d[-1],d.max()]
   if target==outer:
    hit=np.where(d>=.03)[0]; rec=None
    if len(hit):
     for j in range(hit[0]+1,len(d)-1):
      if d[j]<=.01 and d[j+1]<=.01:rec=j;break
    recovery.append(dict(game=int(outer),event=b[i]['event'],peak=float(d.max()),residual=float(d[-1]),excursion=bool(len(hit)),recovery_seconds=None if rec is None else float((rec-hit[0])*.2),positive_area=float(np.maximum(d,0).sum()*.2)))
 tr=h!=outer;te=~tr
 for name,n in [('context',2),('offense',3),('residual',6)]:
  x=F[:,:n];sc=StandardScaler().fit(x[tr]);u=sc.transform(x[tr]);v=sc.transform(x[te]);pred[name][te,0]=LogisticRegression(C=1,max_iter=1000).fit(u,s[tr]).predict_proba(v)[:,1];pred[name][te,1]=np.clip(Ridge(alpha=20).fit(u,q[tr]).predict(v),0,3)
 for i in np.where(te)[0]:records.append(dict(game=int(outer),event=b[i]['event'],features=F[i].tolist(),shot=int(s[i]),y=float(q[i]),predictions={k:v[i].tolist() for k,v in pred.items()}))
summary={'n':len(b),'models':{},'recovery':{'excursions':sum(r['excursion'] for r in recovery),'recovered':sum(r['recovery_seconds'] is not None for r in recovery)}}
for k,v in pred.items():summary['models'][k]={'auc':float(roc_auc_score(s,v[:,0])),'brier':float(brier_score_loss(s,v[:,0])),'rmse':float(np.sqrt(np.mean((q-v[:,1])**2))),'game_rmse':{str(i):float(np.sqrt(np.mean((q[h==i]-v[h==i,1])**2))) for i in games}}
for name,rows in [('predictions',records),('recovery',recovery)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
