import sys,json,gzip,zipfile,collections,pathlib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.metrics import roc_auc_score
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(base); meta={}; shots=collections.defaultdict(list)
for name in z.namelist():
 if not name.split('_')[0].isdigit() or not name.endswith('_dynamic_events.json'):continue
 e=json.loads(z.read(name));ps={p['id']:p for p in e['possessions']}
 for c in e['chances']:meta[c['id']]=(c,ps[c['possessionId']]['leftHoop'])
 for s in e['shots']:shots[s['chanceId']].append(s)
rows=[];audit=collections.Counter()
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f:
 for l in f:
  g,cid,fm,carrier,ids,xy,vel,direct,clock,status,gc=json.loads(l);c,left=meta[cid]
  audit['sampled']+=1
  if c['startType'] in ('FGORB','FTORB') or c.get('frontcourtFrame') is None or fm<c['frontcourtFrame'] or not isinstance(clock,(int,float)) or clock<=0: audit['context_excluded']+=1;continue
  ss=sorted(shots[cid],key=lambda s:s['startFrame']);
  if any(s['startFrame']<=fm for s in ss):audit['postshot']+=1;continue
  q=next((s for s in ss if fm<s['startFrame']<=fm+75 and s['startFrame']<c['endFrame']),None)
  if q and (q.get('fouled') or q.get('shotQuality') is None):audit['unknown_quality']+=1;continue
  xy=np.array(xy);vel=np.array(vel);i=ids.index(carrier);rim=np.array([-41.75 if left else 41.75,0]);off=xy[:5];df=xy[5:];dist=np.linalg.norm(off[:,None]-df[None,:],axis=2);near=dist.min(axis=1);j=dist[i].argmin();axis=rim-off[i];rd=np.linalg.norm(axis);axis=axis/max(rd,1e-9);other=np.delete(df,j,axis=0)-off[i];along=other@axis;lat=np.linalg.norm(other-along[:,None]*axis,axis=1);rec=[k for k in range(5) if k!=i];pd=np.linalg.norm(off[rec]-off[i],axis=1);rimd=np.linalg.norm(off-rim,axis=1)
  rows.append(dict(game=g,chance=cid,frame=fm,direct=direct,context=[clock,gc],offense=[float(rd),float(vel[i]@axis),float(np.linalg.norm(vel[i])),float(pd.min()),float(rimd[rec].min()),float(rimd[rec].mean()),float(np.linalg.norm(off[rec]-off[i],axis=1).mean()),float(np.linalg.norm(vel[:5],axis=1).mean())],mechanical=[float(near.mean())],access=[float(near[i]),float(rd),float((df[j]-off[i])@axis),float((vel[i]-vel[5+j])@axis),int(((along>0)&(along<rd)&(lat<=6)).sum()),float(near[rec].max()),float(pd.min()),float(rimd[rec].min())],shot=int(q is not None),y=q['shotQuality']/100*(3 if q['three'] else 2) if q else 0))
g=np.array([r['game'] for r in rows]);y=np.array([r['y'] for r in rows]);s=np.array([r['shot'] for r in rows]);direct=np.array([r['direct'] for r in rows]);summary=dict(n=len(rows),shots=int(s.sum()),direct=int(direct.sum()),chances=len({r['chance'] for r in rows}),audit=dict(audit),models={});pred=[]
for name,keys in [('context',['context']),('offense',['context','offense']),('mechanical',['context','offense','mechanical']),('integrated',['context','offense','mechanical','access'])]:
 X=np.array([sum([r[k] for k in keys],[]) for r in rows]);p=np.zeros(len(rows));v=p.copy();h=p.copy()
 for game in sorted(set(g)):
  tr=g!=game;te=~tr;sc=StandardScaler().fit(X[tr]);a=sc.transform(X[tr]);b=sc.transform(X[te]);p[te]=LogisticRegression(C=1,max_iter=1000).fit(a,s[tr]).predict_proba(b)[:,1];v[te]=np.clip(Ridge(alpha=20).fit(a,y[tr]).predict(b),0,3);h[te]=p[te]*np.clip(Ridge(alpha=20).fit(a[s[tr]==1],y[tr][s[tr]==1]).predict(b),0,3)
 summary['models'][name]={k:dict(n=int(m.sum()),auc=float(roc_auc_score(s[m],p[m])),brier=float(np.mean((p[m]-s[m])**2)),direct_rmse=float(np.sqrt(np.mean((v[m]-y[m])**2))),hurdle_rmse=float(np.sqrt(np.mean((h[m]-y[m])**2)))) for k,m in [('all',np.ones(len(rows),bool)),('direct',direct)]+[(str(i),g==i) for i in sorted(set(g))]};pred.extend([dict(game=r['game'],chance=r['chance'],frame=r['frame'],model=name,p=float(a),value=float(b),hurdle=float(c)) for r,a,b,c in zip(rows,p,v,h)])
for name,data in [('rows',rows),('predictions',pred)]:
 with (out/(name+'.jsonl.gz')).open('wb') as f:
  with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as w:
   for r in data:w.write((json.dumps(r,sort_keys=True)+'\n').encode())
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
