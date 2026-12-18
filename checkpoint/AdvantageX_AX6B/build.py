import sys,pathlib,json,gzip,zipfile,collections
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
def read(p):return [json.loads(l) for l in gzip.open(p,'rt')]
rows=read(root/'AdvantageX_AX5B/rows.jsonl.gz'); key=lambda r:(r['game'],r['chance'],r['frame']); keys={key(r):i for i,r in enumerate(rows)}
states={}
for l in gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt'):
 r=json.loads(l);k=tuple(r[:3]);
 if k in keys:states[k]=r
rim={}
with zipfile.ZipFile(base) as z:
 for n in z.namelist():
  if n.split('_')[0].isdigit() and n.endswith('_dynamic_events.json'):
   e=json.loads(z.read(n));p={x['id']:x['leftHoop'] for x in e['possessions']};rim.update({c['id']:-41.75 if p[c['possessionId']] else 41.75 for c in e['chances']})
X=np.array([r['context']+r['offense']+r['mechanical']+r['access'] for r in rows]);y=np.array([r['y'] for r in rows]);games=np.array([r['game'] for r in rows]);models={}
for g in sorted(set(games)):
 tr=games!=g;sc=StandardScaler().fit(X[tr]);m=Ridge(alpha=20).fit(sc.transform(X[tr]),y[tr]);models[g]=(m.coef_/sc.scale_,m.intercept_-np.dot(m.coef_/sc.scale_,sc.mean_))
def features(x,v,i,ctx,r):
 # vectorized batch, identical feature definitions to AX5B
 off=x[:,:5];df=x[:,5:];d=np.linalg.norm(off[:,:,None]-df[:,None,:],axis=3);near=d.min(axis=2);j=d[:,i].argmin(axis=1);a=np.arange(len(x));axis=np.array([r,0])-off[:,i];rd=np.linalg.norm(axis,axis=1);axis=axis/np.maximum(rd[:,None],1e-9);rel=df-off[:,i,None];along=np.einsum('bji,bi->bj',rel,axis);lat=np.linalg.norm(rel-along[:,:,None]*axis[:,None],axis=2);rec=[k for k in range(5) if k!=i];pd=np.linalg.norm(off[:,rec]-off[:,i,None],axis=2);rimd=np.linalg.norm(off-np.array([r,0]),axis=2);dot=lambda a,b:np.sum(a*b,axis=1)
 corridor=(along>0)&(along<rd[:,None])&(lat<=6);corridor[a,j]=False
 return np.column_stack([np.broadcast_to(ctx,(len(x),2)),rd,dot(v[:,i],axis),np.linalg.norm(v[:,i],axis=1),pd.min(1),rimd[:,rec].min(1),rimd[:,rec].mean(1),pd.mean(1),np.linalg.norm(v[:,:5],axis=2).mean(1),near.mean(1),near[:,i],rd,dot(df[a,j]-off[:,i],axis),dot(v[:,i]-v[a,5+j],axis),corridor.sum(1),near[:,rec].max(1),pd.min(1),rimd[:,rec].min(1)])
# fixed antithetic permutations, context as eleventh group; sample every eligible pair
rng=np.random.default_rng(62026);p=rng.permutation(11);orders=np.array([p,p[::-1],np.arange(11),np.arange(11)[::-1]])
mask=np.zeros((4,12,11),bool)
for a,o in enumerate(orders):
 for k,j in enumerate(o):mask[a,k+1]=mask[a,k];mask[a,k+1,j]=True
mask=mask.reshape(-1,11);audit=collections.Counter();agg=collections.defaultdict(lambda:[0,0.,0.,0.]);errors=[];orderdiff=[];enderrors=[];deltas=[];examples=[]
with (out/'contributions.jsonl.gz').open('wb') as f:
 with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as w:
  for k in sorted(keys):
   prev=(k[0],k[1],k[2]-5)
   if prev not in keys:continue
   a,b=states[prev],states[k];audit['pairs']+=1
   if a[3]!=b[3] or a[4]!=b[4]:audit['identity_or_carrier_change']+=1;continue
   i=a[4].index(a[3]);x=np.where(mask[:,:10,None],np.array(b[5]),np.array(a[5]));v=np.where(mask[:,:10,None],np.array(b[6]),np.array(a[6]));ctx=np.where(mask[:,10,None],X[keys[k],:2],X[keys[prev],:2]);F=features(x,v,i,ctx,rim[k[1]]);coef,inter=models[k[0]];vals=np.clip(F@coef+inter,0,3).reshape(4,12);d=np.diff(vals,axis=1);cs=np.zeros((4,11))
   for j,o in enumerate(orders):cs[j,o]=d[j]
   c=cs.mean(0);delta=vals[0,-1]-vals[0,0];err=abs(c.sum()-delta);errors.append(err);orderdiff.append(float(np.max(np.ptp(cs,axis=0))));enderrors.append(float(max(np.max(abs(F[0]-X[keys[prev]])),np.max(abs(F[11]-X[keys[k]])))));deltas.append(abs(delta));audit['qualified']+=1;direct=bool(a[7] and b[7]);audit['direct']+=direct
   for j,pid in enumerate(a[4]):
    t=agg[(pid,'off' if j<5 else 'def')];t[0]+=1;t[1]+=float(c[j]);t[2]+=abs(float(c[j]));t[3]+=float(c[j]>0)
   record=dict(game=k[0],chance=k[1],frame=k[2],players=a[4],carrier=a[3],direct=direct,delta=float(delta),contributions=c.tolist(),order_range=float(orderdiff[-1]),before=float(vals[0,0]),after=float(vals[0,-1]));w.write((json.dumps(record,sort_keys=True)+'\n').encode())
   if len(examples)<3:examples.append(record)
(out/'players.json').write_text(json.dumps([dict(player=k[0],side=k[1],n=v[0],net=v[1],mean_absolute=v[2]/v[0],positive_fraction=v[3]/v[0]) for k,v in sorted(agg.items())],indent=2,sort_keys=True)+'\n')
s=dict(audit=dict(audit),players=len({k[0] for k in agg}),groups=len(agg),max_conservation_error=max(errors),max_endpoint_feature_error=max(enderrors),median_order_range=float(np.median(orderdiff)),p95_order_range=float(np.quantile(orderdiff,.95)),median_abs_delta=float(np.median(deltas)),examples=examples,orders=orders.tolist());(out/'summary.json').write_text(json.dumps(s,indent=2,sort_keys=True)+'\n');print(json.dumps(s,indent=2))
