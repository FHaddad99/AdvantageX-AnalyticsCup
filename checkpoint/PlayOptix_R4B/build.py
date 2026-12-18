import sys,json,pathlib,numpy as np
root,out=map(pathlib.Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
def rows(p):return [json.loads(l) for l in (root/p).open()]
D=rows('PlayOptix_R3B/model_candidates.jsonl'); C={(r['game'],r['chance']):r for r in rows('PlayOptix_R1/chances.jsonl')}; y=np.array([r['expected_fg_points'] for r in D]);g=np.array([r['game'] for r in D]);games=sorted(set(g.tolist())); labels=sorted({r['action_label'] for r in D}); A=np.eye(len(labels))[[labels.index(r['action_label']) for r in D]]; hit=np.array([C[r['game'],r['chance']]['shot_count']>0 for r in D]);assert np.all(y[~hit]==0)
X=[]
for r in D:
 o=np.array(list(r['off'].values()))[:,:2];d=np.array(list(r['defense'].values()))[:,:2];b=np.array(r['ball'])[:2];dist=np.linalg.norm(o[:,None]-d[None,:],axis=2).min(axis=1);X.append([r['shot_clock'] if r['shot_clock'] is not None else 14,r['shot_clock'] is None,r['game_clock'],r['period'],*b,*np.ptp(o,axis=0),*np.ptp(d,axis=0),dist.mean(),dist.max(),np.linalg.norm(o-b,axis=1).min(),r['detected']])
X=np.array(X,float)
def design(tr,k):
 z=(X-X[tr].mean(0))/np.maximum(X[tr].std(0),1e-8);cols=[np.ones(len(y))];
 if k!='action':cols.append(z)
 if k!='context':cols.append(A)
 if k=='interaction':cols.append((z[:,:,None]*A[:,None,:]).reshape(len(y),-1))
 return np.column_stack(cols)
def ridge(x,tr,t,a):
 reg=np.eye(x.shape[1])*a;reg[0,0]=0;return np.linalg.solve(x[tr].T@x[tr]+reg,x[tr].T@t[tr])
def predict(x,tr,te,a,m):
 if m=='direct':return np.maximum(0,x[te]@ridge(x,tr,y,a))
 return np.clip(x[te]@ridge(x,tr,hit.astype(float),a),0,1)*np.maximum(0,x[te]@ridge(x,tr&hit,y,a))
ks=['action','context','context_action','interaction'];ms=['direct','hurdle'];aa=[10,100,1000,10000];configs=[(k,m,a) for k in ks for m in ms for a in aa];p={k+'_'+m:np.zeros(len(y)) for k in ks for m in ms};p.update(mean=np.zeros(len(y)),nested_select=np.zeros(len(y)));choices={}
for o in games:
 tr=g!=o;te=~tr;loss={c:0. for c in configs}
 for i in games:
  if i==o:continue
  it=tr&(g!=i);iv=g==i
  for k in ks:
   x=design(it,k)
   for m in ms:
    for a in aa:loss[k,m,a]+=float(np.sum((predict(x,it,iv,a,m)-y[iv])**2))
 choices[o]={};p['mean'][te]=y[tr].mean()
 for k in ks:
  x=design(tr,k)
  for m in ms:
   c=min((c for c in configs if c[:2]==(k,m)),key=loss.get);n=k+'_'+m;choices[o][n]=c[2];p[n][te]=predict(x,tr,te,c[2],m)
 c=min(configs,key=loss.get);choices[o]['nested_select']=list(c);p['nested_select'][te]=predict(design(tr,c[0]),tr,te,c[2],c[1])
def score(v,t):
 e=v[t]-y[t];return dict(rmse=round(float(np.sqrt(np.mean(e**2))),8),mae=round(float(np.mean(abs(e))),8),bias=round(float(e.mean()),8))
s=dict(n=len(y),attempt_chances=int(hit.sum()),alphas=aa,choices=choices,models={k:dict(overall=score(v,np.ones(len(y),bool)),games={i:score(v,g==i) for i in games}) for k,v in p.items()});(out/'summary.json').write_text(json.dumps(s,sort_keys=True,indent=2)+'\n')
with (out/'predictions.jsonl').open('w') as f:
 for i,r in enumerate(D):f.write(json.dumps(dict(game=r['game'],chance=r['chance'],target=float(y[i]),predictions={k:round(float(v[i]),8) for k,v in p.items()}),sort_keys=True)+'\n')
print(json.dumps({k:v['overall'] for k,v in s['models'].items()},indent=2))
