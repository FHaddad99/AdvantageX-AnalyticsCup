import sys,pathlib,json,gzip,zipfile,collections,itertools,csv
import numpy as np
from sklearn.linear_model import Ridge
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
z=zipfile.ZipFile(base); aliases={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())}; canon=lambda x:aliases.get(x,x)
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f: rows=[json.loads(l) for l in f]
tim=[json.loads(l) for l in (root/'AdvantageX_AX3A/rows.jsonl').open()]; ev=collections.defaultdict(lambda:np.zeros(5,dtype=np.int64)); passes=[]; counts=collections.defaultdict(collections.Counter); perms=np.array(list(itertools.permutations(range(5))))[:,:4]
def reach(p,v,q,t,r):
 tt=np.asarray(t); bound=tt[...,0] if tt.ndim else tt; return (np.linalg.norm(p-q,axis=-1)<=r+25*bound)&(np.linalg.norm(p+v*t-q,axis=-1)<=r+15*bound*bound)
for g in sorted({r[0] for r in rows}):
 rr=[r for r in rows if r[0]==g]; E=json.loads(z.read(f'{g}_dynamic_events.json')); ch={c['id']:c for c in E['chances']}; by={(r[1],r[2]):r for r in rr}; train=[r for r in tim if r['kind']=='pass' and r['game']!=g]; x=np.array([r['x'][0] for r in train]); mu=x.mean();sd=x.std();m=Ridge(alpha=100).fit(((x-mu)/sd)[:,None],np.log([r['duration'] for r in train])); pred=lambda d:np.exp(m.predict(((np.asarray(d).reshape(-1)-mu)/sd)[:,None])); release=np.quantile([r['duration'] for r in tim if r['kind']=='catch_release' and r['game']!=g],[.1,.5,.9]);
 for h in [10,25,30,40,50]:
  pairs=[(r,by[(r[1],r[2]+h)]) for r in rr if r[7] and (r[1],r[2]+h) in by and by[(r[1],r[2]+h)][7] and r[4]==by[(r[1],r[2]+h)][4]]
  if not pairs:continue
  p=np.array([r[5][5:] for r,s in pairs]);v=np.array([r[6][5:] for r,s in pairs]);q=np.array([s[5][5:] for r,s in pairs]);t=h/25;ok=reach(p,v,q,t,0);ev[h]+=np.array([ok.size,ok.sum(),(np.linalg.norm(p-q,axis=-1)<=25*t).sum(),(np.linalg.norm(p+v*t-q,axis=-1)<=15*t*t).sum(),len(pairs)])
 for p in E['passes']:
  if p.get('inbounds') or p.get('backcourt'):continue
  r=next((by[(p['chanceId'],p['startFrame']-lag)] for lag in range(1,6) if (p['chanceId'],p['startFrame']-lag) in by),None); target=p.get('receiverId') if p.get('complete') else p.get('toReceiverId');
  if not r or not r[7] or canon(p['passerId'])!=r[3] or target is None or canon(target) not in r[4][:5] or canon(target)==r[3]:continue
  xy=np.array(r[5]);v=np.array(r[6][5:]);a=xy[r[4].index(r[3])];b=xy[r[4].index(canon(target))];d=np.linalg.norm(a-b);t=pred([d])[0];flag=any(reach(xy[5:],v,a+u*(b-a),t*u,2).any() for u in np.arange(.1,1,.1));passes.append([g,p['id'],bool(p['complete']),bool(flag),float(d),p['startFrame']-r[2]])
 eligible=[r for r in rr if r[8] is not None and ch[r[1]].get('frontcourtFrame') is not None and r[2]>=ch[r[1]]['frontcourtFrame']]
 for group in ['le3','3to5','gt5']:
  ss=[r for r in eligible if ('le3' if r[8]<=3 else '3to5' if r[8]<=5 else 'gt5')==group]
  if not ss:continue
  xy=np.array([r[5] for r in ss]);v=np.array([r[6][5:] for r in ss]);idx=np.array([r[4].index(r[3]) for r in ss]);ai=xy[np.arange(len(ss)),idx];targets=xy[:,:5][np.arange(5)[None,:]!=idx[:,None]].reshape(-1,4,2);pt=pred(np.linalg.norm(targets-ai[:,None,:],axis=-1)).reshape(-1,4);clock=np.array([r[8] for r in ss])[:,None]
  for j,rel in enumerate(release):
   t=pt+rel; feasible=t<=clock; valid=feasible&(t<=2);cover=reach(xy[:,None,5:,:],v[:,None,:,:],targets[:,:,None,:],t[:,:,None,None],6);n=cover.any(axis=2);c=counts[(group,j)];c['states']+=len(ss);c['candidates']+=4*len(ss);c['clock_exceeded']+=int((~feasible).sum());c['outside_2s']+=int((feasible&~valid).sum());c['no_recovery']+=int((valid&~n).sum());c['potential_recovery']+=int((valid&n).sum());c['all_direct_candidates']+=4*sum(r[7] for r in ss);graph=cover&valid[:,:,None]; best=graph[:,np.arange(4)[None,:],perms].sum(axis=2).max(axis=1);c['assignment_conflict_states']+=int((graph.any(axis=2).sum(axis=1)>best).sum())
 print(g,flush=True)
summary={'endpoint':{str(h/25):dict(zip(['n','both','speed','accel','states'],map(int,a))) for h,a in sorted(ev.items())},'pass':{str(k):dict(collections.Counter(str(r[3]) for r in passes if r[2]==k)) for k in [True,False]},'scenarios':{f'{k[0]}_{k[1]}':dict(v) for k,v in sorted(counts.items())}};(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');(out/'pass_rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in passes));print(json.dumps(summary,indent=2))
