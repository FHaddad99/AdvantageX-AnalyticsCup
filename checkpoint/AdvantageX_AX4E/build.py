import sys,json,gzip,zipfile,collections,pathlib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
def load(p):
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
  for l in f:yield json.loads(l)
z=zipfile.ZipFile(base); A=collections.defaultdict(list)
for a in load(root/'PlayOptix_R1/actions.jsonl'):
 if a['eligible_context']:A[a['game'],a['chance']].append(a)
old=list(load(root/'AdvantageX_AX4B/events.jsonl.gz'));keys={(r['game'],r['chance'],r['seq'][-1][0]) for r in old if r['residual'] is not None};states={tuple(r[:3]):r for r in load(root/'AdvantageX_AX3C/states.jsonl.gz') if tuple(r[:3]) in keys};rows=[];audit=collections.Counter()
for g in sorted({r['game'] for r in old}):
 e=json.loads(z.read(f'{g}_dynamic_events.json'));cs={c['id']:c for c in e['chances']};ps={p['id']:p for p in e['possessions']};shots=collections.defaultdict(list)
 for s in e['shots']:shots[s['chanceId']].append(s)
 for r in old:
  if r['game']!=g or r['residual'] is None:continue
  c=cs[r['chance']];aa=A[g,r['chance']];f=r['seq'][-1][0];nxt=[a for a in aa if f<a['frame']<=f+5];
  if len(nxt)!=1:audit['ambiguous_next']+=1;continue
  n=nxt[0]['frame'];
  if c['startType'] in ('FGORB','FTORB'):audit['rebound']+=1;continue
  if n<r['duration_end']:audit['overlap']+=1;continue
  s=states.get((g,r['chance'],f))
  if s is None or s[9]!='positive' and not (isinstance(s[8],(int,float)) and s[8]>0):audit['missing_state_clock']+=1;continue
  if not isinstance(s[8],(int,float)) or s[8]<=0:audit['missing_clock']+=1;continue
  end=min(n+75,c['endFrame'],min((a['frame'] for a in aa if a['frame']>n),default=10**12)); ss=sorted([q for q in shots[r['chance']] if n<=q['startFrame']<end],key=lambda q:q['startFrame']);q=ss[0] if ss else None
  xy=np.array(s[5]);vel=np.array(s[6]);i=s[4].index(s[3]);sign=1 if ps[c['possessionId']]['leftHoop'] else -1;rim=np.array([-41.75*sign,0]);off=xy[:5];df=xy[5:];dist=np.linalg.norm(off[:,None]-df[None,:],axis=2);near=dist.min(axis=1);j=dist[i].argmin();axis=rim-xy[i];rd=np.linalg.norm(axis);axis=axis/max(rd,1e-9);lead=float((df[j]-xy[i])@axis);closing=float((vel[i]-vel[5+j])@axis);other=np.delete(df,j,axis=0)-xy[i];along=other@axis;lat=np.linalg.norm(other-along[:,None]*axis,axis=1);helpn=int(((along>0)&(along<rd)&(lat<=6)).sum());rec=[k for k in range(5) if k!=i];pd=np.linalg.norm(off[rec]-xy[i],axis=1);rimd=np.linalg.norm(off-rim,axis=1)
  # Raw, outcome-blind proxies only: no fitted timing or contest model leakage.
  rows.append(dict(game=g,chance=r['chance'],event=r['event'],next_event=nxt[0]['source']['id'],frame=f,next_frame=n,family=r['family'],next_family=nxt[0]['family'],clock=s[8],baseline=r['baseline'],geo=r['residual'],direct=bool(s[7]),shot=int(q is not None),quality=None if q is None or q.get('fouled') or q.get('shotQuality') is None else q['shotQuality']/100*(3 if q['three'] else 2),shot_id=q['id'] if q else None,shoot=[float(near[i]),float(rd)],drive=[lead,closing,helpn],receive=[float(near[rec].max()),float(pd.min()),float(rimd[rec].min())]))
# Deduplicate next-action anchors; avoid counting one opportunity repeatedly.
counts=collections.Counter((r['game'],r['next_event']) for r in rows);audit['duplicate_next']=sum(counts[r['game'],r['next_event']]>1 for r in rows);rows=[r for r in rows if counts[r['game'],r['next_event']]==1];families=sorted({r['family'] for r in rows}|{r['next_family'] for r in rows});summary={'n':len(rows),'shots':sum(r['shot'] for r in rows),'audit':dict(audit),'models':{}};pred=[]
for name,extra in [('context',[]),('geometry',['geo']),('shoot',['shoot']),('drive',['drive']),('receive',['receive']),('all',['geo','shoot','drive','receive'])]:
 X=np.array([[r['clock'],r['baseline']]+[int(r['family']==f) for f in families]+[int(r['next_family']==f) for f in families]+[v for k in extra for v in (r[k] if isinstance(r[k],list) else [r[k]])] for r in rows]);y=np.array([r['shot'] for r in rows]);g=np.array([r['game'] for r in rows]);p=np.zeros(len(rows))
 for game in sorted(set(g)):
  tr=g!=game;te=~tr;sc=StandardScaler().fit(X[tr]);p[te]=LogisticRegression(C=1,max_iter=1000).fit(sc.transform(X[tr]),y[tr]).predict_proba(sc.transform(X[te]))[:,1]
 from sklearn.metrics import roc_auc_score,log_loss
 summary['models'][name]={'brier':float(np.mean((p-y)**2)),'auc':float(roc_auc_score(y,p)),'logloss':float(log_loss(y,p))};pred.extend(dict(event=r['event'],game=r['game'],model=name,p=float(v),y=r['shot']) for r,v in zip(rows,p))
for name,data in [('rows',rows),('predictions',pred)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in data))
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
