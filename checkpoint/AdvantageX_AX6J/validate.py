"""Independent source identity, coverage, weak labels, fold and trigger audit."""
import sys,pathlib,json,zipfile,gzip,collections,csv,io
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
base,root,out=map(pathlib.Path,sys.argv[1:])
def load(n):return json.loads((out/n).read_text())
def arr(n):
 with gzip.open(out/n,'rb') as f:return np.load(f,allow_pickle=False)
s=load('summary.json');ev=load('events.json');pred=load('triggers.json');receipts=load('fit_receipts.json');sc=arr('score.npy.gz');Y=arr('labels.npy.gz')
z=zipfile.ZipFile(base);alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))};can=lambda x:alias.get(x,x)
ch={};src={};raw_counts=collections.Counter()
for g in s['games']:
 e=json.loads(z.read(f'{g}_dynamic_events.json'))
 for c in e['chances']:
  if c.get('usable') and len(c['offPlayerIds'])==5 and len(set(map(can,c['offPlayerIds']+c['defPlayerIds'])))==10 and len(c['offPlayerIds']+c['defPlayerIds'])==10 and c['endFrame']>c['startFrame']:ch[c['id']]=c
 for f in s['family_order']:
  for v in e[f]:src[v['id']]=v;raw_counts[f]+=1
rows=[]
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f:
 for line in f:
  r=json.loads(line)
  if r[1] in ch:rows.append(r)
rows.sort(key=lambda r:tuple(r[:3]));N=len(rows);P=20;assert N==s['population'] and sc.shape==(2,3,3,N*P)
gs=np.array([r[0] for r in rows]);G=np.repeat(gs,P);pairs=[(i,j) for i in range(5) for j in range(5) if i!=j];F=s['family_order'];by=collections.defaultdict(list)
for i,r in enumerate(rows):by[r[1]].append(i)
truth=np.zeros_like(Y);fields=[('cutterId','screenerId','cutterDefId','screenerDefId'),('ballhandlerId','screenerId','ballhandlerDefId','screenerDefId'),('receiverId','setterId','receiverDefId','setterDefId')]
expected=set()
for f,fs in zip(F,fields):
 for v in src.values():
  if not all(k in v for k in fs):continue
  # family identity from native event id, field subsets cannot be used for a different family.
  if not v['id'].startswith({'off_ball_screens':'off_ball_screen-','picks':'pick-','handoffs':'handoff-'}[f]):continue
  c=ch.get(v['chanceId']);t,u,d,h=map(can,[v[k] for k in fs])
  if c and isinstance(v['frame'],int) and c['startFrame']<=v['frame']<=c['endFrame'] and v['offTeamId']==c['offTeamId'] and v['defTeamId']==c['defTeamId'] and t!=u and {t,u}<=set(map(can,c['offPlayerIds'])) and {d,h}<=set(map(can,c['defPlayerIds'])):expected.add(v['id'])
assert expected=={e['id'] for e in ev} and len(expected)==len(ev)
for e in ev:
 v=src[e['id']];f=F.index(e['family']);a,b=fields[f][:2];assert [e['target'],e['screener'],e['frame'],e['chance']]==[can(v[a]),can(v[b]),v['frame'],v['chanceId']]
 near=[]
 for i in by[e['chance']]:
  r=rows[i]
  if abs(r[2]-e['frame'])>25 or e['target'] not in r[4][:5] or e['screener'] not in r[4][:5]:continue
  near.append(i)
  if abs(r[2]-e['frame'])<=10:truth[i,pairs.index((r[4].index(e['target']),r[4].index(e['screener']))),f]=True
 assert e['observable25']==bool(near) and e['observable10']==any(abs(rows[i][2]-e['frame'])<=10 for i in near) and e['observable_direct25']==any(rows[i][7] for i in near)
assert np.array_equal(truth,Y)
rec={(r['mode'],r['model'],r['family'],r['game']):r for r in receipts};assert len(rec)==153
for mode,kind in enumerate(s['score_order']):
 for g in s['games']:
  train=set(s['games'])-{g} if kind=='held' else set(s['chron'][:s['chron'].index(g)])
  x=sc[mode,:,:,G==g];assert np.isfinite(x).all() if len(train)>=3 else np.isnan(x).all()
  if len(train)<3:continue
  for m in s['model_order']:
   for f in F:
    q=rec[kind,m,f,g];assert set(q['train'])==train and g not in train and q['positives']==int(Y.reshape(-1,3)[np.isin(G,list(train)),F.index(f)].sum());assert q['iterations']<500 and 0<=q['threshold']<=1
# audit trigger exact identity, threshold, causal refractory and exhaustive crossing reconstruction independently
last={};observed=collections.defaultdict(set)
for p in pred:
 i,j=p['row'],p['pair'];r=rows[i];a,b=pairs[j];assert (p['game'],p['chance'],p['frame'],p['target'],p['screener'])==(r[0],r[1],r[2],r[4][a],r[4][b])
 k=(p['mode'],p['model'],p['family'],p['game']);q=rec[k];v=sc[s['score_order'].index(k[0]),s['model_order'].index(k[1]),F.index(k[2]),i*P+j]
 assert float(v)==p['score'] and v>=q['threshold'];assert (i,j) not in observed[k];observed[k].add((i,j))
segments=[];seg=0
for i,r in enumerate(rows):
 if i==0 or r[1]!=rows[i-1][1] or r[2]-rows[i-1][2]!=5 or r[4]!=rows[i-1][4]:seg+=1
 segments.append(seg)
for k,q in rec.items():
 mode,m,f,g=k;v=sc[s['score_order'].index(mode),s['model_order'].index(m),F.index(f)].reshape(N,P)
 hits=np.argwhere((v>=q['threshold'])&(gs==g)[:,None]);accepted=set();last={}
 for i,j in hits:
  key=(segments[i],int(j))
  if rows[i][2]-last.get(key,-100000)>25:last[key]=rows[i][2];accepted.add((int(i),int(j)))
 assert accepted==observed[k]
for md in s['metrics']:
 if md['family'] not in F:continue
 mode=s['score_order'].index(md['mode']);m=s['model_order'].index(md['model']);f=F.index(md['family']);a=sc[mode,m,f];ok=np.isfinite(a);y=Y[:,:,f].ravel()
 assert abs(average_precision_score(y[ok],a[ok])-md['ap'])<1e-12 and abs(roc_auc_score(y[ok],a[ok])-md['auc'])<1e-12
 # independent greedy match over candidate temporal edges
 p=[p for p in pred if p['mode']==md['mode'] and p['model']==md['model'] and p['family']==md['family']]
 gset=set(G[ok]);e=[e for e in ev if e['family']==md['family'] and e['game'] in gset]
 byp=collections.defaultdict(list)
 for j,v in enumerate(e):byp[v['chance'],v['target'],v['screener']].append(j)
 for tol in [25,10]:
  edges=sorted((abs(a['frame']-e[j]['frame']),i,j) for i,a in enumerate(p) for j in byp[a['chance'],a['target'],a['screener']] if abs(a['frame']-e[j]['frame'])<=tol)
  aa=set();bb=set()
  for d,i,j in edges:
   if i not in aa and j not in bb:aa.add(i);bb.add(j)
  assert len(bb)==md['matched'+str(tol)]
result=dict(status='PASS',rows=N,pairs=N*P,valid_events=len(ev),labelled_pairs=Y.sum((0,1)).tolist(),fits=len(rec),triggers=len(pred),metrics=len(s['metrics']),scope='Source event identity and eligibility, point labels, score support, training isolation, exact trigger reapplication, AP/AUC and one-to-one counts. Numerical model bytes audited by isolated replay; no independent video truth.')
(out/'acceptance.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(result)
# Game-level sensitivity: paired AP differences and event-level agreement, no tuning.
game_metrics=[]
for mode,kind in enumerate(s['score_order']):
 for g in s['chron']:
  idx=G==g
  if not np.isfinite(sc[mode,0,0,idx]).all():continue
  for fi,f in enumerate(F):
   y=Y[:,:,fi].ravel()[idx]
   if not y.any():continue
   v=[float(average_precision_score(y,sc[mode,m,fi,idx])) for m in range(3)]
   game_metrics.append(dict(mode=kind,game=g,family=f,instant_ap=v[0],causal_ap=v[1],retrospective_ap=v[2],positive=int(y.sum())))
# Independently reconstruct pair co-occurrence qualification: nearest greedy matching per key.
def matched(p,e):
 by=collections.defaultdict(list)
 for j,a in enumerate(e):by[a['chance'],a['family'],a['target'],a['screener']].append(j)
 edges=sorted((abs(a['frame']-e[j]['frame']),i,j) for i,a in enumerate(p) for j in by[a['chance'],a['family'],a['target'],a['screener']] if abs(a['frame']-e[j]['frame'])<=25)
 aa=set();bb={}
 for d,i,j in edges:
  if i not in aa and j not in bb:aa.add(i);bb[j]=i
 return bb
def clusters(e,lo,hi):
 by=collections.defaultdict(list)
 for j,a in enumerate(e):by[a['chance']].append(j)
 return [(i,j) for js in by.values() for i in js for j in js if i<j and (e[i]['target'],e[i]['screener'])!=(e[j]['target'],e[j]['screener']) and lo<=abs(e[i]['frame']-e[j]['frame'])<=hi]
for md in s['metrics']:
 if md['family']!='cooccurrence':continue
 mode=s['score_order'].index(md['mode']);m=s['model_order'].index(md['model']);gset=set(G[np.isfinite(sc[mode,m,0])]);e=[q for q in ev if q['game'] in gset];p=[q for q in pred if q['mode']==md['mode'] and q['model']==md['model']];a=matched(p,e)
 for name,lo,hi in [('concurrent',0,25),('sequential',26,75)]:
  c=clusters(e,lo,hi);obs=[(i,j) for i,j in c if e[i]['observable25'] and e[j]['observable25']];both=[(i,j) for i,j in obs if i in a and j in a];r=md[name]
  assert (len(c),len(obs),len(both),sum(abs(p[a[i]]['frame']-p[a[j]]['frame'])<=25 for i,j in both))==(r['source'],r['observable'],r['both_matched'],r['both_predicted_within25'])
  assert len(clusters(p,lo,hi))==md['predicted_'+name]
rng=np.random.default_rng(20261218);comparisons=[]
for mode in s['score_order']:
 for f in F:
  d=np.array([q['causal_ap']-q['instant_ap'] for q in game_metrics if q['mode']==mode and q['family']==f]);boot=d[rng.integers(len(d),size=(20000,len(d)))].mean(1)
  comparisons.append(dict(mode=mode,family=f,n_games=len(d),mean_game_ap_delta=float(d.mean()),improved=int((d>0).sum()),bootstrap95=np.quantile(boot,[.025,.975]).tolist()))
(out/'game_diagnostics.json').write_text(json.dumps(dict(game_metrics=game_metrics,comparisons=comparisons,cooccurrence_audit='PASS'),indent=2,sort_keys=True)+'\n')
print('PASS independent cooccurrence and game sensitivity')
