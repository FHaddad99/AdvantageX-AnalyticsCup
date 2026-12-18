"""Independent state/score/causal emission and prior-only selection audit."""
import sys,pathlib,json,gzip,zipfile,csv,io,collections,itertools
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:]);p=root/'AdvantageX_AX6J'
def read(d,n):return json.loads((d/n).read_text())
s=read(p,'summary.json');e=read(p,'events.json');config=read(out,'grid.json');grid=read(out,'grid_metrics.json');sel=read(out,'selection.json');pred=read(out,'triggers.json');summary=read(out,'summary.json')
F=s['family_order'];games=s['chron'][3:];assert len(config)==36 and len(grid)==len(config)*len(games)*len(F);cfg={c['name']:c for c in config}
rec={(q['game'],q['family']):q['threshold'] for q in read(p,'fit_receipts.json') if q['mode']=='forward' and q['model']=='causal'}
with gzip.open(p/'score.npy.gz','rb') as f:sc=np.load(f,allow_pickle=False)[1,1].reshape(3,s['population'],20).copy()
z=zipfile.ZipFile(base);alias={int(q['player_id']):int(q['canonical_player_id']) for q in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))};can=lambda x:alias.get(x,x)
ch={}
for g in s['games']:
 for c in json.loads(z.read(f'{g}_dynamic_events.json'))['chances']:
  if c.get('usable') and len(c['offPlayerIds'])==5 and len(c['offPlayerIds']+c['defPlayerIds'])==10 and len(set(map(can,c['offPlayerIds']+c['defPlayerIds'])))==10 and c['endFrame']>c['startFrame']:ch[c['id']]=c
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f:rows=[q for l in f if (q:=json.loads(l))[1] in ch]
rows.sort(key=lambda q:tuple(q[:3]));assert len(rows)==s['population']
pairs=[(a,b) for a in range(5) for b in range(5) if a!=b];gs=np.array([q[0] for q in rows]);frame=np.array([q[2] for q in rows]);segment=[0]*len(rows)
for i in range(1,len(rows)):segment[i]=segment[i-1]+int(rows[i][1]!=rows[i-1][1] or rows[i][2]-rows[i-1][2]!=5 or rows[i][4]!=rows[i-1][4])
gdict={(q['game'],q['family'],q['config']):q for q in grid};assert len(gdict)==len(grid);selection={(q['game'],q['family']):q for q in sel}
def rank(fs,prior,name):
 q=[gdict[g,fs,name] for g in prior];n=sum(v['pred'] for v in q);m=sum(v['events'] for v in q);t=sum(v['tp10'] for v in q)
 return (2*t/(n+m),2*sum(v['tp25'] for v in q)/(n+m),t/n if n else 0) if n+m else (0,0,0)
for g in games:
 prior=games[:games.index(g)]
 for f in F:
  q=selection[g,f];assert q['training_games']==prior
  best=max(config,key=lambda c:rank(f,prior,c['name']))['name'] if prior else 'baseline';assert best==q['config']
  if prior:assert np.allclose(q['objective'],rank(f,prior,best),atol=0,rtol=0)
# independent detection: reconstruct low score runs with sequential state machine, then emit
def emit(g,f,policy):
 v=sc[F.index(f)];q=cfg[policy];t=rec[g,f];t=t*q['mult']/(1-t+t*q['mult']);l=t*q['low']/(1-t+t*q['low'])
 ix=np.flatnonzero(gs==g);a0,b0=ix[0],ix[-1]+1;output=[]
 for j in range(20):
  x=v[:,j];lastseg=-1;lastframe=-100000;run=[];runs=[]
  for i in np.flatnonzero(x[a0:b0]>=l)+a0:
   if run and (i!=run[-1]+1 or segment[i]!=segment[run[-1]]):runs.append(run);run=[]
   run.append(i)
  if run:runs.append(run)
  for run in runs:
   eligible=[i for i in run if x[i]>=t]
   if not eligible:continue
   if q['kind']=='repeat':
    for i in eligible:
     if segment[i]!=lastseg or frame[i]-lastframe>25:output.append((i,j,i,run[0],run[-1],len(run)));lastseg=segment[i];lastframe=frame[i]
   elif q['kind']=='first':i=eligible[0];output.append((i,j,i,run[0],run[-1],len(run)))
   elif q['kind']=='confirm':
    for k in range(1,len(eligible)):
     if eligible[k]==eligible[k-1]+1:output.append((eligible[k],j,eligible[k-1],run[0],run[-1],len(run)));break
   else:
    i=eligible[0]
    for n in [1,2,3]:
     h=i+n
     if h>=b0 or segment[h]!=segment[i]:break
     if x[h]<x[h-1] or n==3:output.append((h,j,i,run[0],run[-1],len(run)));break
 return sorted(output)
def key(q):return q['chance'],q['family'],q['target'],q['screener']
def match(p,e,t):
 by=collections.defaultdict(list)
 for j,q in enumerate(e):by[key(q)].append(j)
 a=set();b=set();matched=[]
 for d,i,j in sorted((abs(q['frame']-e[j]['frame']),i,j) for i,q in enumerate(p) for j in by[key(q)] if abs(q['frame']-e[j]['frame'])<=t):
  if i not in a and j not in b:a.add(i);b.add(j);matched.append((i,j))
 return matched
ntr=0;cached={}
for mode,ps in pred.items():
 for g in games:
  for f in F:
   name=selection[g,f]['config'] if mode=='selected' else 'baseline' if mode=='baseline' else mode+'_1_0.65'
   q=[q for q in ps if q['game']==g and q['family']==f];k=(g,f,name)
   if k not in cached:cached[k]=emit(*k)
   exp=cached[k];assert len(q)==len(exp)
   for v,(i,j,st,lo,hi,n) in zip(q,exp):
    a,b=pairs[j];row=rows[i];assert (v['row'],v['pair'],v['frame'],v['chance'],v['target'],v['screener'])==(i,j,row[2],row[1],row[4][a],row[4][b])
    assert v['score']==float(sc[F.index(f),i,j]) and v['direct']==row[7]
    assert (v['onset'],v['episode_start'],v['episode_end'],v['episode_samples'])==(frame[st],frame[lo],frame[hi],n)
    assert v['onset']<=v['frame'] and segment[st]==segment[i]==segment[lo]==segment[hi]
   ev=[a for a in e if a['game']==g and a['family']==f];m=gdict[k]
   for t in [5,10,25]:assert len(match(q,ev,t))==m['tp'+str(t)]
   ntr+=len(q)
# validate aggregate metrics including concurrent exact pair identities
def clusters(q,lo,hi):
 by=collections.defaultdict(list)
 for i,v in enumerate(q):by[v['chance']].append(i)
 return [(i,j) for js in by.values() for i,j in itertools.combinations(js,2) if (q[i]['target'],q[i]['screener'])!=(q[j]['target'],q[j]['screener']) and lo<=abs(q[i]['frame']-q[j]['frame'])<=hi]
for m in summary['metrics']:
 games0=games if m['mode']=='forward' else games[1:]
 pp=[q for q in pred[m['model']] if q['game'] in games0 and (m['family']=='all' or q['family']==m['family'])];ee=[q for q in e if q['game'] in games0 and (m['family']=='all' or q['family']==m['family'])]
 assert m['events']==len(ee) and m['pred']==len(pp)
 for t in [5,10,25]:assert m['tp'+str(t)]==len(match(pp,ee,t))
 if m['family']=='all':
  ma=dict(match(pp,ee,25))
  for name,lo,hi in [('concurrent',0,25),('sequential',26,75)]:
   pc=clusters(pp,lo,hi);ec=set(clusters(ee,lo,hi));tp=sum(i in ma and j in ma and tuple(sorted((ma[i],ma[j]))) in ec for i,j in pc);v=m[name]
   assert (len(pc),len(ec),tp)==(v['pred'],v['source'],v['matched'])
result=dict(status='PASS',states=len(rows),pair_states=len(rows)*20,grid_configs=len(config),grid_rows=len(grid),selections=len(sel),saved_triggers=ntr,independent_policy_reapplications=len(cached),aggregate_rows=len(summary['metrics']),scope='Authenticated AX6J scores; independent causal emission reapplication, preceding-game policy selection, identity, timing, one-to-one and concurrent/sequence metrics. Other grid results reproduced by isolated rerun. No independent video.')
(out/'acceptance.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(result,flush=True)
