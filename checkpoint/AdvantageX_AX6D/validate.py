"""Independent replay audit of saved profile counts and prediction metrics."""
import sys,pathlib,zipfile,json,gzip,csv,io,collections,math
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:])
def rd(p):
 with gzip.open(p,'rt') as f:return [json.loads(l) for l in f]
rows=rd(root/'AdvantageX_AX5B/rows.jsonl.gz');snap=rd(out/'profiles.jsonl.gz');s=json.loads((out/'summary.json').read_text())
with gzip.open(out/'predictions.npy.gz','rb') as f:arr=np.load(f,allow_pickle=False)
assert arr.shape==(55013,18) and np.isfinite(arr[:,:12]).all() and np.all((arr[:,:12]>=0)&(arr[:,:12]<=3))
g=np.array([r['game'] for r in rows]);y=np.array([r['y'] for r in rows]);cset={r['chance'] for r in rows};assert len(snap)==len(cset)==1581 and {q['chance'] for q in snap}==cset
for j,m in enumerate(['base','geometry','personnel','scheme','combined','pregame_combined']):
 assert abs(np.sqrt(np.mean((arr[:,2*j]-y)**2))-s['models'][m]['all']['rmse'])<1e-12
good=np.isfinite(arr[:,12]);assert np.isfinite(arr[good,12:]).all() and np.isnan(arr[~good,12:]).all()
for j,m in enumerate(['base','geometry','combined']):assert abs(np.sqrt(np.mean((arr[good,12+2*j]-y[good])**2))-s['forward'][m]['all']['rmse'])<1e-12
z=zipfile.ZipFile(base);alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))};can=lambda p:alias.get(p,p)
dates={int(a):b for a,b in s['chronology']};ev={gg:json.loads(z.read(f'{gg}_dynamic_events.json')) for gg in dates}
# Independently construct records for eligible completed chances and their offensive events.
history=[];B=['over','under','switch','blitz','ice','other'];S=['soft','show','switch','blitz','ice','other']
for gg,e in ev.items():
 by=collections.defaultdict(list)
 for fam in ('shots','touches','drives','picks','handoffs','off_ball_screens'):
  for q in e[fam]:by[q['chanceId']].append((fam,q))
 for c in e['chances']:
  of={can(p) for p in c['offPlayerIds']};de={can(p) for p in c['defPlayerIds']}
  if not c.get('usable') or c['endFrame']<=c['startFrame'] or len(of)!=5 or len(de)!=5 or of&de:continue
  a={p:np.array([1]+[0]*9) for p in of};t=np.zeros(13,int)
  for fam,q in by[c['id']]:
   f=q.get('startFrame',q.get('frame'));end=q.get('endFrame',f)
   if not isinstance(f,int) or not isinstance(end,int) or not c['startFrame']<=f<=end<=c['endFrame'] or (q.get('offTeamId'),q.get('defTeamId'))!=(c['offTeamId'],c['defTeamId']):continue
   if fam=='shots':
    p=can(q.get('shooterId'))
    if p in of and not q.get('fouled'):a[p][1:6]+=[1,int(bool(q.get('three'))),int(bool(q.get('three') and q.get('outcome'))),int(bool(q.get('three') and q.get('catchAndShoot'))),int(q.get('region')=='ra')]
   elif fam in ('touches','drives','off_ball_screens'):
    col,field={'touches':(7,'playerId'),'drives':(6,'ballhandlerId'),'off_ball_screens':(9,'screenerId')}[fam];p=can(q.get(field))
    if p in of:a[p][col]+=1
   else:
    h,sc,hd,sd,b,sf=('ballhandlerId','screenerId','ballhandlerDefId','screenerDefId','bhrDefType','scrDefType') if fam=='picks' else ('receiverId','setterId','receiverDefId','setterDefId','receiverDefType','setterDefType')
    p,q2=can(q.get(h)),can(q.get(sc))
    if p in of:a[p][8]+=1
    if q2 in of:a[q2][9]+=1
    if p in of and q2 in of and can(q.get(hd)) in de and can(q.get(sd)) in de:
     t[0]+=1;t[1+(B.index(q.get(b)) if q.get(b) in B else 5)]+=1;t[7+(S.index(q.get(sf)) if q.get(sf) in S else 5)]+=1
  history.append((gg,c['id'],c['startFrame'],c['endFrame'],c['defTeamId'],a,t))
lookup={c['id']:c for e in ev.values() for c in e['chances']}
# Every snapshot is checked against separate source accumulation, not build's cumulative cache.
for q in snap:
 gg=q['game'];c=lookup[q['chance']];pre=np.zeros((5,10),int);online=pre.copy();pt=np.zeros(13,int);ot=pt.copy()
 for h,cid,st,end,team,a,t in history:
  if not (dates[h]<dates[gg] or (h==gg and end<c['startFrame'])):continue
  assert cid!=q['chance']
  v=np.array([a.get(p,np.zeros(10,int)) for p in q['offensive_players']]);online+=v
  if team==c['defTeamId']:ot+=t
  if h!=gg:
   pre+=v
   if team==c['defTeamId']:pt+=t
 assert np.array_equal(pre,q['pregame_counts']) and np.array_equal(online,q['online_counts']) and np.array_equal(pt,q['pregame_scheme']) and np.array_equal(ot,q['online_scheme']),q['chance']
report=dict(status='PASS',rows=len(rows),profile_snapshots_checked=len(snap),model_rmse_reconciled=6,forward_model_rmse_reconciled=3,forward_states=int(good.sum()),strict_prior_source_reconciliation='all chance snapshots')
# Same held-game predictions: incremental comparison against geometry, resample games.
rng=np.random.default_rng(62029); gg=sorted(set(g));draw=rng.integers(0,len(gg),(10000,len(gg)));ns=np.array([(g==i).sum() for i in gg])
report['paired_geometry']={}
for j,m in enumerate(['base','geometry','personnel','scheme','combined','pregame_combined']):
 if j<2:continue
 delta=(arr[:,j*2]-y)**2-(arr[:,2]-y)**2
 sums=np.array([delta[g==i].sum() for i in gg]); bs=sums[draw].sum(1)/ns[draw].sum(1)
 report['paired_geometry'][m]=dict(mse_delta=float(sums.sum()/ns.sum()),bootstrap_95_mse_delta=np.quantile(bs,[.025,.975]).tolist(),games_improved=int((sums<0).sum()))
(out/'acceptance.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n');print(json.dumps(report))
