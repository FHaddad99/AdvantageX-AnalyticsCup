"""Independent replay audit of saved profile counts and prediction metrics."""
import sys,pathlib,zipfile,json,gzip,csv,io,collections,math
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:])
def rd(p):
 with gzip.open(p,'rt') as f:return [json.loads(l) for l in f]
rows=rd(root/'AdvantageX_AX5B/rows.jsonl.gz');snap=rd(out/'profiles.jsonl.gz');s=json.loads((out/'summary.json').read_text())
with gzip.open(out/'predictions.npy.gz','rb') as f:arr=np.load(f,allow_pickle=False)
from sklearn.metrics import roc_auc_score
with gzip.open(out/'masks.npy.gz','rb') as f:mask_arr=np.load(f,allow_pickle=False)
with gzip.open(root/'AdvantageX_AX6D/predictions.npy.gz','rb') as f:old=np.load(f,allow_pickle=False)
names=s['prediction_model_order'];K=len(names)*2
assert arr.shape==(55013,2*K) and mask_arr.shape==(55013,len(s['mask_order']))
assert np.isfinite(arr[:,:K]).all()
good=np.isfinite(old[:,14]);assert np.isfinite(arr[good,K:]).all() and np.isnan(arr[~good,K:]).all()
g=np.array([r['game'] for r in rows]);y=np.array([r['y'] for r in rows]);shot=np.array([r['shot'] for r in rows]);cset={r['chance'] for r in rows};assert len(snap)==len(cset)==1581 and {q['chance'] for q in snap}==cset
assert np.all((arr[:,:K:2]>=0)&(arr[:,:K:2]<=3)) and np.all((arr[:,1:K:2]>=0)&(arr[:,1:K:2]<=1))
assert np.all((arr[good,K::2]>=0)&(arr[good,K::2]<=3)) and np.all((arr[good,K+1::2]>=0)&(arr[good,K+1::2]<=1))
c=collections.Counter(r['chance'] for r in rows);cw=np.array([1/c[r['chance']] for r in rows]);masks={k:mask_arr[:,j] for j,k in enumerate(s['mask_order'])}
checked=0;fallback={}
for kind,offset,valid,geom in [('held',0,np.ones(len(rows),bool),old[:,2:4]),('forward',K,good,old[:,14:16])]:
 P={'geometry':geom};P.update({m:arr[:,offset+j*2:offset+j*2+2] for j,m in enumerate(names)})
 for m,p in P.items():
  for k,mk in masks.items():
   sel=mk&valid
   if not sel.any():continue
   rec=s['models'][kind][m][k];e=(p[sel,0]-y[sel])**2
   assert rec['n']==sel.sum()
   assert abs(np.sqrt(e.mean())-rec['rmse'])<1e-12
   assert abs(np.sqrt(np.average(e,weights=cw[sel]))-rec['chance_balanced_rmse'])<1e-12
   assert abs(np.mean((p[sel,1]-shot[sel])**2)-rec['brier'])<1e-12
   assert abs(np.mean(p[sel,0]-y[sel])-rec['bias'])<1e-12
   if rec['auc'] is not None:assert abs(roc_auc_score(shot[sel],p[sel,1])-rec['auc'])<1e-12
   checked+=1
  ref=s['matched_reference'].get(m,'geometry')
  if m in ['geometry','geometry_chance','local_geometry_state','local_geometry_chance']:continue
  assert np.max(abs(p[valid,0]-P[ref][valid,0]))<=.10000000001
  from scipy.special import logit
  a=p[valid,1];b=P[ref][valid,1]
  q=(a>0)&(a<1)&(b>0)&(b<1)
  assert q.all() and np.max(abs(logit(a[q])-logit(b[q])))<=.35000000001
  if m=='pregame_combined':cold=masks['cold_pregame']&valid
  elif m in ['combined','local_state_combined','local_chance_combined','chance_combined','state_combined']:cold=masks['cold_combined']&valid
  elif m.endswith('shoot'):cold=~masks['active_shoot']&valid
  elif m=='personnel':cold=~masks['active_personnel']&valid
  elif m=='scheme':cold=~masks['active_scheme']&valid
  else:continue
  assert np.allclose(p[cold],P[ref][cold],rtol=0,atol=1e-12), (kind,m)
  fallback[kind+'_'+m]=int(cold.sum())
# Old ten counting fields and team counts must remain identical; new counts reconciled below.
prior={r['chance']:r for r in rd(root/'AdvantageX_AX6D/profiles.jsonl.gz')}
for r in snap:
 a=prior[r['chance']]
 for k in ('pregame_counts','online_counts'):assert np.array_equal(np.array(r[k])[:,:10],a[k]),(r['chance'],k)
 for k in ('pregame_scheme','online_scheme','offensive_players'):assert r[k]==a[k],(r['chance'],k)
z=zipfile.ZipFile(base);alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))};can=lambda p:alias.get(p,p)
dates={int(a):b for a,b in s['chronology']};ev={gg:json.loads(z.read(f'{gg}_dynamic_events.json')) for gg in dates}
# Independently construct records for eligible completed chances and their offensive events.
history=[];B=['over','under','switch','blitz','ice','other'];S=['soft','show','switch','blitz','ice','other']
for gg,e in ev.items():
 by=collections.defaultdict(list)
 for fam in ('shots','touches','drives','picks','handoffs','off_ball_screens','passes'):
  for q in e[fam]:by[q['chanceId']].append((fam,q))
 for c in e['chances']:
  of={can(p) for p in c['offPlayerIds']};de={can(p) for p in c['defPlayerIds']}
  if not c.get('usable') or c['endFrame']<=c['startFrame'] or len(of)!=5 or len(de)!=5 or of&de:continue
  a={p:np.array([1]+[0]*11) for p in of};t=np.zeros(13,int)
  for fam,q in by[c['id']]:
   f=q.get('startFrame',q.get('frame'));end=q.get('endFrame',f)
   if not isinstance(f,int) or not isinstance(end,int) or not c['startFrame']<=f<=end<=c['endFrame'] or (q.get('offTeamId'),q.get('defTeamId'))!=(c['offTeamId'],c['defTeamId']):continue
   if fam=='shots':
    p=can(q.get('shooterId'))
    if p in of and not q.get('fouled'):a[p][1:6]+=[1,int(bool(q.get('three'))),int(bool(q.get('three') and q.get('outcome'))),int(bool(q.get('three') and q.get('catchAndShoot'))),int(q.get('region')=='ra')]
   elif fam in ('touches','drives','off_ball_screens'):
    col,field={'touches':(7,'playerId'),'drives':(6,'ballhandlerId'),'off_ball_screens':(9,'screenerId')}[fam];p=can(q.get(field))
    if p in of:a[p][col]+=1
   elif fam=='passes':
    p=can(q.get('passerId'))
    if p in of and q.get('complete') and not q.get('inbounds'):
     a[p][10]+=1
     a[p][11]+=bool(q.get('assistOpp'))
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
 gg=q['game'];c=lookup[q['chance']];pre=np.zeros((5,12),int);online=pre.copy();pt=np.zeros(13,int);ot=pt.copy()
 for h,cid,st,end,team,a,t in history:
  if not (dates[h]<dates[gg] or (h==gg and end<c['startFrame'])):continue
  assert cid!=q['chance']
  v=np.array([a.get(p,np.zeros(12,int)) for p in q['offensive_players']]);online+=v
  if team==c['defTeamId']:ot+=t
  if h!=gg:
   pre+=v
   if team==c['defTeamId']:pt+=t
 assert np.array_equal(pre,q['pregame_counts']) and np.array_equal(online,q['online_counts']) and np.array_equal(pt,q['pregame_scheme']) and np.array_equal(ot,q['online_scheme']),q['chance']
receipts=json.loads((out/'fit_receipts.json').read_text());assert len(receipts)==17*15 and max(r['logit_gradient_inf'] for r in receipts)<=1e-8
report=dict(solver_fits=len(receipts),max_logit_gradient_inf=max(r['logit_gradient_inf'] for r in receipts),status='PASS',rows=len(rows),profile_snapshots_checked=len(snap),metric_cohorts_reconciled=checked,forward_states=int(good.sum()),strict_prior_source_reconciliation='all chance snapshots; AX6D ten count fields unchanged',fallback_checks=fallback,prediction_caps='all residual variants pass 0.10 expected-point and 0.35 logit caps',model_count_including_geometry=1+len(names))
(out/'acceptance.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n');print(json.dumps(report))
