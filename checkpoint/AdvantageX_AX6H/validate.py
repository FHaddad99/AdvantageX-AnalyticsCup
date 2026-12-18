"""Independent source target, assignment, split, prediction and metric audit."""
import sys,pathlib,zipfile,gzip,json,csv,io,collections
import numpy as np
from scipy.special import expit,logit,softmax
base,root,out=map(pathlib.Path,sys.argv[1:])
def read(p):return json.loads(p.read_text())
def load(p):
 with gzip.open(p,'rb') as f:return np.load(f,allow_pickle=False)
with gzip.open(root/'AdvantageX_AX5B/rows.jsonl.gz','rt') as f:rows=[json.loads(l) for l in f]
n=len(rows);g=np.array([r['game'] for r in rows]);cid=np.array([r['chance'] for r in rows]);f=np.array([r['frame'] for r in rows]);y=np.array([r['y'] for r in rows]);clock=np.array([r['context'][0] for r in rows])
_,ci,counts=np.unique(cid,return_inverse=True,return_counts=True);cw=1/counts[ci];cap=np.array([3,2,2]);z=zipfile.ZipFile(base);dates={};source={};shotlist=collections.defaultdict(list);tac=collections.defaultdict(lambda:np.zeros(n,bool));alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))};can=lambda p:alias.get(p,p)
for h in sorted(set(g)):
 validcids=set(cid[g==h]);dates[h]=json.loads(z.read(f'{h}_game_data.json'))['date'];e=json.loads(z.read(f'{h}_dynamic_events.json'))
 for c in e['chances']:source[c['id']]=c
 for q in e['shots']:shotlist[q['chanceId']].append(q)
 for fam in ['drives','picks','handoffs','off_ball_screens']:
  for q in e[fam]:
   c=source[q['chanceId']];a=q.get('startFrame',q.get('frame'));b=q.get('endFrame',a);k=c['id']
   if k not in validcids:continue
   if not isinstance(a,int) or not isinstance(b,int) or not c['startFrame']<=a<=b<=c['endFrame'] or q.get('offTeamId')!=c['offTeamId'] or q.get('defTeamId')!=c['defTeamId']:continue
   fields={'drives':(('ballhandlerId',),('ballhandlerDefId',)),'picks':(('ballhandlerId','screenerId'),('ballhandlerDefId','screenerDefId')),'handoffs':(('setterId','receiverId'),('setterDefId','receiverDefId')),'off_ball_screens':(('cutterId','screenerId'),('cutterDefId','screenerDefId'))}[fam]
   if not all(can(q.get(v)) in set(map(can,c[roster])) for group,roster in zip(fields,['offPlayerIds','defPlayerIds']) for v in group):continue
   m=(cid==k)&(f>=a)&(f<=(b if fam=='drives' else a+25));tac['provider_'+fam]|=m
   if fam in ('picks','handoffs'):
    fields=('bhrDefType','scrDefType') if fam=='picks' else ('receiverDefType','setterDefType')
    for role,v in zip(('handler','screener'),fields):tac['provider_coverage_'+role+'_'+str(q.get(v))]|=m
labels=np.zeros(n,int)
for i,r in enumerate(rows):
 shots=sorted(shotlist[r['chance']],key=lambda q:q['startFrame']);assert not any(q['startFrame']<=r['frame'] for q in shots)
 q=next((q for q in shots if r['frame']<q['startFrame']<=r['frame']+75 and q['startFrame']<source[r['chance']]['endFrame']),None)
 if q:
  assert not q['fouled'] and q['shotQuality'] is not None and q['region'] is not None
  labels[i]=1 if q['three'] else 2 if q['region']=='ra' else 3
  assert abs(y[i]-q['shotQuality']/100*(3 if q['three'] else 2))<1e-12
 else:assert y[i]==0
assert np.array_equal(labels,load(root/'AdvantageX_AX6F/labels.npy.gz'))
from scipy.optimize import linear_sum_assignment
s=read(out/'summary.json');r=read(out/'fit_receipts.json');pr=read(out/'profile_receipts.json')
a=load(out/'predictions.npy.gz');masks=load(out/'masks.npy.gz');A=load(out/'assignment.npy.gz');cm=dict(zip(s['mask_names'],masks.T))
prior=read(root/'AdvantageX_AX6G/summary.json');old=load(root/'AdvantageX_AX6G/predictions.npy.gz');oldm=load(root/'AdvantageX_AX6G/masks.npy.gz')
for k,m in tac.items():assert np.array_equal(m,cm[k])
for k in set(cm)&set(prior['cohorts']):assert np.array_equal(cm[k],oldm[:,prior['cohorts'].index(k)])
keys={(x['game'],x['chance'],x['frame']):i for i,x in enumerate(rows)}
states=[None]*n
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f0:
 for line in f0:
  x=json.loads(line);i=keys.get(tuple(x[:3]))
  if i is not None:states[i]=x
assert all(x is not None for x in states)
mt=collections.defaultdict(list);hoop={}
for h in dates:
 e=json.loads(z.read(f'{h}_dynamic_events.json'))
 for q in e['matchups']:mt[q['chanceId']].append(q)
 for q in e['possessions']:hoop[q['id']]=q['leftHoop']
match=np.zeros((n,5),bool);partial=np.zeros_like(match);complete=np.zeros(n,bool);qual=np.zeros_like(match);helper=np.zeros_like(match)
maxmargin=0.;maxgate=0.
for i,x in enumerate(states):
 xyz=np.asarray(x[5]);o=xyz[:5];d=xyz[5:];C=np.sqrt(((o[:,None,:]-d[None,:,:])**2).sum(2));oo,dd=linear_sum_assignment(C);j=A[i,:5].astype(int)
 opt=C[oo,dd].sum();assert abs(C[oo,j].sum()-opt)<1e-10 and len(set(j))==5
 alternatives=[]
 for k,l in zip(oo,dd):
  V=C.copy();V[k,l]=np.inf;u,v=linear_sum_assignment(V);alternatives.append(C[u,v].sum())
 margin=min(alternatives)-opt;maxmargin=max(maxmargin,abs(margin-A[i,5]))
 np.testing.assert_allclose(C[oo,j],A[i,6:11],atol=1e-12,rtol=0)
 carrier=x[4].index(x[3]);q=(margin>=2)&(C[oo,j]<=12)&(oo!=carrier);qual[i]=q;assert np.array_equal(q,A[i,11:16])
 c=source[x[1]];rim=np.array([-41.75 if hoop[c['possessionId']] else 41.75,0]);ball=o[carrier];axis=rim-ball;length=np.linalg.norm(axis);axis/=max(length,1e-9);rel=d[j]-ball;along=rel@axis;lat=np.linalg.norm(rel-along[:,None]*axis,axis=1)
 gate=q*np.clip((C[oo,j]-3)/7,0,1)*np.maximum(np.clip((12-np.linalg.norm(rel,axis=1))/8,0,1),(along>0)&(along<length)&(lat<=6));maxgate=max(maxgate,float(abs(gate-A[i,16:21]).max()));helper[i]=gate>=.1
 ids=list(map(can,x[4]));truth=np.full(5,-1)
 for k in range(5):
  opts={ids[5:].index(can(t['defPlayerId'])) for t in mt[x[1]] if t['startFrame']<=x[2]<=t['endFrame'] and can(t['offPlayerId'])==ids[k] and can(t['defPlayerId']) in ids[5:]}
  if len(opts)==1:truth[k]=opts.pop()
 partial[i]=truth>=0;complete[i]=partial[i].all() and len(set(truth))==5;match[i]=truth==j
 assert np.array_equal(truth,A[i,21:26]) and np.array_equal(partial[i],A[i,26:31]) and complete[i]==A[i,31]
assert maxmargin<1e-10 and maxgate<1e-10
assert np.array_equal(qual.any(1),cm['qualified_offball']) and np.array_equal(helper.any(1),cm['help_geometry']) and np.array_equal(complete,cm['provider_complete_matchup'])
folds=read(root/'AdvantageX_AX6G/fit_receipts.json')['outer']
expected={(v['outer'],(v['outer'],)) for v in folds}
for v in folds:
 if v['inner_games']>=2:expected.update((j['validation'],tuple(sorted((v['outer'],j['validation'])))) for j in v['splits'])
assert len(pr)==len(expected)==len({(x['game'],tuple(x['excluded'])) for x in pr})
for x in pr:
 h=x['game'];ex=tuple(x['excluded']);assert (h,ex) in expected
 assert x['allowed_earlier_games']==[j for j in sorted(dates,key=dates.get) if dates[j]<dates[h] and j not in ex]
 assert h in ex and x['rows']==(g==h).sum() and x['chances']==len(set(cid[g==h]))
pool={k:{w:{nm:a[:,ix] for nm,ix in z.items()} for w,z in p.items()} for k,p in s['layout'].items()}
def ep(v):return np.einsum('ij,ij->i',v[:,1:4],v[:,4:])
def check(x,y):np.testing.assert_allclose(x,y,atol=2e-12,rtol=0)
maxprob=0;maxbinary=0;maxtype=0;checks=0;exactfallback=0;fitcount=0;pergame={}
for k,P in pool.items():
 sel=np.isfinite(P['state']['base'][:,0]);cs={**{c:cm[c] for c in s['cohort_names']},**{c:cm[k+'_'+c] for c in s['support_names']},'nested_supported':~cm[k+'_fallback']}
 M=match;D=s['matchup_diagnostic'][k]
 for mask,name in [(sel[:,None]&partial,'slot_match_rate'),(sel[:,None]&partial&qual,'qualified_offball_match_rate'),(sel[:,None]&partial&helper,'helper_match_rate')]:check(M[mask].mean(),D[name])
 check(M[sel&complete].all(1).mean(),D['complete_bijection_match_rate'])
 for w,Q in P.items():
  b=Q['base'];assert np.array_equal(b[sel],old[:,prior['prediction_layout'][k][w+'_base']][sel])
  pergame[k+'_'+w]={}
  for name,v in Q.items():
   assert np.isnan(v[~sel]).all() and np.isfinite(v[sel]).all() and (v[sel,:4]>=0).all() and np.array_equal(v[sel,4:],b[sel,4:])
   maxprob=max(maxprob,float(abs(v[sel,:4].sum(1)-1).max()))
   ref=b if name in ('base','base_role','help_geometry') else Q['help_geometry']
   m=sel&cm[k+'_fallback'];assert np.array_equal(v[m],b[m])
   if name!='base':
    p=v[sel,:4];t=ref[sel,:4];ds=logit(1-p[:,0])-logit(1-t[:,0]);maxbinary=max(maxbinary,float(abs(ds).max()))
    dt=np.log(p[:,1:4])-np.log(t[:,1:4]);maxtype=max(maxtype,float(np.ptp(dt,axis=1).max()))
    cold=~(cm['qualified_offball'] if name=='help_geometry' else cm[k+'_active_shoot'] if name=='help_shoot' else cm[k+'_active_interactions'] if name=='help_interactions' else cm[k+'_active_role']|cm[k+'_active_interactions'] if name=='help_full' else cm[k+'_active_role'])
    assert np.array_equal(v[sel&cold],ref[sel&cold])
   for c,m0 in cs.items():
    m=sel&m0
    if not m.any():continue
    t=s['metrics'][k][w][name][c];err=ep(v[m])-y[m];l=labels[m];p=v[m,:4];loss=-np.log(p[np.arange(len(l)),l])
    assert t['n']==m.sum() and t['chances']==len(set(cid[m]));check(t['rmse'],np.sqrt(np.mean(err**2)));check(t['chance_rmse'],np.sqrt(np.average(err**2,weights=cw[m])));check(t['logloss'],loss.mean());check(t['chance_logloss'],np.average(loss,weights=cw[m]));check(t['bias'],err.mean());check(t['chance_bias'],np.average(err,weights=cw[m]));check(t['class_pred'],p.mean(0));check(t['class_obs'],np.bincount(l,minlength=4));check(t['class_brier'],np.mean((p-np.eye(4)[l])**2,axis=0));checks+=1
   pergame[k+'_'+w][name]={str(h):dict(n=int((g==h).sum()),rmse=float(np.sqrt(np.mean((ep(v[g==h])-y[g==h])**2))),chance_rmse=float(np.sqrt(np.average((ep(v[g==h])-y[g==h])**2,weights=cw[g==h])))) for h in sorted(set(g[sel]))}
for x in r:
 f=next(v for v in folds if v['kind']==x['kind'] and v['outer']==x['outer']);assert x['inner_games']==[v['validation'] for v in f['splits']]
 Q=pool[x['kind']][x['weight']];m=g==x['outer']
 if not x['fits']:assert f['inner_games']<2;exactfallback+=int(m.sum())
 for nm,fr in x['fits'].items():
  assert fr['binary_gradient']<=1e-7 and fr['type_gradient']<=1e-7
  ref=Q['base'] if nm in ('base_role','help_geometry') else Q['help_geometry']
  assert np.array_equal(Q[nm][m,4:],ref[m,4:]);assert (Q[nm][m]==ref[m]).all(1).sum()>=fr['cold_test'];fitcount+=1
assert maxprob<1e-12 and maxbinary<=.35000000001 and maxtype<=.70000000001
result=dict(status='PASS',source_rows=n,source_chances=len(counts),outer_folds=len(folds),profile_receipts=len(pr),residual_fit_receipts=fitcount,metric_cohorts=checks,max_assignment_margin_error=maxmargin,max_help_gate_error=maxgate,max_probability_conservation=maxprob,max_binary_logit_delta=maxbinary,max_conditional_pairwise_log_ratio_delta=maxtype,exact_fallback_states=exactfallback//2,base_exact=True,per_game=pergame,scope='Source labels, geometry, annotation, splits, forecast invariants and metrics independently recomputed; profile count and optimizer receipts checked, exact reconstruction via separate replay.')
(out/'acceptance.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print({k:v for k,v in result.items() if k!='per_game'})
