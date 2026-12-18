"""Independent population, split, numerical calibration and prediction audit."""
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
s=read(out/'summary.json');r=read(out/'fit_receipts.json');a=load(out/'predictions.npy.gz');inner=load(out/'inner_predictions.npy.gz');masks=load(out/'masks.npy.gz');chron=sorted(dates,key=dates.get)
cm={k:masks[:,i] for i,k in enumerate(s['cohorts'])}
for k,m in tac.items():assert np.array_equal(m,cm[k])
assert np.array_equal(cm['clock_le3'],clock<=3) and np.array_equal(cm['clock_3_8'],(clock>3)&(clock<=8))
p6e=read(root/'AdvantageX_AX6E/summary.json');m6e=load(root/'AdvantageX_AX6E/masks.npy.gz')
for k in set(cm)&set(p6e['mask_order']):assert np.array_equal(cm[k],m6e[:,p6e['mask_order'].index(k)]),k
reg=np.column_stack([cm[k] for k in s['regime_names']]).astype(float)
old=read(root/'AdvantageX_AX6F/summary.json');oldp=load(root/'AdvantageX_AX6F/predictions.npy.gz')
refs={'state_base':'hurdle_local_geometry','ax6f_joint_local':'joint_local_geometry','ax6f_local_role_shoot':'hurdle_local_role_shoot','ax6f_local_role_combined':'hurdle_local_role_combined'}
pools={k:{nm:a[:,ix] for nm,ix in p.items()} for k,p in s['prediction_layout'].items()}
def splitparts(v):
 ss=1-v[:,0];ls=logit(np.clip(ss,1e-12,1-1e-12));lt=np.log(np.maximum(v[:,1:4]/ss[:,None],1e-12));return ls,lt-lt.mean(1)[:,None]
def ep(v):return np.einsum('ij,ij->i',v[:,1:4],v[:,4:])
def check(x,z,tol=2e-12):assert np.max(np.abs(np.asarray(x)-np.asarray(z)))<=tol,(x,z)
def support(D,l,c,kind):
 return np.array([len(np.unique(c[abs(x)>1e-14]))>= (5 if kind==0 else 20) and (kind==0 or all(len(np.unique(c[(abs(x)>1e-14)&(l==j)]))>=5 for j in range(kind))) for x in D.T])
maxgrad=0.;maxpred=0.;maxprob=0.;numfits=0;checks=0;fallback=0
basekeys={(tuple(v['train']),tuple(v['test']),v['weight']) for v in r['base']}
assert len(basekeys)==len(r['base'])==124
for v in r['base']:
 assert not set(v['train'])&set(v['test'])
 assert v['n_train']==np.isin(g,v['train']).sum() and v['n_test']==np.isin(g,v['test']).sum()
offset=0
for v in s['inner_layout']:
 assert v['offset']==offset;offset+=v['length']
assert offset==len(inner)
for rec in r['outer']:
 k=rec['kind'];h=rec['outer'];tr=rec['training'];test=g==h;pool=pools[k]
 assert tr==[j for j in chron if (j!=h if k=='held' else dates[j]<dates[h])]
 for w in ('state','chance'):assert (tuple(sorted(tr)),(h,),w) in basekeys
 for split in rec['splits']:
  v=split['validation'];train=split['train'];assert v in tr and h not in train and v not in train
  assert train==[j for j in tr if (j!=v if k=='held' else dates[j]<dates[v])]
  for w in ('state','chance'):assert (tuple(sorted(train)),tuple(sorted(split['prediction_test'])),w) in basekeys
 m=np.isin(g,[q['validation'] for q in rec['splits']]);assert m.sum()==rec['inner_n'] and len(set(cid[m]))==rec['inner_chances'] and not (m&test).any()
 if rec['inner_games']<2:
  assert not rec['fits'];fallback+=test.sum()
  for name in s['models'][2:10]:assert np.array_equal(pool[name][test],pool['chance_base' if name.startswith('chance_') else 'state_base'][test])
  continue
 for name,fit in rec['fits'].items():
  bw='chance' if name.startswith('chance_') else 'state';calw='chance' if 'chance' in name else 'state';r1=next(q for q in s['inner_layout'] if q['kind']==k and q['outer']==h and q['weight']==bw)
  v=inner[r1['offset']:r1['offset']+r1['length']];assert len(v)==m.sum();p=v[:,:4];check(p.sum(1),1);assert ((v[:,4:]>=0)&(v[:,4:]<=cap)).all()
  D=np.column_stack([np.ones(m.sum()),reg[m]]) if fit['regime'] else np.ones((m.sum(),1));W=cw[m] if calw=='chance' else np.full(m.sum(),cw[m].sum()/m.sum());l=labels[m];ls,lt=splitparts(v);A=np.column_stack([D,ls]);beta=np.array(fit['binary']);ok=np.array(fit['binary_support']);assert np.array_equal(ok,support(A,l>0,ci[m],2)) and not np.any(beta[~ok])
  grad=A[:,ok].T@(W*(expit(ls+A@beta)-(l>0)))+10*beta[ok];maxgrad=max(maxgrad,float(np.max(abs(grad))) if len(grad) else 0)
  q=l>0;C=D[q];T=np.eye(3)[l[q]-1];B=np.array(fit['type']);ok=np.array(fit['type_support']);assert np.array_equal(ok,support(C,l[q]-1,ci[m][q],3)) and not np.any(B[~ok]);L=lt[q];scale=fit['type_scale'];res=W[q,None]*(softmax(L+C@B+scale*L,axis=1)-T)
  grad=C[:,ok].T@res+10*B[ok];maxgrad=max(maxgrad,float(np.max(abs(grad))) if grad.size else 0,abs(np.sum(res*L)+10*scale) if fit['type_scale_support'] else 0)
  for j,c in enumerate(cap,1):
   q=l==j;A=np.column_stack([D[q],v[q,j+3]/c]);b=np.array(fit['quality'][j-1]);ok=np.array(fit['quality_support'][j-1]);assert np.array_equal(ok,support(A,l[q],ci[m][q],0)&(len(set(ci[m][q]))>=20)) and not np.any(b[~ok]);grad=A[:,ok].T@(W[q]*(A@b+v[q,j+3]-y[m][q]))+10*b[ok];maxgrad=max(maxgrad,float(np.max(abs(grad))) if grad.size else 0)
  assert maxgrad<1e-7
  # reapply independent, using only recorded fit and test geometry mask.
  v=pool[bw+'_base'][test];ls,lt=splitparts(v);D=np.column_stack([np.ones(test.sum()),reg[test]]) if fit['regime'] else np.ones((test.sum(),1))
  ss=expit(ls+np.clip(np.column_stack([D,ls])@beta,-.5,.5));tt=softmax(lt+np.clip(D@B+scale*lt,-.5,.5),axis=1);pp=np.column_stack([1-ss,ss[:,None]*tt])
  qq=np.column_stack([np.clip(v[:,j+3]+np.clip(np.column_stack([D,v[:,j+3]/c])@fit['quality'][j-1],-.15,.15),0,c) for j,c in enumerate(cap,1)])
  targets={'state_global': [('state_global_prob',pp,v[:,4:]),('state_global_quality',v[:,:4],qq),('state_global_full',pp,qq)]}.get(name,[(('state_regime_full' if name=='state_regime' else name),pp,qq)])
  for target,p,q in targets:
   err=float(abs(pool[target][test]-np.column_stack([p,q])).max());maxpred=max(maxpred,err);assert err<1e-12
  numfits+=1
for k,pool in pools.items():
 sel=np.ones(n,bool) if k=='held' else np.isin(g,chron[3:]);cs={**cm,'calibration_supported':~masks[:,-2 if k=='held' else -1]}
 for name,v in pool.items():
  if name in refs:assert np.array_equal(v[sel],oldp[:,old['prediction_layout'][k][refs[name]]][sel])
  assert np.isnan(v[~sel]).all() and np.isfinite(v[sel]).all()
  maxprob=max(maxprob,float(abs(v[sel,:4].sum(1)-1).max()));assert maxprob<1e-12 and (v[sel,:4]>=0).all() and ((v[sel,4:]>=0)&(v[sel,4:]<=cap)).all()
  for c,m in cs.items():
   m=m&sel
   if not m.any():continue
   row=s['metrics'][k][name][c];l=labels[m];w=cw[m];ev=ep(v[m]);err=(ev-y[m])**2;ll=-np.log(v[m,:4][np.arange(m.sum()),l]);assert row['n']==m.sum() and row['chances']==len(set(cid[m]));check(row['rmse'],np.sqrt(err.mean()));check(row['chance_rmse'],np.sqrt(np.average(err,weights=w)));check(row['logloss'],ll.mean());check(row['bias'],np.mean(ev-y[m]));check(row['chance_bias'],np.average(ev-y[m],weights=w))
   for j,t in enumerate(['no_shot','three','rim','other_two']):
    d=row['types'][t];check(d['observed'],np.mean(l==j));check(d['predicted'],v[m,j].mean())
    if j:check(d['predicted_contribution'],np.mean(v[m,j]*v[m,j+3]));check(d['target_contribution'],np.mean(y[m]*(l==j)))
   checks+=1
result=dict(status='PASS',source_rows=n,source_chances=len(counts),outer_folds=len(r['outer']),base_fits=len(basekeys),calibrator_fits=numfits,inner_prediction_rows=len(inner),exact_fallback_states=int(fallback),source_tactical_masks=len(tac),metric_cohorts=checks,max_gradient=maxgrad,max_reapplication_error=maxpred,max_probability_conservation_error=maxprob,prior_comparators_exact=True)
(out/'acceptance.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(result)
