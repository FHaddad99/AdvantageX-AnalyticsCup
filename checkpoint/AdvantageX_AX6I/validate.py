"""AX6I independent source target, tactical cohorts, causal geometry and numerical audit."""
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
s=read(out/'summary.json');receipts=read(out/'fit_receipts.json')
X=load(out/'features.npy.gz');A=load(out/'temporal.npy.gz');P=load(out/'predictions.npy.gz');M=load(out/'masks.npy.gz');mask=dict(zip(s['mask_names'],M.T))
old=load(root/'AdvantageX_AX6H/assignment.npy.gz');prior=read(root/'AdvantageX_AX6G/summary.json');oldp=load(root/'AdvantageX_AX6G/predictions.npy.gz');inner=load(root/'AdvantageX_AX6G/inner_predictions.npy.gz')
for k,m in tac.items():assert np.array_equal(m,mask[k])
assert np.array_equal(mask['offball_and_primary'],tac['provider_off_ball_screens']&(tac['provider_picks']|tac['provider_handoffs']|tac['provider_drives']))
assert np.array_equal(mask['offball_and_onball'],tac['provider_off_ball_screens']&(tac['provider_picks']|tac['provider_handoffs']))
assert np.array_equal(mask['offball_and_drive'],tac['provider_off_ball_screens']&tac['provider_drives'])
keys={(x['game'],x['chance'],x['frame']):i for i,x in enumerate(rows)};states=[None]*n
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f0:
 for line in f0:
  x=json.loads(line);i=keys.get(tuple(x[:3]))
  if i is not None:states[i]=x
assert all(x is not None for x in states)
prev=A[:,0].astype(int);ass=A[:,1:6].astype(int);margin=A[:,6];qual=A[:,7:12].astype(bool);anchor=A[:,12:17].astype(int);age=A[:,17:22];donor=A[:,22:27];rot=A[:,27:32];recov=A[:,32:37];left=A[:,37:42];offp=A[:,42];onp=A[:,43];distinct=A[:,44];drive=A[:,45]
def check(x,y,tol=2e-12):np.testing.assert_allclose(x,y,atol=tol,rtol=0)
clip=lambda v:np.clip(v,0,1)
last={};mx=0.;maxfeature=0.
hoops={}
for h in dates:
 e=json.loads(z.read(f'{h}_dynamic_events.json'))
 for p in e['possessions']:hoops[p['id']]=p['leftHoop']
for i in sorted(range(n),key=lambda k:(cid[k],f[k])):
 x=states[i];xy=np.array(x[5]);o=xy[:5];de=xy[5:];cost=np.linalg.norm(o[:,None]-de[None,:,:],axis=2);j=ass[i];idx=np.arange(5);c=x[4].index(x[3]);other=idx!=c
 p=last.get(cid[i],-1);last[cid[i]]=i
 if p<0 or f[i]-f[p]!=5 or list(map(can,x[4]))!=list(map(can,states[p][4])):p=-1
 assert prev[i]==p
 C=cost.copy()
 if p>=0:C+=2*(np.arange(5)[None,:]!=ass[p,:,None])
 a,b=linear_sum_assignment(C);opt=C[a,b].sum();assert abs(C[idx,j].sum()-opt)<1e-10
 al=[]
 for ii,jj in zip(a,b):
  D=C.copy();D[ii,jj]=np.inf;aa,bb=linear_sum_assignment(D);al.append(C[aa,bb].sum())
 mm=min(al)-opt;mx=max(mx,abs(mm-margin[i]));assert np.array_equal(qual[i],(mm>=2)&(cost[idx,j]<=12))
 ij=old[i,:5].astype(int);sq=(old[i,5]>=2)&(cost[idx,ij]<=12);pair=np.zeros((5,5));on=np.zeros((5,5))
 for t in range(5):
  for k in range(5):
   if t==k or not sq[t]:continue
   v=clip((5-np.linalg.norm(o[t]-o[k]))/4)*clip((5-cost[k,ij[t]])/4)
   if t==c:on[t,k]=v
   elif k!=c:pair[t,k]=v
 dis=max([pair[t,k]*on[c,jj] for t in range(5) for k in range(5) for jj in range(5) if jj not in (t,k)]+[0.])
 check([pair.max(),on.max(),dis],[offp[i],onp[i],distinct[i]])
 rr=np.array([-41.75 if hoops[source[cid[i]]['possessionId']] else 41.75,0]);rd=np.linalg.norm(o-rr,axis=1);per=clip((rd-19)/4);g0=old[i,16:21];qq=old[i,11:16];stay=qq*clip((5-cost[idx,ij])/4)
 static=np.array([qq.mean(),g0.mean(),g0.max(),np.mean(g0*per),stay.mean(),pair.max(),pair.sum()/12,on.max(),on.sum()/4,(pair>.1).sum()/12]);maxfeature=max(maxfeature,float(abs(static-X[i,:10]).max()))
 if p<0:
  assert not X[i,10:34].any() and not age[i].any() and np.all(anchor[i]==-1)
  continue
 # Independently verify donor identity and age progression, backward-only movement and rolling screen context.
 po=np.array(states[p][5]);pc=states[p][4].index(states[p][3]);oldcost=np.linalg.norm(po[:5,None]-po[None,5:],axis=2)
 h=np.where(anchor[p]>=0,anchor[p],ass[p]);od=oldcost[idx,h];nd=cost[idx,h];pq=(qual[p]&other)|((anchor[p]>=0)&(age[p]>0)&other)
 rel=de[h]-o[c];axis=rr-o[c];length=np.linalg.norm(axis);unit=axis/max(length,1e-9);along=rel@unit;lat=np.linalg.norm(rel-along[:,None]*unit,axis=1)
 gate=pq*clip((nd-3)/7)*np.maximum(clip((12-np.linalg.norm(rel,axis=1))/8),(along>0)&(along<length)&(lat<=6))
 dn=gate*np.maximum(clip((nd-od)/3),(age[p]>0).astype(float));ex=gate*clip((nd-5)/7)
 othercost=cost.copy();othercost[idx,h]=np.inf;alt=othercost.argmin(1);gap=cost[idx,alt];rg=ex*clip((oldcost[idx,alt]-gap)/3)*clip((12-gap)/8);re=(age[p]>0)*clip((od-nd)/3)
 ac=dn>=.1;aa=np.where(ac,np.minimum(age[p]+.2,3),0);anc=np.where(ac,h,-1);check(dn,donor[i]);check(ex,left[i]);check(rg,rot[i]);check(re,recov[i]);check(aa,age[i]);assert np.array_equal(anc,anchor[i])
 dr=clip(((np.linalg.norm(po[pc]-rr)-rd[c])/.2-3)/9) if pc==c else 0.;check(dr,drive[i])
 trail=[];pp=p
 for _ in range(5):
  if pp<0:break
  trail.append(pp);pp=prev[pp]
 of=max(offp[trail]);on0=max(onp[trail])
 temp=np.array([(j!=ass[p]).mean(),qual[i].mean(),np.mean(qual[i]&qual[p]&(j==ass[p])),clip(mm/10),dn.mean(),dn.max(),ex.mean(),rg.max(),rg.mean(),re.mean(),aa.mean()/3,aa.max()/3,dr,np.mean(clip((nd-od)/3)*pq)])
 conc=np.array([pair.max()*on.max(),dis,pair.max()*dr,pair.max()*dn.max(),pair.max()*rg.max(),pair.max()*on0,on.max()*of,dr*of,pair.max()*clip(((pair>.1).sum()-1)/3),pair.max()*re.max()])
 maxfeature=max(maxfeature,float(abs(np.r_[temp,conc]-X[i,10:34]).max()))
assert mx<1e-10 and maxfeature<1e-10
assert np.array_equal(mask['contiguous'],prev>=0)
pool={k:{w:{nm:P[:,ix] for nm,ix in z.items()} for w,z in p.items()} for k,p in s['layout'].items()}
folds=read(root/'AdvantageX_AX6G/fit_receipts.json')['outer']
def ep(v):return np.einsum('ij,ij->i',v[:,1:4],v[:,4:])
blocks=dict(static=X[:,:10],temporal=X[:,10:24],concurrent=X[:,24:34],joint=X[:,10:34],temporal_only=X[:,10:24],concurrent_only=X[:,24:34])
def parts(v):
 ss=1-v[:,0];L=np.log(np.maximum(v[:,1:4]/ss[:,None],1e-12));return logit(np.clip(ss,1e-12,1-1e-12)),L-L.mean(1)[:,None]
def apply(A,v,fr):
 ls,L=parts(v);active=np.array(fr['active_columns']);B=np.asarray(fr['binary']);T=np.asarray(fr['type']);ss=expit(ls+np.clip(A@B,-.35,.35));tt=softmax(L+np.clip(A@T,-.35,.35),axis=1);p=np.column_stack([1-ss,ss[:,None]*tt,v[:,4:]]);cold=~np.any(A[:,active],axis=1);p[cold]=v[cold];return p
maxgrad=0.;maxpred=0.;fitcount=0;exactfallback=0;checks=0
for rec in receipts:
 k=rec['kind'];w=rec['weight'];h=rec['outer'];test=g==h;fold=next(x for x in folds if x['kind']==k and x['outer']==h);assert rec['inner_games']==[q['validation'] for q in fold['splits']]
 it=np.isin(g,rec['inner_games']);Q=pool[k][w];v0=oldp[:,prior['prediction_layout'][k][w+'_base']][test];assert np.array_equal(Q['base'][test],v0)
 if not rec['fits']:
  assert fold['inner_games']<2
  for name in s['models']:assert np.array_equal(Q[name][test],v0)
  exactfallback+=test.sum();continue
 ir=next(x for x in prior['inner_layout'] if x['kind']==k and x['outer']==h and x['weight']==w);v=inner[ir['offset']:ir['offset']+ir['length']];assert len(v)==it.sum()
 W=cw[it] if w=='chance' else np.full(it.sum(),cw[it].sum()/it.sum());l=labels[it];pos=l>0
 vg=apply(blocks['static'][it],v,rec['fits']['static']);tg=apply(blocks['static'][test],v0,rec['fits']['static'])
 for nm,fr in rec['fits'].items():
  D=blocks[nm][it];ref=vg if nm in ('temporal','concurrent','joint') else v;ref2=tg if nm in ('temporal','concurrent','joint') else v0;ls,L=parts(ref);B=np.asarray(fr['binary']);T=np.asarray(fr['type']);active=np.array(fr['active_columns']);assert np.array_equal(active,np.any(D!=0,axis=0));assert not B[~active].any() and not T[~active].any()
  grad=D.T@(W*(expit(ls+D@B)-pos))+10*B;grad2=D[pos].T@(W[pos,None]*(softmax(L[pos]+D[pos]@T,axis=1)-np.eye(3)[l[pos]-1]))+10*T
  maxgrad=max(maxgrad,float(abs(grad).max()),float(abs(grad2).max()))
  pred=apply(blocks[nm][test],ref2,fr);maxpred=max(maxpred,float(abs(pred-Q[nm][test]).max()));assert maxpred<1e-12;fitcount+=1
assert maxgrad<=1e-7
for k,ps in pool.items():
 for w,Q in ps.items():
  sel=np.isfinite(Q['base'][:,0]);cs={c:m for c,m in mask.items() if c not in ('held_fallback','forward_fallback')};cs['nested_supported']=~mask[k+'_fallback']
  for nm,v in Q.items():
   assert np.isnan(v[~sel]).all() and np.isfinite(v[sel]).all() and np.array_equal(v[sel,4:],Q['base'][sel,4:]);assert abs(v[sel,:4].sum(1)-1).max()<1e-12
   for c,m0 in cs.items():
    m=m0&sel
    if not m.any():continue
    t=s['metrics'][k][w][nm][c];err=ep(v[m])-y[m];ll=-np.log(v[m,:4][np.arange(m.sum()),labels[m]]);assert t['n']==m.sum() and t['chances']==len(set(cid[m]));check(t['rmse'],np.sqrt(np.mean(err**2)));check(t['chance_rmse'],np.sqrt(np.average(err**2,weights=cw[m])));check(t['logloss'],ll.mean());check(t['chance_logloss'],np.average(ll,weights=cw[m]));check(t['bias'],err.mean());checks+=1
result=dict(status='PASS',source_rows=n,source_chances=len(counts),tactical_masks=len(tac),outer_folds=len(folds),fits=fitcount,metric_cohorts=checks,exact_fallback_states=int(exactfallback//2),max_assignment_margin_error=mx,max_feature_error=maxfeature,max_gradient=maxgrad,max_reapplication_error=maxpred,scope='Independent target/event masks; assignment via Hungarian edge exclusions; source-linked geometry, backward causal feature reconstruction, gradients, forecast reapplication and metrics.')
(out/'acceptance.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(result)
