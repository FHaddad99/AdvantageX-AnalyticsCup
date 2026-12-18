"""AX6F coherent three-second shot-type opportunity decomposition."""
import sys,pathlib,hashlib
base,root,out=map(pathlib.Path,sys.argv[1:])
# Reuse authenticated AX6E feature construction + fixed fold-local role transforms, without rerunning its terminal stage.
prefix=(root/'AdvantageX_AX6E/build.py').read_text().split('\nfor h in games:\n',1)[0]
assert hashlib.sha256(prefix.encode()).hexdigest()=='335cbff7daa239c52cc3e825e60db507de405976060a92ea2a30760c479fb5bc'
exec(compile(prefix,'AX6E_authenticated_feature_prefix','exec'))
from scipy.special import softmax,logsumexp
from sklearn.metrics import log_loss
# Label reconstruction follows AX5B exact target, not future labels as features.
types=['no_shot','three','rim','other_two'];maxq=np.array([3.,2.,2.])
labels=np.zeros(N,dtype=np.int8);unknown=np.zeros(N,bool);future={}
for g,e in events.items():
 for q in e['shots']:future.setdefault(q['chanceId'],[]).append(q)
for i,r in enumerate(rows):
 c=chance[r['chance']][1];ss=sorted(future.get(r['chance'],[]),key=lambda q:q['startFrame'])
 assert not any(q['startFrame']<=r['frame'] for q in ss)
 q=next((q for q in ss if r['frame']<q['startFrame']<=r['frame']+75 and q['startFrame']<c['endFrame']),None)
 assert bool(q)==bool(r['shot'])
 if q:
  assert not q['fouled'] and q['shotQuality'] is not None
  assert abs(q['shotQuality']/100*(3 if q['three'] else 2)-y[i])<1e-12
  assert isinstance(q['three'],bool)
  labels[i]=1 if q['three'] else 2 if q['region']=='ra' else 3
  unknown[i]=q['region'] is None
assert np.all((y>=0)&(y<=np.r_[0,maxq][labels]))
def arrload(p):
 with gzip.open(root/p,'rb') as f:return np.load(f,allow_pickle=False)
prior_summary=json.loads((root/'AdvantageX_AX6E/summary.json').read_text())
maskarr=arrload('AdvantageX_AX6E/masks.npy.gz')
for j,t in enumerate(types):assert np.array_equal(labels==j,maskarr[:,prior_summary['mask_order'].index('outcome_'+t)])
old=arrload('AdvantageX_AX6D/predictions.npy.gz');last=arrload('AdvantageX_AX6E/predictions.npy.gz')
# All fixed candidates specified before viewing AX6F evaluation: state loss primary; chance weight sensitivity.
models=['hurdle_geometry','hurdle_local_geometry','joint_geometry','joint_local_geometry','hurdle_role_shoot','hurdle_role_combined','hurdle_role_quality','joint_role_combined','hurdle_local_role_shoot','hurdle_local_role_combined']
matched={'hurdle_role_shoot':'hurdle_geometry','hurdle_role_combined':'hurdle_geometry','hurdle_role_quality':'hurdle_role_combined','joint_role_combined':'joint_geometry','hurdle_local_geometry':'hurdle_geometry','joint_local_geometry':'joint_geometry','joint_geometry':'hurdle_geometry','hurdle_local_role_shoot':'hurdle_local_geometry','hurdle_local_role_combined':'hurdle_local_geometry'}
pools={k:{m:np.full((N,7),np.nan) for m in models} for k in ['held','forward']}
# Exact fallback checks, cap and solver certificates.
receipts=[];active={k:{m:np.zeros(N,bool) for m in ['hurdle_role_shoot','hurdle_role_combined','hurdle_role_quality','joint_role_combined','hurdle_local_role_shoot','hurdle_local_role_combined']} for k in pools}
def skl(train,test,Zx,conditional):
 sc=StandardScaler().fit(Zx[train]);A=sc.transform(Zx[train]);B=sc.transform(Zx[test])
 trlabels=labels[train]
 pfit=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(A[trlabels>0] if conditional else A,trlabels[trlabels>0] if conditional else trlabels)
 assert np.array_equal(pfit.classes_,np.arange(1,4) if conditional else np.arange(4))
 # Use decision values for residual fitting and softmax; fit with no unknown outcome-dependent features.
 return A,B,pfit.decision_function(A),pfit.decision_function(B),int(pfit.n_iter_.max())
def quality(A,B,l,Y):
 qs=[];qt=[]
 for j,cap in enumerate(maxq,1):
  m=l==j;assert m.sum()>0
  reg=Ridge(alpha=20).fit(A[m],Y[m])
  qs.append(np.clip(reg.predict(A),0,cap));qt.append(np.clip(reg.predict(B),0,cap))
 return np.column_stack(qs),np.column_stack(qt)
def resmulti(a,b,lt,le,l,weights):
 # Symmetric softmax logit residual with ridge 10 per effective chance, no intercept. All classes fitted jointly.
 d,k=a.shape[1],lt.shape[1];Y=np.eye(k)[l];pen=10.
 def obj(z):
  q=z.reshape(d,k);eta=lt+a@q;pr=softmax(eta,axis=1)
  val=np.dot(weights,logsumexp(eta,axis=1)-np.sum(eta*Y,axis=1))+.5*pen*np.sum(q*q)
  grad=a.T@(weights[:,None]*(pr-Y))+pen*q
  return val,grad.ravel()
 r=minimize(obj,np.zeros(d*k),jac=True,method='L-BFGS-B',options={'gtol':1e-9,'ftol':1e-15,'maxiter':1000,'maxls':60})
 grad=float(np.max(abs(obj(r.x)[1])))
 if grad>1e-7:
  z=r.x.copy()
  for i in range(30):
   val,g=obj(z);grad=float(np.max(abs(g)))
   if grad<=1e-7:break
   pp=softmax(lt+a@z.reshape(d,k),axis=1)
   H=np.empty((d,k,d,k))
   for j in range(k):
    for v in range(k):
     H[:,j,:,v]=(a.T*(weights*pp[:,j]*((j==v)-pp[:,v])))@a
   step=np.linalg.solve(H.reshape(d*k,d*k)+pen*np.eye(d*k),g);scale=1.
   while scale>1e-8 and obj(z-scale*step)[0]>val-1e-4*scale*np.dot(g,step)+1e-11:scale*=.5
   assert scale>1e-8;z-=scale*step
  r.x=z;grad=float(np.max(abs(obj(z)[1])))
 assert grad<=1e-7,grad
 delta=b@r.x.reshape(d,k);p=softmax(le+np.clip(delta,-.35,.35),axis=1);inactive=~np.any(b,axis=1);p[inactive]=softmax(le[inactive],axis=1)
 return p,dict(gradient_inf=grad,cap_hits=int((abs(delta)>.35).sum()),beta=r.x.reshape(d,k).tolist(),inactive=int(inactive.sum()))
def bundle(p,q):
 assert p.shape[1]==4 and q.shape[1]==3
 return np.column_stack([p,q])
def hurdle(s,t,q):return bundle(np.column_stack([1-s,s[:,None]*t]),q)
def qualres(B,tr,te,qt,qv):
 # Conditional provider valuation correction; excludes historical conversion accuracy fields.
 a=B[tr];b=B[te];outq=qv.copy();l=labels[tr];w0=cw[tr].sum()/tr.sum();rec=[]
 for j,cap in enumerate(maxq,1):
  m=l==j;A=a[m];w=np.full(m.sum(),w0)
  H=(A.T*w)@A+10*np.eye(A.shape[1])
  beta=np.linalg.solve(H,A.T@(w*(y[tr][m]-qt[m,j-1])))
  off=b@beta;outq[:,j-1]=np.clip(qv[:,j-1]+np.clip(off,-.10,.10),0,cap)
  rec.append(dict(type=types[j],beta=beta.tolist(),cap_hits=int((abs(off)>.10).sum()),normal_residual_inf=float(np.max(abs(H@beta-A.T@(w*(y[tr][m]-qt[m,j-1])))))))
 return outq,rec
def runfold(h,tr,te,kind,F):
 pool=pools[kind];tt=labels[tr];m=tt>0;w=np.full(tr.sum(),cw[tr].sum()/tr.sum())
 # Independent original direct-prediction comparator and shot probability reproduction.
 vt,ve,lt,le=baseline(tr,te);s=expit(le)
 ref=old[te,2:4] if kind=='held' else old[te,14:16]
 assert np.array_equal(np.column_stack([ve,s]),ref)
 A,B,tc,vc,it=skl(tr,te,Z,True);qt,qv=quality(A,B,tt,y[tr]);pcond=softmax(vc,axis=1)
 pool['hurdle_geometry'][te]=hurdle(s,pcond,qv)
 Aj,Bj,jt,jv,ji=skl(tr,te,Z,False);assert np.array_equal(A,Aj) and np.array_equal(B,Bj)
 pj=softmax(jv,axis=1);pool['joint_geometry'][te]=bundle(pj,qv)
 Al,Bl,tl,vl,li=skl(tr,te,Zlocal,True);_,ql=quality(Al,Bl,tt,y[tr]);localbase=baseline(tr,te,Zlocal);sl=expit(localbase[3]);pool['hurdle_local_geometry'][te]=hurdle(sl,softmax(vl,axis=1),ql)
 _,_,_,jl,jli=skl(tr,te,Zlocal,False);pool['joint_local_geometry'][te]=bundle(softmax(jl,axis=1),ql)
 receipts.append(dict(game=int(h),kind=kind,model='geometry_fit',iterations=[it,ji,li,jli],accuracy='conditional provider shotQuality*nominal points'))
 allF=np.column_stack([F[k] for k in blocks_for['combined']]);qualityF=np.column_stack([F['shoot'][:,[0,2,3,5,6]],F['drive_create'],F['screen'],F['scheme']])
 for name,C,prev in [('hurdle_role_shoot',F['shoot'],'state_shoot'),('hurdle_role_combined',allF,'state_combined')]:
  asp,arec=solve(C,tr,te,vt,ve,lt,le,weight='state')
  idx=prior_summary['prediction_model_order'].index(prev);idx+=0 if kind=='held' else len(prior_summary['prediction_model_order'])
  assert np.array_equal(asp,last[te,idx*2:idx*2+2])
  p,rec=resmulti(C[tr][m],C[te],tc[m],vc,tt[m]-1,w[m]);pa=hurdle(asp[:,1],p,qv)
  inactive=~np.any(C[te],axis=1);pa[inactive]=pool['hurdle_geometry'][te][inactive];pool[name][te]=pa;active[kind][name][te]=~inactive
  receipts.append(dict(game=int(h),kind=kind,model=name,shot_gradient_inf=arec['logit_gradient_inf'],conditional=rec))
 qadj,qrec=qualres(qualityF,tr,te,qt,qv)
 pa=pool['hurdle_role_combined'][te].copy();pa[:,4:]=qadj;pool['hurdle_role_quality'][te]=pa;active[kind]['hurdle_role_quality'][te]=np.any(qualityF[te],axis=1)
 receipts.append(dict(game=int(h),kind=kind,model='hurdle_role_quality',quality=qrec))
 p,rec=resmulti(allF[tr],allF[te],jt,jv,tt,w);pa=bundle(p,qv);inactive=~np.any(allF[te],axis=1);pa[inactive]=pool['joint_geometry'][te][inactive];pool['joint_role_combined'][te]=pa;active[kind]['joint_role_combined'][te]=~inactive
 receipts.append(dict(game=int(h),kind=kind,model='joint_role_combined',joint=rec))
 # Supplementary matched local-geometry role controls, requested after initial eight models' results.
 # Exploratory; same fixed prior, penalty, caps, and state loss; no tuned thresholds.
 for name,C,prev in [('hurdle_local_role_shoot',F['shoot'],'local_state_shoot'),('hurdle_local_role_combined',allF,'local_state_combined')]:
  asp,arec=solve(C,tr,te,*localbase,weight='state')
  idx=prior_summary['prediction_model_order'].index(prev)+(0 if kind=='held' else len(prior_summary['prediction_model_order']))
  assert np.array_equal(asp,last[te,idx*2:idx*2+2])
  pp,rec=resmulti(C[tr][m],C[te],tl[m],vl,tt[m]-1,w[m]);pa=hurdle(asp[:,1],pp,ql)
  inactive=~np.any(C[te],axis=1);pa[inactive]=pool['hurdle_local_geometry'][te][inactive];pool[name][te]=pa;active[kind][name][te]=~inactive
  receipts.append(dict(game=int(h),kind=kind,model=name,shot_gradient_inf=arec['logit_gradient_inf'],conditional=rec,exploratory_supplement=True))

for h in games:
 tr=gs!=h;te=~tr;F,_,_=blocks(h,True);runfold(h,tr,te,'held',F)
 past=np.isin(gs,[g for g in games if dates[g]<dates[h]])
 if len(set(gs[past]))>=3:runfold(h,past,te,'forward',F)
 print('completed',h,flush=True)
fs=np.isfinite(pools['forward']['hurdle_geometry'][:,0])
def ep(a):return (a[:,1:4]*a[:,4:]).sum(1)
def scalar(a,sel):
 v,p=a[sel].T;s=shot[sel];err=(v-y[sel])**2
 return dict(n=int(sel.sum()),chances=len(set(rci[sel])),games=len(set(gs[sel])),rmse=float(np.sqrt(err.mean())),chance_rmse=float(np.sqrt(np.average(err,weights=cw[sel]))),shot_auc=float(roc_auc_score(s,p)) if len(set(s))>1 else None,shot_brier=float(np.mean((p-s)**2)),bias=float(np.mean(v-y[sel])))
def summarize(a,sel,detail=False):
 ss=a[sel];p=ss[:,:4];q=ss[:,4:];l=labels[sel];truth=np.eye(4)[l];v=ep(ss)
 rec=scalar(np.column_stack([ep(a),1-a[:,0]]),sel);rec.update(multiclass_logloss=float(-np.mean(np.log(np.maximum(p[np.arange(len(l)),l],1e-15)))),multiclass_brier=float(np.mean(np.sum((p-truth)**2,axis=1))),chance_logloss=float(-np.average(np.log(np.maximum(p[np.arange(len(l)),l],1e-15)),weights=cw[sel])),types={})
 for j,t in enumerate(types):
  m=l==j;z=p[:,j];ztruth=truth[:,j];r=dict(n=int(m.sum()),observed=float(m.mean()),predicted=float(z.mean()),brier=float(np.mean((z-ztruth)**2)),auc=float(roc_auc_score(ztruth,z)) if 0<m.sum()<len(l) else None)
  if j>0:
   contrib=z*q[:,j-1];target=y[sel]*m
   r.update(contribution_mean=float(contrib.mean()),target_mean=float(target.mean()),contribution_rmse=float(np.sqrt(np.mean((contrib-target)**2))),conditional_quality_rmse=float(np.sqrt(np.mean((q[m,j-1]-y[sel][m])**2))) if m.any() else None)
  if detail:
   r['calibration']=[]
   for low,high in zip([0,.05,.1,.2,.4,.6,.8],[.05,.1,.2,.4,.6,.8,1.00000001]):
    mm=(z>=low)&(z<high)
    if mm.any():r['calibration'].append(dict(lo=low,hi=min(high,1),n=int(mm.sum()),observed=float(ztruth[mm].mean()),predicted=float(z[mm].mean())))
  rec['types'][t]=r
 return rec
def paired(a,b,sel):
 # Resample entire games; paired state and chance-weighted deltas; not independent frames.
 gg=sorted(set(gs[sel]));err=(a[:,0]-y)**2-(b[:,0]-y)**2
 d=np.array([err[sel&(gs==g)].sum() for g in gg]);n=np.array([(sel&(gs==g)).sum() for g in gg])
 dd=np.array([(err[sel&(gs==g)]*cw[sel&(gs==g)]).sum() for g in gg]);nn=np.array([cw[sel&(gs==g)].sum() for g in gg])
 rng=np.random.default_rng(62031);draw=rng.integers(0,len(gg),(10000,len(gg)))
 b1=d[draw].sum(1)/n[draw].sum(1);b2=dd[draw].sum(1)/nn[draw].sum(1)
 return dict(games=len(gg),games_improved=int((d<0).sum()),mse_delta=float(d.sum()/n.sum()),mse_ci95=np.quantile(b1,[.025,.975]).tolist(),chance_weighted_mse_delta=float(dd.sum()/nn.sum()),chance_weighted_ci95=np.quantile(b2,[.025,.975]).tolist())

def pairedscalar(a,b,sel):return paired(np.column_stack([a,np.zeros(N)]),np.column_stack([b,np.zeros(N)]),sel)
def pairedloss(a,b,sel):
 d=-np.log(np.maximum(a[np.arange(N),labels],1e-15))+np.log(np.maximum(b[np.arange(N),labels],1e-15));gg=sorted(set(gs[sel]))
 ds=np.array([d[sel&(gs==g)].sum() for g in gg]);ns=np.array([(sel&(gs==g)).sum() for g in gg]);rng=np.random.default_rng(62031);ixs=rng.integers(0,len(gg),(10000,len(gg)));bs=ds[ixs].sum(1)/ns[ixs].sum(1)
 return dict(delta=float(ds.sum()/ns.sum()),games_improved=int((ds<0).sum()),ci95=np.quantile(bs,[.025,.975]).tolist())
def oldpred(kind,name):
 if name=='geometry':return old[:,2:4] if kind=='held' else old[:,14:16]
 i=prior_summary['prediction_model_order'].index(name)+(0 if kind=='held' else len(prior_summary['prediction_model_order']))
 return last[:,2*i:2*i+2]
summary=dict(n=N,chances=len(cids),games=len(games),forward_n=int(fs.sum()),forward_games=len(set(gs[fs])),types=types,model_order=models,output_columns=['p_none','p_three','p_rim','p_other_two','q_three','q_rim','q_other_two'],unknown_region_states=int(unknown.sum()),unknown_region_two_states=int((unknown&(labels==3)).sum()),class_counts={t:int((labels==j).sum()) for j,t in enumerate(types)},class_chances={t:len(set(rci[labels==j])) for j,t in enumerate(types)},matched_reference=matched,models={},baseline={},folds=[(int(g),dates[g]) for g in chron])
for kind,pool in pools.items():
 sel=np.ones(N,bool) if kind=='held' else fs
 cohorts={'all':sel,'direct':sel&direct,**{str(g):sel&(gs==g) for g in games if (sel&(gs==g)).any()},**{k:sel&g for k,g in gates.items()}}
 summary['baseline'][kind]={n:{k:scalar(oldpred(kind,n),v) for k,v in cohorts.items() if v.any()} for n in ['geometry','state_shoot','state_combined']}
 summary['models'][kind]={}
 for name,a in pool.items():
  assert np.all(np.isfinite(a[sel])) and np.all(np.isnan(a[~sel]))
  p=a[sel,:4];q=a[sel,4:]
  assert np.all(p>=0) and np.max(abs(p.sum(1)-1))<1e-12 and np.all((q>=0)&(q<=maxq))
  record={k:summarize(a,v,k=='all') for k,v in cohorts.items() if v.any()}
  val=ep(a);record['paired_direct']={n:pairedscalar(val,oldpred(kind,n)[:,0],sel) for n in ['geometry','state_shoot','state_combined']}
  if name in matched:
   ref=pool[matched[name]];record['paired_matched']=pairedscalar(val,ep(ref),sel);record['paired_type_logloss']=pairedloss(a[:,:4],ref[:,:4],sel)
   if name in active[kind]:
    inactive=sel&~active[kind][name];assert np.array_equal(a[inactive],ref[inactive]);record['exact_fallback_states']=int(inactive.sum())
  summary['models'][kind][name]=record
  print(kind,name,record['all']['rmse'],record['all']['multiclass_logloss'],record['all']['shot_auc'],flush=True)
# Lossless but deduplicated column storage: each repeated whole-array component stored once.
columns=[];digests={};layout={}
for kind,pool in pools.items():
 layout[kind]={}
 for name,a in pool.items():
  ii=[]
  for j in range(7):
   col=np.ascontiguousarray(a[:,j]);dig=hashlib.sha256(col.tobytes()).hexdigest()
   if dig not in digests:digests[dig]=len(columns);columns.append(col)
   ii.append(digests[dig])
  layout[kind][name]=ii
summary['supplementary_models']=['hurdle_local_role_shoot','hurdle_local_role_combined'];summary['prediction_layout']=layout;summary['unique_prediction_columns']=len(columns)
def save(n,a):
 with (out/n).open('wb') as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as w:np.save(w,a,allow_pickle=False)
save('predictions.npy.gz',np.column_stack(columns));save('labels.npy.gz',labels)
activeorder=[(k,m) for k,d in active.items() for m in d];summary['active_order']=activeorder
save('active.npy.gz',np.column_stack([active[k][m] for k,m in activeorder]))
dump('summary.json',summary);dump('fit_receipts.json',receipts)
