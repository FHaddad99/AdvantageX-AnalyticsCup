"""AX6G nested outcome calibration, no outer-game labels used in any fit."""
import sys,pathlib,hashlib
base,root,out=map(pathlib.Path,sys.argv[1:])
prefix=(root/'AdvantageX_AX6F/build.py').read_text().split('\nold=arrload',1)[0]
# The AX6F prefix authenticates AX6E and reconstructs source labels.
assert hashlib.sha256(prefix.encode()).hexdigest()=='bccd1160d7fafa0f8c8f847765b1462f52ffc7434e73f2761ff09f8a37f62d26'
exec(compile(prefix,'AX6F_authenticated_label_prefix','exec'))
from scipy.special import logsumexp,softmax
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
previous=json.loads((root/'AdvantageX_AX6F/summary.json').read_text())
prevcols=arrload('AdvantageX_AX6F/predictions.npy.gz')
clock=X[:,0]
regnames=['clock_le3','clock_3_8','perimeter','drive','rim_receive','creation','potential_screen','lane_helper_geometry']
reg=np.column_stack([clock<=3,(clock>3)&(clock<=8),*[gates[k] for k in regnames[2:7]],lane.sum(1)>=1]).astype(float)
# Fit base, state exact AX6F settings; chance weighted all three components.
def basefit(tr,te,weight):
 w=None if weight=='state' else cw[tr]*tr.sum()/cw[tr].sum()
 sc=StandardScaler().fit(Zlocal[tr],sample_weight=w);A=sc.transform(Zlocal[tr]);B=sc.transform(Zlocal[te])
 binary=LogisticRegression(C=1,max_iter=1000).fit(A,shot[tr],sample_weight=w)
 s=expit(binary.decision_function(B));l=labels[tr];m=l>0
 fit=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(A[m],l[m],sample_weight=None if w is None else w[m])
 assert np.array_equal(fit.classes_,np.arange(1,4))
 t=softmax(fit.decision_function(B),axis=1)
 q=np.column_stack([np.clip(Ridge(alpha=20).fit(A[l==j],y[tr][l==j],sample_weight=None if w is None else w[l==j]).predict(B),0,maxq[j-1]) for j in range(1,4)])
 return np.column_stack([1-s,s[:,None]*t,q])
def oldpred(kind,name):return prevcols[:,previous['prediction_layout'][kind][name]]
def mask(gslist):return np.isin(gs,gslist)
cache={};base_receipts=[]
def get(train,test,weight):
 key=(tuple(sorted(train)),tuple(sorted(test)),weight)
 if key not in cache:
  assert not set(train)&set(test)
  tr=mask(train);te=mask(test);p=basefit(tr,te,weight)
  cache[key]=p
  base_receipts.append(dict(train=list(key[0]),test=list(key[1]),weight=weight,n_train=int(tr.sum()),n_test=int(te.sum()),train_chances=len(set(rci[tr])),test_chances=len(set(rci[te]))))
 return cache[key]
def parts(v):
 s=1-v[:,0];ls=logit(np.clip(s,1e-12,1-1e-12));tc=np.log(np.maximum(v[:,1:4]/s[:,None],1e-12));tc-=tc.mean(1)[:,None]
 return ls,tc
# support by realized distinct chance, positive and negative/each class, masked to validation only.
def distinct(c,m):return len(np.unique(c[m]))
def support(D,l,c,kind):
 ans=[]
 for col in D.T:
  a=abs(col)>1e-14
  if kind=='binary':ok=distinct(c,a)>=20 and all(distinct(c,a&(l==j))>=5 for j in (0,1))
  elif kind=='type':ok=distinct(c,a)>=20 and all(distinct(c,a&(l==j))>=5 for j in (0,1,2))
  else:ok=distinct(c,a)>=5
  ans.append(ok)
 return np.array(ans,bool)
def calfit(v,rv,lab,Y,ci,weights,regime):
 ls,lt=parts(v)
 # Support applies to intercept/slope and each regime term, but not using held data.
 D=np.column_stack([np.ones(len(v)),rv]) if regime else np.ones((len(v),1))
 weight=weights
 ds=np.column_stack([D,ls]);ok=support(ds,lab>0,ci,'binary');A=ds[:,ok]
 def binfun(b):
  eta=ls+A@b
  return np.dot(weight,np.logaddexp(0,eta)-(lab>0)*eta)+5*np.dot(b,b),A.T@(weight*(expit(eta)-(lab>0)))+10*b
 def opt(fun,n):
  if n==0:return np.zeros(0),0.
  sol=minimize(fun,np.zeros(n),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-15,'gtol':1e-9})
  # Numerical refinement of the same strictly convex objective, not hyperparameter tuning.
  b=sol.x.copy()
  for _ in range(12):
   val,g=fun(b);err=float(np.max(abs(g)))
   if err<1e-7:break
   step=1e-5
   H=np.column_stack([(fun(b+step*e)[1]-fun(b-step*e)[1])/(2*step) for e in np.eye(n)])
   delta=np.linalg.solve((H+H.T)/2,g);a=1.
   while a>1e-8 and fun(b-a*delta)[0]>val-1e-4*a*np.dot(g,delta)+1e-10:a*=.5
   assert a>1e-8
   b-=a*delta
  err=float(np.max(abs(fun(b)[1])))
  assert err<1e-7,(sol.message,err)
  return b,err
 b,be=opt(binfun,A.shape[1]);bb=np.zeros(ds.shape[1]);bb[ok]=b
 m=lab>0;ll=lab[m]-1;W=weight[m];C=D[m];L=lt[m];Cok=support(C,ll,ci[m],'type');C=C[:,Cok]
 # shared scale, supported when all three types meet same condition.
 scaleok=bool(support(np.ones((len(ll),1)),ll,ci[m],'type')[0])
 T=np.eye(3)[ll]
 def tfun(b):
  B=b[:C.shape[1]*3].reshape(-1,3);offset=C@B
  if scaleok:offset+=b[-1]*L
  eta=L+offset;p=softmax(eta,axis=1);res=W[:,None]*(p-T)
  grad=(C.T@res).ravel()
  if scaleok:grad=np.r_[grad,np.sum(res*L)]
  return np.dot(W,logsumexp(eta,axis=1)-np.sum(T*eta,axis=1))+5*np.dot(b,b),grad+10*b
 b,te=opt(tfun,C.shape[1]*3+int(scaleok));tb=np.zeros((D.shape[1],3));tb[Cok]=b[:C.shape[1]*3].reshape(-1,3);ts=float(b[-1]) if scaleok else 0.
 qb=[];qok=[];qres=[]
 for j,cap in enumerate(maxq,1):
  m=lab==j;A=np.column_stack([D[m],v[m,j+3]/cap]);active=support(A,lab[m],ci[m],'value') & (distinct(ci[m],np.ones(m.sum(),bool))>=20)
  B=A[:,active];ww=weight[m];rhs=B.T@(ww*(Y[m]-v[m,j+3]));H=(B.T*ww)@B+10*np.eye(B.shape[1])
  q=np.zeros(A.shape[1]);q[active]=np.linalg.solve(H,rhs);qb.append(q.tolist());qok.append(active.tolist());qres.append(float(np.max(abs(H@q[active]-rhs))) if len(rhs) else 0.)
 return dict(binary=bb.tolist(),binary_support=ok.tolist(),type=tb.tolist(),type_support=Cok.tolist(),type_scale=ts,type_scale_support=scaleok,quality=qb,quality_support=qok,regime=regime,binary_gradient=be,type_gradient=te,quality_normal_residual=qres)
def apply(v,r,fit,prob=True,quality=True):
 ls,lt=parts(v);D=np.column_stack([np.ones(len(v)),r]) if fit['regime'] else np.ones((len(v),1));res=v.copy()
 if prob:
  p=expit(ls+np.clip(np.column_stack([D,ls])@fit['binary'],-.5,.5))
  t=softmax(lt+np.clip(D@fit['type']+fit['type_scale']*lt,-.5,.5),axis=1)
  res[:,:4]=np.column_stack([1-p,p[:,None]*t])
 if quality:
  for j,cap in enumerate(maxq,1):
   off=np.column_stack([D,v[:,j+3]/cap])@fit['quality'][j-1]
   res[:,j+3]=np.clip(v[:,j+3]+np.clip(off,-.15,.15),0,cap)
 return res
names=['state_base','chance_base','state_global_prob','state_global_quality','state_global_full','state_regime_full','state_chance_global','state_chance_regime','chance_global','chance_regime','ax6f_joint_local','ax6f_local_role_shoot','ax6f_local_role_combined']
pool={k:{n:np.full((N,7),np.nan) for n in names} for k in ['held','forward']}
innerstore={k:{w:np.full((N,7),np.nan) for w in ['state','chance']} for k in []}
# Persist each outer's inner OOF predictions in one rectangular row-order array plus fold-specific schema; dedup where exact.
innercols=[];innerlayout=[];receipts=[];fallback={k:np.zeros(N,bool) for k in pool}
# Each held pair is fit once, predicting both excluded games. chronological inner fits reused.
for h in chron:
 for kind in pool:
  train=[g for g in chron if g!=h] if kind=='held' else [g for g in chron if dates[g]<dates[h]]
  if kind=='forward' and len(train)<3:continue
  te=gs==h;tr=mask(train);outpool=pool[kind]
  bas={w:get(train,[h],w) for w in ['state','chance']}
  ref=oldpred(kind,'hurdle_local_geometry')[te]
  assert np.array_equal(bas['state'],ref),float(np.max(abs(bas['state']-ref)))
  for w in bas:outpool[w+'_base'][te]=bas[w]
  for n,oldname in [('ax6f_joint_local','joint_local_geometry'),('ax6f_local_role_shoot','hurdle_local_role_shoot'),('ax6f_local_role_combined','hurdle_local_role_combined')]:outpool[n][te]=oldpred(kind,oldname)[te]
  inn={w:np.full((N,7),np.nan) for w in bas};splits=[]
  for v in train:
   it=[g for g in train if g!=v] if kind=='held' else [g for g in train if dates[g]<dates[v]]
   if len(it)<2:continue
   tests=sorted([h,v]) if kind=='held' else [v]
   for w in bas:
    raw=get(it,tests,w);inn[w][gs==v]=raw[gs[mask(tests)]==v]
   splits.append(dict(validation=int(v),train=[int(g) for g in it],prediction_test=[int(g) for g in tests]))
  eligible=np.isfinite(inn['state'][:,0]);assert not np.any(eligible&~tr)
  record=dict(kind=kind,outer=int(h),training=train,splits=splits,inner_n=int(eligible.sum()),inner_chances=len(set(rci[eligible])),inner_games=len(splits),fits={})
  # Preserve exact inner predictions as evidence (compact flattened rows, no repeated NaN cells).
  for w in bas:
   innerlayout.append(dict(kind=kind,outer=int(h),weight=w,offset=sum(len(a) for a in innercols),length=int(eligible.sum())))
   innercols.append(inn[w][eligible])
  if len(splits)<2:
   fallback[kind][te]=True
   for n in names[2:10]:outpool[n][te]=bas['chance' if n.startswith('chance_') else 'state']
  else:
   for basew,calw,regime,spec in [('state','state',False,'state_global'),('state','state',True,'state_regime'),('state','chance',False,'state_chance_global'),('state','chance',True,'state_chance_regime'),('chance','chance',False,'chance_global'),('chance','chance',True,'chance_regime')]:
    weights=cw[eligible] if calw=='chance' else np.full(eligible.sum(),cw[eligible].sum()/eligible.sum())
    fit=calfit(inn[basew][eligible],reg[eligible],labels[eligible],y[eligible],rci[eligible],weights,regime)
    record['fits'][spec]=fit
    if spec=='state_global':
     for suffix,p,q in [('prob',True,False),('quality',False,True),('full',True,True)]:outpool['state_global_'+suffix][te]=apply(bas[basew],reg[te],fit,p,q)
    else:outpool['state_regime_full' if spec=='state_regime' else spec][te]=apply(bas[basew],reg[te],fit)
  receipts.append(record);print('outer',kind,h,'inner',len(splits),'basefits',len(cache),flush=True)
# Retrospective event annotations for auditing ONLY. No current/future labels in calibration.
frames=np.array([r["frame"] for r in rows])
tactical=collections.defaultdict(lambda:np.zeros(N,bool));eventaudit=collections.Counter()
for g,e in events.items():
 for fam in ['drives','picks','handoffs','off_ball_screens']:
  for q in e[fam]:
   cid=q['chanceId']
   if cid not in cidx:continue
   _,c,*_=chance[cid];a=q.get('startFrame',q.get('frame'));b=q.get('endFrame',a)
   fields={'drives':['ballhandlerId','ballhandlerDefId'],'picks':['ballhandlerId','screenerId','ballhandlerDefId','screenerDefId'],'handoffs':['setterId','receiverId','setterDefId','receiverDefId'],'off_ball_screens':['cutterId','screenerId','cutterDefId','screenerDefId']}[fam]
   half=len(fields)//2
   if not isinstance(a,int) or not isinstance(b,int) or not c['startFrame']<=a<=b<=c['endFrame'] or q.get('offTeamId')!=c['offTeamId'] or q.get('defTeamId')!=c['defTeamId'] or any(can(q.get(f)) not in [can(p) for p in c['offPlayerIds' if j<half else 'defPlayerIds']] for j,f in enumerate(fields)):
    eventaudit[fam+'_invalid']+=1;continue
   sel=(rci==cidx[cid])&(frames>=a)&(frames<=(b if fam=='drives' else a+25))
   tactical['provider_'+fam]|=sel;eventaudit[fam+'_valid']+=1
   if fam in ('picks','handoffs'):
    for f in (['bhrDefType','scrDefType'] if fam=='picks' else ['receiverDefType','setterDefType']):
     k=q.get(f);role='handler' if f in ('bhrDefType','receiverDefType') else 'screener'
     tactical['provider_coverage_'+role+'_'+str(k)]|=sel
# Held-game history masks are diagnostic only, including on forward games.
supportnames=['carrier20','offball20_all','perimeter_attempts5','scheme20','active_shoot','active_scheme','cold_combined']
cohorts={'all':np.ones(N,bool),'direct':direct,'clock_le3':clock<=3,'clock_3_8':(clock>3)&(clock<=8),'clock_gt8':clock>8,**gates,'lane_helper_geometry':lane.sum(1)>=1,**{k:maskarr[:,prior_summary['mask_order'].index(k)] for k in supportnames},**tactical,**{str(g):gs==g for g in games}}
def ep(a):return np.sum(a[:,1:4]*a[:,4:],axis=1)
def metric(a,m,detail=False):
 p=a[m,:4];q=a[m,4:];l=labels[m];Y=y[m];w=cw[m];v=ep(a[m]);s=1-p[:,0];t=np.eye(4)[l]
 log=-np.log(np.maximum(p[np.arange(len(l)),l],1e-15));e=(v-Y)**2
 r=dict(n=int(m.sum()),games=len(set(gs[m])),chances=len(set(rci[m])),rmse=float(np.sqrt(e.mean())),chance_rmse=float(np.sqrt(np.average(e,weights=w))),bias=float((v-Y).mean()),chance_bias=float(np.average(v-Y,weights=w)),logloss=float(log.mean()),chance_logloss=float(np.average(log,weights=w)),multiclass_brier=float(np.mean(np.sum((p-t)**2,axis=1))),shot_brier=float(np.mean((s-(l>0))**2)),types={})
 for j,typ in enumerate(types):
  z=l==j;r0=dict(n=int(z.sum()),observed=float(z.mean()),predicted=float(p[:,j].mean()),brier=float(np.mean((p[:,j]-z)**2)))
  if j:
   r0.update(target_contribution=float((Y*z).mean()),predicted_contribution=float((p[:,j]*q[:,j-1]).mean()),quality_rmse=float(np.sqrt(np.mean((q[z,j-1]-Y[z])**2))) if z.any() else None,quality_bias=float((q[z,j-1]-Y[z]).mean()) if z.any() else None)
  if detail:
   r0['bins']=[]
   for lo,hi in zip([0,.05,.1,.2,.4,.6,.8],[.05,.1,.2,.4,.6,.8,1.00000001]):
    b=(p[:,j]>=lo)&(p[:,j]<hi)
    if b.any():r0['bins'].append(dict(lo=lo,hi=min(1,hi),n=int(b.sum()),actual=float(z[b].mean()),predicted=float(p[b,j].mean())))
   r0['ece']=float(sum(b['n']*abs(b['actual']-b['predicted']) for b in r0['bins'])/len(l))
  r['types'][typ]=r0
 return r
def paired(a,b,m):
 delta=(ep(a)-y)**2-(ep(b)-y)**2
 loss=-np.log(np.maximum(a[np.arange(N),labels],1e-15))+np.log(np.maximum(b[np.arange(N),labels],1e-15))
 gg=sorted(set(gs[m]));rng=np.random.default_rng(62031);ixs=rng.integers(0,len(gg),(10000,len(gg)))
 def boot(d,w):
  ds=np.array([(d[m&(gs==g)]*w[m&(gs==g)]).sum() for g in gg]);ns=np.array([w[m&(gs==g)].sum() for g in gg]);v=ds[ixs].sum(1)/ns[ixs].sum(1)
  return dict(delta=float(ds.sum()/ns.sum()),ci95=np.quantile(v,[.025,.975]).tolist(),games_improved=int((ds<0).sum()))
 return dict(state_mse=boot(delta,np.ones(N)),chance_mse=boot(delta,cw),state_logloss=boot(loss,np.ones(N)),chance_logloss=boot(loss,cw))
def save(n,a):
 with (out/n).open('wb') as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as w:np.save(w,a,allow_pickle=False)
summary=dict(n=N,chances=len(cids),games=len(games),chronology=[(int(g),dates[g]) for g in chron],models=names,regime_names=regnames,provider_event_audit=dict(eventaudit),cohorts=list(cohorts),metrics={},paired={},fallback={},inner_layout=innerlayout,outer_folds=len(receipts),unique_base_fits=len(cache))
columns=[];hashes={};layout={}
for k,p in pool.items():
 sel=np.isfinite(p['state_base'][:,0]);cc={**cohorts,'calibration_supported':~fallback[k]};summary['fallback'][k]=dict(states=int(fallback[k].sum()),games=sorted(set(gs[fallback[k]])))
 summary['metrics'][k]={};summary['paired'][k]={};layout[k]={}
 for n,a in p.items():
  assert np.all(np.isfinite(a[sel])) and np.all(np.isnan(a[~sel]))
  assert np.max(abs(a[sel,:4].sum(1)-1))<1e-12 and np.all((a[sel,:4]>=0)&(a[sel,:4]<=1)) and np.all((a[sel,4:]>=0)&(a[sel,4:]<=maxq))
  summary['metrics'][k][n]={c:metric(a,sel&m,c in ('all','calibration_supported')) for c,m in cc.items() if (sel&m).any()}
  ref=p['chance_base'] if n in ('chance_global','chance_regime') else p['state_base']
  summary['paired'][k][n]={c:paired(a,ref,sel&cc[c]) for c in ['all','calibration_supported'] if (sel&cc[c]).any()}
  print(k,n,summary['metrics'][k][n]['all']['rmse'],summary['metrics'][k][n]['all']['chance_rmse'],summary['metrics'][k][n]['all']['logloss'],flush=True)
  ls=[]
  for j in range(7):
   col=np.ascontiguousarray(a[:,j]);h=hashlib.sha256(col.tobytes()).hexdigest()
   if h not in hashes:hashes[h]=len(columns);columns.append(col)
   ls.append(hashes[h])
  layout[k][n]=ls
summary['prediction_layout']=layout;summary['unique_columns']=len(columns)
save('predictions.npy.gz',np.column_stack(columns));save('inner_predictions.npy.gz',np.concatenate(innercols));save('masks.npy.gz',np.column_stack([*[cohorts[c] for c in cohorts],fallback['held'],fallback['forward']]))
dump('fit_receipts.json',dict(outer=receipts,base=base_receipts));dump('summary.json',summary)
