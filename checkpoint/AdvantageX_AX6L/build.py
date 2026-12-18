"""AX6L prospective calibration, clock-regime, weighting and leakage-controlled role qualification."""
import sys,pathlib,hashlib
base,root,out=map(pathlib.Path,sys.argv[1:])
# Reuse authenticated AX6F definitions (which themselves reuse the authenticated AX6E feature prefix); no AX6F folds rerun here.
_src=(root/'AdvantageX_AX6F/build.py').read_text()
_prefix=_src.split('\nfor h in games:\n',1)[0]
assert hashlib.sha256(_prefix.encode()).hexdigest()=='ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
exec(compile(_prefix,'AX6F_authenticated_prefix','exec'))
import time
from scipy.optimize import minimize as _minimize
fsum=json.loads((root/'AdvantageX_AX6F/summary.json').read_text());fpred=arrload('AdvantageX_AX6F/predictions.npy.gz')
def ax6f(kind,m):return fpred[:,fsum['prediction_layout'][kind][m]]
assert np.array_equal(arrload('AdvantageX_AX6F/labels.npy.gz'),labels)

# ---------------- Fixed design (declared before any AX6L result was computed) ----------------
# Effective clock = min(period, shot clock) seconds, AX5B context column 0. Game clock column 1.
clock=X[:,0];gclock=X[:,1]
regime_edges=[0,5,10,16,1e9];regime_names=['clock_le5','clock_5_10','clock_10_16','clock_gt16']
regime=np.digitize(clock,regime_edges[1:-1],right=True);R=len(regime_names)
assert np.all((clock>0)) and np.bincount(regime,minlength=R).min()>0
end_period=gclock<=24 # shot clock may be switched off; reported only, never a fitted regime
CAL_PEN=1.0;Q_PEN=10.0 # fixed weak penalties toward identity calibration, not tuned

# Soft-prior role profile variant: derived by exact textual substitution of the authenticated AX6E profile function.
_e=(root/'AdvantageX_AX6E/build.py').read_text().split('\nfor h in games:\n',1)[0]
_b=_e[_e.find('def blocks(held,online):'):_e.find('# Fixed ablations.')]
KP,KA=60,30 # 3x the AX6E player pseudo-counts (20 chances, 10 3PA); fixed a priori
for old_s,new_s in [('+20*other_rates)/(counts[:,:,0,None]+20)',f'+{KP}*other_rates)/(counts[:,:,0,None]+{KP})'),('sup=counts[:,:,0]/(counts[:,:,0]+20)',f'sup=counts[:,:,0]/(counts[:,:,0]+{KP})'),('+10*other_acc)/(counts[:,:,2]+10)',f'+{KA}*other_acc)/(counts[:,:,2]+{KA})'),('accsup=counts[:,:,2]/(counts[:,:,2]+10)',f'accsup=counts[:,:,2]/(counts[:,:,2]+{KA})')]:
 assert _b.count(old_s)==1;_b=_b.replace(old_s,new_s)
exec(compile(_b.replace('def blocks(held,online):','def blocks_soft(held,online):',1),'AX6L_soft_prior_blocks','exec'))

def geo(tr,te,weight='state'):
 """Local-geometry hurdle and joint components. weight='state' reproduces AX6F exactly."""
 tt=labels[tr];m=tt>0
 if weight=='state':
  A,B,_,vc,_=skl(tr,te,Zlocal,True);_,_,_,vj,_=skl(tr,te,Zlocal,False);_,q=quality(A,B,tt,y[tr]);s=baseline(tr,te,Zlocal)[3]
 else:
  w=cw[tr]*tr.sum()/cw[tr].sum();sc=StandardScaler().fit(Zlocal[tr],sample_weight=w);A=sc.transform(Zlocal[tr]);B=sc.transform(Zlocal[te])
  vc=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(A[m],tt[m],sample_weight=w[m]).decision_function(B)
  vj=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(A,tt,sample_weight=w).decision_function(B)
  q=np.column_stack([np.clip(Ridge(alpha=20).fit(A[tt==j],y[tr][tt==j],sample_weight=w[tt==j]).predict(B),0,cap) for j,cap in enumerate(maxq,1)])
  s=baseline(tr,te,Zlocal,'chance')[3]
 return dict(s=s,c=vc,j=vj,q=q)
def hprob(s,c):return np.column_stack([1-expit(s),expit(s)[:,None]*softmax(c,axis=1)])
def fit_vs(L,lab,reg,nreg):
 """Vector-scaling calibration: softmax(a*L + B[regime]); penalty CAL_PEN on (a-1) and B. Certified gradient."""
 n,k=L.shape;Y=np.eye(k)[lab]
 def obj(z):
  a=z[0];Bm=z[1:].reshape(nreg,k);eta=a*L+Bm[reg];P=softmax(eta,axis=1);G=P-Y
  gb=np.zeros((nreg,k));np.add.at(gb,reg,G)
  val=np.sum(logsumexp(eta,axis=1)-np.sum(eta*Y,axis=1))+CAL_PEN*((a-1)**2+np.sum(Bm*Bm))
  # Scaled by 1/n for a scale-free gradient certificate; same minimiser.
  return val/n,np.r_[np.sum(G*L)+2*CAL_PEN*(a-1),(gb+2*CAL_PEN*Bm).ravel()]/n
 r=_minimize(obj,np.r_[1.,np.zeros(nreg*k)],jac=True,method='L-BFGS-B',options={'gtol':1e-10,'ftol':1e-15,'maxiter':5000,'maxls':60})
 # Damped Newton refinement with exact Hessian (strictly convex given penalty) to a gradient certificate.
 z=r.x.copy();d=z.size;Jc=np.zeros((n,k,d));Jc[:,:,0]=L
 for c in range(k):Jc[np.arange(n),c,1+reg*k+c]=1
 for it in range(100):
  val,g=obj(z);gi=float(np.max(abs(g)))
  if gi<=1e-10:break
  P=softmax(z[0]*L+z[1:].reshape(nreg,k)[reg],axis=1);JP=np.einsum('nk,nkd->nd',P,Jc)
  H=(np.einsum('nk,nkd,nke->de',P,Jc,Jc)-JP.T@JP+2*CAL_PEN*np.eye(d))/n
  step=np.linalg.solve(H,g);sc=1.
  while sc>1e-10 and obj(z-sc*step)[0]>val-1e-4*sc*np.dot(g,step)+1e-15:sc*=.5
  if sc<=1e-10:break
  z-=sc*step
 g=float(np.max(abs(obj(z)[1])));assert g<=1e-8,g
 return dict(a=float(z[0]),B=z[1:].reshape(nreg,k).tolist(),gradient_inf=g)
def apply_vs(p,L,reg):return softmax(p['a']*L+np.array(p['B'])[reg],axis=1)
def fit_q(q,lab,yy):
 out=[]
 for j in range(3):
  m=lab==j+1;D=np.column_stack([np.ones(m.sum()),q[m,j]]);t=yy[m]
  # minimise |t-D c|^2 + Q_PEN|c-(0,1)|^2
  c=np.linalg.solve(D.T@D+Q_PEN*np.eye(2),D.T@t+Q_PEN*np.array([0.,1.]));out.append(c.tolist())
 return out
def apply_q(c,q):return np.column_stack([np.clip(c[j][0]+c[j][1]*q[:,j],0,maxq[j]) for j in range(3)])

models=['HLG','HLG_cal','HLG_calR','JLG','JLG_cal','JLG_calR','HLG_chance','JLG_chance',
 'HLRS_online','HLRS_outgame','HLRS_soft','HLRS_outgame_soft','HLRC_online','HLRC_outgame','HLRC_soft','HLRC_outgame_soft']
matched={'HLG_cal':'HLG','HLG_calR':'HLG','JLG':'HLG','JLG_cal':'JLG','JLG_calR':'JLG','HLG_chance':'HLG','JLG_chance':'JLG',**{m:'HLG' for m in models if m.startswith('HLR')},
 'HLRS_outgame':'HLRS_online','HLRS_soft':'HLRS_online','HLRS_outgame_soft':'HLRS_online','HLRC_outgame':'HLRC_online','HLRC_soft':'HLRC_online','HLRC_outgame_soft':'HLRC_online'}
pools={k:{m:np.full((N,7),np.nan) for m in models} for k in ['held','forward']}
receipts=[];leak=[]
def outer(h,tr,te,kind):
 pool=pools[kind];T=sorted(set(gs[tr]));g0=geo(tr,te)
 HLG=bundle(hprob(g0['s'],g0['c']),g0['q']);JLG=bundle(softmax(g0['j'],axis=1),g0['q'])
 assert np.array_equal(HLG,ax6f(kind,'hurdle_local_geometry')[te]) and np.array_equal(JLG,ax6f(kind,'joint_local_geometry')[te])
 pool['HLG'][te]=HLG;pool['JLG'][te]=JLG
 # Inner leave-one-training-game-out out-of-fold components; outer test game never enters.
 inner={k:np.full((N,)+((3,) if k in 'cq' else (4,) if k=='j' else ()),np.nan) for k in 'scjq'};isel=np.zeros(N,bool)
 for g in T:
  itr=tr&(gs!=g);ite=gs==g;assert not np.any(itr&te) and not np.any(ite&te)
  gi=geo(itr,ite)
  for k in 'scjq':inner[k][ite]=gi[k]
  isel|=ite
 assert np.array_equal(isel,tr)
 L=labels[tr];sh=(L>0).astype(int);rr=regime[tr];m=L>0
 cal={}
 for nm,rg,nr in [('global',np.zeros(tr.sum(),int),1),('regime',rr,R)]:
  ps=fit_vs(np.column_stack([np.zeros(tr.sum()),inner['s'][tr]]),sh,rg,nr)
  pc=fit_vs(inner['c'][tr][m],L[m]-1,rg[m],nr)
  pj=fit_vs(inner['j'][tr],L,rg,nr)
  cal[nm]=dict(shot=ps,conditional=pc,joint=pj)
 cq=fit_q(inner['q'][tr],L,y[tr]);qcal=apply_q(cq,g0['q'])
 for nm,suffix in [('global','_cal'),('regime','_calR')]:
  rg=np.zeros(te.sum(),int) if nm=='global' else regime[te];c=cal[nm]
  sp=apply_vs(c['shot'],np.column_stack([np.zeros(te.sum()),g0['s']]),rg)[:,1]
  cp=apply_vs(c['conditional'],g0['c'],rg)
  pool['HLG'+suffix][te]=bundle(np.column_stack([1-sp,sp[:,None]*cp]),qcal)
  pool['JLG'+suffix][te]=bundle(apply_vs(c['joint'],g0['j'],rg),qcal)
 gc=geo(tr,te,'chance')
 pool['HLG_chance'][te]=bundle(hprob(gc['s'],gc['c']),gc['q']);pool['JLG_chance'][te]=bundle(softmax(gc['j'],axis=1),gc['q'])
 receipts.append(dict(game=int(h),kind=kind,training_games=[int(g) for g in T],inner_folds=len(T),calibration=cal,quality_affine=cq,inner_oof_states=int(isel.sum())))
 # Role variants on the AX6F supplementary local hurdle pipeline.
 tt=labels[tr];m=tt>0;w=np.full(tr.sum(),cw[tr].sum()/tr.sum())
 localbase=baseline(tr,te,Zlocal);Al,Bl,tl,vl,_=skl(tr,te,Zlocal,True);_,ql=quality(Al,Bl,tt,y[tr])
 for var,(fn,online) in {'online':(blocks,True),'outgame':(blocks,False),'soft':(blocks_soft,True),'outgame_soft':(blocks_soft,False)}.items():
  F,counts,_=fn(h,online)
  if var=='outgame':
   # Leakage audit: out-of-game profile counts must equal sums of complete earlier-dated games other than the held game.
   for g in sorted(set(gs)):
    rr_=np.flatnonzero(gs==g)[:1]
    exp=sum((game_p[x] for x in chron if dates[x]<dates[g] and x!=h),np.zeros_like(game_p[g]))
    assert np.array_equal(counts[rr_][0],exp[pi[rr_][0]]);leak.append([int(h),kind,int(g)])
  for fam,C in [('S',F['shoot']),('C',np.column_stack([F[k] for k in blocks_for['combined']]))]:
   asp,arec=solve(C,tr,te,*localbase,weight='state')
   pp,rec=resmulti(C[tr][m],C[te],tl[m],vl,tt[m]-1,w[m]);pa=hurdle(asp[:,1],pp,ql)
   inactive=~np.any(C[te],axis=1);pa[inactive]=HLG[inactive];name=f'HLR{fam}_{var}';pool[name][te]=pa
   if var=='online':assert np.array_equal(pa,ax6f(kind,'hurdle_local_role_shoot' if fam=='S' else 'hurdle_local_role_combined')[te])
   receipts.append(dict(game=int(h),kind=kind,model=name,active=int((~inactive).sum()),shot_gradient_inf=arec['logit_gradient_inf'],conditional_gradient_inf=rec['gradient_inf'],cap_hits=rec['cap_hits']+arec['logit_cap_hits']))
t0=time.time()
for h in games:
 tr=gs!=h;te=~tr;outer(h,tr,te,'held')
 past=np.isin(gs,[g for g in games if dates[g]<dates[h]])
 if len(set(gs[past]))>=3:outer(h,past,te,'forward')
 print('completed',h,round(time.time()-t0),flush=True)
fs=np.isfinite(pools['forward']['HLG'][:,0]);assert np.array_equal(fs,np.isfinite(ax6f('forward','hurdle_geometry')[:,0]))

# ---------------- Evaluation ----------------
def ep(a):return (a[:,1:4]*a[:,4:]).sum(1)
BINS=[0,.05,.1,.2,.4,.6,.8,1.00000001]
def classcal(z,t):
 e=0.;bins=[]
 for lo,hi in zip(BINS[:-1],BINS[1:]):
  mm=(z>=lo)&(z<hi)
  if mm.any():e+=mm.mean()*abs(t[mm].mean()-z[mm].mean());bins.append(dict(lo=lo,hi=min(hi,1),n=int(mm.sum()),observed=float(t[mm].mean()),predicted=float(z[mm].mean())))
 lz=np.log(np.clip(z,1e-12,1))-np.log(np.clip(1-z,1e-12,1))
 slope=intercept=None
 if 0<t.sum()<len(t):
  lr=LogisticRegression(C=1e6,max_iter=1000).fit(lz[:,None],t);slope=float(lr.coef_[0,0]);intercept=float(lr.intercept_[0])
 return dict(observed=float(t.mean()),predicted=float(z.mean()),ece=float(e),slope=slope,intercept=intercept,bins=bins)
def evaluate(a,sel,detail=False):
 s=a[sel];p=s[:,:4];q=s[:,4:];l=labels[sel];T=np.eye(4)[l];v=ep(s);err=(v-y[sel])**2;ll=-np.log(np.maximum(p[np.arange(len(l)),l],1e-15))
 rec=dict(n=int(sel.sum()),chances=len(set(rci[sel])),games=len(set(gs[sel])),rmse=float(np.sqrt(err.mean())),chance_rmse=float(np.sqrt(np.average(err,weights=cw[sel]))),bias=float(np.mean(v-y[sel])),logloss=float(ll.mean()),chance_logloss=float(np.average(ll,weights=cw[sel])),brier=float(np.mean(np.sum((p-T)**2,1))),classes={},quality={})
 for j,t in enumerate(types):
  c=classcal(p[:,j],T[:,j])
  if not detail:c.pop('bins')
  rec['classes'][t]=c
  if j:
   mm=l==j
   if mm.sum()>=2:
    qq=q[mm,j-1];yy=y[sel][mm];sl=float(np.cov(qq,yy)[0,1]/np.var(qq,ddof=1)) if np.var(qq)>0 else None
    rec['quality'][t]=dict(n=int(mm.sum()),bias=float(np.mean(qq-yy)),rmse=float(np.sqrt(np.mean((qq-yy)**2))),slope=sl,contribution_bias=float(np.mean(p[:,j]*q[:,j-1]-y[sel]*(l==j))))
 return rec
def boot(dsum,nsum,seed=62031):
 rng=np.random.default_rng(seed);ix=rng.integers(0,len(dsum),(10000,len(dsum)));return np.quantile(dsum[ix].sum(1)/nsum[ix].sum(1),[.025,.975]).tolist()
def paired(a,b,sel):
 gg=sorted(set(gs[sel]));e=(ep(a)-y)**2-(ep(b)-y)**2
 la=-np.log(np.maximum(a[np.arange(N),labels],1e-15));lb=-np.log(np.maximum(b[np.arange(N),labels],1e-15));dl=la-lb
 out={}
 for nm,d,wt in [('state_mse',e,np.ones(N)),('chance_mse',e,cw),('state_logloss',dl,np.ones(N)),('chance_logloss',dl,cw)]:
  ds=np.array([(d*wt)[sel&(gs==g)].sum() for g in gg]);ns=np.array([wt[sel&(gs==g)].sum() for g in gg])
  out[nm]=dict(delta=float(ds.sum()/ns.sum()),games_improved=int((ds<0).sum()),games=len(gg),ci95=boot(ds,ns))
 return out
summary=dict(n=N,forward_n=int(fs.sum()),games=len(games),models=models,matched=matched,regimes=dict(names=regime_names,edges=regime_edges[:-1],counts=np.bincount(regime,minlength=R).tolist()),end_period_states=int(end_period.sum()),
 penalties=dict(calibration=CAL_PEN,quality=Q_PEN,soft_player=KP,soft_accuracy=KA),results={})
for kind,pool in pools.items():
 sel=np.ones(N,bool) if kind=='held' else fs
 cohorts={'all':sel,'direct':sel&direct,'end_period':sel&end_period,**{r:sel&(regime==i) for i,r in enumerate(regime_names)},**{f'game_{g}':sel&(gs==g) for g in games if (sel&(gs==g)).any()}}
 summary['results'][kind]={}
 for name,a in pool.items():
  assert np.all(np.isfinite(a[sel])) and np.all(np.isnan(a[~sel]))
  assert np.max(abs(a[sel,:4].sum(1)-1))<1e-12 and np.all(a[sel,:4]>=0) and np.all((a[sel,4:]>=0)&(a[sel,4:]<=maxq))
  r={k:evaluate(a,v,k=='all') for k,v in cohorts.items() if v.sum()>0}
  if name in matched:r['paired_vs_'+matched[name]]=paired(a,pool[matched[name]],sel)
  summary['results'][kind][name]=r
  print(kind,name,round(r['all']['rmse'],6),round(r['all']['logloss'],6),flush=True)
 # Cross-game generalisation: dispersion of per-game class ECE and log loss for every model.
 summary['results'][kind]['_cross_game']={name:dict(logloss_sd=float(np.std([summary['results'][kind][name][c]['logloss'] for c in cohorts if c.startswith('game_')])),
  max_class_ece={t:float(max(summary['results'][kind][name][c]['classes'][t]['ece'] for c in cohorts if c.startswith('game_'))) for t in types}) for name in models}
columns=[];digests={};layout={}
for kind,pool in pools.items():
 layout[kind]={}
 for name,a in pool.items():
  ii=[]
  for j in range(7):
   col=np.ascontiguousarray(a[:,j]);dg=hashlib.sha256(col.tobytes()).hexdigest()
   if dg not in digests:digests[dg]=len(columns);columns.append(col)
   ii.append(digests[dg])
  layout[kind][name]=ii
summary['prediction_layout']=layout;summary['unique_prediction_columns']=len(columns);summary['leakage_audit_rows']=len(leak)
def save(n,a):
 with (out/n).open('wb') as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as w:np.save(w,a,allow_pickle=False)
save('predictions.npy.gz',np.column_stack(columns));save('regime.npy.gz',regime.astype(np.int8))
dump('summary.json',summary);dump('fit_receipts.json',receipts)
