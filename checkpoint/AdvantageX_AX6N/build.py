"""AX6N targeted late-clock correction on the promoted AX6M season-context model (HLGS)."""
import sys,pathlib,hashlib
base,root,out=map(pathlib.Path,sys.argv[1:])
_prefix=(root/'AdvantageX_AX6M/build.py').read_text().split('\nfor h in games:\n',1)[0]
assert hashlib.sha256(_prefix.encode()).hexdigest()=='3d4a389df437599c3295c095cddd198c1585000dfef8eda3b8dd9b3978aa00c9'
exec(compile(_prefix,'AX6M_authenticated_prefix','exec'))
_src=(root/'AdvantageX_AX6M/build.py').read_text();_seg=_src[_src.index('def ep(a):'):_src.index('summary=dict(n=N')]
assert hashlib.sha256(_seg.encode()).hexdigest()=='4d42517c3f620965b3dbc174469d6a79b987359e8f97bbe71346ac868c98fb0d'
exec(compile(_seg,'AX6M_authenticated_metrics','exec'))
hsum=json.loads((root/'AdvantageX_AX6M/summary.json').read_text());hpred=arrload('AdvantageX_AX6M/predictions.npy.gz')
def ax6h(kind,m):return hpred[:,hsum['prediction_layout'][kind][m]]

# Fixed design (declared before any AX6N result). AX6M showed the full clock block fixes the late 3PA share
# but over-predicts late rim attempts and does not lower EP error. Hypothesis: the clock acts on shot *choice*
# (which type, given a shot), not on whether a shot happens or its quality.
CLK2=np.column_stack([late,endp])
HS=FEATS['HLGS'];HSC=np.column_stack([HS,CLK])
variants={
 'HLGS':dict(shot=HS,cond=HS,qual=HS),                                   # AX6M promoted model, parity
 'HLGS_ct':dict(shot=HS,cond=HSC,qual=HS),                               # full clock block in conditional type only
 'HLGS_ct_s2':dict(shot=np.column_stack([HS,CLK2]),cond=HSC,qual=HS),    # + main clock terms in shot probability
 'HLGS_c2':dict(shot=np.column_stack([HS,CLK2]),cond=np.column_stack([HS,CLK2]),qual=HS), # main clock terms only, no interactions
}
models=list(variants);matched={m:'HLGS' for m in models[1:]}
RULE=dict(promote='forward state EP MSE paired 95% CI upper < +0.25% of HLGS MSE (no material harm) AND held likewise AND forward <=5 s 3PA gap reduced by >=50% AND forward <=5 s rim-attempt gap not enlarged',
 interpretation='a promoted variant closes the late-clock item of the calibration/cross-game step')
def comp(tr,te,F):
 sc=StandardScaler().fit(F[tr]);return sc.transform(F[tr]),sc.transform(F[te])
def fitv(tr,te,v):
 tt=labels[tr];m=tt>0
 A,B=comp(tr,te,v['shot']);s=LogisticRegression(C=1,max_iter=1000).fit(A,shot[tr]).decision_function(B)
 A,B=comp(tr,te,v['cond']);c=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(A[m],tt[m]).decision_function(B)
 A,B=comp(tr,te,v['qual']);q=np.column_stack([np.clip(Ridge(alpha=20).fit(A[tt==j],y[tr][tt==j]).predict(B),0,cap) for j,cap in enumerate(maxq,1)])
 return bundle(hprob(s,c),q)
pools={k:{m:np.full((N,7),np.nan) for m in models} for k in ['held','forward']}
for h in games:
 for kind,tr in [('held',gs!=h),('forward',np.isin(gs,[g for g in games if dates[g]<dates[h]]))]:
  if kind=='forward' and len(set(gs[tr]))<3:continue
  te=gs==h
  for name,v in variants.items():pools[kind][name][te]=fitv(tr,te,v)
  assert np.allclose(pools[kind]['HLGS'][te],ax6h(kind,'HLGS')[te],atol=1e-10,rtol=0)
 print('completed',h,flush=True)
fs=np.isfinite(pools['forward']['HLGS'][:,0])
summary=dict(n=N,forward_n=int(fs.sum()),models=models,matched=matched,rule=RULE,results={},decision={})
for kind,pool in pools.items():
 sel=np.ones(N,bool) if kind=='held' else fs
 cohorts={'all':sel,'end_period':sel&(endp>0),**{r:sel&(regime==i) for i,r in enumerate(regime_names)},**{f'game_{g}':sel&(gs==g) for g in games if (sel&(gs==g)).any()}}
 summary['results'][kind]={}
 for name,a in pool.items():
  assert np.all(np.isfinite(a[sel])) and np.max(abs(a[sel,:4].sum(1)-1))<1e-12 and np.all((a[sel,4:]>=0)&(a[sel,4:]<=maxq))
  r={k:evaluate(a,v) for k,v in cohorts.items()};r['paired_vs_HLGS']=paired(a,pool['HLGS'],sel);r['paired_vs_HLG']=paired(a,ax6h(kind,'HLG'),sel)
  summary['results'][kind][name]=r;print(kind,name,round(r['all']['rmse'],6),round(r['all']['logloss'],6),flush=True)
gap=lambda m,t:summary['results']['forward'][m]['clock_le5']['classes'][t]['observed']-summary['results']['forward'][m]['clock_le5']['classes'][t]['predicted']
for name in models[1:]:
 f=summary['results']['forward'][name]['paired_vs_HLGS'];h_=summary['results']['held'][name]['paired_vs_HLGS']
 nh=lambda p:bool(p['state_mse']['ci95'][1]<=.0025*p['reference_state_mse'])
 g3=1-abs(gap(name,'three'))/abs(gap('HLGS','three'));grim=abs(gap(name,'rim'))<=abs(gap('HLGS','rim'))
 summary['decision'][name]=dict(no_harm_forward=nh(f),no_harm_held=nh(h_),late3_gap_reduction=g3,late_rim_gap_not_enlarged=grim,promote=bool(nh(f) and nh(h_) and g3>=.5 and grim))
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
summary['prediction_layout']=layout
def save(n,a):
 with (out/n).open('wb') as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as w:np.save(w,a,allow_pickle=False)
save('predictions.npy.gz',np.column_stack(columns));dump('summary.json',summary)
