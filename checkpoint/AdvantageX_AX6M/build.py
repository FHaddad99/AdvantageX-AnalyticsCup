"""AX6M shot-clock x geometry interaction, season lineup context, and cross-game drift diagnosis."""
import sys,pathlib,hashlib
base,root,out=map(pathlib.Path,sys.argv[1:])
_prefix=(root/'AdvantageX_AX6F/build.py').read_text().split('\nfor h in games:\n',1)[0]
assert hashlib.sha256(_prefix.encode()).hexdigest()=='ac7382d08234a8c5f832c9738ac40c477df14755164ddacc705ac8cd1ebfcba8'
exec(compile(_prefix,'AX6F_authenticated_prefix','exec'))
from scipy.stats import spearmanr
fsum=json.loads((root/'AdvantageX_AX6F/summary.json').read_text());fpred=arrload('AdvantageX_AX6F/predictions.npy.gz')
def ax6f(kind,m):return fpred[:,fsum['prediction_layout'][kind][m]]

# ---------------- Fixed design (declared before any AX6M result was computed) ----------------
clock=X[:,0];gclock=X[:,1]
regime=np.digitize(clock,[5,10,16],right=True);regime_names=['clock_le5','clock_5_10','clock_10_16','clock_gt16']
late=np.clip((10-clock)/8,0,1)            # 1 at <=2 s, 0 at >=10 s; fixed a priori
endp=(gclock<=24).astype(float)            # shot clock may be off; no imputation
gates_local=Zlocal[:,Z.shape[1]:]          # the nine AX6E local-geometry gates (same order as Zlocal tail)
assert gates_local.shape[1]==9
CLK=np.column_stack([late,endp,late[:,None]*gates_local])

# Season lineup context from the supplied ACB season shot aggregates (same source zip; no external data).
# Leave-own-game-out: each player's shots recorded in the state's own game are subtracted (all shot events, floored at 0).
agg=collections.defaultdict(lambda:np.zeros(4))  # attempts, threes, restricted-area attempts, games
for r in csv.DictReader(io.StringIO(z.read('acb_shotsaggregates_20252026.csv').decode())):
 agg[can(int(r['player_id']))]+=[float(r['attempts']),float(r['three_attempts']),float(r['zone_restricted_area_attempts']),float(r['games_played'])]
own=collections.defaultdict(lambda:np.zeros(4))
for g,e in events.items():
 seen=set()
 for q in e['shots']:
  p=can(q['shooterId']);own[(g,p)]+=[1,bool(q['three']),q['region']=='ra',0];seen.add(p)
 for c in e['chances']:
  for p in c['offPlayerIds']:own[(g,can(p))][3]=1
tot=np.sum([v for v in agg.values()],axis=0);L3=tot[1]/tot[0];LRA=tot[2]/tot[0];LUSE=np.log(tot[0]/tot[3])
KS=20.  # pseudo-attempts toward league shares; fixed a priori
def prof(g,p):
 a=np.maximum(agg[p]-own[(g,p)],0);s3=(a[1]+KS*L3)/(a[0]+KS);sra=(a[2]+KS*LRA)/(a[0]+KS)
 use=np.log((a[0]+5*np.exp(LUSE))/(a[3]+5))-LUSE  # shrunk log attempts per game vs league
 return s3-L3,sra-LRA,float(np.clip(use,-1.5,1.5)),a[0]
cache={};P3=np.zeros((N,5));PRA=np.zeros((N,5));PUS=np.zeros((N,5));PATT=np.zeros((N,5))
for i in range(N):
 for k in range(5):
  key=(int(gs[i]),int(ids[i,k]))
  if key not in cache:cache[key]=prof(*key)
  P3[i,k],PRA[i,k],PUS[i,k],PATT[i,k]=cache[key]
coverage=float((PATT>0).mean())
oth=lambda v,w:np.sum(v*w*other,axis=1)/4
SEA=np.column_stack([P3[ix,ci]*handler_shoot,PRA[ix,ci]*drive_gate,oth(P3,perim_gate),oth(PRA,rim_gate),P3.mean(1),PRA.mean(1),late*P3.mean(1),PUS[ix,ci]])
assert np.all(np.isfinite(SEA))
FEATS={'HLG':Zlocal,'HLGC':np.column_stack([Zlocal,CLK]),'HLGCS':np.column_stack([Zlocal,CLK,SEA])}
models=['HLG','HLGC','JLGC','HLGCS','JLGCS','HLGS']
FEATS['HLGS']=np.column_stack([Zlocal,SEA])
matched={'HLGC':'HLG','JLGC':'HLGC','HLGCS':'HLGC','JLGCS':'JLGC','HLGS':'HLG'}
# Completion / promotion rule, fixed now:
RULE=dict(promote='forward state EP MSE paired 95% CI entirely below 0 vs matched reference AND held paired CI upper bound <= +0.25% of reference MSE',
 late_clock_fix='forward <=5 s 3PA calibration-in-the-large gap (observed-predicted) reduced by >=50% vs HLG without breaking promote rule',
 step_complete='calibration qualified (AX6L) + per-game generalisation quantified with drift diagnosis + late-clock error either fixed by a promoted model or shown not fixable with available features')

def fit(tr,te,F):
 tt=labels[tr];m=tt>0
 sc=StandardScaler().fit(F[tr]);A=sc.transform(F[tr]);B=sc.transform(F[te])
 vc=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(A[m],tt[m]).decision_function(B)
 vj=LogisticRegression(C=1,max_iter=2000,tol=1e-8).fit(A,tt).decision_function(B)
 q=np.column_stack([np.clip(Ridge(alpha=20).fit(A[tt==j],y[tr][tt==j]).predict(B),0,cap) for j,cap in enumerate(maxq,1)])
 s=LogisticRegression(C=1,max_iter=1000).fit(A,shot[tr]).decision_function(B)
 return s,vc,vj,q
def hprob(s,c):return np.column_stack([1-expit(s),expit(s)[:,None]*softmax(c,axis=1)])
pools={k:{m:np.full((N,7),np.nan) for m in models} for k in ['held','forward']}
for h in games:
 for kind,tr in [('held',gs!=h),('forward',np.isin(gs,[g for g in games if dates[g]<dates[h]]))]:
  if kind=='forward' and len(set(gs[tr]))<3:continue
  te=gs==h;pool=pools[kind]
  for fam in ['HLG','HLGC','HLGCS','HLGS']:
   s,vc,vj,q=fit(tr,te,FEATS[fam]);pool[fam][te]=bundle(hprob(s,vc),q)
   if fam=='HLG':assert np.allclose(pool['HLG'][te],ax6f(kind,'hurdle_local_geometry')[te],atol=1e-10,rtol=0)
   if fam in ('HLGC','HLGCS'):pool['J'+fam[1:]][te]=bundle(softmax(vj,axis=1),q)
 print('completed',h,flush=True)
fs=np.isfinite(pools['forward']['HLG'][:,0])

def ep(a):return (a[:,1:4]*a[:,4:]).sum(1)
def evaluate(a,sel):
 s=a[sel];p=s[:,:4];q=s[:,4:];l=labels[sel];T=np.eye(4)[l];v=ep(s);err=(v-y[sel])**2;ll=-np.log(np.maximum(p[np.arange(len(l)),l],1e-15))
 rec=dict(n=int(sel.sum()),rmse=float(np.sqrt(err.mean())),chance_rmse=float(np.sqrt(np.average(err,weights=cw[sel]))),bias=float(np.mean(v-y[sel])),logloss=float(ll.mean()),brier=float(np.mean(np.sum((p-T)**2,1))),classes={})
 for j,t in enumerate(types):
  rec['classes'][t]=dict(observed=float(T[:,j].mean()),predicted=float(p[:,j].mean()))
  if j:mm=l==j;rec['classes'][t]['quality_bias']=float(np.mean(q[mm,j-1]-y[sel][mm])) if mm.any() else None
 return rec
def boot(ds,ns):
 rng=np.random.default_rng(62031);ixx=rng.integers(0,len(ds),(10000,len(ds)));return np.quantile(ds[ixx].sum(1)/ns[ixx].sum(1),[.025,.975]).tolist()
def paired(a,b,sel):
 gg=sorted(set(gs[sel]));e=(ep(a)-y)**2-(ep(b)-y)**2;dl=-np.log(np.maximum(a[np.arange(N),labels],1e-15))+np.log(np.maximum(b[np.arange(N),labels],1e-15));out_={}
 basemse=float(np.mean((ep(b)[sel]-y[sel])**2))
 for nm,d,w in [('state_mse',e,np.ones(N)),('chance_mse',e,cw),('state_logloss',dl,np.ones(N))]:
  ds=np.array([(d*w)[sel&(gs==g)].sum() for g in gg]);ns=np.array([w[sel&(gs==g)].sum() for g in gg])
  out_[nm]=dict(delta=float(ds.sum()/ns.sum()),games_improved=int((ds<0).sum()),games=len(gg),ci95=boot(ds,ns))
 out_['reference_state_mse']=basemse
 return out_
summary=dict(n=N,forward_n=int(fs.sum()),models=models,matched=matched,rule=RULE,late_definition='clip((10-effective_clock)/8,0,1)',season_profile=dict(pseudo_attempts=KS,league_three_share=L3,league_ra_share=LRA,lineup_player_coverage=coverage,leave_own_game_out=True,forward_note='season aggregates include later games: forward results for *S models are season-context, not strictly prospective'),results={},drift={},decision={})
for kind,pool in pools.items():
 sel=np.ones(N,bool) if kind=='held' else fs
 cohorts={'all':sel,'end_period':sel&(endp>0),**{r:sel&(regime==i) for i,r in enumerate(regime_names)},**{f'game_{g}':sel&(gs==g) for g in games if (sel&(gs==g)).any()}}
 summary['results'][kind]={}
 for name,a in pool.items():
  assert np.all(np.isfinite(a[sel])) and np.max(abs(a[sel,:4].sum(1)-1))<1e-12 and np.all((a[sel,4:]>=0)&(a[sel,4:]<=maxq))
  r={k:evaluate(a,v) for k,v in cohorts.items()}
  r['paired_vs_HLG']=paired(a,pool['HLG'],sel)
  if name in matched:r['paired_vs_'+matched[name]]=paired(a,pool[matched[name]],sel)
  summary['results'][kind][name]=r;print(kind,name,round(r['all']['rmse'],6),round(r['all']['logloss'],6),flush=True)
 # Drift diagnosis: per-game bias, share of squared error from game-level mean bias, and Spearman association with game covariates.
 summary['drift'][kind]={}
 gg=[g for g in games if (sel&(gs==g)).any()]
 cov={'date_rank':[chron.index(g) for g in gg],'states':[int((sel&(gs==g)).sum()) for g in gg],'late_share':[float(late[sel&(gs==g)].mean()) for g in gg],'observed_shot_rate':[float(shot[sel&(gs==g)].mean()) for g in gg],'observed_three_share':[float((labels[sel&(gs==g)]==1).mean()) for g in gg],'lineup_season_three_dev':[float(P3[sel&(gs==g)].mean()) for g in gg]}
 for name in ['HLG','HLGC','HLGCS']:
  a=pool[name];v=ep(a);err=(v-y)**2;bias=[float(np.mean(v[sel&(gs==g)]-y[sel&(gs==g)])) for g in gg];n=[int((sel&(gs==g)).sum()) for g in gg]
  shotgap=[float(np.mean((1-a[sel&(gs==g),0])-shot[sel&(gs==g)])) for g in gg]
  summary['drift'][kind][name]=dict(games=[int(g) for g in gg],ep_bias=bias,shot_rate_gap=shotgap,game_bias_share_of_mse=float(np.dot(n,np.square(bias))/err[sel].sum()),
   spearman_ep_bias={k:float(spearmanr(bias,c)[0]) for k,c in cov.items()},spearman_shot_gap={k:float(spearmanr(shotgap,c)[0]) for k,c in cov.items()})
 summary['drift'][kind]['covariates']=cov
# Decision under the fixed rule.
def ok(name,ref):
 f=summary['results']['forward'][name]['paired_vs_'+ref];h_=summary['results']['held'][name]['paired_vs_'+ref]
 return bool(f['state_mse']['ci95'][1]<0 and h_['state_mse']['ci95'][1]<=.0025*h_['reference_state_mse'])
gap=lambda m:summary['results']['forward'][m]['clock_le5']['classes']['three']['observed']-summary['results']['forward'][m]['clock_le5']['classes']['three']['predicted']
for name in models[1:]:
 summary['decision'][name]=dict(promote_vs_HLG=ok(name,'HLG'),late3_gap_forward=gap(name),late3_gap_reduction=1-gap(name)/gap('HLG'))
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
save('predictions.npy.gz',np.column_stack(columns));save('season_profile.npy.gz',np.stack([P3,PRA,PUS,PATT],axis=2))
dump('summary.json',summary)
