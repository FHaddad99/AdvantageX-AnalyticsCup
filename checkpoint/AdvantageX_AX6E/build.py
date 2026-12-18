"""AX6E support-aware role-mechanism residual qualification. Source-only historical event counts."""
import sys,pathlib,zipfile,json,gzip,csv,io,collections,math
import numpy as np
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
from scipy.special import expit,logit
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
def read(p):
 with gzip.open(root/p,'rt') as f:return [json.loads(l) for l in f]
def dump(n,x): (out/n).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False,default=lambda v:v.item() if isinstance(v,np.generic) else (_ for _ in ()).throw(TypeError(type(v).__name__)))+'\n')
def gz(n,rs):
 with (out/n).open('wb') as f:
  with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as w:
   for r in rs:w.write((json.dumps(r,sort_keys=True,separators=(',',':'))+'\n').encode())
rows=read('AdvantageX_AX5B/rows.jsonl.gz'); N=len(rows)
keys={(r['game'],r['chance'],r['frame']):k for k,r in enumerate(rows)}
gs=np.array([r['game'] for r in rows]);games=sorted(set(gs));y=np.array([r['y'] for r in rows]);shot=np.array([r['shot'] for r in rows]);direct=np.array([r['direct'] for r in rows])
X=np.array([r['context']+r['offense']+r['mechanical']+r['access'] for r in rows])
state=[None]*N
for r in read('AdvantageX_AX3C/states.jsonl.gz'):
 k=keys.get(tuple(r[:3]))
 if k is not None: state[k]=r
assert all(r is not None for r in state)
z=zipfile.ZipFile(base)
alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))}
can=lambda p:alias.get(p,p)
events={g:json.loads(z.read(f'{g}_dynamic_events.json')) for g in games}
dates={g:json.loads(z.read(f'{g}_game_data.json'))['date'] for g in games}
chron=sorted(games,key=dates.get);assert len(set(dates.values()))==len(games)
players=sorted({can(p) for e in events.values() for c in e['chances'] for p in c['offPlayerIds']+c['defPlayerIds']})
pidx={p:i for i,p in enumerate(players)};teams=sorted({c['defTeamId'] for e in events.values() for c in e['chances']});tidx={p:i for i,p in enumerate(teams)}
# profile count order: offensive on-court chances, FGA, 3PA, 3PM, catch-and-shoot 3PA, rim FGA, drives, touches, handler picks/handoffs, screens.
P=12; K=13
btypes=['over','under','switch','blitz','ice','other']; stypes=['soft','show','switch','blitz','ice','other']
chance={};chance_p={};chance_t={};game_p={};game_t={}; prior_p={};prior_t={}; audit=collections.Counter()
for g in games:
 e=events[g]; ps={p['id']:p for p in e['possessions']}; by=collections.defaultdict(lambda:collections.defaultdict(list))
 for family in ['shots','touches','drives','picks','handoffs','off_ball_screens','passes','matchups']:
  for q in e[family]:by[q['chanceId']][family].append(q)
 ordered=sorted(e['chances'],key=lambda c:(c['startFrame'],c['id'])); valid=[]
 for c in ordered:
  cid=c['id'];off=[can(p) for p in c['offPlayerIds']];df=[can(p) for p in c['defPlayerIds']]
  chance[cid]=(g,c,ps[c['possessionId']]['leftHoop'],by[cid]['matchups'])
  pc=np.zeros((len(players),P),int);tc=np.zeros((len(teams),K),int);chance_p[cid]=pc;chance_t[cid]=tc
  if not c.get('usable') or c['endFrame']<=c['startFrame'] or len(set(off+df))!=10 or len(off)!=5 or len(df)!=5: audit['invalid_chances']+=1;continue
  audit['profile_chances']+=1
  for pid in off:pc[pidx[pid],0]+=1
  def inc(q,f,idx):
   p=can(q.get(f)); 
   if p in off:pc[pidx[p],idx]+=1;return True
   audit['off_event_lineup_mismatch']+=1;return False
  for fam,es in by[cid].items():
   for q in es:
    if fam=='matchups':continue
    a=q.get('startFrame',q.get('frame')); b=q.get('endFrame',a)
    if not isinstance(a,int) or not isinstance(b,int) or not (c['startFrame']<=a<=b<=c['endFrame']) or q.get('offTeamId')!=c['offTeamId'] or q.get('defTeamId')!=c['defTeamId']:
     audit['event_boundary_or_team_rejected']+=1;continue
    if fam=='shots':
     if q.get('fouled'):continue
     p=can(q.get('shooterId'))
     if p not in off:audit['off_event_lineup_mismatch']+=1;continue
     j=pidx[p];pc[j,1]+=1;pc[j,2]+=bool(q.get('three'));pc[j,3]+=bool(q.get('three') and q.get('outcome'));pc[j,4]+=bool(q.get('three') and q.get('catchAndShoot'));pc[j,5]+=q.get('region')=='ra'
    elif fam=='touches':inc(q,'playerId',7)
    elif fam=='drives':inc(q,'ballhandlerId',6)
    elif fam=='off_ball_screens':inc(q,'screenerId',9)
    elif fam=='passes':
     if q.get('complete') and not q.get('inbounds'):
      if inc(q,'passerId',10) and q.get('assistOpp'):inc(q,'passerId',11)
    elif fam in ('picks','handoffs'):
     f,h,d1,d2,bf,sf=('ballhandlerId','screenerId','ballhandlerDefId','screenerDefId','bhrDefType','scrDefType') if fam=='picks' else ('receiverId','setterId','receiverDefId','setterDefId','receiverDefType','setterDefType')
     ok1=inc(q,f,8);ok2=inc(q,h,9)
     if ok1 and ok2 and can(q.get(d1)) in df and can(q.get(d2)) in df:
      t=tidx[c['defTeamId']];bt=q.get(bf);st=q.get(sf);tc[t,0]+=1;tc[t,1+(btypes.index(bt) if bt in btypes else 5)]+=1;tc[t,7+(stypes.index(st) if st in stypes else 5)]+=1
      audit['scheme_events']+=1
     else:audit['scheme_identity_rejected']+=1
  valid.append(c)
 # chronological history; no current chance, even if earlier event in same chance.
 cp=np.zeros((len(players),P),int);ct=np.zeros((len(teams),K),int);ends=sorted(valid,key=lambda c:(c['endFrame'],c['id']));j=0
 for c in ordered:
  while j<len(ends) and ends[j]['endFrame']<c['startFrame']:
   k=ends[j]['id'];cp+=chance_p[k];ct+=chance_t[k];j+=1
  prior_p[c['id']]=cp.copy();prior_t[c['id']]=ct.copy()
 game_p[g]=sum((chance_p[c['id']] for c in valid),np.zeros_like(cp));game_t[g]=sum((chance_t[c['id']] for c in valid),np.zeros_like(ct))
print('history built',dict(audit),flush=True)
# geometry in AX3C canonical state order; exact carrier not inferred anew.
xy=np.array([r[5] for r in state]);vel=np.array([r[6] for r in state]);ids=np.array([[can(p) for p in r[4]] for r in state]);ci=np.array([r[4].index(r[3]) for r in state]);assert (ci<5).all()
ix=np.arange(N);rim=np.array([[-41.75 if chance[r['chance']][2] else 41.75,0] for r in rows])
off=xy[:,:5];df=xy[:,5:];d=np.linalg.norm(off[:,:,None]-df[:,None],axis=3);near=d.min(2);rd=np.linalg.norm(off-rim[:,None],axis=2);far=rd>=22
cr=off[ix,ci];axis=rim-cr;length=np.linalg.norm(axis,axis=1);axis/=np.maximum(length[:,None],1e-9)
rel=df-cr[:,None];along=np.einsum('nki,ni->nk',rel,axis);lat=np.linalg.norm(rel-along[:,:,None]*axis[:,None],axis=2)
nd=np.sort(d[ix,ci],axis=1);nearest=d[ix,ci].argmin(1);clear=(nd[:,0]<=8)&(nd[:,1]-nd[:,0]>=1)
lane=(along>0)&(along<length[:,None])&(lat<=6)
lane[ix,nearest]=False
other=np.arange(5)[None]!=ci[:,None];otheri=np.argsort(~other,axis=1)[:,:4];opennear=np.minimum(near,15)
take=lambda a:a[ix[:,None],otheri]
G=np.column_stack([take(rd).mean(1),take(rd).std(1),take(near).mean(1),take(near).min(1),take(near).std(1),take(far).sum(1),(take(far)*take(opennear)).sum(1)/4,nd[:,1],lane.sum(1),np.linalg.norm(df-rim[:,None],axis=2).min(1),np.linalg.norm(df-rim[:,None],axis=2).mean(1)])
# All orientation-invariant local mechanism gates from current tracking only.
# Heuristic distances (feet); these are opportunity proxies, not provider action labels.
clip=lambda x:np.clip(x,0,1)
perim=clip((rd-19)/4) # smooth band around typical three-point range; not legal arc adjudication
gap=clip((near-3)/5)
route=off-cr[:,None];length_pass=np.linalg.norm(route,axis=2)
unit=route/np.maximum(length_pass[:,:,None],1e-9)
relpass=df[:,None,:,:]-cr[:,None,None,:]
alongpass=np.einsum('nfdk,nfk->nfd',relpass,unit)
latpass=np.linalg.norm(relpass-alongpass[:,:,:,None]*unit[:,:,None,:],axis=3)
pass_block=((alongpass>0)&(alongpass<length_pass[:,:,None])&(latpass<=2.5)).sum(axis=2)
pass_gate=clip((length_pass-4)/5)*np.exp(-.55*pass_block)
perim_gate=perim*gap*pass_gate*other
handler_shoot=perim[ix,ci]*gap[ix,ci]
carrier_rd=rd[ix,ci]
drive_gate=clip((carrier_rd-5)/8)*clip((32-carrier_rd)/10)*np.exp(-.35*lane.sum(1))
# Off-ball rim opportunity combines proximity to rim with separation and pass corridor.
rim_gate=clip((16-rd)/10)*gap*pass_gate*other
creation_gate=clip((take(pass_gate).mean(1)))*clip((near[ix,ci]-1)/5)
# A teammate near the ballhandler and his/her closest defender suggests potential screen geometry.
# No claim this constitutes a real pick or handoff.
scr=clip((9-length_pass)/5)*clip((7-near)/4)*other
screen_gate=scr.max(1)
# Team scheme features are historical ONLY, locally gated to potential on-ball screen geometry.
Z=np.column_stack([X,G])
Zlocal=np.column_stack([Z,handler_shoot,perim_gate.max(1),perim_gate.mean(1),drive_gate,rim_gate.max(1),rim_gate.mean(1),creation_gate,screen_gate,take(pass_gate).mean(1)])
cids=sorted({r['chance'] for r in rows});cidx={c:i for i,c in enumerate(cids)};rci=np.array([cidx[r['chance']] for r in rows])
pi=np.vectorize(pidx.__getitem__,otypes=[int])(ids[:,:5])
# Prior means fixed a priori for cold starts, then adapted by all *other* players in each allowed chance-start history.
# Rate units are counts per offensive chance; accuracy separately per prior 3PA.
rate_indices=[2,4,5,6,7,8,9,10,11]
fixed=np.array([.07,.045,.055,.06,.65,.10,.13,.50,.07])
scales=np.array([.12,.09,.10,.12,.70,.18,.24,.65,.16])
# Counts up to current chance are constructed excluding held game from other-game histories.
def blocks(held,online):
 pc=[];tc=[]
 for cid in cids:
  g,c,*_=chance[cid]
  pp=np.zeros_like(game_p[g]);tt=np.zeros_like(game_t[g])
  for h in chron:
   if dates[h]<dates[g] and h!=held:pp+=game_p[h];tt+=game_t[h]
  if online:pp+=prior_p[cid];tt+=prior_t[cid]
  pc.append(pp);tc.append(tt[tidx[c['defTeamId']]])
 pc=np.array(pc);tc=np.array(tc)
 counts=pc[rci[:,None],pi];pop=pc.sum(1)[rci,None,:]-counts
 # Other-player rate and accuracy priors, with fixed prior pseudo-observations.
 other_rates=(pop[:,:,rate_indices]+100*fixed)/(pop[:,:,0,None]+100)
 rates=(counts[:,:,rate_indices]+20*other_rates)/(counts[:,:,0,None]+20)
 other_acc=(pop[:,:,3]+30*.33)/(pop[:,:,2]+30)
 acc=(counts[:,:,3]+10*other_acc)/(counts[:,:,2]+10)
 # Posterior deviations already shrink with support. Additional conservative support gates.
 sup=counts[:,:,0]/(counts[:,:,0]+20)
 accsup=counts[:,:,2]/(counts[:,:,2]+10)
 d=np.clip((rates-other_rates)/scales,-1,1)*sup[:,:,None]
 a=np.clip((acc-other_acc)/.25,-1,1)*accsup
 # Shooting tendency and finishing accuracy kept separate. Off-ball channels modulated by a local passing path.
 weighted=lambda v,w:np.sum(v*w,axis=1)/4
 # Separate carrier shooting, offball shooting, catch-and-shoot, and accuracy.
 sh=np.column_stack([d[ix,ci,0]*handler_shoot,a[ix,ci]*handler_shoot,weighted(d[:,:,0],perim_gate),weighted(d[:,:,1],perim_gate),weighted(a,perim_gate),np.max(np.maximum(d[:,:,0],0)*perim_gate,axis=1),np.max(np.maximum(-d[:,:,0],0)*perim_gate,axis=1)])
 # Prior drives, rim attempts, touch volume, completed passes and assist opportunities.
 dr=np.column_stack([d[ix,ci,3]*drive_gate,d[ix,ci,2]*drive_gate,weighted(d[:,:,2],rim_gate),d[ix,ci,4]*creation_gate,d[ix,ci,7]*creation_gate,d[ix,ci,8]*creation_gate])
 # Screen-set rate of local candidate, handler pick/handoff rate. Relevant geometry is needed to activate features.
 se=np.column_stack([weighted(d[:,:,6],scr),d[ix,ci,5]*screen_gate])
 nt=tc[rci,0];prior=tc[rci,:]; # team history coverage proportions with conservative shrink and support
 fr=(prior[:,1:]+8/6)/(nt[:,None]+8)
 dv=(fr-1/6)*(nt[:,None]/(nt[:,None]+20))
 scheme=dv*screen_gate[:,None]
 # Only historical scheme distribution with local opportunity and offensive propensity; no observed current scheme.
 scheme=np.column_stack([scheme,screen_gate*dv[:,1]*d[ix,ci,0],screen_gate*dv[:,2]*d[ix,ci,5]])
 # exact neutral fallback when histories or local gates are zero.
 return dict(shoot=sh,drive_create=dr,screen=se,scheme=scheme),counts,tc[rci]
# Fixed ablations. No search over hyperparameters on outer folds. New residuals cannot alter the frozen geometry coefficients.
initial=['geometry','shoot','drive_create','screen','scheme','personnel','combined','pregame_combined']
controls=['geometry_chance','chance_shoot','chance_combined','state_shoot','state_combined','local_geometry_state','local_geometry_chance','local_state_shoot','local_state_combined','local_chance_shoot','local_chance_combined']
names=initial+controls
matched={'chance_shoot':'geometry_chance','chance_combined':'geometry_chance','state_shoot':'geometry','state_combined':'geometry','local_state_shoot':'local_geometry_state','local_state_combined':'local_geometry_state','local_chance_shoot':'local_geometry_chance','local_chance_combined':'local_geometry_chance'}
blocks_for={'shoot':['shoot'],'drive_create':['drive_create'],'screen':['screen'],'scheme':['scheme'],'personnel':['shoot','drive_create','screen'],'combined':['shoot','drive_create','screen','scheme'],'pregame_combined':['shoot','drive_create','screen','scheme']}
# Opportunity thresholds used only for reporting, not fitting.
gates={'perimeter':(perim_gate.max(1)>=.25)|(handler_shoot>=.25),'drive':drive_gate>=.35,'rim_receive':rim_gate.max(1)>=.25,'creation':creation_gate>=.35,'potential_screen':screen_gate>=.35}
# Prior support strata are computed from held-game profiles; overlapping mechanisms are reported separately.
masks={**gates}; support_masks={k:np.zeros(N,bool) for k in ['carrier20','offball20_all','perimeter_attempts5','scheme20','cold_pregame','active_shoot','active_personnel','active_scheme','cold_combined']}
pred={m:np.full((N,2),np.nan) for m in names};fwd={m:np.full((N,2),np.nan) for m in names}
snapshots=[];fit_receipts=[];cs=np.bincount(rci);cw=1/cs[rci]
# Fixed penalty 10 effective chances, ±0.10 point and ±0.35 logit caps (development heuristic, not fit to test results).
penalty=10.; vcap=.10; lcap=.35
def baseline(train,test,features=Z,weight='state'):
 if weight=='chance':
  w=cw[train]*train.sum()/cw[train].sum()
  sc=StandardScaler().fit(features[train],sample_weight=w)
 else:
  w=None;sc=StandardScaler().fit(features[train])
 a=sc.transform(features[train]);b=sc.transform(features[test])
 lr=Ridge(alpha=20).fit(a,y[train],sample_weight=w);lg=LogisticRegression(C=1,max_iter=1000).fit(a,shot[train],sample_weight=w)
 return np.clip(lr.predict(a),0,3),np.clip(lr.predict(b),0,3),lg.decision_function(a),lg.decision_function(b)
def solve(B,train,test,vt,ve,lt,le,weight='chance'):
 a=B[train];b=B[test];w=cw[train] if weight=='chance' else np.full(train.sum(),cw[train].sum()/train.sum())
 # chance-weighted additive residual fits in physically bounded features; no intercept, no new scaling.
 H=(a.T*w)@a+penalty*np.eye(a.shape[1]);beta=np.linalg.solve(H,a.T@(w*(y[train]-vt)))
 def objective(q):
  eta=lt+a@q;p=expit(eta)
  return np.dot(w,np.logaddexp(0,eta)-shot[train]*eta)+.5*penalty*np.dot(q,q),a.T@(w*(p-shot[train]))+penalty*q
 # Strictly convex ridge-logistic residual; deterministic damped Newton with gradient certificate.
 # A preliminary L-BFGS run reported abnormal line search in a control fold, so use the same solver everywhere.
 q=np.zeros(a.shape[1]);gradnorm=None
 for it in range(100):
  val,grad=objective(q);gradnorm=float(np.max(abs(grad)))
  if gradnorm<=1e-8:break
  p=expit(lt+a@q);H=(a.T*(w*p*(1-p)))@a+penalty*np.eye(a.shape[1])
  step=np.linalg.solve(H,grad);scale=1.
  while scale>1e-8 and objective(q-scale*step)[0]>val-1e-4*scale*np.dot(grad,step)+1e-12:scale*=.5
  assert scale>1e-8
  q-=scale*step
 else:raise RuntimeError('Newton did not converge')
 delta=b@beta;ld=b@q
 outp=np.column_stack([np.clip(ve+np.clip(delta,-vcap,vcap),0,3),expit(le+np.clip(ld,-lcap,lcap))])
 return outp,dict(beta=beta.tolist(),logit_beta=q.tolist(),logit_gradient_inf=gradnorm,logit_iterations=it,n_train=int(train.sum()),training_chances=len(set(rci[train])),value_cap_hits=int((abs(delta)>vcap).sum()),logit_cap_hits=int((abs(ld)>lcap).sum()),active=int(np.any(b!=0,axis=1).sum()))
def one_fold(h,train,test,kind,F,F0):
 vt,ve,lt,le=baseline(train,test);outpred=pred if kind=='held' else fwd
 outpred['geometry'][test]=np.column_stack([ve,expit(le)])
 for m in initial[1:]:
  v=F0 if m=='pregame_combined' else F
  B=np.column_stack([v[k] for k in blocks_for[m]])
  p,receipt=solve(B,train,test,vt,ve,lt,le);outpred[m][test]=p
  fit_receipts.append(dict(game=int(h),kind=kind,model=m,**receipt))
  inactive=~np.any(B[test]!=0,axis=1);assert np.array_equal(p[inactive],outpred['geometry'][test][inactive])
 # Supplementary matched objective and local geometry-only controls. Added after observing the objective tradeoff,
 # NOT treated as preregistered independent evidence; no hyperparameter search or test-driven model selection.
 for ref,features,w in [('geometry',Z,'state'),('geometry_chance',Z,'chance'),('local_geometry_state',Zlocal,'state'),('local_geometry_chance',Zlocal,'chance')]:
  ref_fit=(vt,ve,lt,le) if ref=='geometry' else baseline(train,test,features,w)
  if ref!='geometry':outpred[ref][test]=np.column_stack([ref_fit[1],expit(ref_fit[3])])
  for m,reference in matched.items():
   if ref!=reference:continue
   family='shoot' if m.endswith('shoot') else 'combined'
   B=np.column_stack([F[k] for k in blocks_for[family]])
   p,receipt=solve(B,train,test,*ref_fit,weight=w);outpred[m][test]=p
   fit_receipts.append(dict(game=int(h),kind=kind,model=m,reference=ref,weight=w,**receipt))
   inactive=~np.any(B[test]!=0,axis=1);assert np.array_equal(p[inactive],outpred[ref][test][inactive])

for h in games:
 tr=gs!=h;te=~tr
 F,C,T=blocks(h,True);F0,C0,T0=blocks(h,False)
 for k in np.flatnonzero(te)[np.unique(rci[te],return_index=True)[1]]:
  snapshots.append(dict(game=int(h),chance=rows[k]['chance'],frame=rows[k]['frame'],offensive_players=ids[k,:5].tolist(),pregame_counts=C0[k].tolist(),online_counts=C[k].tolist(),pregame_scheme=T0[k].tolist(),online_scheme=T[k].tolist()))
 support_masks['carrier20'][te]=(C[ix,ci,0][te]>=20)
 support_masks['offball20_all'][te]=np.all(take(C[:,:,0])[te]>=20,axis=1)
 support_masks['perimeter_attempts5'][te]=np.any((C[:,:,2][te]>=5)&((perim_gate[te]>=.25)|((np.arange(5)[None,:]==ci[te,None])&(handler_shoot[te,None]>=.25))),axis=1)
 support_masks['scheme20'][te]=T[te,0]>=20
 support_masks['cold_pregame'][te]=~np.any(np.column_stack(list(F0.values()))[te]!=0,axis=1)
 support_masks['active_shoot'][te]=np.any(F['shoot'][te]!=0,axis=1)
 support_masks['active_personnel'][te]=np.any(np.column_stack([F[k] for k in blocks_for['personnel']])[te]!=0,axis=1)
 support_masks['active_scheme'][te]=np.any(F['scheme'][te]!=0,axis=1)
 support_masks['cold_combined'][te]=~np.any(np.column_stack(list(F.values()))[te]!=0,axis=1)
 one_fold(h,tr,te,'held',F,F0)
 past=np.isin(gs,[g for g in games if dates[g]<dates[h]])
 if len(set(gs[past]))>=3:one_fold(h,past,te,'forward',F,F0)
 print('completed held and eligible forward',h,flush=True)
# Frozen AX6D geometry parity.
with gzip.open(root/'AdvantageX_AX6D/predictions.npy.gz','rb') as f:old=np.load(f,allow_pickle=False)
held_parity=float(np.max(abs(pred['geometry']-old[:,2:4])))
fs=np.isfinite(fwd['geometry'][:,0]);forward_parity=float(np.max(abs(fwd['geometry'][fs]-old[fs,14:16])))
assert max(held_parity,forward_parity)<1e-10,(held_parity,forward_parity)
def metrics(a,sel):
 v,p=a[sel].T;e=(v-y[sel])**2
 return dict(n=int(sel.sum()),games=len(set(gs[sel])),chances=len(set(rci[sel])),rmse=float(np.sqrt(e.mean())),chance_balanced_rmse=float(np.sqrt(np.average(e,weights=cw[sel]))),auc=float(roc_auc_score(shot[sel],p)) if len(set(shot[sel]))>1 else None,brier=float(np.mean((p-shot[sel])**2)),bias=float(np.mean(v-y[sel])))
def paired(a,b,sel):
 # Resample entire games; paired state and chance-weighted deltas; not independent frames.
 gg=sorted(set(gs[sel]));err=(a[:,0]-y)**2-(b[:,0]-y)**2
 d=np.array([err[sel&(gs==g)].sum() for g in gg]);n=np.array([(sel&(gs==g)).sum() for g in gg])
 dd=np.array([(err[sel&(gs==g)]*cw[sel&(gs==g)]).sum() for g in gg]);nn=np.array([cw[sel&(gs==g)].sum() for g in gg])
 rng=np.random.default_rng(62031);draw=rng.integers(0,len(gg),(10000,len(gg)))
 b1=d[draw].sum(1)/n[draw].sum(1);b2=dd[draw].sum(1)/nn[draw].sum(1)
 return dict(games=len(gg),games_improved=int((d<0).sum()),mse_delta=float(d.sum()/n.sum()),mse_ci95=np.quantile(b1,[.025,.975]).tolist(),chance_weighted_mse_delta=float(dd.sum()/nn.sum()),chance_weighted_ci95=np.quantile(b2,[.025,.975]).tolist())
# Report AX5B target mechanism (future shot type) only retrospectively for diagnostics, never in predictors.
future={}
for g,e in events.items():
 by=collections.defaultdict(list)
 for sh in e['shots']:by[sh['chanceId']].append(sh)
 for cid,ss in by.items():future[cid]=sorted(ss,key=lambda q:q['startFrame'])
shot_type=np.full(N,'no_shot',dtype='<U12')
for i,r in enumerate(rows):
 if r['shot']:
  q=next(q for q in future[r['chance']] if r['frame']<q['startFrame']<=r['frame']+75 and q['startFrame']<chance[r['chance']][1]['endFrame'])
  shot_type[i]='three' if q['three'] else ('rim' if q['region']=='ra' else 'other_two')
splits={'all':np.ones(N,bool),'direct':direct,**{str(g):gs==g for g in games},**masks,**support_masks,**{f'outcome_{k}':shot_type==k for k in sorted(set(shot_type))}}
summary=dict(n=N,chances=len(cids),games=len(games),forward_n=int(fs.sum()),forward_games=len(set(gs[fs])),baseline_parity=held_parity,forward_parity=forward_parity,profile_audit=dict(audit),chronology=[(int(g),dates[g]) for g in chron],models={},parameters=dict(penalty=penalty,value_cap=vcap,logit_cap=lcap,rate_pseudocount=20,accuracy_pseudocount=10,coverage_pseudocount=8,support_weight=20),support={k:int(v.sum()) for k,v in {**masks,**support_masks}.items()})
for kind,pool,avail in [('held',pred,np.ones(N,bool)),('forward',fwd,fs)]:
 summary['models'][kind]={}
 for m,a in pool.items():
  rec={k:metrics(a,sel&avail) for k,sel in splits.items() if (sel&avail).any()}
  if m!='geometry':
   rec['paired_geometry']={k:paired(a,pool['geometry'],sel&avail) for k,sel in splits.items() if (sel&avail).any() and len(set(gs[sel&avail]))>=3 and not k.startswith('outcome_')}
  if m in matched:
   rec['paired_matched']={k:paired(a,pool[matched[m]],sel&avail) for k,sel in splits.items() if (sel&avail).any() and len(set(gs[sel&avail]))>=3 and not k.startswith('outcome_')}
  summary['models'][kind][m]=rec
# Archive exact only increment arrays (base columns available AX6D). Store float64 predictions for all candidates with gzip.
arr=np.column_stack([pred[m] for m in names[1:]]+[fwd[m] for m in names[1:]])
with (out/'predictions.npy.gz').open('wb') as f:
 with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as w:np.save(w,arr,allow_pickle=False)
gz('profiles.jsonl.gz',sorted(snapshots,key=lambda r:(r['game'],r['chance'])))
# State-level masks encode support + gates, plus retrospective shot type, aligned by source row order.
mask_order=sorted(splits);mask_arr=np.column_stack([splits[k] for k in mask_order])
with (out/'masks.npy.gz').open('wb') as f:
 with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as w:np.save(w,mask_arr,allow_pickle=False)
summary['matched_reference']=matched;summary['mask_order']=mask_order;summary['prediction_model_order']=names[1:];dump('summary.json',summary);dump('fit_receipts.json',fit_receipts)
for kind in ['held','forward']:
 print(kind,flush=True)
 for m,rec in summary['models'][kind].items():print(m,rec['all'],rec.get('paired_geometry',{}).get('all'),flush=True)
