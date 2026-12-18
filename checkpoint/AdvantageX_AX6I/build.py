"""AX6I causal tracking-only temporal and concurrent action experiment."""
import sys,pathlib,hashlib,itertools
base,root,out=map(pathlib.Path,sys.argv[1:])
prefix=(root/'AdvantageX_AX6F/build.py').read_text().split('\nold=arrload',1)[0]
assert hashlib.sha256(prefix.encode()).hexdigest()=='bccd1160d7fafa0f8c8f847765b1462f52ffc7434e73f2761ff09f8a37f62d26'
exec(compile(prefix,'AX6F_authenticated_label_prefix','exec'))
from scipy.special import softmax,logsumexp
from sklearn.metrics import roc_auc_score
from collections import defaultdict
p6h=arrload('AdvantageX_AX6H/assignment.npy.gz')
inst=p6h[:,:5].astype(int);truth=p6h[:,21:26].astype(int);part=p6h[:,26:31].astype(bool);complete=p6h[:,31].astype(bool)
prior=json.loads((root/'AdvantageX_AX6G/summary.json').read_text());r0=json.loads((root/'AdvantageX_AX6G/fit_receipts.json').read_text())
outerp=arrload('AdvantageX_AX6G/predictions.npy.gz');innerp=arrload('AdvantageX_AX6G/inner_predictions.npy.gz');oldm=arrload('AdvantageX_AX6G/masks.npy.gz')
# solver, same authenticated AX6H objective (no histories used here).
src=(root/'AdvantageX_AX6H/build.py').read_text()
solver=src[src.index('def pieces(a):'):src.index("models=['base'")]
exec(compile(solver,'AX6H_residual_solver','exec'))
frames=np.array([r['frame'] for r in rows]);perms=np.array(list(itertools.permutations(range(5))));idx=np.arange(5)
assign=np.empty((N,5),int);margin=np.empty(N);prev=np.full(N,-1,int);q=np.zeros((N,5),bool)
G=np.zeros((N,10));T=np.zeros((N,14));C=np.zeros((N,10));D=np.zeros((N,5));offscore=np.zeros(N);onscore=np.zeros(N);jointscore=np.zeros(N);drive=np.zeros(N)
# Per row geometry and history; separate grouping sorted within chance; no lookahead.
last={};age=np.zeros((N,5));donors=np.zeros((N,5));rot=np.zeros((N,5));recov=np.zeros((N,5));left=np.zeros((N,5));anchor=np.full((N,5),-1,int);screen_pairs=np.zeros((N,5,5));offlag=np.zeros(N);onlag=np.zeros(N)
for i in sorted(range(N),key=lambda k:(rci[k],frames[k])):
 old=last.get(rci[i],-1);last[rci[i]]=i
 valid=old>=0 and frames[i]-frames[old]==5 and np.array_equal(ids[i],ids[old])
 if valid:prev[i]=old
 costs=d[i][idx[None,:],perms].sum(1)
 if valid:costs=costs+2*(perms!=assign[old]).sum(1)
 a=np.argsort(costs,kind='stable')[:2];j=perms[a[0]];assign[i]=j;margin[i]=costs[a[1]]-costs[a[0]]
 dist=d[i,idx,j];q[i]=(margin[i]>=2)&(dist<=12)
 # static screen proximity uses instant linkage, not persistent filter, and qualified target.
 ij=inst[i];static_dist=d[i,idx,ij];sq=(p6h[i,5]>=2)&(static_dist<=12)
 oo=np.linalg.norm(off[i,:,None,:]-off[i,None,:,:],axis=2)
 # pair matrix indexed [target,screener]
 prox=clip((5-oo)/4)*clip((5-d[i][:,ij].T)/4)*sq[:,None];np.fill_diagonal(prox,0)
 offp=prox*other[i,:,None]*other[i,None,:];onp=prox.copy();onp[other[i],:]=0
 screen_pairs[i]=offp
 offscore[i]=offp.max();onscore[i]=onp.max()
 g=p6h[i,16:21];qual0=p6h[i,11:16];stay=qual0*clip((5-static_dist)/4)
 G[i]=[qual0.mean(),g.mean(),g.max(),np.mean(g*perim[i]),np.mean(stay),offp.max(),offp.sum()/12,onp.max(),onp.sum()/4,(offp>.1).sum()/12]
 # Distinct four-player concurrency: on-ball target+screen and disjoint offball target+screen.
 distinct=0.
 for t,scr0 in zip(*np.where(offp>0)):
  for k0 in np.flatnonzero(onp[ci[i]]>0):
   if k0 not in (t,scr0):distinct=max(distinct,offp[t,scr0]*onp[ci[i],k0])
 jointscore[i]=distinct
 if not valid:continue
 # Prior linked defender as donor. Continue anchor when previous episode remains active.
 h=np.where(anchor[old]>=0,anchor[old],assign[old]);anchor[i]=h
 olddist=d[old,idx,h];newdist=d[i,idx,h]
 prevqual=q[old]&(other[i])  # no current carrier as donor
 prevqual|=(anchor[old]>=0)&(age[old]>0)&other[i]
 nearball=np.linalg.norm(df[i,h]-cr[i],axis=1);inlane=(along[i,h]>0)&(along[i,h]<length[i])&(lat[i,h]<=6)
 gate=prevqual*clip((newdist-3)/7)*np.maximum(clip((12-nearball)/8),inlane)
 increasing=clip((newdist-olddist)/3);donors[i]=gate*np.maximum(increasing, (age[old]>0)*1.)
 left[i]=gate*clip((newdist-5)/7)
 alternatives=d[i].copy();alternatives[idx,h]=np.inf;k=alternatives.argmin(1)
 gap=d[i,idx,k];prev_gap=d[old,idx,k]
 rot[i]=left[i]*clip((prev_gap-gap)/3)*clip((12-gap)/8)
 recov[i]=(age[old]>0)*clip((olddist-newdist)/3)
 active=donors[i]>=.1;age[i,active]=np.minimum(age[old,active]+.2,3);anchor[i,~active]=-1
 # signed previous/current carrier location only if same carrier
 if ci[i]==ci[old]:
  drive[i]=clip(((rd[old,ci[i]]-rd[i,ci[i]])/.2-3)/9)
 # trail max only previous 5 connected samples; no future.
 p=old;trail=[]
 for _ in range(5):
  if p<0:break
  trail.append(p);p=prev[p]
 offlag[i]=max(offscore[trail]) if trail else 0;onlag[i]=max(onscore[trail]) if trail else 0
 T[i]=[(j!=assign[old]).mean(),q[i].mean(),np.mean(q[i]&q[old]&(j==assign[old])),clip(margin[i]/10),np.mean(donors[i]),donors[i].max(),left[i].mean(),rot[i].max(),rot[i].mean(),recov[i].mean(),age[i].mean()/3,age[i].max()/3,drive[i],np.mean(clip((newdist-olddist)/3)*prevqual)]
 C[i]=[offscore[i]*onscore[i],distinct,offscore[i]*drive[i],offscore[i]*donors[i].max(),offscore[i]*rot[i].max(),offscore[i]*onlag[i],onscore[i]*offlag[i],drive[i]*offlag[i],offscore[i]*clip(((offp>.1).sum()-1)/3),offscore[i]*recov[i].max()]
 D[i]=[offlag[i],onlag[i],distinct,drive[i],np.sum(age[i]>0)]
# Provider diagnostics: retain multi-label masks from independently source-reconstructed AX6G; exact point coincidences independently direct.
masks={k:oldm[:,j] for j,k in enumerate(prior['cohorts']) if not k in ('carrier20','offball20_all','scheme20','active_shoot','active_scheme','cold_combined','perimeter_attempts5')}
offobs=masks['provider_off_ball_screens'];onobs=masks['provider_picks']|masks['provider_handoffs'];drobs=masks['provider_drives'];overlap=offobs&(onobs|drobs)
masks.update(contiguous=prev>=0,qualified_temporal=q.any(1),full_qualified_temporal=q.all(1),temporal_changed=(prev>=0)&(assign!=assign[np.maximum(prev,0)]).any(1),donor=donors.max(1)>=.1,rotation=rot.max(1)>=.1,recovery=recov.max(1)>=.1,offball_proxy=offscore>.1,onball_proxy=onscore>.1,concurrent_proxy=C.max(1)>.1,offball_and_onball=offobs&onobs,offball_and_drive=offobs&drobs,offball_and_primary=overlap,offball_without_primary=offobs&~(onobs|drobs),multiple_primary=onobs&drobs)
# event-level point coincidence and screen interval overlap (event timestamps are point evidence only).
by=defaultdict(lambda:defaultdict(list))
for g0,e in events.items():
 for fam,fields in [('off_ball_screens',(('cutterId','screenerId'),('cutterDefId','screenerDefId'))),('picks',(('ballhandlerId','screenerId'),('ballhandlerDefId','screenerDefId'))),('handoffs',(('setterId','receiverId'),('setterDefId','receiverDefId'))),('drives',(('ballhandlerId',),('ballhandlerDefId',)))]:
  for ev in e[fam]:
   cid=ev['chanceId']
   if cid not in cidx:continue
   c=chance[cid][1];a=ev.get('startFrame',ev.get('frame'));b=ev.get('endFrame',a)
   if not isinstance(a,int) or not isinstance(b,int) or not c['startFrame']<=a<=b<=c['endFrame'] or ev.get('offTeamId')!=c['offTeamId'] or ev.get('defTeamId')!=c['defTeamId']:continue
   if not all(can(ev.get(f)) in set(map(can,c[roster])) for fs,roster in zip(fields,['offPlayerIds','defPlayerIds']) for f in fs):continue
   by[cid][fam].append((a,b))
eventcounts=collections.Counter()
for cid,events0 in by.items():
 for a,b in events0['off_ball_screens']:
  eventcounts['offball_events']+=1
  pts=events0['picks']+events0['handoffs']
  eventcounts['exact_onball_point']+=any(x==a for x,y0 in pts)
  eventcounts['within_1s_onball_point']+=any(abs(x-a)<=25 for x,y0 in pts)
  eventcounts['during_drive']+=any(x<=a<=y0 for x,y0 in events0['drives'])
  eventcounts['within_1s_other_offball_point']+=sum(abs(x-a)<=25 for x,y0 in events0['off_ball_screens'])>1
# Compare instantaneous and persistence on identical labeled sets (and their own qualified subsets).
def diag(m):
 ok=m[:,None]&part;pair=m&(prev>=0);p=np.maximum(prev,0);valid=pair[:,None]&part&part[p];actual=truth!=truth[p]
 result={}
 for name,ass,qual in [('instant',inst,(p6h[:,5,None]>=2)&(p6h[:,6:11]<=12)),('persistent',assign,q)]:
  change=ass!=ass[p];tp=(valid&actual&change).sum();fp=(valid&~actual&change).sum();fn=(valid&actual&~change).sum();qualmask=ok&qual;match=ass==truth
  result[name]=dict(slot_rate=float(match[ok].mean()),complete_rate=float(match[m&complete].all(1).mean()),qual_slots=int(qualmask.sum()),qual_rate=float(match[qualmask].mean()),change_tp=int(tp),change_fp=int(fp),change_fn=int(fn),change_precision=float(tp/max(tp+fp,1)),change_recall=float(tp/max(tp+fn,1)),change_exact_new_identity=float(match[valid&actual&change].mean()) if tp else None)
 same=ok&q&(p6h[:,5,None]>=2)&(p6h[:,6:11]<=12)
 result['common_qualified']=dict(slots=int(same.sum()),instant=float((inst==truth)[same].mean()),persistent=float((assign==truth)[same].mean()))
 return result
diagnostics=dict(all=diag(np.ones(N,bool)),forward=diag(np.isin(gs,chron[3:])),events=dict(eventcounts),states={k:int(m.sum()) for k,m in masks.items()},proxy_auc={n:float(roc_auc_score(y0,x)) for n,y0,x in [('offball',offobs,offscore),('onball',onobs,onscore),('concurrent',overlap,C.max(1))]})
print('DIAGNOSTICS',diagnostics,flush=True)
models=['base','static','temporal','concurrent','joint','temporal_only','concurrent_only']
pools={k:{w:{n:np.full((N,7),np.nan) for n in models} for w in ('state','chance')} for k in ('held','forward')}
fitting=[];fallback={k:np.zeros(N,bool) for k in pools}
for rec in r0['outer']:
 kind,h=rec['kind'],rec['outer'];te=gs==h;it=np.isin(gs,[v['validation'] for v in rec['splits']])
 if rec['inner_games']<2:fallback[kind][te]=True
 for w,P in pools[kind].items():
  v0=outerp[:,prior['prediction_layout'][kind][w+'_base']][te];P['base'][te]=v0;rr=dict(kind=kind,outer=h,weight=w,inner_games=[v['validation'] for v in rec['splits']],fits={})
  if rec['inner_games']<2:
   for n in models[1:]:P[n][te]=v0
  else:
   ir=next(x for x in prior['inner_layout'] if x['kind']==kind and x['outer']==h and x['weight']==w);v=innerp[ir['offset']:ir['offset']+ir['length']];assert len(v)==it.sum()
   wt=cw[it] if w=='chance' else np.full(it.sum(),cw[it].sum()/it.sum())
   vg,tg,fr=fit(G[it],G[te],v,v0,labels[it],wt);P['static'][te]=tg;rr['fits']['static']=fr
   for n,block,inner0,test0 in [('temporal',T,vg,tg),('concurrent',C,vg,tg),('joint',np.column_stack([T,C]),vg,tg),('temporal_only',T,v,v0),('concurrent_only',C,v,v0)]:
    _,pred,fr=fit(block[it],block[te],inner0,test0,labels[it],wt);P[n][te]=pred;rr['fits'][n]=fr
  fitting.append(rr)
 print(kind,h,flush=True)
def ep(p):return (p[:,1:4]*p[:,4:]).sum(1)
def metrics(p,m):
 v=ep(p[m]);err=v-y[m];ll=-np.log(p[m,:4][np.arange(m.sum()),labels[m]])
 return dict(n=int(m.sum()),chances=len(set(rci[m])),games=len(set(gs[m])),rmse=float(np.sqrt(np.mean(err**2))),chance_rmse=float(np.sqrt(np.average(err**2,weights=cw[m]))),logloss=float(ll.mean()),chance_logloss=float(np.average(ll,weights=cw[m])),bias=float(err.mean()),chance_bias=float(np.average(err,weights=cw[m])))
def paired(a,b,m):
 err=(ep(a)-y)**2-(ep(b)-y)**2;gg=sorted(set(gs[m]));rng=np.random.default_rng(62032);ix=rng.integers(0,len(gg),(10000,len(gg)))
 res={}
 for name,W in [('state',np.ones(N)),('chance',cw)]:
  x=np.array([(err[m&(gs==g)]*W[m&(gs==g)]).sum() for g in gg]);n=np.array([W[m&(gs==g)].sum() for g in gg]);ds=x[ix].sum(1)/n[ix].sum(1);res[name]=dict(delta=float(x.sum()/n.sum()),ci95=np.quantile(ds,[.025,.975]).tolist(),games_improved=int((x<0).sum()))
 return res
summary=dict(models=models,diagnostics=diagnostics,metrics={},paired={},layout={},fallback={k:int(v.sum()) for k,v in fallback.items()},feature_names={'static':['qualified','help_mean','help_max','perimeter_help','stay','offball_max','offball_mean','onball_max','onball_mean','offball_multiple'],'temporal':['assignment_change','qualified','persistent_qualified','margin','donor_mean','donor_max','exposure','rotation_max','rotation_mean','recovery','episode_mean','episode_max','drive','separation_increase'],'concurrent':['off_x_on','distinct_pairs','off_x_drive','off_x_donor','off_x_rotation','off_x_trailing_on','on_x_trailing_off','drive_x_trailing_off','multiple_offball','off_x_recovery']})
cols=[];hashes={}
for k,P in pools.items():
 summary['layout'][k]={};summary['metrics'][k]={};summary['paired'][k]={}
 for w,Q in P.items():
  sel=np.isfinite(Q['base'][:,0]);summary['layout'][k][w]={};summary['metrics'][k][w]={};summary['paired'][k][w]={}
  for n,a in Q.items():
   assert np.array_equal(a[sel,4:],Q['base'][sel,4:]) and abs(a[sel,:4].sum(1)-1).max()<1e-12
   cc={**masks,'nested_supported':~fallback[k]}
   summary['metrics'][k][w][n]={c:metrics(a,m&sel) for c,m in cc.items() if (m&sel).any()}
   ref=Q['static'] if n in ('temporal','concurrent','joint') else Q['base']
   summary['paired'][k][w][n]={c:paired(a,ref,cc[c]&sel) for c in ('all','nested_supported','offball_and_primary','offball_without_primary') if (cc[c]&sel).any()}
   ls=[]
   for j in range(7):
    col=np.ascontiguousarray(a[:,j]);hh=hashlib.sha256(col.tobytes()).hexdigest()
    if hh not in hashes:hashes[hh]=len(cols);cols.append(col)
    ls.append(hashes[hh])
   summary['layout'][k][w][n]=ls
   print(k,w,n,summary['metrics'][k][w][n]['all'],flush=True)
summary['mask_names']=list(masks)+['held_fallback','forward_fallback'];summary['feature_layout']={'G':[0,10],'T':[10,24],'C':[24,34],'D':[34,39]}
def save(n,a):
 with (out/n).open('wb') as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:np.save(z,a,allow_pickle=False)
save('predictions.npy.gz',np.column_stack(cols));save('masks.npy.gz',np.column_stack([*masks.values(),fallback['held'],fallback['forward']]));save('features.npy.gz',np.column_stack([G,T,C,D]));save('temporal.npy.gz',np.column_stack([prev,assign,margin,q,anchor,age,donors,rot,recov,left,offscore,onscore,jointscore,drive]));dump('summary.json',summary);dump('fit_receipts.json',fitting)
