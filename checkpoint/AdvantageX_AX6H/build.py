"""AX6H double-excluded, nested personnel and geometric-help residuals."""
import sys,pathlib,hashlib,itertools
base,root,out=map(pathlib.Path,sys.argv[1:])
prefix=(root/'AdvantageX_AX6F/build.py').read_text().split('\nold=arrload',1)[0]
assert hashlib.sha256(prefix.encode()).hexdigest()=='bccd1160d7fafa0f8c8f847765b1462f52ffc7434e73f2761ff09f8a37f62d26'
exec(compile(prefix,'AX6F_authenticated_label_prefix','exec'))
from scipy.special import logsumexp,softmax
prior=json.loads((root/'AdvantageX_AX6G/summary.json').read_text())
receipts0=json.loads((root/'AdvantageX_AX6G/fit_receipts.json').read_text())
outerp=arrload('AdvantageX_AX6G/predictions.npy.gz');innerp=arrload('AdvantageX_AX6G/inner_predictions.npy.gz');prior_masks=arrload('AdvantageX_AX6G/masks.npy.gz')
frames=np.array([r['frame'] for r in rows]);perms=np.array(list(itertools.permutations(range(5))))
assign=np.empty((N,5),int);margin=np.empty(N)
for i in range(0,N,2048):
 sl=slice(i,min(i+2048,N));cost=d[sl][:,np.arange(5)[None,:],perms].sum(2);order=np.argsort(cost,axis=1,kind='stable')[:,:2]
 assign[sl]=perms[order[:,0]];margin[sl]=np.take_along_axis(cost,order,axis=1)[:,1]-np.take_along_axis(cost,order,axis=1)[:,0]
I=np.arange(N)[:,None];J=np.arange(5)[None,:];dist=d[I,J,assign];assigned_xy=df[I,assign];ball_dist=np.linalg.norm(assigned_xy-cr[:,None],axis=2)
qual=(margin[:,None]>=2)&(dist<=12)&other
inlane=(along[I,assign]>0)&(along[I,assign]<length[:,None])&(lat[I,assign]<=6)
nearball=clip((12-ball_dist)/8);far_from_mark=clip((dist-3)/7)
help_gate=qual*far_from_mark*np.maximum(nearball,inlane)
stay=qual*clip((5-dist)/4)
# A geometric assignment is not a labelled defensive assignment. Help gate identifies plausible geometry, not intent.
avg=lambda x:x.sum(1)/4
Ghelp=np.column_stack([avg(qual),avg(help_gate),help_gate.max(1),avg(help_gate*perim),avg(help_gate*clip((16-rd)/10)),avg(help_gate*inlane),avg(stay*perim),avg(stay),avg(qual*far_from_mark),avg(qual*nearball)])
geom_names=['qualified_fraction','help_mean','help_max','perimeter_help','rim_help','lane_help','perimeter_stay','stay','separation','near_carrier']
# Historical profile prefix exact. Build only game-specific rows and explicitly exclude outer plus inner in other-game history.
profile_receipts=[];rolecache={}
def profiles(game,excluded):
 key=(int(game),tuple(sorted(map(int,excluded))))
 if key in rolecache:return rolecache[key]
 m=gs==game;k=np.flatnonzero(m);excluded=set(excluded);allowed=[g for g in chron if dates[g]<dates[game] and g not in excluded]
 pp=sum((game_p[g] for g in allowed),np.zeros_like(game_p[game]));tt=sum((game_t[g] for g in allowed),np.zeros_like(game_t[game]))
 # Per chance online data are exactly the AX6E earlier-completed-chance ledger, never the current chance.
 cs=sorted(set(rci[m]));cmap={c:i for i,c in enumerate(cs)};idx=np.array([cmap[c] for c in rci[m]])
 allp=np.array([pp+prior_p[cids[c]] for c in cs]);allt=np.array([(tt+prior_t[cids[c]])[tidx[chance[cids[c]][1]['defTeamId']]] for c in cs])
 cnt=allp[idx[:,None],pi[k]];pop=allp.sum(1)[idx,None,:]-cnt
 rmean=(pop[:,:,rate_indices]+100*fixed)/(pop[:,:,0,None]+100)
 rate=(cnt[:,:,rate_indices]+20*rmean)/(cnt[:,:,0,None]+20)
 support=cnt[:,:,0]/(cnt[:,:,0]+20)
 dev=np.clip((rate-rmean)/scales,-1,1)*support[:,:,None]
 kk=np.arange(len(k));carrier=ci[k]
 def weighted(x,w):return np.sum(x*w,axis=1)/4
 sh=np.column_stack([dev[kk,carrier,0]*handler_shoot[k],weighted(dev[:,:,0],perim_gate[k]),weighted(dev[:,:,1],perim_gate[k]),np.max(np.maximum(dev[:,:,0],0)*perim_gate[k],axis=1),np.max(np.maximum(-dev[:,:,0],0)*perim_gate[k],axis=1)])
 dr=np.column_stack([dev[kk,carrier,3]*drive_gate[k],dev[kk,carrier,2]*drive_gate[k],weighted(dev[:,:,2],rim_gate[k]),dev[kk,carrier,4]*creation_gate[k],dev[kk,carrier,7]*creation_gate[k],dev[kk,carrier,8]*creation_gate[k]])
 se=np.column_stack([weighted(dev[:,:,6],scr[k]),dev[kk,carrier,5]*screen_gate[k]])
 nt=allt[idx,0];dv=((allt[idx,1:]+8/6)/(nt[:,None]+8)-1/6)*(nt[:,None]/(nt[:,None]+20))
 scheme=np.column_stack([dv*screen_gate[k,None],screen_gate[k]*dv[:,1]*dev[kk,carrier,0],screen_gate[k]*dv[:,2]*dev[kk,carrier,5]])
 # Positive and negative role deviations are continuous relative to support-shrunk population, not hard player classes.
 pos=np.maximum(dev[:,:,0],0);neg=np.maximum(-dev[:,:,0],0);pg=perim[k];hg=help_gate[k];st=stay[k];q=qual[k]
 hshoot=np.column_stack([weighted(pos,hg*pg),weighted(neg,hg*pg),weighted(pos,st*pg),weighted(neg,st*pg)])
 hrest=np.column_stack([weighted(dev[:,:,2],hg*clip((16-rd[k])/10)),weighted(dev[:,:,3],hg),dev[kk,carrier,3]*drive_gate[k]*avg(hg),dev[kk,carrier,2]*drive_gate[k]*avg(hg),weighted(dev[:,:,6],hg*scr[k]),dv[:,1]*screen_gate[k]*avg(hg),dv[:,2]*screen_gate[k]*avg(hg)])
 role=np.column_stack([sh,dr,se,scheme]);inter=np.column_stack([hshoot,hrest]);full=np.column_stack([role,inter]);shoot=np.column_stack([sh,hshoot])
 features=dict(role=role,interactions=inter,full=full,shoot=shoot)
 supportm=dict(carrier20=cnt[kk,carrier,0]>=20,offball20_all=(np.where(other[k],cnt[:,:,0],1000)>=20).all(1),scheme20=nt>=20,active_role=np.any(role!=0,axis=1),active_interactions=np.any(inter!=0,axis=1),active_shoot=np.any(shoot!=0,axis=1),help_shooter_profile=np.any((hg*pg>0)&(cnt[:,:,0]>=20),axis=1))
 hasharr=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
 profile_receipts.append(dict(game=int(game),excluded=sorted(map(int,excluded)),allowed_earlier_games=list(map(int,allowed)),same_game_rule='endFrame strictly before chance startFrame',rows=len(k),chances=len(cs),counts_sha256=hasharr(cnt),team_counts_sha256=hasharr(allt[idx]),feature_sha256={n:hasharr(v) for n,v in features.items()},support={n:int(v.sum()) for n,v in supportm.items()}))
 rolecache[key]=(features,supportm);return rolecache[key]
def pieces(a):
 s=1-a[:,0];ls=logit(np.clip(s,1e-12,1-1e-12));L=np.log(np.maximum(a[:,1:4]/s[:,None],1e-12));L-=L.mean(1)[:,None];return ls,L
def fit(A,B,v,t,l,w):
 ls,L=pieces(v);ts,T=pieces(t);active=np.any(A!=0,axis=0);a=A[:,active];b=B[:,active];d0=a.shape[1];label=l>0
 def solve(fun,hess,n):
  if n==0:return np.zeros(0),0.
  r=minimize(fun,np.zeros(n),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-15,'gtol':1e-9});z=r.x.copy()
  for _ in range(25):
   val,grad=fun(z);err=float(np.max(abs(grad)))
   if err<=1e-7:break
   step=np.linalg.solve(hess(z)+10*np.eye(n),grad);scale=1.
   while scale>1e-8 and fun(z-scale*step)[0]>val-1e-4*scale*np.dot(grad,step)+1e-11:scale*=.5
   assert scale>1e-8;z-=scale*step
  err=float(np.max(abs(fun(z)[1])));assert err<=1e-7,err
  return z,err
 def bf(q):
  eta=ls+a@q;return np.dot(w,np.logaddexp(0,eta)-label*eta)+5*np.dot(q,q),a.T@(w*(expit(eta)-label))+10*q
 def bh(q):
  p=expit(ls+a@q);return (a.T*(w*p*(1-p)))@a
 bs,bg=solve(bf,bh,d0)
 c=a[label];xx=L[label];ww=w[label];Y=np.eye(3)[l[label]-1]
 def tf(q):
  beta=q.reshape(d0,3);eta=xx+c@beta;p=softmax(eta,axis=1);return np.dot(ww,logsumexp(eta,axis=1)-np.sum(Y*eta,axis=1))+5*np.dot(q,q),(c.T@(ww[:,None]*(p-Y))+10*beta).ravel()
 def th(q):
  p=softmax(xx+c@q.reshape(d0,3),axis=1);H=np.empty((d0,3,d0,3))
  for j in range(3):
   for k in range(3):H[:,j,:,k]=(c.T*(ww*p[:,j]*((j==k)-p[:,k])))@c
  return H.reshape(d0*3,d0*3)
 bt,tg=solve(tf,th,d0*3);bt=bt.reshape(d0,3)
 def apply(features,old,sl,tl):
  nn=features@bs;mm=features@bt;ss=expit(sl+np.clip(nn,-.35,.35));tt=softmax(tl+np.clip(mm,-.35,.35),axis=1);res=np.column_stack([1-ss,ss[:,None]*tt,old[:,4:]])
  cold=~np.any(features,axis=1);res[cold]=old[cold];return res,int(cold.sum()),int((abs(nn)>.35).sum()),int((abs(mm)>.35).sum())
 iv,*_=apply(a,v,ls,L);ov,cold,c1,c2=apply(b,t,ts,T)
 fullb=np.zeros(A.shape[1]);fullb[active]=bs;fullt=np.zeros((A.shape[1],3));fullt[active]=bt
 return iv,ov,dict(active_columns=active.tolist(),binary=fullb.tolist(),type=fullt.tolist(),binary_gradient=bg,type_gradient=tg,cold_test=cold,binary_cap_hits=c1,type_cap_hits=c2)
models=['base','base_role','help_geometry','help_shoot','help_role','help_interactions','help_full']
pools={k:{w:{n:np.full((N,7),np.nan) for n in models} for w in ['state','chance']} for k in ['held','forward']}
support_masks={k:{} for k in pools};fitting=[];fall={k:np.zeros(N,bool) for k in pools}
for rec in receipts0['outer']:
 kind,h=rec['kind'],rec['outer'];te=gs==h;innergames=[v['validation'] for v in rec['splits']];it=np.isin(gs,innergames)
 F,S=profiles(h,{h})
 for n,s in S.items():
  support_masks[kind].setdefault(n,np.zeros(N,bool))[te]=s
 if rec['inner_games']>=2:
  # AX6G held inner models exclude both h and v; same explicit double exclusion here.
  sets={n:np.zeros((N,a.shape[1])) for n,a in F.items()}
  for v in innergames:
   FF,_=profiles(v,{h,v})
   for n,a in FF.items():sets[n][gs==v]=a
  innerF={n:a[it] for n,a in sets.items()};del sets
 else:fall[kind][te]=True
 for w,pool in pools[kind].items():
  t=outerp[:,prior['prediction_layout'][kind][w+'_base']][te];pool['base'][te]=t
  record=dict(kind=kind,outer=h,weight=w,inner_games=innergames,inner_n=int(it.sum()),fits={})
  if fall[kind][te].all():
   for n in models[1:]:pool[n][te]=t
  else:
   ir=next(x for x in prior['inner_layout'] if x['kind']==kind and x['outer']==h and x['weight']==w);v=innerp[ir['offset']:ir['offset']+ir['length']];assert len(v)==it.sum()
   weight=cw[it] if w=='chance' else np.full(it.sum(),cw[it].sum()/it.sum())
   _,p,fr=fit(innerF['role'],F['role'],v,t,labels[it],weight);pool['base_role'][te]=p;record['fits']['base_role']=fr
   vg,tg,fr=fit(Ghelp[it],Ghelp[te],v,t,labels[it],weight);pool['help_geometry'][te]=tg;record['fits']['help_geometry']=fr
   for n,block in [('help_shoot','shoot'),('help_role','role'),('help_interactions','interactions'),('help_full','full')]:
    _,p,fr=fit(innerF[block],F[block],vg,tg,labels[it],weight);pool[n][te]=p;record['fits'][n]=fr
  fitting.append(record)
 print('outer',kind,h,'inner',len(innergames),'role histories',len(rolecache),flush=True)
# Provider matchup source annotation diagnostics, no input.
truth=np.full((N,5),-1,int);complete=np.zeros(N,bool);partial=np.zeros((N,5),bool)
for i,r in enumerate(rows):
 mm=chance[r['chance']][3];o=ids[i,:5];de=ids[i,5:];opts=[set() for _ in range(5)]
 for q in mm:
  if q['startFrame']<=r['frame']<=q['endFrame']:
   p1=can(q['offPlayerId']);p2=can(q['defPlayerId'])
   if p1 in o and p2 in de:opts[int(np.where(o==p1)[0][0])].add(int(np.where(de==p2)[0][0]))
 for j,op in enumerate(opts):
  if len(op)==1:truth[i,j]=next(iter(op));partial[i,j]=True
 complete[i]=all(len(op)==1 for op in opts) and len(set(truth[i]))==5
match=(assign==truth);helper=help_gate>=.1
def diag(m):
 return dict(states=int(m.sum()),provider_complete_states=int((m&complete).sum()),slots=int((m[:,None]&partial).sum()),slot_match_rate=float(match[m[:,None]&partial].mean()) if (m[:,None]&partial).any() else None,complete_bijection_match_rate=float(match[m&complete].all(1).mean()) if (m&complete).any() else None,qualified_offball_slots=int((m[:,None]&qual&partial).sum()),qualified_offball_match_rate=float(match[m[:,None]&qual&partial].mean()) if (m[:,None]&qual&partial).any() else None,helper_slots=int((m[:,None]&helper&partial).sum()),helper_match_rate=float(match[m[:,None]&helper&partial].mean()) if (m[:,None]&helper&partial).any() else None)
print('matchup diagnostic',diag(np.ones(N,bool)),flush=True)
cohorts={k:prior_masks[:,i] for i,k in enumerate(prior['cohorts']) if not k in ('carrier20','offball20_all','scheme20','active_shoot','active_scheme','cold_combined','perimeter_attempts5')}
cohorts.update(assignment_margin2=margin>=2,qualified_offball=qual.any(1),help_geometry=helper.any(1),provider_complete_matchup=complete)
def ep(p):return (p[:,1:4]*p[:,4:]).sum(1)
def metrics(a,m):
 p=a[m,:4];q=a[m,4:];l=labels[m];v=ep(a[m]);err=(v-y[m])**2;w=cw[m];loss=-np.log(np.maximum(p[np.arange(len(l)),l],1e-15))
 return dict(n=int(m.sum()),chances=len(set(rci[m])),games=len(set(gs[m])),rmse=float(np.sqrt(err.mean())),chance_rmse=float(np.sqrt(np.average(err,weights=w))),logloss=float(loss.mean()),chance_logloss=float(np.average(loss,weights=w)),bias=float((v-y[m]).mean()),chance_bias=float(np.average(v-y[m],weights=w)),shot_brier=float(np.mean(((1-p[:,0])-(l>0))**2)),class_obs=np.bincount(l,minlength=4).astype(float).tolist(),class_pred=p.mean(0).tolist(),class_brier=np.mean((p-np.eye(4)[l])**2,axis=0).tolist())
def paired(a,b,m):
 error=(ep(a)-y)**2-(ep(b)-y)**2;ll=-np.log(np.maximum(a[np.arange(N),labels],1e-15))+np.log(np.maximum(b[np.arange(N),labels],1e-15));gg=sorted(set(gs[m]));rng=np.random.default_rng(62031);ix=rng.integers(0,len(gg),(10000,len(gg)))
 def go(v,w):
  x=np.array([(v[m&(gs==g)]*w[m&(gs==g)]).sum() for g in gg]);n=np.array([w[m&(gs==g)].sum() for g in gg]);d=x[ix].sum(1)/n[ix].sum(1);return dict(delta=float(x.sum()/n.sum()),ci95=np.quantile(d,[.025,.975]).tolist(),games_improved=int((x<0).sum()))
 return dict(state=go(error,np.ones(N)),chance=go(error,cw),state_logloss=go(ll,np.ones(N)),chance_logloss=go(ll,cw))
summary=dict(n=N,chances=len(cids),games=len(games),models=models,geom_names=geom_names,role_features={'shoot':9,'role':27,'interactions':11,'full':38},metrics={},paired={},layout={},matchup_diagnostic={},fallback={},support_names=list(support_masks['held']),cohort_names=list(cohorts),role_profile_receipts=len(profile_receipts))
cols=[];hashes={};maskcols=[*cohorts.values()];masknames=list(cohorts)
for k,P in pools.items():
 summary['metrics'][k]={};summary['paired'][k]={};summary['layout'][k]={};sel=np.isfinite(P['state']['base'][:,0]);summary['fallback'][k]=int(fall[k].sum())
 cc={**cohorts,**support_masks[k],'nested_supported':~fall[k]};summary['matchup_diagnostic'][k]=diag(sel)
 for n,m in {**support_masks[k],'fallback':fall[k]}.items():masknames.append(k+'_'+n);maskcols.append(m)
 for w,pool in P.items():
  summary['metrics'][k][w]={};summary['paired'][k][w]={};summary['layout'][k][w]={}
  for n,a in pool.items():
   p=a[sel,:4];assert np.isfinite(a[sel]).all() and np.isnan(a[~sel]).all() and np.max(abs(p.sum(1)-1))<1e-12 and (p>=0).all()
   assert np.array_equal(a[sel,4:],pool['base'][sel,4:])
   ref=pool['base'] if n in ('base','base_role','help_geometry') else pool['help_geometry']
   summary['metrics'][k][w][n]={c:metrics(a,sel&m) for c,m in cc.items() if (sel&m).any()};summary['paired'][k][w][n]={c:paired(a,ref,sel&cc[c]) for c in ('all','nested_supported') if (sel&cc[c]).any()}
   ls=[]
   for j in range(7):
    col=np.ascontiguousarray(a[:,j]);h=hashlib.sha256(col.tobytes()).hexdigest()
    if h not in hashes:hashes[h]=len(cols);cols.append(col)
    ls.append(hashes[h])
   summary['layout'][k][w][n]=ls
   z=summary['metrics'][k][w][n]['all'];print(k,w,n,z['rmse'],z['chance_rmse'],z['logloss'],flush=True)
summary['mask_names']=masknames;summary['unique_prediction_columns']=len(cols);summary['role_features']={n:int(v.shape[1]) for n,v in F.items()}
def save(n,a):
 with (out/n).open('wb') as f:
  with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:np.save(z,a,allow_pickle=False)
save('predictions.npy.gz',np.column_stack(cols));save('masks.npy.gz',np.column_stack(maskcols));save('assignment.npy.gz',np.column_stack([assign,margin,dist,qual,help_gate,truth,partial,complete]));dump('summary.json',summary);dump('fit_receipts.json',fitting);dump('profile_receipts.json',profile_receipts)
