import sys,pathlib,json,gzip,zipfile,collections,csv,itertools
import numpy as np
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss,roc_auc_score
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
load=lambda path:[json.loads(l) for l in path.open()]
shots=load(root/'AdvantageX_AX3E/shots.jsonl');tim=load(root/'AdvantageX_AX3A/rows.jsonl');rows=collections.defaultdict(list)
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f:
 for l in f:
  r=json.loads(l);rows[r[0]].append(r)
z=zipfile.ZipFile(base);fs=['distance','rim_distance','closing','projected','goal','count6'];hs=[.2,.4,.8,1.];counts=collections.defaultdict(collections.Counter); sums=collections.defaultdict(lambda:[0.,0]); subgroup=[]; model_records=[]; state_counts=collections.defaultdict(collections.Counter); state_sums=collections.defaultdict(lambda:[0.,0]); perms=np.array(list(itertools.permutations(range(5))))
# output one record per candidate with three timing scenarios, separate on-ball drive diagnostics.
with (out/'candidates.jsonl.gz').open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:
 for g,rr in sorted(rows.items()):
  E=json.loads(z.read(f'{g}_dynamic_events.json'));ch={c['id']:c for c in E['chances']};poss={p['id']:p for p in E['possessions']};ss=[r for r in rr if r[8] is not None and ch[r[1]].get('frontcourtFrame') is not None and r[2]>=ch[r[1]]['frontcourtFrame'] and isinstance(poss[ch[r[1]]['possessionId']].get('leftHoop'),bool)]
  if not ss:continue
  models=[]
  for h in hs:
   tr=[r for r in shots if r['game']!=g and r['h']==round(h*25)];te=[r for r in shots if r['game']==g and r['h']==round(h*25) and r['catch']];x=np.array([[r[k] for k in fs] for r in tr]);sc=StandardScaler().fit(x);m=LogisticRegression(C=1,max_iter=1000).fit(sc.transform(x),[r['contested'] for r in tr]);models.append((sc,m,x.min(axis=0),x.max(axis=0)));model_records.append(dict(game=g,h=h,feature_min=x.min(axis=0).tolist(),feature_max=x.max(axis=0).tolist(),mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=m.coef_[0].tolist(),intercept=float(m.intercept_[0])))
   if te:
    pr=m.predict_proba(sc.transform([[r[k] for k in fs] for r in te]))[:,1];subgroup.extend([dict(game=g,h=h,y=r['contested'],p=float(p)) for r,p in zip(te,pr)])
  train=[r for r in tim if r['kind']=='pass' and r['game']!=g];d=np.array([r['x'][0] for r in train]);mu=d.mean();sd=d.std();m=Ridge(alpha=100).fit(((d-mu)/sd)[:,None],np.log([r['duration'] for r in train]));lo,hi=np.min(d),np.max(d);release=np.quantile([r['duration'] for r in tim if r['kind']=='catch_release' and r['game']!=g],[.1,.5,.9]);model_records.append(dict(game=g,pass_support=[float(lo),float(hi)],pass_mu=float(mu),pass_sd=float(sd),pass_coef=float(m.coef_[0]),pass_intercept=float(m.intercept_),release=release.tolist()))
  sign=np.array([1 if poss[ch[r[1]]['possessionId']]['leftHoop'] else -1 for r in ss]);xy=np.array([r[5] for r in ss])*sign[:,None,None];vel=np.array([r[6] for r in ss])*sign[:,None,None];vel*=np.minimum(1,25/np.maximum(np.linalg.norm(vel,axis=2,keepdims=True),1e-9));ci=np.array([r[4].index(r[3]) for r in ss]);ix=np.arange(len(ss));a=xy[ix,ci];targets=xy[:,:5];dv=vel[:,5:];tv=vel[:,:5];rel=xy[:,None,5:]-targets[:,:,None];rv=dv[:,None]-tv[:,:,None];dist=np.linalg.norm(rel,axis=-1);j=dist.argmin(axis=2);nearest=np.take_along_axis(dist,j[:,:,None],axis=2)[...,0];u=np.array([-41.75,0])-targets;rim=np.linalg.norm(u,axis=-1);u/=np.maximum(rim[:,:,None],1e-9);goal=np.sum(rel*u[:,:,None],axis=-1);closing=-np.sum(rel*rv,axis=-1)/np.maximum(dist,1e-9);get=lambda x:np.take_along_axis(x,j[:,:,None],axis=2)[...,0];pred=[]; feature_support=[]
  for h,(sc,mod,xlo,xhi) in zip(hs,models):
   x=np.stack([nearest,rim,get(closing),np.linalg.norm(rel+rv*h,axis=-1).min(axis=2),get(goal),(dist<=6).sum(axis=2)],axis=-1);pred.append(mod.predict_proba(sc.transform(x.reshape(-1,6)))[:,1].reshape(-1,5));feature_support.append(((x>=xlo)&(x<=xhi)).all(axis=2))
  pred=np.stack(pred,axis=-1);pd=np.linalg.norm(targets-a[:,None],axis=-1);pt=np.exp(m.predict(((pd.ravel()-mu)/sd)[:,None])).reshape(-1,5);carrier=np.arange(5)[None,:]==ci[:,None];support=(pd>=lo)&(pd<=hi);clk=np.array([r[8] for r in ss]);deadline=pt[:,:,None]+release;deadline=np.where(carrier[:,:,None],np.array([.2,.4,.8])[None,None,:],deadline);probs=np.full(deadline.shape,np.nan);status=np.zeros(deadline.shape,dtype=int)
  for k in range(3):
   t=deadline[:,:,k];supported=support|carrier;feasible=t<=clk[:,None];in_h=(t>=.2)&(t<=1.);valid=supported&feasible&in_h;status[:,:,k]=np.where(~supported,1,np.where(~feasible,2,np.where(~in_h,3,0)))
   for l in range(3):
    mask=valid&(t>=hs[l])&(t<=hs[l+1])&feature_support[l]&feature_support[l+1];w=(t[mask]-hs[l])/(hs[l+1]-hs[l]);probs[:,:,k][mask]=pred[:,:,l][mask]*(1-w)+pred[:,:,l+1][mask]*w
   for l,h in enumerate(hs):
    mask=valid&(t==h)&feature_support[l];probs[:,:,k][mask]=pred[:,:,l][mask]
   status[:,:,k][valid&~np.isfinite(probs[:,:,k])]=4
  # Physical optimistic graph, distinct from contest model; pass targets only.
  physical=[]; conflict=[]
  for k in range(3):
   t=deadline[:,:,k];eligible=(~carrier)&support&(t<=clk[:,None])&(t<=2)&(t>=0);tt=t[:,:,None,None];graph=(np.linalg.norm(rel,axis=-1)<=6+25*t[:,:,None])&(np.linalg.norm(rel+dv[:,None,:,:]*tt,axis=-1)<=6+15*t[:,:,None]**2)&eligible[:,:,None];ind=graph.any(axis=2);best=graph[:,np.arange(5)[None,:],perms].sum(axis=2).max(axis=1);conflict.append(ind.sum(axis=1)>best);physical.append(np.where(eligible,np.where(ind,1,0),-1))
  physical=np.stack(physical,axis=2);conflict=np.stack(conflict,axis=1)
  for i,r in enumerate(ss):
   group='le3' if r[8]<=3 else '3to5' if r[8]<=5 else 'gt5';direct='direct' if r[7] else 'mixed'; candidates=[]
   for j0 in range(5):
    kind='onball' if carrier[i,j0] else 'pass'; st=status[i,j0].tolist();pr=[round(float(p),6) if np.isfinite(p) else None for p in probs[i,j0]];td=[round(float(t),5) for t in deadline[i,j0]]
    for k,s in enumerate(st):
     for key in [(kind,'all',k),(kind,group,k),(kind,direct,k)]:
      counts[key][str(s)]+=1
      if s==0:sums[key][0]+=pr[k];sums[key][1]+=1
    candidates.append([r[4][j0],kind,td,st,pr,round(float(rim[i,j0]),4),physical[i,j0].tolist()])
   # nearest defender positional proxy, help-side count, no imported blowby probability
   jj=ci[i]; gd=goal[i,jj]; lat=np.sqrt(np.maximum(0,dist[i,jj]**2-gd**2)); nearest_idx=j[i,jj]; help_count=int(((gd>0)&(lat<=6)&(gd<=rim[i,jj])&(np.arange(5)!=nearest_idx)).sum()); lead=float(gd[nearest_idx]); relgoal=float(np.dot(tv[i,jj]-dv[i,nearest_idx],u[i,jj]));
   state_scores=[]
   for k in range(3):
    pv=probs[i,:,k];available=np.isfinite(pv);n=int(available.sum());mx=round(float(1-pv[available].min()),6) if n else None;state_scores.append([n,mx,bool(conflict[i,k])]);
    for key in [('all',k),(group,k),(direct,k)]:
     c=state_counts[key];c['states']+=1;c['any_scored']+=int(n>0);c['all_five_scored']+=int(n==5);c['any_receiver_scored']+=int((available&~carrier[i]).any());c['physical_conflict']+=int(conflict[i,k]);c['physical_no_recovery_receivers']+=int((physical[i,:,k]==0).sum());c['physical_evaluable_receivers']+=int((physical[i,:,k]>=0).sum());c['score_count_'+str(n)]+=1
     if n:state_sums[key][0]+=mx;state_sums[key][1]+=1
   for key in [('all',-1),(group,-1),(direct,-1)]:
    c=state_counts[key];c['states']+=1;c['nearest_trailing']+=int(lead<0);c['nearest_trailing_no_geometric_help']+=int(lead<0 and help_count==0)
   f.write((json.dumps([g,r[1],r[2],r[3],r[7],r[8],candidates,[r[4][5+nearest_idx],round(lead,5),round(relgoal,5),help_count],state_scores],separators=(',',':'))+'\n').encode())
  print(g,len(ss),flush=True)
summary={'status_codes':{'0':'conditional interpolation','1':'pass distance out of training support','2':'deadline exceeds clock','3':'deadline outside fitted horizon','4':'outside marginal training feature ranges'},'counts':{'|'.join(map(str,k)):dict(v) for k,v in sorted(counts.items())},'mean_contest':{'|'.join(map(str,k)):v[0]/v[1] for k,v in sorted(sums.items()) if v[1]},'catch_shot_subgroup':{},'state_counts':{'|'.join(map(str,k)):dict(v) for k,v in sorted(state_counts.items())},'mean_max_conditional_uncontested':{'|'.join(map(str,k)):v[0]/v[1] for k,v in sorted(state_sums.items()) if v[1]}}
for h in hs:
 s=[r for r in subgroup if r['h']==h];y=[r['y'] for r in s];p=[r['p'] for r in s];summary['catch_shot_subgroup'][str(h)]={'n':len(s),'auc':float(roc_auc_score(y,p)),'brier':float(brier_score_loss(y,p))}
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');(out/'models.json').write_text(json.dumps(model_records,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
