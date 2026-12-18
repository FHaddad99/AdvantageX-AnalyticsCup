import sys,pathlib,zipfile,gzip,json,csv,io,collections,itertools
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.special import expit
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
def dump(n,x): (out/n).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False,default=lambda v:v.item())+'\n')
def save(n,x):
 with (out/n).open('wb') as f:
  with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0,compresslevel=4) as w:np.save(w,x,allow_pickle=False)
z=zipfile.ZipFile(base);alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))};can=lambda x:alias.get(x,x)
games=sorted(int(n.split('_')[0]) for n in z.namelist() if n.endswith('_dynamic_events.json') and not n.startswith('__'))
dates={g:json.loads(z.read(f'{g}_game_data.json'))['date'] for g in games};chron=sorted(games,key=dates.get)
families=['off_ball_screens','picks','handoffs'];fields=[('cutterId','screenerId','cutterDefId','screenerDefId'),('ballhandlerId','screenerId','ballhandlerDefId','screenerDefId'),('receiverId','setterId','receiverDefId','setterDefId')]
chances={};events=[];reject=collections.Counter()
for g in games:
 e=json.loads(z.read(f'{g}_dynamic_events.json'))
 for c in e['chances']:
  ids=list(map(can,c['offPlayerIds']+c['defPlayerIds']))
  if c.get('usable') and len(ids)==len(set(ids))==10 and len(c['offPlayerIds'])==5 and c['endFrame']>c['startFrame']:chances[c['id']]=c
 for f,fs in zip(families,fields):
  for v in e[f]:
   c=chances.get(v['chanceId']);a=v.get('frame');p,s,d,h=[can(v.get(k)) for k in fs]
   if c is None or not isinstance(a,int) or not c['startFrame']<=a<=c['endFrame'] or v['offTeamId']!=c['offTeamId'] or v['defTeamId']!=c['defTeamId'] or p==s or not {p,s}<=set(map(can,c['offPlayerIds'])) or not {d,h}<=set(map(can,c['defPlayerIds'])):
    reject[f]+=1;continue
   events.append(dict(game=g,chance=c['id'],frame=a,target=p,screener=s,family=f,id=v['id']))
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f:rows=[r for l in f if (r:=json.loads(l))[1] in chances]
rows.sort(key=lambda r:(r[0],r[1],r[2]))
N=len(rows);gs=np.array([r[0] for r in rows]);cs=np.array([r[1] for r in rows]);fr=np.array([r[2] for r in rows]);ids=np.array([r[4] for r in rows]);xy=np.array([r[5] for r in rows]);vel=np.array([r[6] for r in rows]);carrier=np.array([r[4].index(r[3]) for r in rows]);direct=np.array([r[7] for r in rows]);assert (carrier<5).all()
ts,ss=np.array([(t,s) for t in range(5) for s in range(5) if s!=t]).T;P=len(ts);M=N*P
keys={c:i for i,c in enumerate(sorted(set(cs)))};cg=np.array([keys[c] for c in cs]);by=collections.defaultdict(list)
for i,c in enumerate(cs):by[c].append(i)
labels=np.zeros((N,P,3),bool)
for ev in events:
 ev['observable10']=False;ev['observable25']=False;ev['observable_direct25']=False
 for i in by[ev['chance']]:
  delta=abs(fr[i]-ev['frame'])
  if delta>25:continue
  j=np.flatnonzero((ids[i,ts]==ev['target'])&(ids[i,ss]==ev['screener']))
  if not len(j):continue
  ev['observable25']=True;ev['observable_direct25']|=bool(direct[i])
  if delta<=10:labels[i,j[0],families.index(ev['family'])]=True;ev['observable10']=True
off=xy[:,:5];df=xy[:,5:];d=np.linalg.norm(off[:,:,None]-df[:,None,:],axis=-1)
perms=np.array(list(itertools.permutations(range(5))));cost=d[:,np.arange(5)[None,:],perms].sum(2);order=np.argsort(cost,axis=1,kind='stable')[:,:2];assign=perms[order[:,0]];margin=np.take_along_axis(cost,order,axis=1);margin=margin[:,1]-margin[:,0];del cost,order
idx=np.arange(N)[:,None];t=off[:,ts];s=off[:,ss];a=df[idx,assign[:,ts]];vt=vel[:,ts];vs=vel[:,ss];va=vel[idx,5+assign[:,ts]]
norm=lambda q:np.linalg.norm(q,axis=-1)
unit=lambda q:q/np.maximum(norm(q)[...,None],1e-6)
dot=lambda x,y:(x*y).sum(-1)
st=s-t;at=a-t;sa=a-s;proj=dot(st,unit(at));lateral=norm(st-proj[...,None]*unit(at))
names=['target_screen_dist','def_target_dist','def_screen_dist','screen_nearest_def','target_speed','screen_speed','def_speed','target_approach_screen','def_approach_screen','target_def_relative_speed','screen_along_target_def','screen_lateral_target_def','target_screen_motion_alignment','target_carrier','screen_carrier','assignment_margin','target_nearest_def']
X=np.stack([norm(st),norm(at),norm(sa),d[:,ss].min(2),norm(vt),norm(vs),norm(va),dot(vt-vs,unit(st)),dot(va-vs,unit(-sa)),norm(vt-va),proj,lateral,dot(unit(vt),unit(vs)),carrier[:,None]==ts,carrier[:,None]==ss,np.broadcast_to(margin[:,None],(N,P)),d[:,ts].min(2)],axis=-1).astype(np.float32)
# first 13 continuous mechanics receive temporal summary, plus margin and nearest, no historical role mixing
cont=np.r_[0:13,15:17];valid=np.r_[False,(cs[1:]==cs[:-1])&(fr[1:]-fr[:-1]==5)&(ids[1:]==ids[:-1]).all(1)]
seg=np.cumsum(~valid);length=np.zeros(N,int)
for i in range(1,N):length[i]=length[i-1]+1 if valid[i] else 0
rev=np.zeros(N,int)
for i in range(N-2,-1,-1):rev[i]=rev[i+1]+1 if valid[i+1] else 0
V=X[:,:,cont];lo=V.copy();hi=V.copy();su=V.copy();cnt=np.ones((N,1,1),np.float32)
for k in range(1,6):
 ix=np.arange(N);j=np.maximum(ix-k,0);ok=length>=k;v=V[j];lo[ok]=np.minimum(lo[ok],v[ok]);hi[ok]=np.maximum(hi[ok],v[ok]);su[ok]+=v[ok];cnt[ok]+=1
C=np.concatenate([X,lo,hi,su/cnt,np.broadcast_to(np.minimum(length,5)[:,None,None]/5,(N,P,1))],axis=2).astype(np.float32)
for k in range(1,6):
 ix=np.arange(N);j=np.minimum(ix+k,N-1);ok=rev>=k;v=V[j];lo[ok]=np.minimum(lo[ok],v[ok]);hi[ok]=np.maximum(hi[ok],v[ok]);su[ok]+=v[ok];cnt[ok]+=1
R=np.concatenate([X,lo,hi,su/cnt,np.broadcast_to(np.minimum(length,5)[:,None,None]/5,(N,P,1)),np.broadcast_to(np.minimum(rev,5)[:,None,None]/5,(N,P,1))],axis=2).astype(np.float32)
del V,lo,hi,su,cnt
print('population',N,M,'events',len(events),'labels',labels.sum((0,1)),flush=True)
models=['instant','causal','retrospective'];features=[X.reshape(M,-1),C.reshape(M,-1),R.reshape(M,-1)];Y=labels.reshape(M,3);G=np.repeat(gs,P)
scores=np.full((2,3,3,M),np.nan,np.float32);receipts=[];triggers=[]
# replayable thresholds and first crossing with per pair refractory, gap resets; no future score used
def trigger(v,thr,eligible):
 hits=np.argwhere((v.reshape(N,P)>=thr)&eligible[:,None]);last={};out=[]
 for i,j in hits:
  k=(seg[i],int(j));f=int(fr[i])
  if f-last.get(k,-100000)>25:last[k]=f;out.append((int(i),int(j)))
 return out
for mode,kind in enumerate(['held','forward']):
 for gi,g in enumerate(chron):
  train=[h for h in games if h!=g] if kind=='held' else chron[:gi]
  if len(train)<3:continue
  tr=np.isin(G,train);te=G==g;bg=(np.arange(M)%20==0) # NOTE pair index correlation: use hashed state/pair instead
  bg=((np.arange(M)//P*17+np.arange(M)%P*13)%20==0)
  for m,F in enumerate(features):
   for fi,fam in enumerate(families):
    y=Y[:,fi];sel=tr&(y|bg);w=np.where(y[sel],1.,20.);sc=StandardScaler().fit(F[sel],sample_weight=w);A=sc.transform(F[sel])
    reg=LogisticRegression(C=1,max_iter=500,tol=1e-7).fit(A,y[sel],sample_weight=w)
    assert reg.n_iter_[0]<500
    pr=reg.predict_proba(sc.transform(F[te]))[:,1].astype(np.float32);scores[mode,m,fi,te]=pr
    thresh=float(np.quantile(reg.predict_proba(A[~y[sel]])[:,1].astype(np.float32),.998));v=scores[mode,m,fi]
    hits=trigger(v,thresh,gs==g)
    triggers.extend([dict(mode=kind,model=models[m],family=fam,game=g,chance=str(cs[i]),frame=int(fr[i]),target=int(ids[i,ts[j]]),screener=int(ids[i,ss[j]]),score=float(v[i*P+j]),row=i,pair=j) for i,j in hits])
    receipts.append(dict(mode=kind,game=g,model=models[m],family=fam,train=train,positives=int(y[sel].sum()),background=int((~y[sel]).sum()),threshold=thresh,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),beta=reg.coef_[0].tolist(),intercept=float(reg.intercept_[0]),iterations=int(reg.n_iter_[0])))
  print(kind,g,'done',flush=True)
def match(pred,evs,tol):
 byp=collections.defaultdict(list);bye=collections.defaultdict(list)
 def key(v):return tuple(v[k] for k in ['chance','family','target','screener'])
 for i,v in enumerate(pred):byp[key(v)].append(i)
 for j,v in enumerate(evs):bye[key(v)].append(j)
 pairs=[]
 for k,pp in byp.items():
  cand=sorted((abs(pred[i]['frame']-evs[j]['frame']),i,j) for i in pp for j in bye[k] if abs(pred[i]['frame']-evs[j]['frame'])<=tol)
  a=set();b=set()
  for d,i,j in cand:
   if i in a or j in b:continue
   a.add(i);b.add(j);pairs.append((i,j,d))
 return pairs
def co_pairs(es):
 b=collections.defaultdict(list)
 for j,e in enumerate(es):b[e['chance']].append(j)
 close=[];seq=[]
 for js in b.values():
  for i,j in itertools.combinations(js,2):
   a,c=es[i],es[j]
   if (a['target'],a['screener'])==(c['target'],c['screener']):continue
   d=abs(a['frame']-c['frame'])
   if d<=25:close.append((i,j))
   elif d<=75:seq.append((i,j))
 return close,seq
metrics=[]
for mode,kind in enumerate(['held','forward']):
 mask=np.isfinite(scores[mode,0,0]);gset=set(G[mask]);evs=[e for e in events if e['game'] in gset];co,seq=co_pairs(evs)
 for m,model in enumerate(models):
  pred=[p for p in triggers if p['mode']==kind and p['model']==model];pairs=match(pred,evs,25);matched={j for i,j,d in pairs};matched10={j for i,j,d in match(pred,evs,10)};cp,sp=co_pairs(pred)
  for fi,fam in enumerate(families):
   vv=scores[mode,m,fi];y=Y[:,fi];p=vv[mask];l=y[mask];ix=[j for j,e in enumerate(evs) if e['family']==fam];npr=sum(e['family']==fam for e in pred);tp=sum(j in matched for j in ix);obs=sum(evs[j]['observable25'] for j in ix)
   md=mask&np.repeat(direct,P)
   metrics.append(dict(mode=kind,model=model,family=fam,states=int(mask.sum()/P),candidates=int(mask.sum()),labels=int(l.sum()),ap=average_precision_score(l,p),auc=roc_auc_score(l,p),direct_ap=average_precision_score(y[md],vv[md]),direct_auc=roc_auc_score(y[md],vv[md]),prevalence=l.mean(),events=len(ix),observable25=obs,observable10=sum(evs[j]['observable10'] for j in ix),predicted=npr,matched25=tp,matched10=sum(j in matched10 for j in ix),weak_precision=tp/npr if npr else 0,recall_all=tp/len(ix),recall_observable=tp/obs))
  def co_report(pairs):
   ob=[(i,j) for i,j in pairs if evs[i]['observable25'] and evs[j]['observable25']]
   sel=[(i,j) for i,j in ob if i in matched and j in matched]
   mapping={j:i for i,j,d in match(pred,evs,25)}
   same=sum(abs(pred[mapping[i]]['frame']-pred[mapping[j]]['frame'])<=25 for i,j in sel)
   return dict(source=len(pairs),observable=len(ob),both_matched=len(sel),both_predicted_within25=same,offball_source=sum(evs[i]['family']==families[0] or evs[j]['family']==families[0] for i,j in pairs),offball_both_matched=sum(evs[i]['family']==families[0] or evs[j]['family']==families[0] for i,j in sel))
  metrics.append(dict(mode=kind,model=model,family='cooccurrence',concurrent=co_report(co),sequential=co_report(seq),predicted_concurrent=len(cp),predicted_sequential=len(sp)))
dump('events.json',events);dump('triggers.json',triggers);dump('fit_receipts.json',receipts)
save('score.npy.gz',scores);save('labels.npy.gz',labels)
dump('summary.json',dict(population=N,pairs=M,chances=len(by),games=games,chron=chron,direct=int(direct.sum()),connected=int(valid.sum()),rejected=dict(reject),event_counts={f:sum(e['family']==f for e in events) for f in families},feature_names=names,temporal_columns=cont.tolist(),score_order=['held','forward'],model_order=models,family_order=families,metrics=metrics,fit_count=len(receipts),source='AX3C sorted game,chance,frame; all usable directional states; 20 ordered pair slots lexicographic target/screener',status='development recognition only; no valuation change'))
print(json.dumps(metrics,default=lambda v:v.item()),flush=True)
