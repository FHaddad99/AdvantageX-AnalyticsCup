"""AX6D exploratory personnel and scheme ablation; source-only prior chance histories."""
import sys,pathlib,zipfile,json,gzip,csv,io,collections,math
import numpy as np
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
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
P=10; K=13
btypes=['over','under','switch','blitz','ice','other']; stypes=['soft','show','switch','blitz','ice','other']
chance={};chance_p={};chance_t={};game_p={};game_t={}; prior_p={};prior_t={}; audit=collections.Counter()
for g in games:
 e=events[g]; ps={p['id']:p for p in e['possessions']}; by=collections.defaultdict(lambda:collections.defaultdict(list))
 for family in ['shots','touches','drives','picks','handoffs','off_ball_screens','matchups']:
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
# Per-chance cached profile arrays in state player order; remove held game from ALL training histories.
cids=sorted({r['chance'] for r in rows});cidx={c:i for i,c in enumerate(cids)};rci=np.array([cidx[r['chance']] for r in rows]);unique_c=np.array([chance[c][0] for c in cids]); 
# target pregame priors include only strictly earlier permitted games; in-game priors only strictly completed chances.
profile_order=['three_attempt_rate','catch_shoot_three_rate','rim_attempt_rate','drive_rate','touch_rate','handler_screen_rate','screen_set_rate','three_accuracy']
# fixed weak priors, not estimated on held games; no permanent categorical shooter designation.
priors=np.array([.07,.045,.055,.06,.65,.10,.13])
def featurize_counts(c):
 den=c[:,:,0,None]+20
 rates=(c[:,:,[2,4,5,6,7,8,9]]+20*priors)/den
 acc=(c[:,:,3]+10*.33)/(c[:,:,2]+10)
 return np.concatenate([rates,acc[:,:,None],np.log1p(c[:,:,0,None]),np.log1p(c[:,:,2,None])],axis=2)
def blocks(held,online):
 # cache full player counts by chance; then gather actual 5 offensive players.
 pc=[];tc=[]
 for cid in cids:
  g,c,*_=chance[cid]
  pp=np.zeros_like(game_p[g]);tt=np.zeros_like(game_t[g])
  for h in chron:
   if dates[h]<dates[g] and h!=held:pp+=game_p[h];tt+=game_t[h]
  if online:pp+=prior_p[cid];tt+=prior_t[cid]
  pc.append(pp);tc.append(tt[tidx[c['defTeamId']]])
 pc=np.array(pc);tc=np.array(tc)
 pi=np.vectorize(pidx.__getitem__,otypes=[int])(ids[:,:5])
 counts=pc[rci[:,None],pi];prof=featurize_counts(counts)
 carrier=prof[ix,ci];others=prof[ix[:,None],otheri]
 # Personnel alone plus interpretable geometry interactions: exposed shooters and driving lanes.
 # Tendency is a rate, not an estimate of gravity or an assignment label.
 t3=prof[:,:,0];cs3=prof[:,:,1];dr=prof[:,:,3];rimr=prof[:,:,2]
 ot=take(t3);ofar=take(far);ogap=take(opennear)
 Pfeat=np.column_stack([carrier,others.mean(1),others.max(1)[:,:8],
   (ot*ofar*ogap).mean(1),(take(cs3)*ofar*ogap).mean(1),
   np.max(ot*ofar*ogap,axis=1),carrier[:,3]*lane.sum(1),
   carrier[:,3]*nd[:,0],(take(rimr)*np.maximum(0,15-take(rd))).mean(1),
   (take(dr)*ogap).mean(1), (ot*ofar).mean(1)])
 counts_t=tc[rci];tot=counts_t[:,0];den=tot[:,None]+8
 # weak uniform pseudo-count; explicit history support feature.
 S=np.column_stack([(counts_t[:,1:7]+8/6)/den,(counts_t[:,7:13]+8/6)/den,np.log1p(tot)])
 I=np.column_stack([carrier[:,0]*S[:,1],carrier[:,3]*S[:,1],carrier[:,3]*S[:,6],carrier[:,0]*S[:,7],others[:,:,0].mean(1)*S[:,2],carrier[:,5]*S[:,3],carrier[:,3]*lane.sum(1)*S[:,6]])
 return Pfeat,S,I,counts,counts_t
# Evaluation: model fit and scalers restricted to non-held games. Online adaptation allowed
# using previously completed held-game chance observations (not labels from current/future chance).
models=['base','geometry','personnel','scheme','combined','pregame_combined']
pred={m:np.zeros((N,2)) for m in models};forward={m:np.full((N,2),np.nan) for m in ('base','geometry','combined')}
support=collections.Counter();role_context=np.zeros((N,5));support_rows=[];snapshots=[]
for h in games:
 tr=gs!=h;te=~tr
 Pm,S,I,counts,T=blocks(h,True);P0,S0,I0,C0,T0=blocks(h,False)
 role_context[te]=featurize_counts(counts)[te,:,0]
 # Save one auditable chance-start snapshot in AX5B row order; no identity used as predictor.
 for k in np.flatnonzero(te)[np.unique(rci[te],return_index=True)[1]]:
  snapshots.append(dict(game=int(h),chance=rows[k]['chance'],frame=rows[k]['frame'],offensive_players=ids[k,:5].tolist(),pregame_counts=C0[k].tolist(),online_counts=counts[k].tolist(),pregame_scheme=T0[k].tolist(),online_scheme=T[k].tolist()))
 for label,C,Q in [('online',counts,T),('pregame',C0,T0)]:
  a=C[te];s=Q[te];support[label+'_slots']+=a[:,:,0].size;support[label+'_slots_prior_chances_ge20']+=int((a[:,:,0]>=20).sum());support[label+'_slots_with_history']+=int((a[:,:,0]>0).sum());support[label+'_slots_prior_3pa_ge5']+=int((a[:,:,2]>=5).sum());support[label+'_carrier_with_history']+=int((C[ix,ci,0][te]>0).sum());support[label+'_scheme_states_prior_events_ge10']+=int((s[:,0]>=10).sum())
 support_rows.append(dict(game=int(h),date=dates[h],states=int(te.sum()),pregame_personnel_slots_with_history=int((C0[te,:,0]>0).sum()),online_personnel_slots_with_history=int((counts[te,:,0]>0).sum()),online_scheme_ge10=int((T[te,0]>=10).sum())))
 xx={'base':X,'geometry':np.column_stack([X,G]),'personnel':np.column_stack([X,G,Pm]),'scheme':np.column_stack([X,G,S]),'combined':np.column_stack([X,G,Pm,S,I]),'pregame_combined':np.column_stack([X,G,P0,S0,I0])}
 def fit(Z,train,test):
  sc=StandardScaler().fit(Z[train]);a=sc.transform(Z[train]);b=sc.transform(Z[test])
  v=np.clip(Ridge(alpha=20).fit(a,y[train]).predict(b),0,3)
  p=LogisticRegression(C=1,max_iter=1000).fit(a,shot[train]).predict_proba(b)[:,1]
  return np.column_stack([v,p])
 for m in models:pred[m][te]=fit(xx[m],tr,te)
 past=np.isin(gs,[g for g in games if dates[g]<dates[h]])
 if len(set(gs[past]))>=3:
  for m in forward:forward[m][te]=fit(xx[m],past,te)
 print('held game',h,'complete',flush=True)
# compare original direct ridge predictions on exactly unchanged population
old={(r['game'],r['chance'],r['frame']):r['value'] for r in read('AdvantageX_AX5B/predictions.jsonl.gz') if r['model']=='integrated'}
parity=float(np.max(np.abs(pred['base'][:,0]-np.array([old[(r['game'],r['chance'],r['frame'])] for r in rows]))));assert parity<1e-10
cs=np.bincount(rci);cw=1/cs[rci]
def metrics(a,sel):
 v,p=a[sel].T;e=(v-y[sel])**2
 return dict(n=int(sel.sum()),chances=len(set(rci[sel])),rmse=float(np.sqrt(e.mean())),chance_balanced_rmse=float(np.sqrt(np.average(e,weights=cw[sel]))),auc=float(roc_auc_score(shot[sel],p)),brier=float(np.mean((p-shot[sel])**2)),bias=float(np.mean(v-y[sel])))
summary={'states':N,'games':len(games),'chances':len(cids),'baseline_parity':parity,'profile_audit':dict(audit),'support':dict(support),'support_by_game':support_rows,'chronology':[(g,dates[g]) for g in chron],'models':{},'forward':{}}
sel={'all':np.ones(N,bool),'direct':direct,**{str(g):gs==g for g in games}}
for m in models:summary['models'][m]={k:metrics(pred[m],s) for k,s in sel.items()}
fs=np.isfinite(forward['base'][:,0]);summary['forward']={m:{'all':metrics(a,fs),'direct':metrics(a,fs&direct),**{str(g):metrics(a,gs==g) for g in games if np.any(fs&(gs==g))}} for m,a in forward.items()}
# game-block bootstrap of paired MSE delta: exploratory small-cluster inference with ten games.
rng=np.random.default_rng(62029);draw=rng.integers(0,len(games),size=(10000,len(games)))
for m in models[1:]:
 sums=np.array([np.sum((pred[m][gs==g,0]-y[gs==g])**2-(pred['base'][gs==g,0]-y[gs==g])**2) for g in games]);ns=np.array([(gs==g).sum() for g in games]);bs=sums[draw].sum(1)/ns[draw].sum(1)
 summary['models'][m]['paired_base']=dict(games_improved=int((sums<0).sum()),mse_delta=float(sums.sum()/ns.sum()),bootstrap_95_mse_delta=np.quantile(bs,[.025,.975]).tolist())
# retain continuous predictions using compact row order. No identity fields are predictors.
# Lossless float64 array aligned to authenticated AX5B rows; column ordering in README.
# Forward predictions are NaN for the three initial games, intentionally unscored.
arr=np.column_stack([pred[m] for m in models]+[forward[m] for m in forward])
with (out/'predictions.npy.gz').open('wb') as f:
 with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as w:np.save(w,arr,allow_pickle=False)
gz('profiles.jsonl.gz',sorted(snapshots,key=lambda r:(r['game'],r['chance'])))
# AX6C role diagnostics. A source matchup interval is retrospective; use only for corroboration,
# never as a prospective predictor or as definitive evidence of a help assignment.
a6=read('AdvantageX_AX6B/contributions.jsonl.gz');ex=read('AdvantageX_AX6C/exact.jsonl.gz');assert len(a6)==len(ex)==50760
n=len(a6);start=np.array([keys[(r['game'],r['chance'],r['frame']-5)] for r in a6]);end=np.array([keys[(r['game'],r['chance'],r['frame'])] for r in a6])
phi=np.array([r['phi'] for r in ex]);assert np.max(abs(phi.sum(1)-[r['delta'] for r in a6]))<1e-10
role=np.full((n,10),'off_ball',dtype='<U20');role[np.arange(n),ci[start]]='carrier'
role[:,5:]=np.where(lane[start],'help_lane_proxy','off_ball_def_proxy')
role[np.arange(n),5+nearest[start]]='on_ball_proxy';role[~clear[start],5:]='ambiguous_def'
match=collections.Counter()
for t,i in enumerate(start):
 r=rows[i];c=chance[r['chance']];es=[e for e in c[3] if e['startFrame']<=r['frame']<e['endFrame'] and can(e['offPlayerId'])==ids[i,ci[i]] and can(e['defPlayerId']) in ids[i,5:]]
 ds={can(e['defPlayerId']) for e in es}
 if len(ds)==1:
  match['unique_provider_matchup']+=1
  if clear[i]:
   match['clear_proxy_with_provider']+=1;match['agreement']+=int(ids[i,5+nearest[i]] in ds)
 # count data support; all categories retained.
match['clear_proxy']=int(clear[start].sum())
# outcome-free role/clock/quality context for original exact contributions; shrunken
# other-game empirical expectation conditional on role (not individual or current game).
v=phi[:,:10].copy();v[:,5:]*=-1;v=v.ravel();gr=np.repeat(gs[start],10);pids=ids[start].ravel();sides=np.tile(np.repeat(['off','def'],5),n)
roles=role.ravel();qd=np.repeat(np.array([r['direct'] for r in a6]),10);clock=np.repeat(np.digitize(X[start,0],[5,10,15]),10)
# Personnel pressure context: offensive player's own prior 3PA rate, or nearest opponent's prior rate for defenders (proxy only).
nearest_off=d[start].argmin(1);pers=np.concatenate([role_context[start],np.take_along_axis(role_context[start],nearest_off,axis=1)],axis=1)
threat=np.digitize(pers.ravel(),[.045,.09]);contexts=list(zip(roles,clock,qd,threat))
# cross-fitted shrunk expectation using other games; amount is diagnostic, no refit of AX6C
total=collections.defaultdict(lambda:[0,0.]);per=collections.defaultdict(lambda:[0,0.]);rt=collections.defaultdict(lambda:[0,0.]);rp=collections.defaultdict(lambda:[0,0.])
for k,g,r,a in zip(contexts,gr,roles,v):
 for store,key in [(total,k),(per,(k,g)),(rt,r),(rp,(r,g))]: store[key][0]+=1;store[key][1]+=a
expected=np.empty(len(v))
for i,(k,g,r) in enumerate(zip(contexts,gr,roles)):
 nt,st=total[k];ng,sg=per[k,g];nr,sr=rt[r];nrg,srg=rp[r,g];prior=(sr-srg)/max(1,nr-nrg);expected[i]=(st-sg+100*prior)/(nt-ng+100)
res=v-expected
# Aggregate within chances; block bootstrap resamples chances, not frames, for each player-side.
ch=np.repeat(np.array([r['chance'] for r in a6]),10);fl=np.repeat(np.array([r['hybrid_close_flag'] for r in ex]),10)
half={};cg=collections.defaultdict(dict)
for r in a6:
 g,c,f=r['game'],r['chance'],r['frame'];cg[g][c]=min(f,cg[g].get(c,f))
for g,ds in cg.items():
 order=sorted(ds,key=lambda c:(ds[c],c))
 for j,c in enumerate(order):half[c]=j>=len(order)//2
hh=np.array([half[c] for c in ch]);group=collections.defaultdict(list)
for i,(p,s) in enumerate(zip(pids,sides)):group[int(p),str(s)].append(i)
def rate(a):return float(100*np.mean(a))
def comp(a,b):
 return dict(n=len(a),spearman=float(spearmanr(a,b).statistic) if len(a)>1 and np.std(a)>0 and np.std(b)>0 else None,mean_abs_difference=float(np.mean(abs(np.array(a)-b))) if len(a) else None)
compare=collections.defaultdict(lambda:[[],[]]);agg=[];rng=np.random.default_rng(62030)
for (p,s),ii in sorted(group.items()):
 j=np.array(ii);a=v[j];b=res[j];item=dict(player=p,side=s,n=len(j),raw_rate=rate(a),context_adjusted_rate=rate(b),chances=len(set(ch[j])),roles={})
 for role_name in sorted(set(roles[j])):
  k=j[roles[j]==role_name];item['roles'][role_name]=dict(n=len(k),raw_rate=rate(v[k]),adjusted_rate=rate(res[k]))
 for name,arr in [('raw',v),('adjusted',res)]:
  if min((hh[j]==0).sum(),(hh[j]==1).sum())>=100:
   compare[s+'_'+name+'_chance_halves'][0].append(rate(arr[j[~hh[j]]]));compare[s+'_'+name+'_chance_halves'][1].append(rate(arr[j[hh[j]]]))
  eg=[g for g in chron if (gr[j]==g).sum()>=100]
  if len(eg)>=2:
   compare[s+'_'+name+'_game_first_last'][0].append(rate(arr[j[gr[j]==eg[0]]]));compare[s+'_'+name+'_game_first_last'][1].append(rate(arr[j[gr[j]==eg[-1]]]))
 if (~fl[j]).sum()>=100 and len(j)>=100:
  compare[s+'_raw_all_vs_no_mixed_close'][0].append(rate(a));compare[s+'_raw_all_vs_no_mixed_close'][1].append(rate(v[j[~fl[j]]]))
 if item['chances']>=10:
  cs=sorted(set(ch[j]));counts2=np.array([(ch[j]==c).sum() for c in cs]);sums=np.array([res[j[ch[j]==c]].sum() for c in cs]);draw2=rng.integers(0,len(cs),(1000,len(cs)));bs=100*sums[draw2].sum(1)/counts2[draw2].sum(1);item['adjusted_chance_block_bootstrap_95']=np.quantile(bs,[.025,.975]).tolist()
 agg.append(item)
summary['attribution']={'role_counts':dict(collections.Counter(roles)),'provider_matchup_audit':dict(match),'comparisons':{k:comp(a,b) for k,(a,b) in sorted(compare.items())},'uncertainty_groups':sum('adjusted_chance_block_bootstrap_95' in a for a in agg),'mixed_flag_excluded_only_in_sensitivity':int(fl.sum()/10)}
dump('player_role_exposure.json',agg);dump('summary.json',summary)
print('Summary saved; full metrics retained.',flush=True)
for m in models:print(m,summary['models'][m]['all'],summary['models'][m].get('paired_base'),flush=True)
for m in forward:print('forward',m,summary['forward'][m]['all'],flush=True)
