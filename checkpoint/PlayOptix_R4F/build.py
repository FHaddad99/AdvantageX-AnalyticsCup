import sys,pathlib,json,collections as C, math,zipfile
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
read=lambda p:[json.loads(l) for l in p.open()]
anchors=read(root/'PlayOptix_R4E/anchor_candidates.jsonl');states={(r['game'],r['chance']):r for r in read(root/'PlayOptix_R3/decisions.jsonl')};ch={(r['game'],r['chance']):r for r in read(root/'PlayOptix_R1/chances.jsonl')}
acts=[a for a in read(root/'PlayOptix_R1/actions.jsonl') if a['family']=='picks' and a['eligible_context'] and ch[a['game'],a['chance']]['usable'] and ch[a['game'],a['chance']]['valid_lineup_interval']];by=C.defaultdict(list)
for a in acts:by[a['game'],a['chance']].append(a)
for v in by.values():v.sort(key=lambda a:(a['frame'],a['source']['id']))
rows=[]; games=sorted({r['game'] for r in anchors}); shots=C.defaultdict(list)
with zipfile.ZipFile(base) as z:
 for g in games:
  for s in json.loads(z.read(f'{g}_dynamic_events.json'))['shots']:shots[g,s['chanceId']].append(s)
for a in anchors:
 if a['carrier'] is None:continue
 key=a['game'],a['chance'];s=states[key];f=a['frame'];h=a['carrier'];p=s['off'][str(h)];c=ch[key];future=[v for v in by[key] if f<v['frame']<=f+100];first=future[0] if future else None; tied=bool(first and len({(v['roles']['ballhandlerId'],v['roles']['screenerId']) for v in future if v['frame']==first['frame']})>1)
 ids=a['candidate_screeners'];label=ids.index(first['roles']['screenerId'])+1 if first and not tied and first['roles']['ballhandlerId']==h and first['roles']['screenerId'] in ids else 0
 dist=[math.dist(p[:2],s['off'][str(i)][:2]) for i in ids];err=[s['player_error'].get(str(h)) for i in ids];err=[e+s['player_error'][str(i)] if e is not None and s['player_error'].get(str(i)) is not None else None for i,e in zip(ids,err)]
 clock=s.get('shot_clock');targets={}
 for sec in [2,4,6]:
  ss=[v for v in shots[key] if v['offTeamId']==c['off_team'] and f<v['startFrame']<=f+25*sec and (not v['fouled'] or v['outcome'])];targets[str(sec)]=None if any(v.get('shotQuality') is None for v in ss) else sum(v['shotQuality']/100*(3 if v['three'] else 2) for v in ss)
 rows.append(dict(game=a['game'],chance=a['chance'],frame=f,carrier=h,screeners=ids,distances=dist,error_sums=err,clock=clock,label=label,other_reason='no_pick' if not first else 'ambiguous' if tied else 'different_handler_or_unlisted' if label==0 else None,targets=targets,defender_distances=[min(math.dist(s['off'][str(i)][:2],d[:2]) for d in s['defense'].values()) for i in ids]))
# choice model includes residual category, not a controllable play. All candidate features measured at anchor.
def design(held,adaptive):
 counts=C.Counter((a['roles']['ballhandlerId'],a['roles']['screenerId']) for a in acts if a['game']!=held)
 Z=[]
 for r in rows:
  clock=r['clock'] if r['clock'] is not None else 14;v=[[0.]*9]
  for i,d,dd in zip(r['screeners'],r['distances'],r['defender_distances']):
   # historical data for training row excludes own game as well; same game only completed prior chances
   n=0
   if adaptive:
    n=sum(a['roles']['ballhandlerId']==r['carrier'] and a['roles']['screenerId']==i and ((a['game']!=held and a['game']!=r['game']) or (a['game']==r['game'] and ch[a['game'],a['chance']]['end_frame']<r['frame'])) for a in acts)
   v.append([1,d/20,(d/20)**2,dd/10,clock/24,d/20*clock/24,int(r['clock'] is None),math.log1p(n),0])
  Z.append(v)
 return np.array(Z)
y=np.array([r['label'] for r in rows]);g=np.array([r['game'] for r in rows]);pred=[]
for held in games:
 tr=g!=held;te=g==held;rate=(sum(y[tr]>0)+1)/(sum(tr)+2);prior=np.array([1-rate]+[rate/4]*4)
 for name in ['baseline','geometry','adaptive']:
  if name=='baseline':p=np.tile(prior,(te.sum(),1))
  else:
   Z=design(held,name=='adaptive');X=Z[tr];Y=y[tr];n=len(Y)
   def obj(b):
    v=X@b;lp=v-logsumexp(v,axis=1,keepdims=True);p=np.exp(lp);loss=-lp[np.arange(n),Y].sum()+10*np.sum(b*b)/2;grad=np.einsum('nkd,nk->d',X,p-np.eye(5)[Y])+10*b;return loss,grad
   fit=minimize(obj,np.zeros(Z.shape[-1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'maxiter':500});assert fit.success,fit.message
   v=Z[te]@fit.x;p=np.exp(v-logsumexp(v,axis=1,keepdims=True))
  for i,pp in zip(np.flatnonzero(te),p):pred.append(dict(game=int(held),chance=rows[i]['chance'],label=int(y[i]),model=name,p=pp.tolist()))
summary={'anchors_total':len(anchors),'carrier_anchors':len(rows),'pairs':4*len(rows),'matched_pick':int(sum(y>0)),'other_reasons':dict(C.Counter(r['other_reason'] for r in rows if r['label']==0)),'thresholds':{},'models':{},'horizons':{},'support':{}}
for threshold in [10,15,20,25,30,40]:
 selected=sum(sum(d<=threshold for d in r['distances']) for r in rows);retained=sum(r['label']>0 and r['distances'][r['label']-1]<=threshold for r in rows);summary['thresholds'][str(threshold)]={'pairs':selected,'observed_retained':retained,'states_with_candidate':sum(min(r['distances'])<=threshold for r in rows)}
for name in ['baseline','geometry','adaptive']:
 q=[r for r in pred if r['model']==name];p=np.array([r['p'] for r in q]);yy=np.array([r['label'] for r in q]);mask=yy>0;summary['models'][name]={'logloss':float(-np.log(p[np.arange(len(q)),yy]).mean()),'brier':float(np.mean(np.sum((p-np.eye(5)[yy])**2,axis=1))),'accuracy':float(np.mean(p.argmax(1)==yy)),'screener_top1_given_match':float(np.mean(p[mask,1:].argmax(1)+1==yy[mask]))}
for sec in ['2','4','6']:
 q=[r['targets'][sec] for r in rows if r['targets'][sec] is not None];summary['horizons'][sec]={'n':len(q),'positive':sum(v>0 for v in q),'mean':float(np.mean(q))}
for lo,hi in [(0,10),(10,20),(20,30),(30,1000)]:
 n=sum(lo<=d<hi for r in rows for d in r['distances']);k=sum(r['label']>0 and lo<=r['distances'][r['label']-1]<hi for r in rows);summary['support'][f'{lo}-{hi}']={'pairs':n,'observed_selected':k}
for name,data in [('candidates',rows),('predictions',pred)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in data))
(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2))
# Diagnostic observed-choice scoring model, not a counterfactual evaluation.
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
scoring=[]
for sec in ['2','4','6']:
 T=np.array([np.nan if r['targets'][sec] is None else r['targets'][sec] for r in rows]);valid=np.isfinite(T)
 for held in games:
  tr=(g!=held)&valid;te=(g==held)&valid
  X=np.array([[r['clock'] if r['clock'] is not None else 14,int(r['clock'] is None),min(r['distances']),np.mean(r['distances']),np.mean(r['defender_distances'])] for r in rows]);A=np.column_stack([X,y>0,[r['distances'][r['label']-1] if r['label'] else 0 for r in rows]])
  for name,Z in [('mean',None),('context',X),('observed_choice',A)]:
   if Z is None:p=np.full(te.sum(),T[tr].mean())
   else:
    st=StandardScaler().fit(Z[tr]);p=Ridge(alpha=1000).fit(st.transform(Z[tr]),T[tr]).predict(st.transform(Z[te]));p=np.maximum(0,p)
   for i,pp in zip(np.flatnonzero(te),p):scoring.append(dict(game=int(held),chance=rows[i]['chance'],horizon=sec,model=name,target=float(T[i]),p=float(pp)))
summary['scoring']={sec:{name:float(np.sqrt(np.mean([(r['p']-r['target'])**2 for r in scoring if r['horizon']==sec and r['model']==name]))) for name in ['mean','context','observed_choice']} for sec in ['2','4','6']}
# Paired game-level diagnostic, fixed predictions only.
D=[]
for held in games:
 losses={name:np.mean([-math.log(r['p'][r['label']]) for r in pred if r['game']==held and r['model']==name]) for name in ['baseline','geometry','adaptive']};D.append([losses['baseline']-losses['adaptive'],losses['geometry']-losses['adaptive']])
D=np.array(D);rng=np.random.default_rng(42);B=D[rng.integers(0,len(D),(10000,len(D)))].mean(1);summary['choice_uncertainty']={'games_improved':(D>0).sum(0).tolist(),'game_mean_improvement':D.mean(0).tolist(),'bootstrap_95':np.quantile(B,[.025,.975],axis=0).tolist(),'comparisons':['baseline-adaptive','geometry-adaptive']}
(out/'scoring_predictions.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in scoring));(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps({'scoring':summary['scoring'],'uncertainty':summary['choice_uncertainty']},indent=2))
