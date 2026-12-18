"""Fixed-specification held-game drive association and tracking-quality sensitivity.
Run: python qualify.py AX2C_OUTPUT_DIR
No model selection or threshold fitting. Provider blowby labels are retrospective.
"""
import sys,pathlib,json,collections
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
p=pathlib.Path(sys.argv[1]);load=lambda n:[json.loads(l) for l in (p/n).open()]
rows=load('rows.jsonl');drives=load('drive_events.jsonl')
y=np.array([int(r['blowby']) for r in drives]);g=np.array([r['game'] for r in drives]);games=sorted(set(g));specs={'population':[],'distance':['distance'],'goal_side':['distance','goal_side'],'momentum':['distance','goal_side','relative_goal_velocity']};pred={k:np.zeros(len(y)) for k in specs}
for game in games:
 tr=g!=game;te=~tr
 for k,fields in specs.items():
  if not fields:pred[k][te]=np.mean(y[tr]);continue
  x=np.array([[r[f] for f in fields] for r in drives]);sc=StandardScaler().fit(x[tr]);m=LogisticRegression(C=1,solver='lbfgs',max_iter=1000).fit(sc.transform(x[tr]),y[tr]);pred[k][te]=m.predict_proba(sc.transform(x[te]))[:,1]
metrics=lambda yy,pp:{'auc':float(roc_auc_score(yy,pp)) if len(set(yy))==2 else None,'brier':float(brier_score_loss(yy,pp)),'log_loss':float(log_loss(yy,pp,labels=[0,1]))}
result={'n':len(y),'positive':int(y.sum()),'models':{k:metrics(y,v) for k,v in pred.items()},'per_game':{},'quality_sensitivity':{},'goal_side_thresholds':{}}
for game in games:
 te=g==game;result['per_game'][str(game)]={'n':int(te.sum()),'positive':int(y[te].sum()),'models':{k:metrics(y[te],v[te]) for k,v in pred.items()}}
for quality in ('direct','mixed'):
 rr=[r for r in rows if r['direct']==(quality=='direct')];result['quality_sensitivity'][quality]={'n':len(rr),'cells':{k:{name:sum(r['cells'][k][i][1]==5 for r in rr) for i,name in enumerate(('speed','directional_static','directional_moving'))} for k in ('10:6','20:6','25:6')}}
for t in (0.,-1.,-2.):
 v=np.array([r['goal_side']<t for r in drives]);result['goal_side_thresholds'][str(t)]={'positive':int(v.sum()),'tp':int((v&(y==1)).sum()),'fp':int((v&(y==0)).sum()),'fn':int((~v&(y==1)).sum()),'tn':int((~v&(y==0)).sum())}
# Cluster resampling of fixed held-game predictions (not full fitting uncertainty).
rng=np.random.default_rng(20261217);idx={game:np.where(g==game)[0] for game in games};improvements=[]
for _ in range(2000):
 ii=np.concatenate([idx[game] for game in rng.choice(games,len(games),replace=True)]);improvements.append(float(np.mean((y[ii]-pred['distance'][ii])**2-(y[ii]-pred['goal_side'][ii])**2)))
result['fixed_prediction_game_bootstrap_goal_side_brier_gain']={'mean':float(np.mean(improvements)),'percentile_2_5':float(np.quantile(improvements,.025)),'percentile_97_5':float(np.quantile(improvements,.975))}
(p/'qualification.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
(p/'drive_predictions.jsonl').write_text(''.join(json.dumps({'event':r['event'],'game':r['game'],'blowby':r['blowby'],'probabilities':{k:float(v[i]) for k,v in pred.items()}},sort_keys=True)+'\n' for i,r in enumerate(drives)))
