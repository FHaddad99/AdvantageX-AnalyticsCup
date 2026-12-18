import json,sys,pathlib,zipfile,collections
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,log_loss
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
rows=[json.loads(l) for l in (root/'AdvantageX_AX4E/rows.jsonl').open()];z=zipfile.ZipFile(base);audit=collections.Counter();actions=collections.defaultdict(list)
for l in (root/'PlayOptix_R1/actions.jsonl').open():
 a=json.loads(l)
 if a['eligible_context']:actions[a['game'],a['chance']].append(a['frame'])
for game in sorted({r['game'] for r in rows}):
 e=json.loads(z.read(f'{game}_dynamic_events.json'));cs={c['id']:c for c in e['chances']};ev=collections.defaultdict(list)
 for k in ['shots','turnovers','fouls']:
  for a in e[k]:ev[a['chanceId']].append((a.get('startFrame',a.get('frame')),k,a))
 for r in rows:
  if r['game']!=game:continue
  c=cs[r['chance']];n=r['next_frame'];nexta=min((f for f in actions[game,r['chance']] if f>n),default=10**12);end=min(n+75,c['endFrame'],nexta);events=sorted((f,k,a['id']) for f,k,a in ev[r['chance']] if n<=f<end);r['outcome']=('shot_known' if r['quality'] is not None else 'shot_unknown') if r['shot'] else (events[0][1] if events else ('continued_action' if end==nexta else 'chance_end' if end==c['endFrame'] else 'horizon'));audit[r['outcome']]+=1
# Unknown shot quality is missing, not zero. Target excludes FT and later actions.
rows=[r for r in rows if r['outcome']!='shot_unknown'];g=np.array([r['game'] for r in rows]);s=np.array([r['shot'] for r in rows]);y=np.array([r['quality'] if r['shot'] else 0 for r in rows]);families=sorted({r['family'] for r in rows});summary={'outcomes':dict(audit),'n':len(rows),'shots':int(s.sum()),'models':{}};pred=[]
for name,extra in [('context',[]),('mechanical',['geo']),('integrated',['geo','shoot','drive','receive'])]:
 X=np.array([[r['clock'],r['baseline']]+[int(r['family']==f) for f in families]+[v for k in extra for v in (r[k] if isinstance(r[k],list) else [r[k]])] for r in rows]);p=np.zeros(len(rows));q=p.copy();d=p.copy()
 for game in sorted(set(g)):
  tr=g!=game;te=~tr;sc=StandardScaler().fit(X[tr]);a=sc.transform(X[tr]);b=sc.transform(X[te]);p[te]=LogisticRegression(C=1,max_iter=1000).fit(a,s[tr]).predict_proba(b)[:,1];q[te]=np.clip(Ridge(alpha=20).fit(a[s[tr]==1],y[tr][s[tr]==1]).predict(b),0,3);d[te]=np.clip(Ridge(alpha=20).fit(a,y[tr]).predict(b),0,3)
 v=p*q;summary['models'][name]={'auc':float(roc_auc_score(s,p)),'brier':float(np.mean((p-s)**2)),'quality_rmse':float(np.sqrt(np.mean((q[s==1]-y[s==1])**2))),'hurdle_rmse':float(np.sqrt(np.mean((v-y)**2))),'direct_rmse':float(np.sqrt(np.mean((d-y)**2))),'hurdle_mae':float(np.mean(abs(v-y))),'game_rmse':{str(game):float(np.sqrt(np.mean((v[g==game]-y[g==game])**2))) for game in sorted(set(g))}};pred.extend(dict(game=r['game'],event=r['next_event'],model=name,p=float(a),q=float(b),value=float(c),direct=float(dd),target=float(t)) for r,a,b,c,dd,t in zip(rows,p,q,v,d,y))
for name,data in [('rows',rows),('predictions',pred)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in data))
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
