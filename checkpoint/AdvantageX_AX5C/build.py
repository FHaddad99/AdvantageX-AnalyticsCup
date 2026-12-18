import sys,pathlib,json,gzip,collections,numpy as np
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,brier_score_loss
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def read(p):
 return [json.loads(l) for l in (gzip.open(root/p,'rt') if p.endswith('.gz') else open(root/p))]
T={(r['game'],r['chance'],r['frame']):r for r in read('AdvantageX_AX5B/trajectories.jsonl.gz')}
B={(r['game'],r['event']):r for r in read('AdvantageX_AX4B/events.jsonl.gz')}
rows=[];skip=collections.Counter()
for r in read('AdvantageX_AX4F/rows.jsonl'):
 b=B[r['game'],r['event']]; f=r['frame']; start=b['seq'][0][0]; keys=[(r['game'],r['chance'],i) for i in range(start,f+1,5)]
 if any(k not in T for k in keys) or len(keys)<3 or keys[-1][-1]!=f:skip['trajectory_gap']+=1;continue
 if r['shot'] and r['quality'] is None:skip['unknown_quality']+=1;continue
 v=[T[k] for k in keys]; base=np.mean([x['residual'] for x in v[:2]]); residual=v[-1]['residual']-base; peak=max(x['residual']-base for x in v[2:]); rows.append(dict(game=r['game'],chance=r['chance'],event=r['event'],family=r['family'],next_family=r['next_family'],clock=r['clock'],frame=f,baseline=float(base),residual=float(residual),peak=float(peak),offense=v[-1]['offense'],integrated=v[-1]['integrated'],geo=r['geo'],shot=r['shot'],y=r['quality'] if r['shot'] else 0))
# Descriptive only: upstream cross-fitted scores are not nested in this cohort.
y=np.array([r['y'] for r in rows]); s=np.array([r['shot'] for r in rows]); g=np.array([r['game'] for r in rows]); summary=dict(n=len(rows),excluded=dict(skip),shots=int(s.sum()),games=len(set(g)),groups={},models={})
for name,mask in [('positive',np.array([r['residual']>0 for r in rows])),('nonpositive',np.array([r['residual']<=0 for r in rows]))]:
 summary['groups'][name]=dict(n=int(mask.sum()),shot_rate=float(s[mask].mean()),value=float(y[mask].mean()),residual=float(np.mean([r['residual'] for r,m in zip(rows,mask) if m])))
for name,fields in [('context',['clock','geo']),('offense',['clock','geo','offense']),('residual',['clock','geo','offense','baseline','residual','peak'])]:
 X=np.array([[r[k] for k in fields] for r in rows]); p=np.zeros(len(rows)); q=p.copy()
 for game in sorted(set(g)):
  tr=g!=game;te=~tr;sc=StandardScaler().fit(X[tr]);a=sc.transform(X[tr]);b=sc.transform(X[te]);p[te]=LogisticRegression(C=1).fit(a,s[tr]).predict_proba(b)[:,1];q[te]=np.clip(Ridge(alpha=20).fit(a,y[tr]).predict(b),0,3)
 summary['models'][name]=dict(auc=roc_auc_score(s,p),brier=brier_score_loss(s,p),rmse=float(np.sqrt(np.mean((q-y)**2))))
(out/'rows.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows));(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2))
