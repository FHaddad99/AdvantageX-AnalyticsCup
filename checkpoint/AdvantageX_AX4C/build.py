import sys,pathlib,json,gzip,collections,statistics,zipfile
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
def load(p):
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return [json.loads(l) for l in f]
cs={r['chance']:r for r in load(root/'PlayOptix_R1/chances.jsonl')}; rows=load(root/'AdvantageX_AX4B/events.jsonl.gz'); counts=collections.Counter(r['shot'] for r in rows if r['shot']); states={(r[0],r[1],r[2]):r for r in load(root/'AdvantageX_AX3F/candidates.jsonl.gz')}; audit=collections.Counter(); result=[]
for r in rows:
 c=cs[r['chance']]; typ=c['source_chance']['startType']; audit['windows']+=1; audit['rebound_start_windows']+=typ in ('FGORB','FTORB')
 assert all(c['start_frame']<=s[0]<=c['end_frame'] for s in r['seq'])
 if r['residual'] is None:continue
 audit['next_sequences']+=1; audit['rebound_start_sequences']+=typ in ('FGORB','FTORB')
 if not r['shot'] or counts[r['shot']]!=1:continue
 audit['unique_shots']+=1
 if typ in ('FGORB','FTORB'):audit['rebound_start_shots']+=1
 fs=[r['seq'][0][0],r['seq'][1][0],r['seq'][-1][0]]; ss=[states.get((r['game'],r['chance'],f)) for f in fs]
 if any(s is None for s in ss):audit['missing_endpoint']+=1;continue
 maps=[{(a[0],a[1]):a for a in s[6] if a[3][0]==0} for s in ss]; common=sorted(set(maps[0])&set(maps[1])&set(maps[2]));
 if not common:audit['no_common']+=1;continue
 # location-weighted openness diagnostic: fixed baseline location weight, inverse rim distance, not expected points
 def scores(m):return [1-m[k][4][0] for k in common]
 w=np.array([1/(1+maps[0][k][5]/15) for k in common]); v=[np.array(scores(m)) for m in maps]; b=(v[0]+v[1])/2; delta=float(max(v[2])-max(b)); weighted=float(max(w*v[2])-max(w*b)); result.append(dict(game=r['game'],chance=r['chance'],possession=c['possession'],start_type=typ,shot=r['shot'],family=r['family'],next_family=r['next_family'],clock=r['clock'],geo=r['residual'],baseline=r['baseline'],xfg=r['xfg'],common=len(common),receivers=sum(k[1]=='pass' for k in common),delta=delta,weighted=weighted,overlap=r['duration_end']>fs[-1],direct=all(s[4] for s in ss)))
summary={'audit':dict(audit),'qualified':len(result),'receiver_qualified':sum(r['receivers']>0 for r in result),'rebound_qualified':sum(r['start_type'] in ('FGORB','FTORB') for r in result),'chance_start_types':dict(collections.Counter(c['source_chance']['startType'] for c in cs.values())),'models':{}}
# exclude rebound-origin chances from primary sensitivity cohort, retain separately; no future shot location in predictors
families=sorted({r['family'] for r in result}|{r['next_family'] for r in result});
for cohort,rr in [('all',result),('non_rebound_nonoverlap',[r for r in result if r['start_type'] not in ('FGORB','FTORB') and not r['overlap']])]:
 y=np.array([r['xfg'] for r in rr]);g=np.array([r['game'] for r in rr]); summary['models'][cohort]={'n':len(rr),'games':len(set(g))}
 for name,extra in [('context',[]),('geometry',['geo']),('conditional',['delta']),('rim_weighted',['weighted']),('combined',['geo','delta','weighted'])]:
  X=np.array([[r['clock'],r['baseline'],r['common']]+[int(r['family']==f) for f in families]+[int(r['next_family']==f) for f in families]+[r[k] for k in extra] for r in rr]); pred=np.zeros(len(rr))
  for game in sorted(set(g)):
   tr=g!=game;te=~tr;sc=StandardScaler().fit(X[tr]);pred[te]=Ridge(alpha=10).fit(sc.transform(X[tr]),y[tr]).predict(sc.transform(X[te]))
  summary['models'][cohort][name]={'rmse':float(np.sqrt(np.mean((pred-y)**2))),'mae':float(np.mean(abs(pred-y)))}
(out/'rows.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in result));(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
