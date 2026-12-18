import sys,pathlib,json,gzip,zipfile,collections
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
def load(p):
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return [json.loads(l) for l in f]
z=zipfile.ZipFile(base); shots={}; starts={}; signs={}
for n in sorted(z.namelist()):
 if not n.endswith('_dynamic_events.json') or n.startswith('__'):continue
 e=json.loads(z.read(n));p={a['id']:a for a in e['possessions']}
 for c in e['chances']:starts[c['id']]=c['startType'];signs[c['id']]=1 if p[c['possessionId']]['leftHoop'] else -1
 for s in e['shots']:shots[s['id']]=s
# Empirical conditional value by actual shot region and contest, with shrinkage; no future shot features in candidate valuation.
def zone(x,y):
 d=np.hypot(x+41.75,y)
 return 'rim' if d<=4 else 'paint' if x<=-28 and abs(y)<=8 else 'three' if (abs(y)>=21.65 and x<=-32.5) or d>=22.15 else 'mid'
train=[]
for s in shots.values():
 if s.get('fouled') or s.get('shotQuality') is None or s.get('contested') is None or starts[s['chanceId']] in ('FGORB','FTORB'):continue
 x,y=s['location'];a=zone(x,y);train.append((s['gameId'],a,int(s['contested']),s['shotQuality']/100*(3 if s['three'] else 2),s['id']))
games=sorted({r[0] for r in train});models={};pred=[]
for g in games:
 tr=[r for r in train if r[0]!=g];mu=np.mean([r[3] for r in tr]);m={}
 for a in ['rim','paint','mid','three']:
  zz=[r[3] for r in tr if r[1]==a];prior=(sum(zz)+20*mu)/(len(zz)+20)
  for c in [0,1]:
   yy=[r[3] for r in tr if r[1]==a and r[2]==c];m[a,c]=(sum(yy)+20*prior)/(len(yy)+20)
 models[g]=m
 for r in train:
  if r[0]==g:pred.append(dict(game=g,shot=r[4],zone=r[1],contested=r[2],y=r[3],baseline=float(mu),zone_only=float((sum(t[3] for t in tr if t[1]==r[1])+20*mu)/(sum(t[1]==r[1] for t in tr)+20)),value=float(m[r[1],r[2]])))
# Reuse exact AX4C cohort and endpoints, fixed baseline zone for like-for-like changes.
old={r['shot']:r for r in load(root/'AdvantageX_AX4C/rows.jsonl')}; events=[r for r in load(root/'AdvantageX_AX4B/events.jsonl.gz') if r['shot'] in old]; keys={(r['game'],r['chance'],s[0]) for r in events for s in [r['seq'][0],r['seq'][1],r['seq'][-1]]};states={};cand={}
for r in load(root/'AdvantageX_AX3C/states.jsonl.gz'):
 if tuple(r[:3]) in keys:states[tuple(r[:3])]=r
for r in load(root/'AdvantageX_AX3F/candidates.jsonl.gz'):
 if tuple(r[:3]) in keys:cand[tuple(r[:3])]=r
rows=[]
for r in events:
 q=old[r['shot']];ks=[(r['game'],r['chance'],s[0]) for s in [r['seq'][0],r['seq'][1],r['seq'][-1]]];ss=[states[k] for k in ks];cc=[cand[k] for k in ks];maps=[{(a[0],a[1]):a for a in s[6] if a[3][0]==0} for s in cc];common=sorted(set.intersection(*(set(m) for m in maps)));assert len(common)==q['common'];m=models[r['game']];v=[]
 for k in common:
  x,y=np.array(ss[0][5][ss[0][4].index(k[0])])*signs[r['chance']];a=zone(x,y);v.append([m[a,0]*(1-t[k][4][0])+m[a,1]*t[k][4][0] for t in maps])
 v=np.array(v);b=v[:,:2].mean(axis=1);q=dict(q,empirical=float(v[:,2].max()-b.max()),empirical_baseline=float(b.max()),empirical_end=float(v[:,2].max()));rows.append(q)
summary={'shot_n':len(train),'shot_zone_counts':dict(collections.Counter(r[1] for r in train)),'shot_metrics':{},'zone_values':{a:{str(c):float(np.mean([models[g][a,c] for g in games])) for c in [0,1]} for a in ['rim','paint','mid','three']},'sequence_models':{}}
for k in ['baseline','zone_only','value']:summary['shot_metrics'][k]=float(np.sqrt(np.mean([(r[k]-r['y'])**2 for r in pred])))
families=sorted({r['family'] for r in rows}|{r['next_family'] for r in rows})
# Nested sequence validation: value features for training rows can depend on held-out game, so report exploratory only, not independent nested validation.
for label,rr in [('all',rows),('strict',[r for r in rows if r['start_type'] not in ('FGORB','FTORB') and not r['overlap']])]:
 y=np.array([r['xfg'] for r in rr]);g=np.array([r['game'] for r in rr]);res={'n':len(rr)}
 for name,extra in [('context',[]),('geometry',['geo']),('empirical',['empirical']),('combined',['geo','empirical'])]:
  X=np.array([[r['clock'],r['baseline'],r['common']]+[int(r['family']==f) for f in families]+[int(r['next_family']==f) for f in families]+[r[k] for k in extra] for r in rr]);p=np.zeros(len(rr))
  for game in games:
   tr=g!=game;te=~tr;sc=StandardScaler().fit(X[tr]);p[te]=Ridge(alpha=10).fit(sc.transform(X[tr]),y[tr]).predict(sc.transform(X[te]))
  res[name]=float(np.sqrt(np.mean((p-y)**2)))
 summary['sequence_models'][label]=res
for name,data in [('rows',rows),('shot_predictions',pred)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in data))
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
