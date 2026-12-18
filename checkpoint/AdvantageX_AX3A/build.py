import sys,json,zipfile,pathlib,collections
import numpy as np
from sklearn.linear_model import Ridge
base,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(base); rows=[]; counts=collections.Counter()
for n in sorted(z.namelist()):
 if not n.endswith('_dynamic_events.json') or n.startswith('__'):continue
 e=json.loads(z.read(n));g=int(n.split('_')[0]); touches={t['id']:t for t in e['touches']}; chances={c['id']:c for c in e['chances']}; passes=collections.defaultdict(list)
 def valid(a,b,c):return c is not None and c['startFrame']<=a<b<=c['endFrame']
 def emit(kind,ev,a,b,x,clock):
  rows.append(dict(game=g,kind=kind,id=ev['id'],chance=ev['chanceId'],start=a,end=b,duration=(b-a)/25,x=x,clock=clock,period_clock=ev.get('startGameClock')))
 for p in e['passes']:
  counts['passes_total']+=1;c=chances.get(p['chanceId']);a,b=p['startFrame'],p['endFrame'];d=p.get('distance')
  if p['passerId']==p['receiverId'] or not p['complete'] or p['turnover'] or p['inbounds'] or p['backcourt'] or d is None or d<=0 or not valid(a,b,c):continue
  emit('pass',p,a,b,[d],p.get('shotClock'));passes[(p['chanceId'],p['receiverId'],b)].append(p)
 for s in e['shots']:
  if not s.get('catchAndShoot'):continue
  counts['catch_shots_total']+=1;t=touches.get(s.get('touchId'));c=chances.get(s['chanceId']);b=s['startFrame']
  if not t or t['playerId']!=s['shooterId'] or t['chanceId']!=s['chanceId'] or t['endFrame']!=b or not valid(t['startFrame'],b,c):continue
  a=t['startFrame'];pp=passes.get((s['chanceId'],s['shooterId'],a),[])
  if len(pp)!=1:continue
  if s.get('releaseTime') is None or abs(s['releaseTime']-(b-a)/25)>0.041:counts['release_mismatch']+=1;continue
  emit('catch_release',t,a,b,[int(s['three'])],t.get('shotClock'))
  p=pp[0];emit('pass_to_release',p,p['startFrame'],b,[p['distance']],p.get('shotClock'))
 for d in e['drives']:
  counts['drives_total']+=1;c=chances.get(d['chanceId']);a,b=d['startFrame'],d['endFrame'];loc=d.get('location')
  if not loc or not valid(a,b,c):continue
  dist=float(np.linalg.norm(np.array(loc)-[-41.75,0]));emit('drive_all',d,a,b,[dist],d.get('shotClock'))
  if d['endType']=='shotNearBasket':
   s=[s for s in e['shots'] if s['chanceId']==d['chanceId'] and s['shooterId']==d['ballhandlerId'] and s['startFrame']==b]
   if len(s)==1:emit('drive_to_shot',d,a,b,[dist],d.get('shotClock'))
summary={'source_counts':dict(counts),'groups':{}};pred=[]
for kind in sorted({r['kind'] for r in rows}):
 rr=[r for r in rows if r['kind']==kind]; y=np.array([r['duration'] for r in rr]); x=np.array([r['x'] for r in rr]); game=np.array([r['game'] for r in rr]); p0=np.zeros(len(rr));p1=p0.copy();lo=p0.copy();hi=p0.copy()
 for g in sorted(set(game)):
  tr=game!=g;te=~tr;p0[te]=np.median(y[tr]);mu=x[tr].mean(0);sd=np.maximum(x[tr].std(0),1e-6);m=Ridge(alpha=100).fit((x[tr]-mu)/sd,np.log(y[tr]));p1[te]=np.exp(m.predict((x[te]-mu)/sd));lo[te],hi[te]=np.quantile(y[tr],[.1,.9]);
 for i,r in enumerate(rr):pred.append(dict(id=r['id'],kind=kind,game=r['game'],actual=float(y[i]),median=float(p0[i]),context=float(p1[i]),p10=float(lo[i]),p90=float(hi[i])))
 known=[r for r in rr if r['clock'] is not None and r['clock']>=0];summary['groups'][kind]=dict(n=len(rr),quantiles=np.quantile(y,[.1,.25,.5,.75,.9]).tolist(),median_mae=float(abs(y-p0).mean()),context_mae=float(abs(y-p1).mean()),interval_coverage=float(((y>=lo)&(y<=hi)).mean()),clock_known=len(known),clock_exceeded=sum(r['duration']>r['clock']+.04 for r in known),games_improved=sum(float(abs(y[game==g]-p1[game==g]).mean())<float(abs(y[game==g]-p0[game==g]).mean()) for g in set(game)))
for name,rr in [('rows',rows),('predictions',pred)]:
 (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rr))
(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2))
