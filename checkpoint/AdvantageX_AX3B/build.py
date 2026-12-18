import sys,json,zipfile,gzip,pathlib,collections,csv
import numpy as np
from sklearn.linear_model import Ridge
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(base);load=lambda p:[json.loads(l) for l in p.open()]
a=load(root/'AdvantageX_AX2C/rows.jsonl');tim=load(root/'AdvantageX_AX3A/rows.jsonl'); clocks=[];cand=[];pr=[]
alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())}
def valid(x):return isinstance(x,(int,float)) and 0<x<=600
def within(p,v,q,t,r):return (np.linalg.norm(p-q,axis=-1)<=r+25*t)&(np.linalg.norm(p+v*t-q,axis=-1)<=r+15*t*t)
for g in sorted({r['game'] for r in a}):
 aa=[r for r in a if r['game']==g];tt=[r for r in tim if r['game']==g];want={r['frame'] for r in aa}|{r[k] for r in tt for k in ('start','end')};frames={};ev=json.loads(z.read(f'{g}_dynamic_events.json'));passes={p['id']:p for p in ev['passes']}
 with gzip.GzipFile(fileobj=z.open(f'{g}_tracking_data.jsonl.gz')) as f:
  for l in f:
   idx=int(l.split(b',',1)[0].split(b':',1)[1]);
   if idx in want:frames[idx]=json.loads(l)
 train=[r for r in tim if r['kind']=='pass' and r['game']!=g];x=np.array([r['x'][0] for r in train]);y=np.array([r['duration'] for r in train]);mu=x.mean();sd=x.std();m=Ridge(alpha=100).fit(((x-mu)/sd)[:,None],np.log(y));pred=lambda d:float(np.exp(m.predict([[(d-mu)/sd]])[0]));release=np.quantile([r['duration'] for r in tim if r['kind']=='catch_release' and r['game']!=g],[.1,.5,.9])
 for r in tt:
  s=frames.get(r['start'],{});e=frames.get(r['end'],{});sc=s.get('shotClock');ec=e.get('shotClock');gc=s.get('gameClock');ge=e.get('gameClock');clocks.append(dict(game=g,kind=r['kind'],id=r['id'],event_clock=r['clock'],source_clock=sc,end_clock=ec,period_clock=gc,end_period_clock=ge,duration=r['duration'],running=bool(s and e and not s.get('gameClockStopped') and not e.get('gameClockStopped') and s['period']==e['period'])))
  if r['kind']=='pass':
   p=passes[r['id']];ids=[alias.get(p[k],p[k]) for k in ('passerId','receiverId')];pp={alias.get(v['playerId'],v['playerId']):v for v in s.get('homePlayers',[])+s.get('awayPlayers',[])}
   if all(i in pp and pp[i].get('xyz') and pp[i].get('isDetected') for i in ids):
    d=float(np.linalg.norm(np.array(pp[ids[0]]['xyz'][:2])-pp[ids[1]]['xyz'][:2]));pr.append(dict(game=g,id=r['id'],distance=d,realized_distance=r['x'][0],duration=r['duration'],predicted=pred(d),realized_predicted=pred(r['x'][0])))
 for r in aa:
  f=frames.get(r['frame'],{});sc=f.get('shotClock');gc=f.get('gameClock');clock=min(sc,gc) if valid(sc) and sc<=24 and valid(gc) and not f.get('gameClockStopped') else None;p=np.array(r['off_xy']);q=np.array(r['def_xy']);v=np.array(r['def_v']);i=r['off'].index(r['carrier'])
  for j in range(5):
   if i==j:continue
   d=float(np.linalg.norm(p[i]-p[j]));pt=pred(d);dead=pt+release;lane=any(within(q,v,p[i]+u*(p[j]-p[i]),pt*u,2).any() for u in np.arange(.1,1,.1));states=[]
   for t in dead:
    if clock is None:st='unknown_clock'
    elif t>clock:st='scenario_clock_exceeded'
    elif t>1:st='outside_tested_horizon'
    elif within(q,v,p[j],t,6).any():st='potential_recovery'
    else:st='no_recovery_in_envelope'
    states.append(st)
   cand.append(dict(game=g,chance=r['chance'],frame=r['frame'],receiver=r['off'][j],direct=r['direct'],clock=clock,source_clock=sc,anchor_clock=r['clock'],distance=d,pass_time=pt,deadlines=dead.tolist(),lane_possible_interception=bool(lane),states=states))
 print(g,len(clocks),len(pr),len(cand),flush=True)
summary={'clock':{},'prospective_pass':{},'candidate':{}}
for k in sorted({r['kind'] for r in clocks}):
 rr=[r for r in clocks if r['kind']==k];known=[r for r in rr if valid(r['source_clock']) and r['running']];both=[r for r in known if valid(r['event_clock'])];summary['clock'][k]={'n':len(rr),'source_positive_running':len(known),'event_zero':sum(r['event_clock']==0 for r in rr),'source_positive_event_zero':sum(r['event_clock']==0 for r in known),'both_positive':len(both),'agree_0_12':sum(abs(r['event_clock']-r['source_clock'])<=.1200001 for r in both),'source_exceeded':sum(r['duration']>r['source_clock']+.04 for r in known),'source_countdown_agrees':sum(valid(r['end_clock']) and abs(r['source_clock']-r['end_clock']-r['duration'])<=.12 for r in known)}
summary['prospective_pass']={'n':len(pr),'mae':float(np.mean([abs(r['duration']-r['predicted']) for r in pr])),'realized_mae_same_sample':float(np.mean([abs(r['duration']-r['realized_predicted']) for r in pr])),'distance_mae':float(np.mean([abs(r['distance']-r['realized_distance']) for r in pr]))}
summary['candidate']={'n':len(cand),'anchors':len(a),'clock_known':sum(r['clock'] is not None for r in cand),'lane_possible':sum(r['lane_possible_interception'] for r in cand),'anchor_clock_agree':sum(r['source_clock']==r['anchor_clock'] for r in cand),'scenarios':[dict(collections.Counter(r['states'][i] for r in cand)) for i in range(3)],'no_recovery_no_sampled_interception':[sum(r['states'][i]=='no_recovery_in_envelope' and not r['lane_possible_interception'] for r in cand) for i in range(3)]}
for name,rr in [('clock_rows',clocks),('pass_rows',pr),('candidates',cand)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rr))
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
