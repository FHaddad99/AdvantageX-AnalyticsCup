"""AX2C: necessary directional reachability conditions and descriptive geometry.
Run: python build.py MASTER_ZIP CHECKPOINT_ROOT OUTPUT_DIR
All forecasts use anchor and earlier positions; future endpoints are evaluation only.
"""
import sys,pathlib,json,zipfile,gzip,csv,itertools,collections
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
z=zipfile.ZipFile(base)
aliases={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())}
def canon(x):return aliases.get(x,x)
def load(p):return [json.loads(l) for l in p.open()]
anchors=load(root/'AdvantageX_AX2B/rows.jsonl')
ch={r['chance']:r for r in load(root/'PlayOptix_R1/chances.jsonl')}
perm=np.array(list(itertools.permutations(range(5))))
rows=[];excluded=collections.Counter();evals=[];drive_rows=[];pick_rows=[];event_excluded=collections.Counter()
SPEED=25.;ACCEL=30.;RIM=np.array([-41.75,0.]) # provisional nominal rim position in normalized feet

def cap(x,m):return x*np.minimum(1,m/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12))
def graph(g):
 n=int(g.any(axis=1).sum());m=int(g[np.arange(5)[None,:],perm].sum(axis=1).max());return [n,m,n-m]
def distance(p,q):return np.linalg.norm(p[:,None]-q[None,:],axis=-1)
def side(p,q,v,w):
 u=RIM-p;u=u/max(np.linalg.norm(u),1e-12);rel=q-p;lead=float(rel@u);lateral=float(np.linalg.norm(rel-lead*u));rv=float((w-v)@u);return lead,lateral,rv

def gap_to_segment(p,q,s):
 seg=p-q;den=float(seg@seg)
 if den<=1e-12:return None,None
 w=s-q;t=float(w@seg/den);gap=float(np.linalg.norm(w-t*seg));return t,gap

for game in sorted({a['game'] for a in anchors}):
 cases=[a for a in anchors if a['game']==game]
 ev=json.loads(z.read(f'{game}_dynamic_events.json'))
 poss={p['id']:p for p in ev['possessions']}
 drives=ev['drives'];picks=ev['picks']
 wanted={a['frame']+h for a in cases for h in [-5,0,10,20,25]}
 wanted.update(d['startFrame']+h for d in drives for h in [-5,0]);wanted.update(p['frame'] for p in picks)
 frames={}
 with gzip.GzipFile(fileobj=z.open(f'{game}_tracking_data.jsonl.gz')) as stream:
  for l in stream:
   f=int(l.split(b',',1)[0].split(b':',1)[1]);
   if f in wanted:frames[f]=json.loads(l)
 def extract(t,ids,period,full=True):
  fr=frames.get(t)
  if fr is None or fr.get('gameClockStopped') or fr['period']!=period:return None
  pp=fr['homePlayers']+fr['awayPlayers'];ppids=[canon(p['playerId']) for p in pp];p={i:x for i,x in zip(ppids,pp) if ppids.count(i)==1 and x.get('xyz')}
  if (full and set(p)!=set(ids)) or any(i not in p for i in ids):return None
  return np.array([p[i]['xyz'][:2] for i in ids]),all(p[i].get('isDetected') for i in ids)
 for a in cases:
  f=a['frame'];c=ch[a['chance']];ids=a['off']+a['defense'];period=c['period'];ref=np.array(a['off_xy']+a['def_xy'])
  if f-5<c['start_frame']:excluded['past_boundary']+=1;continue
  p0=extract(f,ids,period);pp=extract(f-5,ids,period)
  if p0 is None or pp is None:excluded['input']+=1;continue
  now,d0=p0;prev,dp=pp;sign=1 if np.max(abs(now-ref))<np.max(abs(-now-ref)) else -1
  if np.max(abs(now*sign-ref))>0.01:excluded['coordinate_mismatch']+=1;continue
  now=now*sign;prev=prev*sign;v=(now-prev)*5;vel=cap(v,SPEED);p=now[:5];q=now[5:];vo=vel[:5];vd=vel[5:];dist=distance(p,q);carrier=a['off'].index(a['carrier']);nearest=int(np.argmin(dist[carrier]));lead,lateral,closing=side(p[carrier],q[nearest],vo[carrier],vd[nearest])
  row=dict(game=game,chance=a['chance'],frame=f,direct=bool(d0 and dp),anchor_direct=bool(d0),clock=a['clock'],period_clock=a['period_clock'],carrier=a['carrier'],nearest=a['defense'][nearest],distance=float(dist[carrier,nearest]),goal_side=lead,lateral=lateral,relative_goal_velocity=closing,cells={},off=a['off'],defense=a['defense'],off_xy=p.tolist(),def_xy=q.tolist(),off_v=vo.tolist(),def_v=vd.tolist())
  obs=[]
  for j in range(5):
   if j==carrier:continue
   s,gap=gap_to_segment(p[carrier],q[nearest],p[j]);
   if s is not None and 0<s<1:obs.append((gap,a['off'][j]))
  row['obstruction_gap']=min(obs)[0] if obs else None;row['obstruction_player']=min(obs)[1] if obs else None
  for h in (10,20,25):
   t=h/25;future=extract(f+h,ids,period) if f+h<=c['end_frame'] else None
   for r in (3,4,6,8):
    # Necessary conditions only. Intersection of individually radius-expanded outer bounds
    # can include impossible joint paths; no assumption of successful contest.
    g0=dist<=r+SPEED*t;g1=g0 & (distance(p,q+vd*t)<=r+.5*ACCEL*t*t);moving=p+vo*t;g2=(distance(moving,q)<=r+SPEED*t)&(distance(moving,q+vd*t)<=r+.5*ACCEL*t*t)
    row['cells'][f'{h}:{r}']=[graph(g0),graph(g1),graph(g2)]
   if future is not None and future[1]:
    actual=future[0]*sign;err=np.linalg.norm(actual[5:]-q-vd*t,axis=1);speed=np.linalg.norm(actual[5:]-q,axis=1)
    # Actual nearby pair must lie within necessary envelope if realized endpoint is in it.
    actual_close=distance(actual[:5],actual[5:])<=6
    actual_target_bound=(distance(actual[:5],q)<=6+SPEED*t)&(distance(actual[:5],q+vd*t)<=6+.5*ACCEL*t*t)
    evals.append(dict(game=game,chance=a['chance'],h=h,direct=row['direct'],acc_inside=int((err<=.5*ACCEL*t*t+1e-9).sum()),speed_inside=int((speed<=SPEED*t+1e-9).sum()),both_inside=int(((err<=.5*ACCEL*t*t+1e-9)&(speed<=SPEED*t+1e-9)).sum()),n=5,close_pairs=int(actual_close.sum()),retained_pairs=int((actual_close&actual_target_bound).sum())))
  rows.append(row)
 # Provider-labeled drive starts: separate descriptive external event check. Not used to fit model.
 for d in drives:
  c=ch.get(d['chanceId']);pos=poss.get(d['possessionId']);f=d['startFrame'];ids=[canon(d.get('ballhandlerId')),canon(d.get('ballhandlerDefId'))]
  if not c or not pos or not isinstance(pos.get('leftHoop'),bool) or None in ids or ids[0]==ids[1] or f-5<c['start_frame'] or f>c['end_frame'] or not isinstance(d.get('blowby'),bool):event_excluded['drive_metadata']+=1;continue
  p0=extract(f,ids,d['period'],False);pp=extract(f-5,ids,d['period'],False)
  if not p0 or not pp or not p0[1] or not pp[1]:event_excluded['drive_detection']+=1;continue
  sign=1 if pos['leftHoop'] else -1;now=p0[0]*sign;v=cap((now-pp[0]*sign)*5,SPEED);lead,lateral,rv=side(now[0],now[1],v[0],v[1]);drive_rows.append(dict(game=game,event=d['id'],chance=d['chanceId'],frame=f,blowby=d['blowby'],distance=float(np.linalg.norm(now[0]-now[1])),goal_side=lead,lateral=lateral,relative_goal_velocity=rv))
 # Provider screen participants: proximity to segment is a geometric diagnostic, not proof of obstruction.
 for d in picks:
  f=d['frame'];ids=[canon(d.get(k)) for k in ('ballhandlerId','ballhandlerDefId','screenerId')]
  if None in ids or len(set(ids))!=3:event_excluded['pick_metadata']+=1;continue
  p0=extract(f,ids,d['period'],False)
  if not p0 or not p0[1]:event_excluded['pick_detection']+=1;continue
  p,q,s=p0[0];u,g=gap_to_segment(p,q,s);pick_rows.append(dict(game=game,event=d['id'],chance=d['chanceId'],frame=f,direct=d.get('direct'),coverage=d.get('bhrDefType'),segment_fraction=u,segment_gap=g,handler_def_distance=float(np.linalg.norm(p-q))))
 print(game,len(rows),len(drive_rows),len(pick_rows),flush=True)
summary={'n':len(rows),'direct':sum(r['direct'] for r in rows),'anchor_direct':sum(r['anchor_direct'] for r in rows),'excluded':dict(excluded),'cells':{},'envelope':{},'goal_side':{},'obstruction':{},'event_excluded':dict(event_excluded),'drives':{},'picks':{}}
for k in rows[0]['cells']:
 summary['cells'][k]={name:{'full':sum(r['cells'][k][i][1]==5 for r in rows),'mean_matched':float(np.mean([r['cells'][k][i][1] for r in rows])),'conflict':sum(r['cells'][k][i][2]>0 for r in rows)} for i,name in enumerate(('speed','directional_static','directional_moving'))}
for h in (10,20,25):
 for direct in (True,False):
  e=[r for r in evals if r['h']==h and r['direct']==direct];summary['envelope'][f'{h}:{direct}']={k:sum(r[k] for r in e) for k in ('n','acc_inside','speed_inside','both_inside','close_pairs','retained_pairs')}
for rad in (3,4,6,8):
 e=[r for r in rows if r['distance']<=rad];summary['goal_side'][str(rad)]={'n':len(e),'behind':sum(r['goal_side']<0 for r in e),'behind_1ft':sum(r['goal_side']< -1 for r in e),'behind_and_losing_ground':sum(r['goal_side']< -1 and r['relative_goal_velocity']<0 for r in e)}
for rad in (1,1.5,2):summary['obstruction'][str(rad)]=sum(r['obstruction_gap'] is not None and r['obstruction_gap']<=rad for r in rows)
for label in (True,False):
 e=[r for r in drive_rows if r['blowby']==label];summary['drives'][str(label)]={'n':len(e),'behind':sum(r['goal_side']<0 for r in e),'behind_1ft':sum(r['goal_side']<-1 for r in e),'mean_goal_side':float(np.mean([r['goal_side'] for r in e])) if e else None,'mean_distance':float(np.mean([r['distance'] for r in e])) if e else None}
for label in ('all','over','under','switch'):
 e=[r for r in pick_rows if label=='all' or r['coverage']==label];summary['picks'][label]={'n':len(e),'interior_2ft':sum(r['segment_fraction'] is not None and 0<r['segment_fraction']<1 and r['segment_gap']<=2 for r in e)}
for name,items in [('rows',rows),('envelope_evaluation',evals),('drive_events',drive_rows),('pick_events',pick_rows)]: (out/f'{name}.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in items))
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
