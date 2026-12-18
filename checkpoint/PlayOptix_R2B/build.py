import csv,collections as C,gzip,json,math,pathlib,sys,zipfile,statistics
base,r1,r2,out=map(pathlib.Path,sys.argv[1:5]);out.mkdir(parents=True,exist_ok=True)
read=lambda p:[json.loads(l) for l in p.open()]
ch=read(r1/'chances.jsonl'); cfg=read(r2/'configurations.jsonl'); z=zipfile.ZipFile(base)
alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())}; canon=lambda x:alias.get(x,x)
by={(c['game'],c['chance']):c for c in ch}; rows=[]; counts=C.Counter(); corner=C.Counter(); support=C.defaultdict(set)
def dist(a,b):return math.hypot(a[0]-b[0],a[1]-b[1])
def valid(p):return isinstance(p.get('xyz'),list) and len(p['xyz'])==3 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in p['xyz'])
for g in sorted({c['game'] for c in ch}):
 ev=json.loads(z.read(f'{g}_dynamic_events.json')); meta=json.loads(z.read(f'{g}_game_data.json')); home=meta['homeTeam']['teamId']; ps={p['id']:p for p in ev['possessions']}; req=C.defaultdict(list); gr=[]
 for c in [x for x in cfg if x['game']==g]:
  b=by[g,c['chance']]; p=ps[b['possession']]; f=c['decision_frame']; anchor=b['source_chance'].get('frontcourtFrame'); targets={'frontcourt':anchor,'pre_action':f-12,'action':f}
  r={'game':g,'chance':c['chance'],'configuration':c['configuration'],'family':c['family'],'roles_retrospective':c['roles'],'decision_frame':f,'snapshots':{}}; gr.append(r)
  for k,t in targets.items():
   if not isinstance(t,int) or not b['start_frame']<=t<=b['end_frame'] or (k=='frontcourt' and t>=f):r['snapshots'][k]={'status':'outside_or_not_before_action'};continue
   r['snapshots'][k]={'status':'missing_frame','frame':t};req[t].append((r,k,b,p))
 with gzip.GzipFile(fileobj=z.open(f'{g}_tracking_data.jsonl.gz')) as inp:
  for line in inp:
   fr=json.loads(line); i=fr['frameIdx']
   if i not in req:continue
   for r,k,b,p in req.pop(i):
    s=r['snapshots'][k]; s.update(status='invalid_geometry'); hp=fr.get('homePlayers') or []; ap=fr.get('awayPlayers') or []; ball=fr.get('ball') or {}; off,df=(hp,ap) if b['off_team']==home else (ap,hp)
    if fr['period']!=b['period'] or fr.get('gameClockStopped') is not False or len(off)!=5 or len(df)!=5 or not all(valid(x) for x in off+df+[ball]):continue
    oi=[canon(x.get('playerId')) for x in off];di=[canon(x.get('playerId')) for x in df]
    if set(oi)!=set(b['off_lineup']) or set(di)!=set(b['def_lineup']) or len(set(oi+di))!=10:s['status']='lineup_mismatch';continue
    if not isinstance(p.get('leftHoop'),bool):s['status']='orientation_unknown';continue
    sign=1 if p['leftHoop'] else -1
    def point(x):return [round(sign*x['xyz'][0],6),round(sign*x['xyz'][1],6),round(x['xyz'][2],6)]
    O={str(j):point(x) for j,x in zip(oi,off)};D={str(j):point(x) for j,x in zip(di,df)}; B=point(ball); o=list(O.values());d=list(D.values()); pair=[dist(a,b) for j,a in enumerate(o) for b in o[j+1:]]
    s.update(status='ok',off=O,defense=D,ball=B,shot_clock=fr.get('shotClock'),game_clock=fr['gameClock'],detected=sum(x.get('isDetected')==1 for x in off+df),player_error={str(j):x.get('predError') for j,x in zip(oi+di,off+df)},mean_spacing=round(statistics.mean(pair),6),width=round(max(x[1] for x in o)-min(x[1] for x in o),6),depth=round(max(x[0] for x in o)-min(x[0] for x in o),6),nearest_defender={j:round(min(dist(x,y) for y in d),6) for j,x in O.items()})
    roles=r['roles_retrospective']; h=O.get(str(roles.get('ballhandlerId'))); sc=O.get(str(roles.get('screenerId')))
    if k=='action' and r['family']=='picks' and h and sc:
     side=1 if sc[1]>=0 else -1; others=[x for j,x in O.items() if j not in (str(roles['ballhandlerId']),str(roles['screenerId']))]; occ=sum(x[0]<=-33 and side*x[1]>=17 for x in others)
     s['pick_geometry_retrospective']={'handler_screener_distance':round(dist(h,sc),6),'screen_side':'positive_y' if side==1 else 'negative_y','corner_occupants':occ,'side_screen':abs(sc[1])>=8,'screen_xy':sc[:2],'handler_xy':h[:2]}
 for r in gr:
  for k,s in r['snapshots'].items():counts[k,s['status']]+=1
  q=r['snapshots']['action'].get('pick_geometry_retrospective')
  if q and q['side_screen']:
   label='empty_corner' if q['corner_occupants']==0 else 'occupied_corner';corner[label]+=1;support[label].add(g)
 rows.extend(gr);print(g,len(gr),flush=True)
with (out/'spatial.jsonl').open('w') as f:
 for r in rows:f.write(json.dumps(r,separators=(',',':'))+'\n')
summary={'n':len(rows),'snapshots':[[k,s,n] for (k,s),n in sorted(counts.items())],'side_pick_corner_counts':dict(corner),'side_pick_corner_games':{k:len(v) for k,v in support.items()},'all_three_ok':sum(all(r['snapshots'][k]['status']=='ok' for k in ('frontcourt','pre_action','action')) for r in rows),'families_frontcourt_ok':dict(C.Counter(r['family'] for r in rows if r['snapshots']['frontcourt']['status']=='ok'))}
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
