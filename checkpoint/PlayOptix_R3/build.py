import collections as C,csv,gzip,json,math,pathlib,sys,zipfile
base,r1,out=map(pathlib.Path,sys.argv[1:4]);out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(base); alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())}; canon=lambda x:alias.get(x,x)
read=lambda p:[json.loads(l) for l in p.open()]; ch=read(r1/'chances.jsonl'); acts=read(r1/'actions.jsonl'); games=sorted({r['game'] for r in ch}); ix={(r['game'],r['chance']):r for r in ch}; by=C.defaultdict(list)
for a in acts:by[a['game'],a['chance']].append(a)
per={g:C.defaultdict(C.Counter) for g in games}; decisions=[]
def add(g,p,k,v=1):
 if p is not None:per[g][p][k]+=v
def valid(p):return isinstance(p.get('xyz'),list) and len(p['xyz'])==3 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in p['xyz'])
for g in games:
 d=json.loads(z.read(f'{g}_dynamic_events.json')); home=json.loads(z.read(f'{g}_game_data.json'))['homeTeam']['teamId']; pos={p['id']:p for p in d['possessions']}; req=C.defaultdict(list)
 for c in [r for r in ch if r['game']==g]:
  if c['usable'] and c['valid_lineup_interval']:
   for p in c['off_lineup']:add(g,p,'off_chances')
   for p in c['def_lineup']:add(g,p,'def_chances')
  f=c['source_chance'].get('frontcourtFrame'); r={k:c[k] for k in ('game','chance','possession','period','off_team','def_team','transition','usable','actual_points','expected_fg_points','ft_count','turnovers')};r.update(frame=f,status='pending',action_label=None);decisions.append(r)
  if not c['usable']:r['status']='provider_unusable';continue
  if not c['valid_lineup_interval']:r['status']='chance_lineup_invalid';continue
  if c['transition'] is not False:r['status']='transition_or_unknown';continue
  if not isinstance(f,int) or not c['start_frame']<=f<=c['end_frame']:r['status']='no_frontcourt_anchor';continue
  r['status']='missing_frame';req[f].append((r,c,pos.get(c['possession'],{})))
 for a in [a for a in acts if a['game']==g and a['eligible_context']]:
  c=ix[g,a['chance']]
  if not(c['usable'] and c['valid_lineup_interval']):continue
  for role,p in a['roles'].items():
   k=a['family']+'.'+role;add(g,p,k+'.n')
   if a['family']=='drives' and isinstance(a['source'].get('blowby'),bool):add(g,p,k+'.blowby_known');add(g,p,k+'.blowby',int(a['source']['blowby']))
  for field,v in a['coverage'].items():
   role={'bhrDefType':'ballhandlerDefId','scrDefType':'screenerDefId','receiverDefType':'receiverDefId','setterDefType':'setterDefId','cutterDefType':'cutterDefId','screenerDefType':'screenerDefId'}.get(field)
   if role and v is not None:add(g,a['roles'].get(role),a['family']+'.'+role+'.coverage.'+str(v))
 for table,role in [('shots','shooterId'),('free_throws','shooterId'),('passes','passerId'),('closeouts','ballhandlerDefId')]:
  for e in d[table]:
   c=ix.get((g,e.get('chanceId')));p=canon(e.get(role))
   if not c or not c['usable'] or not c['valid_lineup_interval'] or e.get('offTeamId')!=c['off_team'] or p not in c['def_lineup' if table=='closeouts' else 'off_lineup']:continue
   if table=='shots':
    if e.get('fouled') and not e.get('outcome'):continue
    k='shot3' if e['three'] else 'shot2';add(g,p,k+'.n');q=e.get('shotQuality')
    if isinstance(e.get('outcome'),bool):add(g,p,k+'.outcome_known');add(g,p,k+'.made',int(e['outcome']))
    if isinstance(q,(int,float)) and math.isfinite(q):add(g,p,k+'.quality_n');add(g,p,k+'.quality_sum',q/100)
   elif table=='free_throws':
    add(g,p,'ft.n')
    if isinstance(e.get('outcome'),bool):add(g,p,'ft.outcome_known');add(g,p,'ft.made',int(e['outcome']))
   elif table=='passes':
    add(g,p,'pass.n')
    for field in ('complete','turnover'):
     if isinstance(e.get(field),bool):add(g,p,'pass.'+field+'_known');add(g,p,'pass.'+field,int(e[field]))
   else:
    add(g,p,'closeout.n');v=e.get('endDistance')
    if isinstance(v,(int,float)) and math.isfinite(v):add(g,p,'closeout.end_distance_n');add(g,p,'closeout.end_distance_sum',v)
 with gzip.GzipFile(fileobj=z.open(f'{g}_tracking_data.jsonl.gz')) as inp:
  for line in inp:
   fr=json.loads(line);f=fr['frameIdx']
   if f not in req:continue
   for r,c,p in req.pop(f):
    hp=fr.get('homePlayers') or [];ap=fr.get('awayPlayers') or [];ball=fr.get('ball') or {};off,df=(hp,ap) if c['off_team']==home else (ap,hp)
    if fr['period']!=c['period'] or fr.get('gameClockStopped') is not False or len(off)!=5 or len(df)!=5 or not all(valid(x) for x in off+df+[ball]):r['status']='invalid_geometry';continue
    oi=[canon(x.get('playerId')) for x in off];di=[canon(x.get('playerId')) for x in df]
    if len(set(oi+di))!=10 or set(oi)!=set(c['off_lineup']) or set(di)!=set(c['def_lineup']):r['status']='lineup_mismatch';continue
    if not isinstance(p.get('leftHoop'),bool):r['status']='orientation_unknown';continue
    s=1 if p['leftHoop'] else -1;point=lambda x:[round(s*x['xyz'][0],6),round(s*x['xyz'][1],6),round(x['xyz'][2],6)]
    r.update(status='ok',off={str(j):point(x) for j,x in zip(oi,off)},defense={str(j):point(x) for j,x in zip(di,df)},ball=point(ball),shot_clock=fr.get('shotClock'),game_clock=fr.get('gameClock'),detected=sum(x.get('isDetected')==1 for x in off+df),player_error={str(j):x.get('predError') for j,x in zip(oi+di,off+df)})
    aa=by[g,c['chance']]; el=[a for a in aa if a['eligible_context'] and isinstance(a['frame'],int)];after=[a for a in el if a['frame']>f];r['prior_or_at_anchor']=any(a['frame']<=f for a in el);r['invalid_action_record_count']=sum(not a['eligible_context'] for a in aa)
    if after:
     first=min(a['frame'] for a in after);tie=[a for a in after if a['frame']==first];r.update(action_label=tie[0]['family'] if len(tie)==1 else 'tied',action_frame=first,action_roles_outcome=tie[0]['roles'] if len(tie)==1 else None)
    else:r.update(action_label='none',action_frame=None)
   if not req:break
 print(g,'processed',flush=True)
profiles={str(g):{str(p):dict(sorted(v.items())) for p,v in sorted(per[g].items())} for g in games};folds={}
for held in games:
 accum=C.defaultdict(C.Counter)
 for g in games:
  if g!=held:
   for p,v in per[g].items():accum[p].update(v)
 folds[str(held)]={'training_games':[g for g in games if g!=held],'players':{str(p):dict(sorted(v.items())) for p,v in sorted(accum.items())}}
q=[r for r in decisions if r['status']=='ok'];labels=C.Counter(r['action_label'] for r in q);unseen=sum(p not in folds[str(r['game'])]['players'] for r in q for side in ('off','defense') for p in r[side]);summary={'games':games,'all_chances':len(decisions),'status':dict(C.Counter(r['status'] for r in decisions)),'labels':dict(labels),'label_game_support':{k:len({r['game'] for r in q if r['action_label']==k}) for k in labels},'qualified':len(q),'prior_or_at_anchor':sum(r['prior_or_at_anchor'] for r in q),'unknown_xfg':sum(r['expected_fg_points'] is None for r in q),'players_in_decisions':len({p for r in q for side in ('off','defense') for p in r[side]}),'held_game_unseen_player_slots':unseen,'total_player_slots':len(q)*10,'fold_player_counts':{k:len(v['players']) for k,v in folds.items()},'fold_all_ten_known':sum(all(p in folds[str(r['game'])]['players'] for side in ('off','defense') for p in r[side]) for r in q)}
for name,data in [('profiles_by_game.json',profiles),('profiles_held_game.json',folds),('summary.json',summary)]: (out/name).write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n')
with (out/'decisions.jsonl').open('w') as f:
 for r in decisions:f.write(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n')
print(json.dumps(summary,indent=2))
