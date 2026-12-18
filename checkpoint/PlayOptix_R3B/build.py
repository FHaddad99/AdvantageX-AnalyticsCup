import collections as C,csv,json,pathlib,sys,zipfile,math
base,r3,out=map(pathlib.Path,sys.argv[1:4]);out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(base); alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())}; canon=lambda x:alias.get(x,x)
D=[json.loads(l) for l in (r3/'decisions.jsonl').open()];games=sorted({r['game'] for r in D}); folds=json.loads((r3/'profiles_held_game.json').read_text());bygame={}; chronological=[]; aggregate={}; metrics={'shots':['attempts','two_attempts','three_attempts','mades','two_mades','three_mades'],'picks':['handler_total_picks','screener_total_picks'],'drives':['total_drives','direct_drives_count','blowby_count','dribble_through_count']}
for tab,fields in metrics.items():
 rows=list(csv.DictReader(z.read(f'acb_{tab}aggregates_20252026.csv').decode().splitlines()));a=C.defaultdict(C.Counter)
 for r in rows:
  if not r['team_id']:continue
  key=(canon(int(r['player_id'])),int(r['team_id']))
  for k in fields:a[key][k]+=int(r[k])
 aggregate[tab]=a
for g in games:
 d=json.loads(z.read(f'{g}_dynamic_events.json'));ch={c['id']:c for c in d['chances']};counts={t:C.defaultdict(C.Counter) for t in metrics};updates=C.defaultdict(lambda:C.defaultdict(C.Counter))
 def inc(tab,e,role,k,v=1):
  p=canon(e.get(role));team=e.get('offTeamId');
  if p is not None:counts[tab][p,team][k]+=v
 def upd(e,role,k,v=1,defensive=False):
  c=ch.get(e.get('chanceId'));p=canon(e.get(role));f=e.get('endFrame',e.get('frame'))
  if c and p is not None and isinstance(f,int) and c['startFrame']<=f<=c['endFrame'] and e.get('offTeamId')==c['offTeamId'] and p in {canon(x) for x in c['defPlayerIds' if defensive else 'offPlayerIds']}:updates[c['id']][p][k]+=v
 for e in d['shots']:
  if e.get('fouled') and not e.get('outcome'):continue
  if not isinstance(e.get('three'),bool) or not isinstance(e.get('outcome'),bool):continue
  k='three' if e['three'] else 'two';inc('shots',e,'shooterId','attempts');inc('shots',e,'shooterId',k+'_attempts');inc('shots',e,'shooterId','mades',int(e['outcome']));inc('shots',e,'shooterId',k+'_mades',int(e['outcome']));upd(e,'shooterId','shot'+('3' if e['three'] else '2')+'.outcome_known');upd(e,'shooterId','shot'+('3' if e['three'] else '2')+'.made',int(e['outcome']))
 for e in d['picks']:
  for role,k,defensive in [('ballhandlerId','handler',False),('screenerId','screener',False),('ballhandlerDefId','handler_def',True),('screenerDefId','screener_def',True)]:
   if not defensive and e.get('direct') is True:inc('picks',e,role,k+'_total_picks')
   upd(e,role,'pick.'+k+'.n',defensive=defensive)
   if defensive:
    v=e.get('bhrDefType' if k=='handler_def' else 'scrDefType')
    if v is not None:upd(e,role,'pick.'+k+'.coverage.'+str(v),defensive=True)
 for e in d['drives']:
  inc('drives',e,'ballhandlerId','total_drives')
  for f,k in [('direct','direct_drives_count'),('blowby','blowby_count'),('dribbleThrough','dribble_through_count')]:
   if e.get(f) is True:inc('drives',e,'ballhandlerId',k)
  for role,defensive in [('ballhandlerId',False),('ballhandlerDefId',True)]:
   if isinstance(e.get('blowby'),bool):
    k='drive.def' if defensive else 'drive.off';upd(e,role,k+'.known',defensive=defensive);upd(e,role,k+'.blowby',int(e['blowby']),defensive=defensive)
 for e in d['passes']:
  if isinstance(e.get('complete'),bool):upd(e,'passerId','pass.complete_known');upd(e,'passerId','pass.complete',int(e['complete']))
 for e in d['free_throws']:
  if isinstance(e.get('outcome'),bool):upd(e,'shooterId','ft.outcome_known');upd(e,'shooterId','ft.made',int(e['outcome']))
 bygame[g]=counts
 # use completed chance records only, strictly earlier than anchor; outcomes available retrospectively at chance end, not live availability proof
 queue=sorted((c['endFrame'],cid) for cid,c in ch.items() if isinstance(c.get('endFrame'),int)); i=0;state=C.defaultdict(C.Counter)
 pool=C.Counter()
 for p in folds[str(g)]['players'].values():pool.update(p)
 rates=[('shot2','shot2.made','shot2.outcome_known'),('shot3','shot3.made','shot3.outcome_known'),('ft','ft.made','ft.outcome_known'),('pass','pass.complete','pass.complete_known')]
 for r in sorted((r for r in D if r['game']==g and r['status']=='ok'),key=lambda r:(r['frame'],r['chance'])):
  while i<len(queue) and queue[i][0]<r['frame']:
   _,cid=queue[i];i+=1
   for p,v in updates[cid].items():state[p].update(v)
  players={}
  for side in ('off','defense'):
   for p in sorted(r[side]):
    old=folds[str(g)]['players'].get(p,{});live=state[int(p)];smooth={}
    for name,num,den in rates:
     prior=pool[num]/pool[den] if pool[den] else None;n=old.get(den,0)+live[den];y=old.get(num,0)+live[num]
     smooth[name]={'n':n,'value':(y+20*prior)/(n+20) if prior is not None else None}
    players[p]={'other_game_known':p in folds[str(g)]['players'],'prior_completed_chance_counts':dict(live),'smoothed_rates':smooth}
  chronological.append({'game':g,'chance':r['chance'],'frame':r['frame'],'players':players,'completed_chances':i})
# subtract all ten games, not merely held game; candidate counts only, no exact aggregate lineage confirmation
res=[];summary={}
for tab,fields in metrics.items():
 total=C.defaultdict(C.Counter)
 for g in games:
  for key,v in bygame[g][tab].items():total[key].update(v)
 bad=[];missing=[];negative=0
 for key,v in sorted(total.items()):
  if key not in aggregate[tab]:missing.append(list(key));continue
  for k in fields:
   if aggregate[tab][key][k]-v[k]<0:bad.append([*key,k,aggregate[tab][key][k],v[k]]);negative+=1
 observed_keys=len(total)
 for key,v in sorted(aggregate[tab].items()):
  residual={k:v[k]-total[key][k] for k in fields};res.append({'table':tab,'player':key[0],'team':key[1],'season_counts':dict(v),'ten_game_counts':{k:total[key][k] for k in fields},'candidate_residual':residual,'nonnegative':min(residual.values())>=0})
 summary[tab]={'season_player_team_rows':len(aggregate[tab]),'ten_game_player_team_rows':observed_keys,'missing_rows':missing,'negative_cells':bad,'candidate_fields':fields,'subtracted_totals':{k:sum(v[k] for v in total.values()) for k in fields}}
q=[r for r in D if r['status']=='ok'];strict=[r for r in q if not r['prior_or_at_anchor'] and r['expected_fg_points'] is not None and r['action_label']!='tied' and not r['invalid_action_record_count']];slots=[p for r in chronological for p in r['players'].values()]; known=lambda p:bool(p['prior_completed_chance_counts'])
s={'aggregate_candidates':summary,'chronological_states':len(chronological),'player_slots':len(slots),'other_game_known':sum(p['other_game_known'] for p in slots),'within_game_known':sum(known(p) for p in slots),'either_known':sum(known(p) or p['other_game_known'] for p in slots),'all_ten_either_known':sum(all(known(p) or p['other_game_known'] for p in r['players'].values()) for r in chronological),'preliminary_strict_population':len(strict),'strict_labels':dict(C.Counter(r['action_label'] for r in strict)),'prior_strength':20,'aggregate_status':'candidate only; exact provider lineage not proven; offense only'}
for name,data in [('summary.json',s),('candidate_residuals.json',res)]: (out/name).write_text(json.dumps(data,sort_keys=True,separators=(',',':'))+'\n')
for name,rows in [('chronological_profiles.jsonl',chronological),('model_candidates.jsonl',strict)]:
 with (out/name).open('w') as f:
  for r in rows:f.write(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n')
print(json.dumps(s,indent=2))
