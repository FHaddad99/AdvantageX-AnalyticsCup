import json,csv,zipfile,collections,sys,pathlib,hashlib,statistics
C=collections.Counter; D=collections.defaultdict
src=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
z=zipfile.ZipFile(src); aliases={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())}; canon=lambda x:aliases.get(x,x)
families=['picks','handoffs','off_ball_screens','drives','isolations','posts']; roles={'picks':['ballhandlerId','screenerId','ballhandlerDefId','screenerDefId'],'handoffs':['setterId','receiverId','setterDefId','receiverDefId'],'off_ball_screens':['cutterId','screenerId','cutterDefId','screenerDefId'],'drives':['ballhandlerId','ballhandlerDefId'],'isolations':['ballhandlerId','ballhandlerDefId'],'posts':['ballhandlerId','ballhandlerDefId']}; covs={'picks':['bhrDefType','scrDefType'],'handoffs':['receiverDefType','setterDefType'],'off_ball_screens':['cutterDefType','screenerDefType']}
rows=[]; actions=[]; coverage=C(); issues=C(); raw=C(); games=[]; pairs=C(); of=C(); de=C(); seq=C(); first=C(); repetition=D(list); rolepairs=D(set); hist={}; transitions=C(); joins=C()
for name in sorted(z.namelist()):
 if name.startswith('__') or not name.endswith('_dynamic_events.json'):continue
 d=json.loads(z.read(name)); g=int(name.split('_')[0]); games.append(g); ix={c['id']:c for c in d['chances']}; assert len(ix)==len(d['chances']); group=D(lambda:D(list))
 for k,vs in d.items():
  raw[k]+=len(vs)
  if k in ('chances','possessions'):continue
  for v in vs:
   if v.get('chanceId') in ix:group[v['chanceId']][k].append(v)
   else:joins[k]+=1
 for c in sorted(ix.values(),key=lambda x:(x['period'],x['startFrame'],x['id'])):
  t=group[c['id']]; off=tuple(sorted(map(canon,c['offPlayerIds']))); deff=tuple(sorted(map(canon,c['defPlayerIds']))); valid=len(off)==len(deff)==len(set(off))==len(set(deff))==5 and not set(off)&set(deff) and c['endFrame']>=c['startFrame']; usable=c.get('usable') is True; key=(c['offTeamId'],off,c['defTeamId'],deff); events=[]
  for k in families:
   for v in t[k]:
    frame=v.get('frame',v.get('startFrame')); r={x:canon(v.get(x)) for x in roles[k]}; cv={x:v.get(x) for x in covs.get(k,[])}; inside=frame is not None and c['startFrame']<=frame<=c['endFrame']; same=v.get('offTeamId')==c['offTeamId']; roleok=all(x in (deff if 'DefId' in a else off) for a,x in r.items()); ok=inside and same and roleok
    for a,x in cv.items():coverage[(k,a,str(x))]+=1
    if not ok:issues['action_context_mismatch']+=1
    actions.append(dict(game=g,chance=c['id'],family=k,frame=frame,roles=r,coverage=cv,region=v.get('region'),location_type=v.get('locationType'),direct=v.get('direct'),handoff_pick=v.get('handoffPick'),eligible_context=ok,source=v))
    if ok:events.append((frame,k,v['id']));rolepairs[k].add(tuple(r.values()))
  events.sort(); signature='>'.join(k for _,k,_ in events); ties=len({f for f,_,_ in events})!=len(events); initial=events[0][1] if events and sum(f==events[0][0] for f,_,_ in events)==1 else 'tied' if events else 'none'; shots=[s for s in t['shots'] if s['offTeamId']==c['offTeamId']]; fts=[s for s in t['free_throws'] if s['offTeamId']==c['offTeamId']]; official=[s for s in shots if not s['fouled'] or s['outcome']]; missing=sum(s.get('shotQuality') is None for s in official); xfg=None if missing else sum(s['shotQuality']/100*(3 if s['three'] else 2) for s in official); pts=sum((3 if s['three'] else 2) for s in shots if s['outcome'])+sum(bool(s['outcome']) for s in fts); eligible=valid and usable and not c.get('transition') and initial not in ('none','tied'); prev=hist.get((g,c['offTeamId'])); repeat=prev is not None and prev[0]==initial and prev[1]==c['period'] and prev[2]!=c['possessionId'];
  if valid: pairs[key]+=1;of[(c['offTeamId'],off)]+=1;de[(c['defTeamId'],deff)]+=1
  if eligible:
   first[initial]+=1;seq[signature]+=1
   if prev and prev[1]==c['period'] and prev[2]!=c['possessionId'] and prev[3]:transitions[(prev[0],initial)]+=1;repetition[(initial,repeat)].append(pts)
  hist[(g,c['offTeamId'])]=(initial,c['period'],c['possessionId'],eligible)
  rows.append(dict(game=g,chance=c['id'],possession=c['possessionId'],period=c['period'],start_frame=c['startFrame'],end_frame=c['endFrame'],off_team=c['offTeamId'],def_team=c['defTeamId'],off_lineup=off,def_lineup=deff,valid_lineup_interval=valid,usable=usable,transition=c.get('transition'),start_shot_clock=c.get('startShotClock'),start_game_clock=c['startGameClock'],start_score=[c['homeStartScore'],c['awayStartScore']],first_action=initial,signature=signature,simultaneous_actions=ties,eligible_initial=eligible,shot_count=len(official),all_shots=len(shots),ft_count=len(fts),turnovers=len(t['turnovers']),actual_points=pts,expected_fg_points=xfg,missing_shot_quality=missing,events=events,start_matchups=[(canon(p['playerId']),canon(p.get('startMatchupId'))) for p in t['chance_players'] if p['offense']],source_chance=c))
def dump(name,data): (out/name).write_text(json.dumps(data,indent=2))
for name,data in [('chances.jsonl',rows),('actions.jsonl',actions)]:
 with (out/name).open('w') as f:
  for r in data:f.write(json.dumps(r)+'\n')
el=[r for r in rows if r['eligible_initial']]; summary=dict(games=games,raw=dict(raw),unlinked=dict(joins),issues=dict(issues),valid_lineups=sum(r['valid_lineup_interval'] for r in rows),unique_offensive_lineups=len(of),unique_defensive_lineups=len(de),unique_lineup_pairs=len(pairs),pair_singletons=sum(v==1 for v in pairs.values()),pair_ge10=sum(v>=10 for v in pairs.values()),pair_max=max(pairs.values()),eligible=len(el),initial=dict(first),unique_sequences=len(seq),sequence_ge5=sum(v>=5 for v in seq.values()),top_sequences=seq.most_common(20),coverage=[(*k,v) for k,v in coverage.items()],role_configurations={k:len(v) for k,v in rolepairs.items()},missing_quality=sum(r['missing_shot_quality'] for r in rows),repetition=[(k,b,len(v),statistics.mean(v)) for (k,b),v in repetition.items()],transitions=[(*k,v) for k,v in transitions.items()],action_counts={k:sum(a['family']==k and a['eligible_context'] for a in actions) for k in families},initial_stats={k:{'n':len(q:=[r for r in el if r['first_action']==k]),'actual_points':statistics.mean(r['actual_points'] for r in q),'expected_fg_points':statistics.mean(r['expected_fg_points'] for r in q if r['expected_fg_points'] is not None),'games':len(set(r['game'] for r in q))} for k in first})
dump('summary.json',summary);dump('lineup_pairs.json',[(*k,v) for k,v in pairs.items()]); print(json.dumps(summary,indent=2))
