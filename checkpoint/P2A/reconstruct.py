import argparse, collections as C, gzip, hashlib, json, math, pathlib, zipfile

def run(archive, game, out):
 out.mkdir(parents=True,exist_ok=True)
 z=zipfile.ZipFile(archive); names=[str(game)+'_'+k for k in ('game_data.json','dynamic_events.json','tracking_data.jsonl.gz')]
 meta=json.loads(z.read(names[0])); ev=json.loads(z.read(names[1])); home=meta['homeTeam']['teamId']; away=meta['awayTeam']['teamId']
 for k,v in [('metadata',meta),('events',ev)]: (out/(k+'.json')).write_text(json.dumps(v,separators=(',',':')))
 starts=C.defaultdict(list); ends=C.defaultdict(list); points=C.defaultdict(list); active=C.defaultdict(dict)
 for t,rows in ev.items():
  for r in rows:
   if isinstance(r.get('startFrame'),int) and isinstance(r.get('endFrame'),int) and r['endFrame']>=r['startFrame']:
    starts[r['startFrame']].append((t,r)); ends[r['endFrame']+1].append((t,r['id']))
   elif isinstance(r.get('frame'),int): points[r['frame']].append([t,r['id']])
 n=C.Counter(); prev={}; last=None; gaps=[]; schedule=sorted(set(starts)|set(ends)); cursor=0
 def valid(x): return isinstance(x.get('xyz'),list) and len(x['xyz'])==3 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in x['xyz'])
 def rows(t,pred): return [r for r in active[t].values() if pred(r)]
 with gzip.GzipFile(fileobj=z.open(names[2])) as src,gzip.open(out/'states.jsonl.gz','wt',compresslevel=1) as dst:
  for line in src:
   f=json.loads(line); i=f['frameIdx']; n['frames']+=1
   if last is not None and i<=last: raise ValueError('Nonmonotonic frame '+str(i))
   if last is not None and i>last+1: gaps.append([last+1,i-1]); n['missing_frame_indices']+=i-last-1
   while cursor<len(schedule) and schedule[cursor]<=i:
    j=schedule[cursor]; cursor+=1
    for t,rid in ends.pop(j,[]): active[t].pop(rid,None)
    for t,r in starts.pop(j,[]): active[t][r['id']]=r
   ps=rows('possessions',lambda r:r['period']==f['period']); cs=rows('chances',lambda r:r['period']==f['period']); p=ps[0] if len(ps)==1 else None; c=cs[0] if len(cs)==1 else None
   n['ambiguous_possession']+=len(ps)>1; n['ambiguous_chance']+=len(cs)>1
   if p and c and c['possessionId']!=p['id']: n['parent_conflict']+=1; c=None
   off=p['offTeamId'] if p else None; hp=f.get('homePlayers') or []; ap=f.get('awayPlayers') or []; ball=f.get('ball') or {}; ids={x.get('playerId') for x in hp+ap}; offids={x.get('playerId') for x in (hp if off==home else ap if off==away else [])}
   full=len(hp)==len(ap)==5 and len(ids)==10 and None not in ids and all(valid(x) for x in hp+ap) and valid(ball)
   n['complete_geometry']+=full; n['possession_frames']+=bool(p); n['chance_frames']+=bool(c)
   eligible=bool(full and p and c and c.get('usable') is True and not f.get('gameClockStopped')); n['eligible_geometry']+=eligible
   def interior(r): return c is not None and r.get('chanceId')==c['id'] and r['startFrame']<i<r['endFrame']
   touch=rows('touches',lambda r:interior(r) and r.get('offTeamId')==off); passes=rows('passes',interior); shots=rows('shots',interior); carrier=None; status='unknown'
   if p and c:
    if passes and not shots and not touch: status='pass_interval'
    elif shots and not passes and not touch: status='shot_interval'
    elif len(touch)==1 and not passes and not shots and touch[0].get('playerId') in offids: carrier=touch[0]['playerId']; status='touch_supported'
    elif touch or passes or shots: status='ambiguous_event_support'
   n['control_'+status]+=1; n['eligible_touch_supported']+=bool(eligible and carrier is not None)
   pairs=[[r['offPlayerId'],r['defPlayerId']] for r in rows('matchups',lambda r:c is not None and r.get('chanceId')==c['id']) if r['offPlayerId'] in offids and r['defPlayerId'] in ids-offids]; n['frames_with_matchups']+=bool(pairs)
   now={x['playerId']:x['xyz'] for x in hp+ap if x.get('playerId') is not None and valid(x)}; vel={}
   if last is not None and i==last+1 and f['period']==lastperiod and not f.get('gameClockStopped') and not laststopped: vel={str(k):[(v[j]-prev[k][j])*25 for j in (0,1)] for k,v in now.items() if k in prev}
   s={'frame':i,'period':f['period'],'wallClock':f['wallClock'],'gameClock':f['gameClock'],'shotClock':f.get('shotClock'),'clockStopped':f.get('gameClockStopped'),'possession':p['id'] if p else None,'chance':c['id'] if c else None,'offTeam':off,'defTeam':p['defTeamId'] if p else None,'leftHoop_raw':p.get('leftHoop') if p else None,'home':hp,'away':ap,'ball':ball,'velocity_xy_ft_s':vel,'carrier':carrier,'control':status,'matchups':pairs,'geometry_eligible':eligible,'events':{t:list(r) for t,r in active.items() if r and t not in ('possessions','chances','matchups','chance_players')},'point_events':points.pop(i,[])}
   dst.write(json.dumps(s,separators=(',',':'))+'\n'); prev=now; last=i; lastperiod=f['period']; laststopped=f.get('gameClockStopped')
 n['unreached_interval_starts']=sum(map(len,starts.values())); n['unreached_point_events']=sum(map(len,points.values())); n['shots']=len(ev['shots']); n['shots_with_quality']=sum(r.get('shotQuality') is not None for r in ev['shots'])
 report={'game':game,'home':meta['homeTeam']['teamName'],'away':meta['awayTeam']['teamName'],'counts':dict(n),'missing_intervals':gaps,'source_sha256':{v:hashlib.sha256(z.read(v)).hexdigest() for v in names}}
 (out/'report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__':
 a=argparse.ArgumentParser(); a.add_argument('archive'); a.add_argument('--game',type=int,default=114086); a.add_argument('--out',type=pathlib.Path,required=True); x=a.parse_args(); run(x.archive,x.game,x.out)
