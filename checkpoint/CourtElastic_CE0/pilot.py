import sys,zipfile,gzip,json,math,csv,collections as C,pathlib,statistics as S
base,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(base); aliases={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())};canon=lambda p:aliases.get(p,p)
game=114086;e=json.loads(z.read(f'{game}_dynamic_events.json')); close=e['closeouts'];picks=e['picks'];wanted=set()
for a in close:
 f=a['startFrame'];wanted.update([f-5,f,f+10,a['endFrame']])
for a in picks:wanted.add(a['frame'])
frames={};
with gzip.GzipFile(fileobj=z.open(f'{game}_tracking_data.jsonl.gz')) as f:
 for l in f:
  r=json.loads(l);i=r['frameIdx'];
  if i in wanted:frames[i]=r

def players(f):
 if f not in frames:return {}
 r=frames[f];p=r['homePlayers']+r['awayPlayers'];ids=[canon(x['playerId']) for x in p];return {canon(x['playerId']):x for x in p if ids.count(canon(x['playerId']))==1 and x.get('xyz') and len(x['xyz'])>=2}
def dist(a,b):return math.dist(a,b)
rows=[];excluded=C.Counter()
for a in close:
 f=a['startFrame'];ids=[canon(a['ballhandlerId']),canon(a['ballhandlerDefId'])]; ps=[players(t) for t in [f-5,f,f+10]]
 if f+10>a['endFrame']:excluded['short_event']+=1;continue
 if any(not all(i in p for i in ids) for p in ps):excluded['missing_identity_or_frame']+=1;continue
 if any(not p[i].get('isDetected') for p in ps for i in ids):excluded['not_directly_detected']+=1;continue
 if any(frames[t].get('gameClockStopped') or frames[t]['period']!=a['period'] for t in [f-5,f,f+10]):excluded['clock_or_period']+=1;continue
 old,now,future=[[p[i]['xyz'][:2] for i in ids] for p in ps];pred=[[v+2*(v-u) for u,v in zip(o,n)] for o,n in zip(old,now)];target=dist(*future);static=dist(*now);linear=dist(*pred)
 rows.append(dict(id=a['id'],frame=f,shotClock=frames[f].get('shotClock'),actual=target,static=static,linear=linear,initial=static,provider_start=a['startDistance'],provider_end=a['endDistance']))
# matchup interval support at recorded screen frame: not prospective validation
ch={a['id']:a for a in e['chances']};by=C.defaultdict(list)
for m in e['matchups']:by[m['chanceId']].append(m)
ms=C.Counter();clock=C.Counter()
for a in picks:
 f=a['frame'];c=ch.get(a['chanceId']);p=players(f)
 if not c or len(set(map(canon,c['offPlayerIds'])))!=5 or len(set(map(canon,c['defPlayerIds'])))!=5 or not all(i in p for i in map(canon,c['offPlayerIds']+c['defPlayerIds'])):ms['ineligible_geometry']+=1;continue
 o=set(map(canon,c['offPlayerIds']));d=set(map(canon,c['defPlayerIds']));pairs={(canon(m['offPlayerId']),canon(m['defPlayerId'])) for m in by[a['chanceId']] if m['startFrame']<=f<m['endFrame'] and canon(m['offPlayerId']) in o and canon(m['defPlayerId']) in d};ms['qualified_geometry']+=1
 if len(pairs)==5 and len({x for x,y in pairs})==len({y for x,y in pairs})==5:ms['bijective_matchup']+=1
 elif pairs:ms['partial_or_conflicting_matchup']+=1
 else:ms['no_matchup']+=1
 sc=frames[f].get('shotClock');clock['missing' if sc is None else '0_to_3' if sc<=3 else '3_to_5' if sc<=5 else 'over_5']+=1
summary=dict(game=game,closeouts=len(close),qualified_closeouts=len(rows),excluded=dict(excluded),screen_records=len(picks),matchups=dict(ms),shot_clock=dict(clock),mae={k:S.mean(abs(r[k]-r['actual']) for r in rows) for k in ['static','linear']},mean_initial_distance=S.mean(r['initial'] for r in rows),mean_future_distance=S.mean(r['actual'] for r in rows))
(out/'pilot_rows.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows));(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2))
