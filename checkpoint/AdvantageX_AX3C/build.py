import sys,json,zipfile,gzip,csv,collections,pathlib
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(base); alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())};canon=lambda x:alias.get(x,x)
counts=collections.Counter(); clocks=collections.Counter(); games={}; rows=[]; posrows=[]
for g in sorted(int(n.split('_')[0]) for n in z.namelist() if n.endswith('_dynamic_events.json') and not n.startswith('__')):
 e=json.loads(z.read(f'{g}_dynamic_events.json')); ps={p['id']:p for p in e['possessions']}; touches=collections.defaultdict(list); plan={}; cc=collections.Counter(); pc=collections.defaultdict(collections.Counter)
 for t in e['touches']:touches[t['chanceId']].append(t)
 for c in e['chances']:
  p=ps.get(c['possessionId']);
  if not p:continue
  for i in range(c['startFrame'],c['endFrame']+1,5):
   if i in plan:plan[i]=None;continue
   ts=[t for t in touches[c['id']] if t['startFrame']<=i<t['endFrame']];plan[i]=(c,p,ts)
 want=set(plan)|{i-5 for i in plan};hist={}
 with gzip.GzipFile(fileobj=z.open(f'{g}_tracking_data.jsonl.gz')) as f:
  for line in f:
   i=int(line.split(b',',1)[0].split(b':',1)[1]);
   if i not in want:continue
   v=json.loads(line);hist[i]=v
   if len(hist)>100:hist={k:a for k,a in hist.items() if k>=i-5}
   if i not in plan:continue
   cc['sampled']+=1
   if plan[i] is None:cc['overlap']+=1;continue
   c,p,ts=plan[i];gc=v.get('gameClock');sc=v.get('shotClock');start=p.get('startGameClock');key='positive' if isinstance(sc,(int,float)) and 0<sc<=24 else 'zero' if sc==0 else 'missing_or_invalid';late=isinstance(start,(int,float)) and 0<start<24
   if v.get('gameClockStopped') or v.get('period')!=c['period']:cc['stopped_or_period']+=1;continue
   clocks[(key,'start_under24' if late else 'other')]+=1;pc[p['id']][key]+=1
   if key=='positive' and isinstance(gc,(int,float)) and gc>0:clock=min(sc,gc);status='positive'
   else:clock=None;status='possible_disabled' if late and isinstance(gc,(int,float)) and 0<gc<24 else 'unknown'
   cc['running']+=1;cc[status]+=1
   if clock is not None:cc['clock_le3' if clock<=3 else 'clock_3to5' if clock<=5 else 'clock_gt5']+=1
   if len(ts)!=1:cc['no_unique_touch']+=1;continue
   carrier=canon(ts[0]['playerId']);ids=list(map(canon,c['offPlayerIds']+c['defPlayerIds']))
   if len(ids)!=10 or len(set(ids))!=10 or carrier not in ids[:5]:cc['identity']+=1;continue
   def players(a):return {canon(x['playerId']):x for x in a.get('homePlayers',[])+a.get('awayPlayers',[]) if x.get('xyz') and len(x['xyz'])>=2}
   pp=players(v);h=hist.get(i-5,{});hh=players(h)
   if not all(j in pp for j in ids):cc['missing_players']+=1;continue
   cc['current_geometry']+=1
   if i-5<c['startFrame'] or h.get('period')!=v.get('period') or h.get('gameClockStopped') or not all(j in hh for j in ids):cc['no_history']+=1;continue
   direct=all(pp[j].get('isDetected') and hh[j].get('isDetected') for j in ids);cc['directional']+=1;cc['direct']+=int(direct);cc['directional_'+status]+=1
   if clock is not None:cc['directional_le3' if clock<=3 else 'directional_3to5' if clock<=5 else 'directional_gt5']+=1
   xy=[[round(float(a),5) for a in pp[j]['xyz'][:2]] for j in ids];vel=[[round((pp[j]['xyz'][k]-hh[j]['xyz'][k])*5,5) for k in (0,1)] for j in ids]
   rows.append([g,c['id'],i,carrier,ids,xy,vel,direct,clock,status,gc])
 cc['missing_source']=len(plan)-cc['sampled']
 for pid,ct in sorted(pc.items()):posrows.append([g,pid,ps[pid]['startGameClock'],dict(ct)])
 games[str(g)]=dict(cc);counts.update(cc);print(g,dict(cc),flush=True)
summary={'counts':dict(counts),'clock_cross':{'|'.join(k):v for k,v in clocks.items()},'games':games,'possession_counts':dict(collections.Counter(('under24' if isinstance(r[2],(int,float)) and 0<r[2]<24 else 'other')+'|'+('no_positive' if not r[3].get('positive') else 'has_positive') for r in posrows))}
for name,data in [('states',rows),('possessions',posrows)]:
 with (out/(name+'.jsonl.gz')).open('wb') as raw:
  with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:
   for r in data:f.write((json.dumps(r,separators=(',',':'),sort_keys=True)+'\n').encode())
(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(summary['counts'],summary['clock_cross'],summary['possession_counts'])
