import sys,json,gzip,zipfile,csv,collections,pathlib,statistics,bisect
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
def load(p):
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
  for l in f:yield json.loads(l)
old=list(load(root/'AdvantageX_AX4A/events.jsonl.gz')); z=zipfile.ZipFile(base); alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())};canon=lambda x:alias.get(x,x)
A=collections.defaultdict(list)
for a in load(root/'PlayOptix_R1/actions.jsonl'):
 if a['eligible_context']:A[a['game'],a['chance']].append(a)
rows=[]; audit=collections.Counter()
for g in sorted({r['game'] for r in old}):
 e=json.loads(z.read(f'{g}_dynamic_events.json')); cs={c['id']:c for c in e['chances']}; ev={a['source']['id']:a for aa in A.values() for a in aa if a['game']==g}; passes=collections.defaultdict(list); shots=collections.defaultdict(list)
 for p in e['passes']:
  if p['complete'] and not p['inbounds']:passes[p['chanceId']].append(p)
 for s in e['shots']:shots[s['chanceId']].append(s)
 rr=[r for r in old if r['game']==g]; plan=collections.defaultdict(set); meta=[]
 for r in rr:
  c=cs[r['chance']]; a=ev[r['event']]; start=r['anchor']; end=a['source'].get('endFrame',a['frame']); nxt=r['next_action']; shot=min((s['startFrame'] for s in shots[r['chance']] if s['startFrame']>=start),default=10**12); limit=min(start+100,c['endFrame'],shot,nxt if nxt is not None else 10**12); fs=list(range(start-10,limit+1,5));fs=[f for f in fs if f<shot and (nxt is None or f<nxt)];meta.append((r,c,end,shot,fs));
  for f in fs:plan[f].add(c['id'])
 G={}
 with gzip.GzipFile(fileobj=z.open(f'{g}_tracking_data.jsonl.gz')) as f:
  for l in f:
   i=int(l.split(b',',1)[0].split(b':',1)[1]);
   if i not in plan:continue
   v=json.loads(l)
   if v.get('gameClockStopped'):continue
   pp={canon(p['playerId']):p for p in v.get('homePlayers',[])+v.get('awayPlayers',[]) if p.get('xyz') and len(p['xyz'])>=2}
   for cid in plan[i]:
    c=cs[cid];ids=list(map(canon,c['offPlayerIds']+c['defPlayerIds']))
    if not(c['startFrame']<=i<=c['endFrame']) or v.get('period')!=c['period'] or len(set(ids))!=10 or len(ids)!=10 or not all(j in pp for j in ids):continue
    xy=np.array([pp[j]['xyz'][:2] for j in ids]); d=np.linalg.norm(xy[:5,None]-xy[None,5:],axis=-1).min(axis=1);G[cid,i]=(float(d.mean()),all(pp[j].get('isDetected') for j in ids))
 for r,c,end,shot,fs in meta:
  cid=c['id']; seq=[]
  for f in fs:
   if (cid,f) not in G:break
   seq.append((f,*G[cid,f]))
  if len(seq)<5:audit['short']+=1;continue
  b=statistics.mean(x[1] for x in seq[:2]);ex=next((j for j in range(2,len(seq)) if seq[j][1]>=b+1),None);rec=next((j for j in range(ex+1,len(seq)-1) if seq[j][0]>=end and seq[j][1]<=b+.25 and seq[j+1][1]<=b+.25),None) if ex is not None else None
  last=seq[-1][0]; nxt=r['next_action']; reached=nxt is not None and 0<nxt-last<=5; nexta=[a for a in A[g,cid] if a['frame']==nxt] if reached else []; qual=[s for s in shots[cid] if nxt is not None and s['startFrame']>=nxt and s.get('shotQuality') is not None and not s.get('fouled')]; nextnext=min((a['frame'] for a in A[g,cid] if nxt is not None and a['frame']>nxt),default=10**12); qual=[s for s in qual if s['startFrame']<nextnext and s['startFrame']-nxt<=75]; q=qual[0] if len(qual)==1 and len(nexta)==1 else None
  reason='next_action' if reached else 'shot' if 0<shot-last<=5 else 'chance_end' if c['endFrame']-last<=5 else 'horizon' if last>=r['anchor']+100 else 'tracking_gap'; flight=sum(any(p['startFrame']<f<p['endFrame'] for p in passes[cid]) for f,_,_ in seq); rows.append(dict(game=g,chance=cid,event=r['event'],family=r['family'],next_family=nexta[0]['family'] if len(nexta)==1 else None,anchor=r['anchor'],duration_end=end,seq=seq,baseline=b,peak=max(x[1] for x in seq[2:])-b,excursion=seq[ex][0] if ex is not None else None,recovery=seq[rec][0] if rec is not None else None,reason=reason,flight=flight,extended=last>r['frames'][-1],residual=seq[-1][1]-b if reached else None,xfg=q['shotQuality']/100*(3 if q['three'] else 2) if q else None,shot=q['id'] if q else None,contested=q.get('contested') if q else None,clock=r['clock']))
 print(g,len(rows),flush=True)
summary={'n':len(rows),'audit':dict(audit),'extended':sum(r['extended'] for r in rows),'flight_windows':sum(r['flight']>0 for r in rows),'flight_samples':sum(r['flight'] for r in rows),'excursion':sum(r['excursion'] is not None for r in rows),'recovered':sum(r['recovery'] is not None for r in rows),'censored':dict(collections.Counter(r['reason'] for r in rows if r['excursion'] is not None and r['recovery'] is None)),'next':sum(r['residual'] is not None for r in rows),'residual_ge1':sum(r['residual'] is not None and r['residual']>=1 for r in rows)}
# unique shot association; exclude duplicate links rather than inflate observations
counts=collections.Counter(r['shot'] for r in rows if r['shot']);q=[r for r in rows if r['shot'] and counts[r['shot']]==1];summary['shot_association']={}
for name,subset in [('residual_ge1',[r for r in q if r['residual']>=1]),('residual_lt1',[r for r in q if r['residual']<1])]:
 summary['shot_association'][name]={'n':len(subset),'mean_xfg':statistics.mean(r['xfg'] for r in subset) if subset else None,'contested':sum(r['contested'] is True for r in subset),'games':len({r['game'] for r in subset})}
summary['shot_association_by_game']={str(g):{name:{'n':len(s),'mean_xfg':statistics.mean(r['xfg'] for r in s) if s else None} for name,s in [('ge1',[r for r in q if r['game']==g and r['residual']>=1]),('lt1',[r for r in q if r['game']==g and r['residual']<1])]} for g in sorted({r['game'] for r in q})}
with (out/'events.jsonl.gz').open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:
 for r in rows:f.write((json.dumps(r,sort_keys=True,separators=(',',':'))+'\n').encode())
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
