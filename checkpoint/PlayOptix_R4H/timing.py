import sys,json,zipfile,collections as C,pathlib
base,root,out=map(pathlib.Path,sys.argv[1:]);read=lambda p:[json.loads(l) for l in (root/p).open()];rows=read('PlayOptix_R4F/candidates.jsonl');acts=C.defaultdict(list);shots=C.defaultdict(list);ch={(r['game'],r['chance']):r for r in read('PlayOptix_R1/chances.jsonl')}
for a in read('PlayOptix_R1/actions.jsonl'):
 if a['eligible_context']:acts[a['game'],a['chance']].append(a)
with zipfile.ZipFile(base) as z:
 for g in sorted({r['game'] for r in rows}):
  for s in json.loads(z.read(f'{g}_dynamic_events.json'))['shots']:shots[g,s['chanceId']].append(s)
result={}
for sec in [4,6]:
 c=C.Counter()
 for r in rows:
  key=r['game'],r['chance'];f=r['frame'];future=[a['frame'] for a in acts[key] if f<a['frame']<=f+100];first=min(future) if future else None
  if r['targets'][str(sec)] is None:continue
  c['known']+=1
  if first is None:continue
  c['recognized']+=1
  ss=[s for s in shots[key] if s['offTeamId']==ch[key]['off_team'] and f<s['startFrame']<=f+25*sec and (not s['fouled'] or s['outcome'])]
  if any(s['startFrame']<=first for s in ss):c['shot_at_or_before_action']+=1
  if any(s['startFrame']<first for s in ss):c['shot_strictly_before_action']+=1
  if any(s['startFrame']>first for s in ss):c['shot_after_action']+=1
 result[str(sec)]=dict(c)
(out/'timing.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n');print(result)
