import sys,json,gzip,pathlib,collections,numpy as np
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
def read(p):return [json.loads(l) for l in (gzip.open(root/p,'rt') if p.endswith('.gz') else open(root/p))]
b=read('AdvantageX_AX5C/rows.jsonl'); a={(r['game'],r['source']['id']):r for r in read('PlayOptix_R1/actions.jsonl')}; c={r['chance']:r for r in read('PlayOptix_R1/chances.jsonl')}; e={(r['game'],r['event']):r for r in read('AdvantageX_AX4B/events.jsonl.gz')}; aa={(r['game'],r['event']):r for r in read('AdvantageX_AX4A/events.jsonl.gz')}; v={(r['game'],r['chance'],r['frame']):r for r in read('AdvantageX_AX5B/trajectories.jsonl.gz')}; rec={(r['game'],r['event']):r for r in read('AdvantageX_AX5D/recovery.jsonl')}; by=collections.defaultdict(list)
for r in a.values():by[r['game'],r['chance'],r['frame']].append(r)
counts=collections.Counter();roles=collections.Counter();players=collections.defaultdict(list);records=[];sens=collections.defaultdict(list)
for r in b:
 k=r['game'],r['event']; p=a[k]; ch=c[r['chance']]; z=rec[k]; nxt=by[r['game'],r['chance'],aa[k]['next_action']]; nxt=[x for x in nxt if x['family']==r['next_family']]; d=np.array([v[r['game'],r['chance'],f]['residual'] for f in range(e[k]['seq'][0][0],r['frame']+1,5)]);d=d[2:]-d[:2].mean();assert abs(d.max()-z['peak'])<1e-10
 for th in [.02,.03,.05,.075]:
  for tol in [0,.01,.02]:
   if tol>=th:continue
   for sustain in [2,3]:
    hit=np.flatnonzero(d>=th);j=None
    if len(hit):
     for i in range(hit[0]+1,len(d)-sustain+1):
      if np.all(d[i:i+sustain]<=tol):j=i;break
    sens[th,tol,sustain].append((bool(len(hit)),None if j is None else (j-hit[0])*.2))
 for stage,action in [('primary',p),('secondary',nxt[0] if len(nxt)==1 else None)]:
  if action is None:counts['ambiguous_secondary']+=1;continue
  valid=[]
  for role,pid in action['roles'].items():
   side='def' if 'DefId' in role else 'off';counts['role_slots']+=1
   if pid not in ch[side+'_lineup']:counts['missing_or_wrong_lineup']+=1;continue
   valid.append((role,pid,side));roles[stage,side,role]+=1
  if len({pid for _,pid,_ in valid})!=len(valid):counts['duplicate_role_identity']+=1;continue
  counts[stage+'_actions']+=1
  for role,pid,side in valid:
   row=dict(game=r['game'],chance=r['chance'],event=r['event'],action=action['source']['id'],stage=stage,role=role,player=pid,side=side,peak=z['peak'],residual=z['residual'],recovery_seconds=z['recovery_seconds'],excursion=z['excursion'],y=r['y'],shot=r['shot']);records.append(row);players[pid,stage,side].append(row)
summary={'sequences':len(b),'counts':dict(counts),'role_counts':{'/'.join(k):n for k,n in sorted(roles.items())},'unique_players':len({r['player'] for r in records}),'sensitivity':[]}
for (th,tol,s),rs in sorted(sens.items()):
 t=[v for _,v in rs if v is not None];n=sum(a for a,_ in rs);summary['sensitivity'].append(dict(threshold=th,tolerance=tol,sustain=s,excursions=n,recovered=len(t),censored=n-len(t),median_seconds=float(np.median(t)) if t else None))
agg=[dict(player=k[0],stage=k[1],side=k[2],n=len(rs),games=len({r['game'] for r in rs}),mean_residual=float(np.mean([r['residual'] for r in rs])),mean_linked_value=float(np.mean([r['y'] for r in rs]))) for k,rs in sorted(players.items())]
summary['player_stage_groups']=len(agg);summary['groups_ge10']=sum(r['n']>=10 for r in agg)
for name,rs in [('roles',records),('player_context',agg)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rs))
(out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n');print(json.dumps(summary,indent=2))
