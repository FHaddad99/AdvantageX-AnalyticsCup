import gzip,json,sys,collections,pathlib,numpy as np
p=pathlib.Path(sys.argv[1]); out=pathlib.Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
d=collections.defaultdict(dict)
for l in gzip.open(p/'predictions.jsonl.gz','rt'):
 r=json.loads(l);d[(r['game'],r['chance'],r['frame'])][r['model']]=r['value']
prev={};changes=[];n=0
with (out/'trajectories.jsonl.gz').open('wb') as f:
 with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as w:
  for (g,c,t),v in sorted(d.items()):
   residual=v['integrated']-v['offense'];old=prev.get((g,c));delta=None
   if old and t-old[0]==5:delta=residual-old[1];changes.append(abs(delta));n+=1
   prev[g,c]=(t,residual);w.write((json.dumps(dict(game=g,chance=c,frame=t,offense=v['offense'],integrated=v['integrated'],residual=residual,delta=delta),sort_keys=True)+'\n').encode())
s=dict(states=len(d),adjacent=n,median_absolute_delta=float(np.median(changes)),p95_absolute_delta=float(np.quantile(changes,.95)),residual_mean=float(np.mean([v['integrated']-v['offense'] for v in d.values()])))
(out/'trajectory_summary.json').write_text(json.dumps(s,sort_keys=True,indent=2)+'\n');print(s)
