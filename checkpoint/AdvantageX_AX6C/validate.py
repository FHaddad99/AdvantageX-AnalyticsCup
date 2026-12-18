"""Independent saved-output reconciliation against AX6B key/endpoint population."""
import pathlib,sys,gzip,json,collections,math,hashlib
root=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2])
def stream(path):
 with gzip.open(path,'rt') as f:
  for line in f:yield json.loads(line)
agg=collections.defaultdict(lambda:[0,0.,0,0.])
n=direct=flags=0;mx=0.;keys=set()
for old,new in __import__('itertools').zip_longest(stream(root/'AdvantageX_AX6B/contributions.jsonl.gz'),stream(out/'exact.jsonl.gz')):
 assert old is not None and new is not None
 k=tuple(new[x] for x in ('game','chance','frame'))
 assert k==tuple(old[x] for x in ('game','chance','frame')) and k not in keys
 keys.add(k)
 p=new['phi'];assert len(p)==11 and all(math.isfinite(x) for x in p)
 mx=max(mx,abs(math.fsum(p)-old['delta']))
 n+=1;direct+=old['direct'];flags+=new['hybrid_close_flag']
 for j,pid in enumerate(old['players']):
  side='off' if j<5 else 'def';s=1 if j<5 else -1
  a=agg[pid,side];a[0]+=1;a[1]+=s*p[j];a[2]+=old['direct'];a[3]+=s*p[j] if old['direct'] else 0
assert n==50760 and direct==35298 and mx<=1e-10
player=json.loads((out/'player_exposure.json').read_text());assert len(player)==len(agg)==404
mxagg=0.;mxrate=0.
for r in player:
 a=agg[r['player'],r['side']]
 assert a[0]==r['n'] and a[2]==r['direct_n']
 mxagg=max(mxagg,abs(a[1]-r['net_favorable_points']))
 mxrate=max(mxrate,abs(a[1]*100/a[0]-r['favorable_points_per_100']))
 if a[2]:mxrate=max(mxrate,abs(a[3]*100/a[2]-r['direct_rate']))
assert mxagg<=1e-10 and mxrate<=1e-10
s=json.loads((out/'summary.json').read_text());assert s['hybrid_close_flag_count']==flags
v=dict(status='PASS',transitions=n,direct=direct,player_side_groups=len(agg),max_saved_conservation_error=mx,max_aggregate_reconciliation_error=mxagg,max_rate_reconciliation_error=mxrate)
(out/'acceptance.json').write_text(json.dumps(v,indent=2,sort_keys=True)+'\n');print(json.dumps(v))
