"""Paired game-level descriptive diagnostics and independent linkage row reconciliation."""
import sys,json,pathlib,random,collections
out=pathlib.Path(sys.argv[-1]);load=lambda n:json.loads((out/n).read_text())
rows=load('grid_metrics.json');sel=load('selection.json');link=load('linkage_rows.json');ls=load('linkage_summary.json')
g=sorted({r['game'] for r in rows});chosen={(r['game'],r['family']):r['config'] for r in sel};tuned=sorted({r['game'] for r in sel if r['training_games']})
keys=['events','observable25','pred','tp5','tp10','tp25']
def sums(rr):return {k:sum(r[k] for r in rr) for k in keys}
def metrics(x):return dict(**x,f1_10=2*x['tp10']/(x['events']+x['pred']),precision25=x['tp25']/x['pred'],observable_recall25=x['tp25']/x['observable25'])
per={}
for game in g:
 a=[r for r in rows if r['game']==game];per[game]=[sums([r for r in a if r['config']==c(r)]) for c in [lambda r:'baseline',lambda r:chosen[(game,r['family'])]]]
def pool(gs,j):return metrics(sums([per[i][j] for i in gs]))
rng=random.Random(60611);d=[]
for _ in range(10000):
 gs=rng.choices(g,k=len(g));a,b=[pool(gs,j) for j in range(2)];d.append(b['f1_10']-a['f1_10'])
d.sort();outdata=dict(scope='Descriptive paired game resampling, not independent external validation; 7 previously inspected forward games, thresholds selected using only preceding supported games.',all_games=[pool(g,j) for j in range(2)],tuned_only=[pool(tuned,j) for j in range(2)],game_metrics={str(i):[metrics(q) for q in per[i]] for i in g},f1_gain_bootstrap_95=[d[250],d[9749]],replicates=10000)
for r in ls['stats']:
 a=[x for x in link[r['group']] if r['family']=='all' or r['family']==x['family']]
 assert len(a)==r['events']==len({x['event'] for x in a})
 assert sum(x['target_match'] for x in a)==r['target_matches']
 assert sum(x['target_match'] and x['screener_match'] and x['both_qualified'] for x in a)==r['qualified_both_matches']
 for s,k in [(True,'switch'),(False,'other')]:
  b=[x for x in a if x['endpoint_qualified'] and x['provider_switch']==s]
  assert len(b)==r['provider_switch' if s else 'other_scheme']
  assert sum(x['exchange'] for x in b)==r[k+'_exchange']
outdata['linkage_reconciliation']='PASS: 12 aggregate rows, unique matched source identities, target agreement, qualified pair agreement, endpoint scheme and exchange subtotals'
(out/'diagnostics.json').write_text(json.dumps(outdata,indent=2,sort_keys=True)+'\n');print(json.dumps(outdata,indent=2))
