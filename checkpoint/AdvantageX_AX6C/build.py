"""Exact 11-group Shapley decomposition; all AX6B eligible transitions.
Uses the authenticated AX6B setup and feature implementation verbatim, without its
four-path execution loop. Context is additive before clipping, permitting 1024
feature evaluations instead of 2048. Full 2048-state parity tested separately.
"""
import sys,pathlib,json,gzip,collections,math,multiprocessing as mp,os
import numpy as np
from scipy.stats import spearmanr
base,root,out=map(pathlib.Path,sys.argv[1:4])
workers=int(os.environ.get('AX6C_WORKERS','4'))
out.mkdir(parents=True,exist_ok=True)
src=(root/'AdvantageX_AX6B/build.py').read_text()
assert src.count('# fixed antithetic permutations')==1
# Execute only immutable previous-stage setup and features.
exec(compile(src.split('# fixed antithetic permutations')[0],str(root/'AdvantageX_AX6B/build.py'),'exec'))
records=read(root/'AdvantageX_AX6B/contributions.jsonl.gz')
N=len(records)
assert N==50760
bits=np.arange(2048)
mask=((bits[:,None]>>np.arange(11))&1).astype(bool)
spatial=mask[:1024,:10,None]
size=mask.sum(1)
subsets=[bits[~mask[:,j]] for j in range(11)]
weights=np.array([1/(11*math.comb(10,int(s))) for s in range(11)])
low=np.stack(subsets);high=low+(1<<np.arange(11))[:,None];w=weights[size[low]]
orders=list(np.array(json.loads((root/'AdvantageX_AX6B/summary.json').read_text())['orders']))
rng=np.random.default_rng(62027)
for _ in range(62):
 p=rng.permutation(11);orders.extend([p,p[::-1]])
orders=np.asarray(orders)
paths=np.column_stack([np.zeros(len(orders),int),np.cumsum(1<<orders,axis=1)])
inv=np.argsort(orders,axis=1)
budgets=[4,8,16,32,64,128]
# Deterministic cross-check covering each game, both quality classes, and high order sensitivity.
check=set()
by=collections.defaultdict(list)
for n,r in enumerate(records):by[(r['game'],r['direct'])].append(n)
rng=np.random.default_rng(62028)
for ns in by.values():
 check.update(rng.choice(ns,size=min(5,len(ns)),replace=False).tolist())
 check.update(sorted(ns,key=lambda n:records[n]['order_range'],reverse=True)[:2])
def calc(n):
 r=records[n];k=(r['game'],r['chance'],r['frame']);prev=(k[0],k[1],k[2]-5)
 a,b=states[prev],states[k];i=a[4].index(a[3]);assert a[3]==b[3]==r['carrier'] and a[4]==b[4]==r['players']
 x0,x1=np.array(a[5]),np.array(b[5]);v0,v1=np.array(a[6]),np.array(b[6])
 c0,c1=X[keys[prev],:2],X[keys[k],:2];coef,inter=models[k[0]]
 xx=np.where(spatial,x1,x0);vv=np.where(spatial,v1,v0)
 F=features(xx,vv,i,c0,rim[k[1]])
 raw=F@coef+inter
 vals=np.clip(np.concatenate([raw,raw+np.dot(c1-c0,coef[:2])]),0,3)
 phi=np.sum((vals[high]-vals[low])*w,axis=1)
 marginal=np.take_along_axis(np.diff(vals[paths],axis=1),inv,axis=1)
 est=np.stack([marginal[:m].mean(0) for m in budgets])
 endpoint=max(abs(vals[0]-r['before']),abs(vals[-1]-r['after']))
 replay4=np.max(abs(est[0]-np.array(r['contributions'])))
 conservation=abs(phi.sum()-(vals[-1]-vals[0]))
 cross=0.;crossphi=0.
 if n in check:
  allx=np.where(mask[:,:10,None],x1,x0);allv=np.where(mask[:,:10,None],v1,v0)
  allctx=np.where(mask[:,10,None],c1,c0)
  full=np.clip(features(allx,allv,i,allctx,rim[k[1]])@coef+inter,0,3)
  cross=float(np.max(abs(full-vals)))
  crossphi=float(np.max(abs(np.sum((full[high]-full[low])*w,axis=1)-phi)))
 # Exploratory support flag: a distinct pair gets closer than 1 foot in a mixed
 # time configuration, though neither observed endpoint has that proximity.
 ii,jj=np.triu_indices(10,1)
 d00=np.linalg.norm(x0[ii]-x0[jj],axis=1);d11=np.linalg.norm(x1[ii]-x1[jj],axis=1)
 d01=np.linalg.norm(x0[ii]-x1[jj],axis=1);d10=np.linalg.norm(x1[ii]-x0[jj],axis=1)
 flag=bool(np.any((d00>=1)&(d11>=1)&(np.minimum(d01,d10)<1)))
 return phi,est,endpoint,replay4,conservation,cross,crossphi,flag
def dump(name,obj):
 (out/name).write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
def main():
 exact=np.empty((N,11));approx=np.empty((N,len(budgets),11));audit=np.empty((N,6));flags=np.empty(N,bool)
 with mp.get_context('fork').Pool(workers) as pool:
  for n,res in enumerate(pool.imap(calc,range(N),chunksize=32)):
   exact[n],approx[n],*tail=res;audit[n]=[*tail[:-1],0];flags[n]=tail[-1]
   if (n+1)%5000==0:print('exact transitions',n+1,flush=True)
 assert np.max(audit[:,:5])<=1e-10
 assert np.max(np.abs(approx.sum(2)-exact.sum(1)[:,None]))<=1e-10
 assert np.isfinite(exact).all()
 # Preserve the full exact attribution vector in AX6B record order, keyed explicitly.
 with (out/'exact.jsonl.gz').open('wb') as f:
  with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:
   for n,r in enumerate(records):
    v=dict(game=r['game'],chance=r['chance'],frame=r['frame'],phi=exact[n].tolist(),hybrid_close_flag=bool(flags[n]))
    z.write((json.dumps(v,separators=(',',':'),sort_keys=True)+'\n').encode())
 direct=np.array([r['direct'] for r in records]);gs=np.array([r['game'] for r in records]);ranges=np.array([r['order_range'] for r in records]);stress=ranges>=np.quantile(ranges,.95)
 old=np.array([r['contributions'] for r in records])
 def metrics(estimate,sel):
  ref=exact[sel,:10];err=estimate[sel,:10]-ref;ma=np.abs(err);material=np.abs(ref)>=.01
  return dict(transitions=int(sel.sum()),individual_terms=int(ref.size),mae=float(ma.mean()),rmse=float(np.sqrt(np.mean(err**2))),p95_abs_error=float(np.quantile(ma,.95)),max_abs_error=float(ma.max()),material_terms=int(material.sum()),material_sign_agreement=float(np.mean(np.sign(estimate[sel,:10][material])==np.sign(ref[material]))),p95_transition_max_error=float(np.quantile(ma.max(1),.95)))
 subsets_eval={'all':np.ones(N,bool),'direct':direct,'non_direct':~direct,'high_AX6B_order_range_top5pct':stress}
 for g in sorted(set(gs)):subsets_eval['game_'+str(g)]=gs==g
 bench={str(b):{name:metrics(old if b==4 else approx[:,j],sel) for name,sel in subsets_eval.items()} for j,b in enumerate(budgets)}
 # Exposure-adjusted, offensive-perspective sign reversed for defense.
 # Aggregate whole chances for split assessment to avoid splitting adjacent pairs.
 chances=collections.defaultdict(dict)
 for r in records:
  g,c,f=r['game'],r['chance'],r['frame'];chances[g][c]=min(f,chances[g].get(c,f))
 half={}
 for g,cs in chances.items():
  ordered=sorted(cs,key=lambda c:(cs[c],c))
  for j,c in enumerate(ordered):half[g,c]=int(j>=len(ordered)//2)
 groups=collections.defaultdict(list)
 for n,r in enumerate(records):
  for j,pid in enumerate(r['players']):groups[(pid,'off' if j<5 else 'def')].append((n,j))
 def rate(v):return float(100*np.mean(v))
 def corr(a,b):
  if len(a)<2 or np.std(a)==0 or np.std(b)==0:return None
  return float(spearmanr(a,b).statistic)
 def comp(a,b):
  return dict(groups=len(a),spearman=corr(a,b),mean_absolute_rate_difference=float(np.mean(np.abs(np.array(a)-b))) if len(a) else None,sign_agreement=float(np.mean(np.sign(a)==np.sign(b))) if len(a) else None)
 result=[];comparisons=collections.defaultdict(lambda:[[],[]])
 for (pid,side),ijs in sorted(groups.items()):
  ns,js=np.asarray(ijs).T;s=1 if side=='off' else -1;v=s*exact[ns,js];o=s*old[ns,js];dr=direct[ns];g=gs[ns];h=np.array([half[records[n]['game'],records[n]['chance']] for n in ns])
  item=dict(player=pid,side=side,n=len(ns),eligible_seconds=len(ns)*.2,net_favorable_points=float(v.sum()),favorable_points_per_100=rate(v),mean_abs_points=float(np.mean(abs(v))),AX6B_favorable_points_per_100=rate(o),direct_n=int(dr.sum()),direct_rate=rate(v[dr]) if dr.any() else None,games=[])
  for gg in sorted(set(g)):
   t=g==gg;item['games'].append(dict(game=int(gg),n=int(t.sum()),rate=rate(v[t])))
  item['half_counts']=[int((h==j).sum()) for j in (0,1)]
  item['half_rates']=[rate(v[h==j]) if (h==j).any() else None for j in (0,1)]
  if len(ns)>=100:
   for b in budgets:
    j=budgets.index(b);comparisons[(side,'AX6B' if b==4 else str(b))][0].append(rate(v));comparisons[(side,'AX6B' if b==4 else str(b))][1].append(rate(s*approx[ns,j,js]) if b!=4 else rate(o))
  if dr.sum()>=100 and len(ns)>=100:
   comparisons[(side,'all_vs_direct')][0].append(rate(v));comparisons[(side,'all_vs_direct')][1].append(rate(v[dr]))
  if min(item['half_counts'])>=100:
   comparisons[(side,'chance_halves')][0].append(item['half_rates'][0]);comparisons[(side,'chance_halves')][1].append(item['half_rates'][1])
  eligible_games=[row for row in item['games'] if row['n']>=100]
  if len(eligible_games)>=2:
   comparisons[(side,'first_last_game_ID')][0].append(eligible_games[0]['rate']);comparisons[(side,'first_last_game_ID')][1].append(eligible_games[-1]['rate'])
  result.append(item)
 dump('player_exposure.json',result)
 dump('benchmark.json',bench)
 summary=dict(n=N,players=len({k[0] for k in groups}),player_side_groups=len(groups),direct=int(direct.sum()),games=len(set(gs)),shapley_groups=11,coalitions_per_transition=2048,feature_evaluations_per_transition=1024,independent_full_enumeration_checks=len(check),max_endpoint_error=float(audit[:,0].max()),max_AX6B_path_reconstruction_error=float(audit[:,1].max()),max_conservation_error=float(audit[:,2].max()),max_full_coalition_value_error=float(audit[:,3].max()),max_full_enumeration_phi_error=float(audit[:,4].max()),hybrid_close_flag_count=int(flags.sum()),hybrid_close_direct_count=int((flags&direct).sum()),mean_abs_context_phi=float(np.mean(abs(exact[:,10]))),median_abs_delta=float(np.median(abs(exact.sum(1)))),mean_abs_individual_phi=float(np.mean(abs(exact[:,:10]))),comparisons={side+'_'+name:comp(a,b) for (side,name),(a,b) in comparisons.items()},orders=orders.tolist())
 dump('summary.json',summary)
 print(json.dumps({k:v for k,v in summary.items() if k!='orders'},indent=2),flush=True)
if __name__=='__main__':main()
