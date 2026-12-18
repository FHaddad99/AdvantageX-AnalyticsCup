import sys,json,gzip,pathlib,collections,bisect,statistics,math
import numpy as np
root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
def load(p):
 with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
  for l in f:yield json.loads(l)
# Join geometry to existing candidate states; no new fitting.
S={}; by=collections.defaultdict(list)
for r in load(root/'AdvantageX_AX3F/candidates.jsonl.gz'):
 S[(r[0],r[1],r[2])]=r;by[(r[0],r[1])].append(r[2])
G={}
for r in load(root/'AdvantageX_AX3C/states.jsonl.gz'):
 k=tuple(r[:3])
 if k in S:
  p=np.array(r[5]);d=np.linalg.norm(p[:5,None]-p[None,5:],axis=-1).min(axis=1);G[k]=[float(d.mean()),float(d.max()),int((d>6).sum())]
A=collections.defaultdict(list)
for a in load(root/'PlayOptix_R1/actions.jsonl'):
 if a['eligible_context']:A[(a['game'],a['chance'])].append(a)
C={ (r['game'],r['chance']):r for r in load(root/'PlayOptix_R1/chances.jsonl')}
counts=collections.Counter();rows=[]
for k,aa in sorted(A.items()):
 aa.sort(key=lambda a:(a['frame'],a['source']['id']));fs=sorted(by[k]);eventframes=sorted(set(a['frame'] for a in aa))
 for a in aa:
  counts['candidate']+=1;f=a['frame'];fam=a['family'];eid=a['source']['id']
  if sum(b['frame']==f for b in aa)>1:counts['simultaneous']+=1;continue
  j=bisect.bisect_left(fs,f)
  if j==len(fs) or fs[j]-f>4:counts['no_anchor']+=1;continue
  anchor=fs[j];prev=max((x for x in eventframes if x<f),default=-1);nxt=min((x for x in eventframes if x>f),default=10**12)
  if prev>=anchor-10:counts['prior_overlap']+=1;continue
  frames=[anchor-10,anchor-5]
  if any((*k,x) not in G for x in frames):counts['no_baseline']+=1;continue
  stop='horizon'
  for x in range(anchor,anchor+51,5):
   if x>=nxt:stop='next_action';break
   if (*k,x) not in G:stop='gap_or_end';break
   frames.append(x)
  if len(frames)<5:counts['short_followup']+=1;continue
  states=[S[(*k,x)] for x in frames];geo=[G[(*k,x)] for x in frames];base=float(np.mean([x[0] for x in geo[:2]]));series=[x[0] for x in geo];peak=max(series[2:]);pi=series.index(peak,2);delta=peak-base
  # recovery after first material excursion (not global peak, to avoid future peak selection); two consecutive samples within baseline + tolerance
  def measure(v,threshold,tol):
   b=sum(v[:2])/2; exc=next((i for i in range(2,len(v)) if v[i]>=b+threshold),None)
   if exc is None:return [b,max(v[2:])-b,None,None,'no_excursion']
   rec=next((i for i in range(exc+1,len(v)-1) if v[i]<=b+tol and v[i+1]<=b+tol),None)
   return [b,max(v[2:])-b,frames[exc],frames[rec] if rec is not None else frames[-1],'recovered' if rec is not None else 'censored']
  # fixed candidate identity AND role across entire observed prefix; typical scenario only
  maps=[{(c[0],c[1]):1-c[4][1] for c in s[6] if c[3][1]==0 and c[4][1] is not None} for s in states];common=set(maps[0]).intersection(*maps[1:]);cs=[max(m[c] for c in common) for m in maps] if common else None
  naive=[s[8][1][1] for s in states]; naive_delta=max(naive[2:])-sum(naive[:2])/2 if all(x is not None for x in naive) else None
  rows.append(dict(game=k[0],chance=k[1],event=eid,family=fam,event_frame=f,anchor=anchor,frames=frames,stop=stop,direct=all(s[4] for s in states),clock=states[2][5],geometry=geo,geo_metric=measure(series,1.,.25),common=[list(x) for x in sorted(common)],conditional=cs,conditional_metric=measure(cs,.15,.05) if cs else None,naive_delta=naive_delta,coverage=[s[8][1][0] for s in states],next_action=None if nxt==10**12 else nxt,first=f==eventframes[0],chance_quality=C[k]['expected_fg_points'] if C[k]['shot_count']==1 and C[k]['missing_shot_quality']==0 else None))
  counts['qualified']+=1

def stats(rr):
 d={'n':len(rr),'direct':sum(r['direct'] for r in rr),'unique_chances':len({(r['game'],r['chance']) for r in rr}),'games':len({r['game'] for r in rr}),'stop':dict(collections.Counter(r['stop'] for r in rr))}
 for key in ['geo_metric','conditional_metric']:
  z=[r[key] for r in rr if r[key] is not None];ct=collections.Counter(x[4] for x in z);dur=[(x[3]-x[2])/25 for x in z if x[4]=='recovered'];d[key]={'n':len(z),'status':dict(ct),'median_peak_delta':statistics.median(x[1] for x in z) if z else None,'median_recovered_seconds':statistics.median(dur) if dur else None}
 d['common_receiver']=sum(any(c[1]=='pass' for c in r['common']) for r in rr);d['coverage_changed']=sum(len(set(r['coverage']))>1 for r in rr)
 both=[r for r in rr if r['conditional_metric'] and r['naive_delta'] is not None];d['naive_vs_fixed_n']=len(both);d['naive_vs_fixed_delta_diff_gt_0.1']=sum(abs(r['naive_delta']-r['conditional_metric'][1])>.1 for r in both)
 return d
summary={'eligibility':dict(counts),'all':stats(rows),'family':{f:stats([r for r in rows if r['family']==f]) for f in sorted({r['family'] for r in rows})},'direct_only':stats([r for r in rows if r['direct']]),'clock':{c:stats([r for r in rows if ('le3' if r['clock']<=3 else '3to5' if r['clock']<=5 else 'gt5')==c]) for c in ['le3','3to5','gt5']}}
# descriptive association in first-action single-shot chances only, not a forecast or causal analysis
q=[r for r in rows if r['first'] and r['chance_quality'] is not None];summary['first_action_single_shot']={s:{'n':len(a),'mean_provider_xfg':float(np.mean([r['chance_quality'] for r in a])) if a else None} for s in ['no_excursion','recovered','censored'] for a in [[r for r in q if r['geo_metric'][4]==s]]}
# Sensitivity: same windows and two-sample confirmation; vary geometry excursion and tolerance.
summary['geometry_sensitivity']={}
for threshold,tol in [(0.5,0.25),(1.,0.25),(1.5,0.25),(1.,0.5)]:
 ct=collections.Counter()
 for r in rows:
  v=[x[0] for x in r['geometry']];b=sum(v[:2])/2;ex=next((i for i in range(2,len(v)) if v[i]>=b+threshold),None)
  if ex is None:ct['no_excursion']+=1;continue
  rec=next((i for i in range(ex+1,len(v)-1) if v[i]<=b+tol and v[i+1]<=b+tol),None)
  ct['recovered' if rec is not None else 'censored']+=1
 summary['geometry_sensitivity'][str(threshold)+'|'+str(tol)]=dict(ct)
summary['geometry_censor_reasons']=dict(collections.Counter(r['stop'] for r in rows if r['geo_metric'][4]=='censored'))
summary['conditional_censor_reasons']=dict(collections.Counter(r['stop'] for r in rows if r['conditional_metric'] and r['conditional_metric'][4]=='censored'))
# Last sampled state before subsequent annotated action; not actual action-start state or causal exploitation.
nextrows=[r for r in rows if r['stop']=='next_action' and r['next_action']-r['frames'][-1]<=5]
summary['next_action_residual']={'n':len(nextrows),'at_least_one_ft_above_baseline':sum(r['geometry'][-1][0]-r['geo_metric'][0]>=1 for r in nextrows),'median_residual_ft':statistics.median(r['geometry'][-1][0]-r['geo_metric'][0] for r in nextrows)}
with (out/'events.jsonl.gz').open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:
 for r in rows:f.write((json.dumps(r,sort_keys=True,separators=(',',':'))+'\n').encode())
(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2))
