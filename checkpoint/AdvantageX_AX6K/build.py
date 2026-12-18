import sys,pathlib,json,gzip,zipfile,collections,itertools
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(exist_ok=True,parents=True)
p=root/'AdvantageX_AX6J'
def load(n):return json.loads((p/n).read_text())
def dump(n,v):(out/n).write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
s=load('summary.json');ev=load('events.json');old=load('triggers.json');r=load('fit_receipts.json')
with gzip.open(p/'score.npy.gz','rb') as f:sc=np.load(f,allow_pickle=False)[1,1].copy()
z=zipfile.ZipFile(base);ch=set()
for g in s['games']:
 for c in json.loads(z.read(f'{g}_dynamic_events.json'))['chances']:
  if c['usable'] and len(c['offPlayerIds'])==5 and len(c['offPlayerIds']+c['defPlayerIds'])==10 and len(set(c['offPlayerIds']+c['defPlayerIds']))==10 and c['endFrame']>c['startFrame']:ch.add(c['id'])
# AX6J canonical alias check
import csv,io
alias={int(a['player_id']):int(a['canonical_player_id']) for a in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))};can=lambda p:alias.get(p,p)
ch=set()
for g in s['games']:
 for c in json.loads(z.read(f'{g}_dynamic_events.json'))['chances']:
  if c.get('usable') and len(c['offPlayerIds'])==5 and len(c['offPlayerIds']+c['defPlayerIds'])==10 and len(set(map(can,c['offPlayerIds']+c['defPlayerIds'])))==10 and c['endFrame']>c['startFrame']:ch.add(c['id'])
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f:rows=[a for l in f if (a:=json.loads(l))[1] in ch]
rows.sort(key=lambda a:tuple(a[:3]));N=len(rows);assert N==s['population'];P=20
ts,ss=np.array([(i,j) for i in range(5) for j in range(5) if i!=j]).T
gs=np.array([a[0] for a in rows]);fr=np.array([a[2] for a in rows]);cs=np.array([a[1] for a in rows]);ids=np.array([a[4] for a in rows]);direct=np.array([a[7] for a in rows]);sc=sc.reshape(3,N,P)
valid=np.r_[False,(cs[1:]==cs[:-1])&(gs[1:]==gs[:-1])&(fr[1:]-fr[:-1]==5)&(ids[1:]==ids[:-1]).all(1)];seg=np.cumsum(~valid);F=s['family_order'];chron=s['chron'][3:]
assert all(np.isfinite(sc[:,gs==g]).all() for g in chron)
threshold={(q['game'],q['family']):q['threshold'] for q in r if q['mode']=='forward' and q['model']=='causal'}
# geometric assignment margin independent of provider event identity.
xy=np.array([a[5] for a in rows]);dist=np.linalg.norm(xy[:,:5,None]-xy[:,None,5:],axis=-1);perms=np.array(list(itertools.permutations(range(5))));cost=dist[:,np.arange(5)[None,:],perms].sum(2);ix=np.argsort(cost,axis=1,kind='stable')[:,:2];assign=perms[ix[:,0]];margin=np.take_along_axis(cost,ix,axis=1);margin=margin[:,1]-margin[:,0];del xy,dist,cost,ix
configs=[dict(name='baseline',kind='repeat',mult=1,low=.65)]
for kind in ['first','confirm','peak']:
 for mult in [.75,1,1.5,2,3,4]:
  configs.append(dict(name=f'{kind}_{mult}_0.65',kind=kind,mult=mult,low=.65))
 for mult in [1,2]:
  for low in [.4,.85]:configs.append(dict(name=f'{kind}_{mult}_{low}',kind=kind,mult=mult,low=low))
for mult in [.75,1.5,2,3,4]:configs.append(dict(name=f'repeat_{mult}',kind='repeat',mult=mult,low=.65))
# Threshold in odds space; scores not calibrated probabilities.
def adjust(t,m):return t*m/(1-t+t*m)
def detect(g,fi,cfg):
 v=sc[fi];t=adjust(threshold[g,F[fi]],cfg['mult']);lo=adjust(t,cfg['low']);pred=[]
 loix=np.flatnonzero(gs==g);a0,b0=loix[0],loix[-1]+1
 for j in range(P):
  a=v[:,j];hits=np.flatnonzero(a[a0:b0]>=lo)+a0
  if not len(hits):continue
  cuts=np.r_[0,np.flatnonzero((np.diff(hits)!=1)|(seg[hits[1:]]!=seg[hits[:-1]]))+1,len(hits)]
  last_seg=-1;last=-100000
  for l,h in zip(cuts[:-1],cuts[1:]):
   q=hits[l:h];high=q[a[q]>=t]
   if not len(high):continue
   kind=cfg['kind']
   if kind=='repeat':
    emits=[]
    for i in high:
     if seg[i]!=last_seg or fr[i]-last>25:emits.append((i,i));last_seg=seg[i];last=fr[i]
   elif kind=='first':emits=[(high[0],high[0])]
   elif kind=='confirm':
    k=np.flatnonzero(np.diff(high)==1);emits=[(high[k[0]+1],high[k[0]])] if len(k) else []
   else:
    i=high[0];emits=[]
    for k in range(1,4):
     if i+k>=b0 or seg[i+k]!=seg[i]:break
     if a[i+k]<a[i+k-1] or k==3:emits=[(i+k,i)];break
   for i,start in emits:
    pred.append(dict(game=g,chance=str(cs[i]),frame=int(fr[i]),target=int(ids[i,ts[j]]),screener=int(ids[i,ss[j]]),family=F[fi],row=int(i),pair=j,score=float(a[i]),onset=int(fr[start]),episode_start=int(fr[q[0]]),episode_end=int(fr[q[-1]]),episode_samples=len(q),direct=bool(direct[i]),assignment_margin=float(margin[i]),assigned_target_defender=int(ids[i,5+assign[i,ts[j]]])))
 return sorted(pred,key=lambda q:(q['row'],q['pair']))
def key(q):return (q['chance'],q['family'],q['target'],q['screener'])
def match(p,e,tol):
 by=collections.defaultdict(list)
 for j,q in enumerate(e):by[key(q)].append(j)
 edges=sorted((abs(q['frame']-e[j]['frame']),i,j) for i,q in enumerate(p) for j in by[key(q)] if abs(q['frame']-e[j]['frame'])<=tol)
 aa=set();bb=set();pairs=[]
 for d,i,j in edges:
  if i not in aa and j not in bb:aa.add(i);bb.add(j);pairs.append((i,j))
 return pairs
def f1(tp,p,e):return 2*tp/(p+e) if p+e else 0.
def evaluate(p,e):
 o=dict(pred=len(p),events=len(e),observable25=sum(q['observable25'] for q in e),observable10=sum(q['observable10'] for q in e))
 for tol in [5,10,25]:
  pairs=match(p,e,tol);tp=len(pairs);d=[p[i]['frame']-e[j]['frame'] for i,j in pairs]
  o.update({f'tp{tol}':tp,f'f1_{tol}':f1(tp,len(p),len(e)),f'precision{tol}':tp/len(p) if p else 0.,f'recall{tol}':tp/len(e) if e else 0.,f'delay_frames{tol}':d})
 return o
metrics=[];chosen=[];saved={v:[] for v in ['baseline','first','confirm','peak','selected']};configs_by={q['name']:q for q in configs};family_events={(g,f):[v for v in ev if v['game']==g and v['family']==f] for g in chron for f in F}
for gi,g in enumerate(chron):
 for fi,f in enumerate(F):
  e=family_events[g,f];oldp=[q for q in old if q['mode']=='forward' and q['model']=='causal' and q['game']==g and q['family']==f]
  # prior-only selection: pooled counts from earlier scored games. No access current metrics.
  def rank(name):
   m=[q for q in metrics if q['family']==f and q['config']==name and q['game'] in chron[:gi]]
   tp=sum(q['tp10'] for q in m);p=sum(q['pred'] for q in m);e=sum(q['events'] for q in m)
   return (f1(tp,p,e),f1(sum(q['tp25'] for q in m),p,e),tp/p if p else 0.)
  pick=max(configs,key=lambda c:rank(c['name'])) if gi else configs[0]
  chosen.append(dict(game=g,family=f,config=pick['name'],training_games=chron[:gi],objective=list(rank(pick['name'])) if gi else None))
  for cfg in configs:
   pp=detect(g,fi,cfg);m=evaluate(pp,e);metrics.append(dict(game=g,family=f,config=cfg['name'],**{k:v for k,v in m.items() if not k.startswith('delay_')}))
   if cfg['name']=='baseline':
    assert [(q['row'],q['pair'],q['score']) for q in pp]==[(q['row'],q['pair'],q['score']) for q in oldp]
   for group,name in [('baseline','baseline'),('first','first_1_0.65'),('confirm','confirm_1_0.65'),('peak','peak_1_0.65'),('selected',pick['name'])]:
    if cfg['name']==name:saved[group].extend(pp)
 print(g,'complete',flush=True)
dump('grid.json',configs);dump('grid_metrics.json',metrics);dump('selection.json',chosen);dump('triggers.json',saved)
# Exact paired event co-occurrence: distinct pair, same chance, family can differ.
def clusters(es,lo,hi):
 by=collections.defaultdict(list)
 for i,q in enumerate(es):by[q['chance']].append(i)
 return [(i,j) for js in by.values() for i,j in itertools.combinations(js,2) if (es[i]['target'],es[i]['screener'])!=(es[j]['target'],es[j]['screener']) and lo<=abs(es[i]['frame']-es[j]['frame'])<=hi]
summary=[]
for mode,games in [('forward',chron),('tuned_only',chron[1:])]:
 e=[q for q in ev if q['game'] in games];gmask=np.isin(gs,games);minutes=gmask.sum()*.2/60;chance_count=len(set(cs[gmask]))
 for group,pred in saved.items():
  pp=[q for q in pred if q['game'] in games]
  for f in F+['all']:
   a=[q for q in pp if f=='all' or q['family']==f];b=[q for q in e if f=='all' or q['family']==f];m=evaluate(a,b);ds=m.pop('delay_frames25');d10=m.pop('delay_frames10');m.pop('delay_frames5')
   pairs=match(a,b,25);ma={i:j for i,j in pairs}
   direct_count=sum(q['direct'] for q in a);qualified_count=sum(q['assignment_margin']>=2 for q in a)
   m.update(mode=mode,model=group,family=f,chances=chance_count,minutes=minutes,unmatched_per100chances=(len(a)-len(pairs))/chance_count*100,unmatched_perminute=(len(a)-len(pairs))/minutes,median_signed25=float(np.median(ds)) if ds else None,median_abs25=float(np.median(np.abs(ds))) if ds else None,mean_signed25=float(np.mean(ds)) if ds else None,median_abs10=float(np.median(np.abs(d10))) if d10 else None,direct_pred=direct_count,direct_tp25=sum(a[i]['direct'] for i in ma),qualified_pred=qualified_count,qualified_tp25=sum(a[i]['assignment_margin']>=2 for i in ma),observable_recall25=len(pairs)/m['observable25'] if m['observable25'] else 0.)
   if f=='all':
    for name,lo,hi in [('concurrent',0,25),('sequential',26,75)]:
     pc=clusters(a,lo,hi);ec=clusters(b,lo,hi);sour=set(ec);joint=[(i,j) for i,j in pc if i in ma and j in ma and tuple(sorted((ma[i],ma[j]))) in sour]
     m[name]=dict(pred=len(pc),source=len(ec),observable=sum(b[i]['observable25'] and b[j]['observable25'] for i,j in ec),matched=len(joint),weak_precision=len(joint)/len(pc) if pc else 0.,recall=len(joint)/len(ec) if ec else 0.,offball_matched=sum(a[i]['family']==F[0] or a[j]['family']==F[0] for i,j in joint))
   summary.append(m)
dump('summary.json',dict(population=N,forward_games=chron,config_count=len(configs),grid_rows=len(metrics),metrics=summary,previous_labels_same_pair_close=sum(1 for i,a in enumerate(ev) for b in ev[i+1:] if key(a)==key(b) and abs(a['frame']-b['frame'])<=25),scope='weak point agreement only; no valuation model changed'))
print('done',len(metrics),flush=True)
