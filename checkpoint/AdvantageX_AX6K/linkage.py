"""Retrospective linkage diagnostic, kept separate from recognition/valuation."""
import sys,pathlib,json,gzip,zipfile,io,csv,itertools,collections
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:]);p=root/'AdvantageX_AX6J'
load=lambda p,n:json.loads((p/n).read_text())
s=load(p,'summary.json');events=load(p,'events.json');pred=load(out,'triggers.json');games=s['chron'][3:];F=s['family_order']
z=zipfile.ZipFile(base);alias={int(q['player_id']):int(q['canonical_player_id']) for q in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))};can=lambda x:alias.get(x,x);ch=set();source={}
for g in s['games']:
 e=json.loads(z.read(f'{g}_dynamic_events.json'))
 for c in e['chances']:
  if c.get('usable') and len(c['offPlayerIds'])==5 and len(c['offPlayerIds']+c['defPlayerIds'])==10 and len(set(map(can,c['offPlayerIds']+c['defPlayerIds'])))==10 and c['endFrame']>c['startFrame']:ch.add(c['id'])
 for f in F:
  for q in e[f]:source[q['id']]=q
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f:rows=[q for l in f if (q:=json.loads(l))[1] in ch]
rows.sort(key=lambda q:tuple(q[:3]));N=len(rows);ids=np.array([r[4] for r in rows]);fr=np.array([r[2] for r in rows]);cs=np.array([r[1] for r in rows]);direct=np.array([r[7] for r in rows]);xy=np.array([r[5] for r in rows]);D=np.linalg.norm(xy[:,:5,None]-xy[:,None,5:],axis=-1);perms=np.array(list(itertools.permutations(range(5))));cost=D[:,np.arange(5)[None,:],perms].sum(2);idx=np.argsort(cost,axis=1,kind='stable')[:,:2];A=perms[idx[:,0]];m=np.take_along_axis(cost,idx,axis=1);m=m[:,1]-m[:,0];del cost,idx
seg=np.cumsum(np.r_[True,(cs[1:]!=cs[:-1])|(fr[1:]-fr[:-1]!=5)|(ids[1:]!=ids[:-1]).any(1)])
by=collections.defaultdict(list)
for i,c in enumerate(cs):by[c].append(i)
fields=[('cutterDefId','screenerDefId','cutterDefType','screenerDefType'),('ballhandlerDefId','screenerDefId','bhrDefType','scrDefType'),('receiverDefId','setterDefId','receiverDefType','setterDefType')]
def key(q):return q['chance'],q['family'],q['target'],q['screener']
def match(pp,ee):
 b=collections.defaultdict(list)
 for j,q in enumerate(ee):b[key(q)].append(j)
 aa=set();bb=set();out=[]
 for d,i,j in sorted((abs(q['frame']-ee[j]['frame']),i,j) for i,q in enumerate(pp) for j in b[key(q)] if abs(q['frame']-ee[j]['frame'])<=25):
  if i not in aa and j not in bb:aa.add(i);bb.add(j);out.append((i,j))
 return out
def geom(ev,i):
 t=int(np.flatnonzero(ids[i,:5]==ev['target'])[0]);u=int(np.flatnonzero(ids[i,:5]==ev['screener'])[0]);a,b=A[i,t],A[i,u]
 v=source[ev['id']];f=fields[F.index(ev['family'])];ta,sb=can(v.get(f[0])),can(v.get(f[1]));types=[v.get(f[2]),v.get(f[3])]
 pre=i-2;post=i+2
 support=pre>=0 and post<N and seg[pre]==seg[i]==seg[post]
 # ±0.4 seconds, same segment, qualified endpoints, only geometry; not exact actual switch.
 qual=support and min(m[pre],m[post])>=2 and max(D[pre,t,A[pre,t]],D[pre,u,A[pre,u]],D[post,t,A[post,t]],D[post,u,A[post,u]])<=12
 changed=bool(A[pre,t]!=A[post,t]) if qual else None
 exchanged=bool(A[pre,t]==A[post,u] and A[pre,u]==A[post,t]) if qual else None
 return dict(event=ev['id'],family=ev['family'],frame=int(fr[i]),point=ev['frame'],row=int(i),direct=bool(direct[i]),margin=float(m[i]),target_match=bool(ids[i,5+a]==ta),screener_match=bool(ids[i,5+b]==sb),target_qualified=bool(m[i]>=2 and D[i,t,a]<=12),both_qualified=bool(m[i]>=2 and max(D[i,t,a],D[i,u,b])<=12),provider_switch=any(str(x).lower()=='switch' for x in types),provider_scheme=types,endpoint_qualified=bool(qual),target_change=changed,exchange=exchanged)
ee=[q for q in events if q['game'] in games];outrows={'source_point':[],'baseline_emit':[],'selected_emit':[]}
for ev in ee:
 cand=[i for i in by[ev['chance']] if abs(fr[i]-ev['frame'])<=10 and ev['target'] in ids[i,:5] and ev['screener'] in ids[i,:5]]
 if cand:outrows['source_point'].append(geom(ev,min(cand,key=lambda i:(abs(fr[i]-ev['frame']),fr[i]))))
for name in ['baseline','selected']:
 pp=pred[name]
 for i,j in match(pp,ee):
  v=geom(ee[j],pp[i]['row']);assert pp[i]['assigned_target_defender']==int(ids[v['row'],5+A[v['row'],np.flatnonzero(ids[v['row'],:5]==ee[j]['target'])[0]]]);outrows[name+'_emit'].append(v)
stats=[]
for group,rs in outrows.items():
 for f in F+['all']:
  a=[r for r in rs if f=='all' or r['family']==f];q=[r for r in a if r['target_qualified']];b=[r for r in a if r['both_qualified']];qep=[r for r in a if r['endpoint_qualified']];sw=[r for r in qep if r['provider_switch']];ns=[r for r in qep if not r['provider_switch']]
  stats.append(dict(group=group,family=f,events=len(a),target_matches=sum(r['target_match'] for r in a),both_matches=sum(r['target_match'] and r['screener_match'] for r in a),target_qualified=len(q),qualified_target_matches=sum(r['target_match'] for r in q),both_qualified=len(b),qualified_both_matches=sum(r['target_match'] and r['screener_match'] for r in b),endpoint_qualified=len(qep),provider_switch=len(sw),other_scheme=len(ns),switch_target_changes=sum(r['target_change'] for r in sw),other_target_changes=sum(r['target_change'] for r in ns),switch_exchange=sum(r['exchange'] for r in sw),other_exchange=sum(r['exchange'] for r in ns)))
for n,x in [('linkage_rows.json',outrows),('linkage_summary.json',dict(stats=stats,scope='Retrospective source annotation agreement at nearest source point and matched emissions; no independent truth. Endpoint margin >=2 feet and both linked distances <=12 feet. Changes between +/-0.4s are geometry proxies, not true defensive switches, and not used in recognition or valuation.'))]:
 (out/n).write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
print('linkage',stats,flush=True)
