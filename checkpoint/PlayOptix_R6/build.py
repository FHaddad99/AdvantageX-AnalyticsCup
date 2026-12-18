import json, pathlib, zipfile, sys, math, collections
root=pathlib.Path(sys.argv[1]); base=pathlib.Path(sys.argv[2]); out=pathlib.Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
def rows(p): return [json.loads(l) for l in (root/p).read_text().splitlines()]
def idx(p): return {r['chance']:r for r in rows(p)}
def info(p): return json.loads((root/p).read_text())
classes=info('PlayOptix_R4G/summary.json')['classes']; covers=info('PlayOptix_R4E/summary.json')['classes']; assert classes==info('PlayOptix_R4I/summary.json')['classes']
g=idx('PlayOptix_R4G/predictions.jsonl'); i=idx('PlayOptix_R4I/predictions.jsonl'); h=idx('PlayOptix_R4H/predictions.jsonl'); d=idx('PlayOptix_R3/decisions.jsonl'); s=idx('PlayOptix_R5/sequence_rows.jsonl'); f={r['chance']:r for r in rows('PlayOptix_R4F/predictions.jsonl') if r['model']=='adaptive'}; candidates=idx('PlayOptix_R4F/candidates.jsonl'); assert set(g)==set(i)==set(h)==set(f)==set(candidates)
actions={r['source']['id']:r for r in rows('PlayOptix_R1/actions.jsonl') if r['family']=='picks'}; cov=collections.defaultdict(list)
for r in rows('PlayOptix_R4E/predictions.jsonl'):
 if r['model']!='adaptive':continue
 a=actions[r['id']]; assert a['chance']==r['chance'] and a['game']==r['game']; cov[r['chance']].append(dict(id=r['id'],frame=a['frame'],roles=a['roles'],p=r['p'],actual=r['y']))
meta={}
with zipfile.ZipFile(base) as z:
 for game in sorted({r['game'] for r in g.values()}):
  m=json.loads(z.read(f'{game}_game_data.json'));meta[game]={'date':m['date'],'teams':{t['teamId']:t['teamName'] for t in [m['homeTeam'],m['awayTeam']]},'players':{p['playerId']:p['firstName']+' '+p['lastName'] for t in [m['homeTeam'],m['awayTeam']] for p in t['players']}}
data=[]; stats=collections.Counter()
for k,r in sorted(g.items(),key=lambda kv:(kv[1]['game'],d[kv[0]]['frame'])):
 st=d[k]; cr=candidates[k]; ir=i[k]['horizons']['4']; hr=h[k]['horizons']['4']; assert r['game']==st['game']==cr['game']==i[k]['game']==f[k]['game'];assert cr['carrier'] in map(int,st['off']); assert set(cr['screeners'])==set(map(int,st['off']))-{cr['carrier']}; assert len(f[k]['p'])==5 and abs(sum(f[k]['p'])-1)<1e-8 and abs(sum(r['p'])-1)<1e-8
 opts=[]
 for j,name in enumerate(classes):
  if name in ('none','simultaneous'):continue
  supported=r['p'][j]>=.1 and r['counts'][j]>=30; assert supported==ir['supported'][j]
  opts.append(dict(name=name,p=r['p'][j],n=r['counts'][j],supported=supported,q=ir['q'][3][0][j],additive=ir['q'][0][0][j]))
 opts.sort(key=lambda x:(not x['supported'],-x['q'],x['name'])); good=[x for x in opts if x['supported']]; stats['states']+=1;stats['rankable']+=len(good)>=2;stats['zero_support']+=not good;stats['single_support']+=len(good)==1;stats['coverage_states']+=bool(cov[k]);stats['coverage_events']+=len(cov[k]);stats['additive_stable']+=bool(hr['stable'])
 if len(good)>=2:stats['top_'+good[0]['name']]+=1
 p=f[k]['p']; den=sum(p[1:]);partners=[dict(id=pid,p=p[j+1],conditional=p[j+1]/den if den else None,distance=cr['distances'][j]) for j,pid in enumerate(cr['screeners'])];partners.sort(key=lambda x:-x['p'])
 data.append(dict(chance=k,game=st['game'],period=st['period'],frame=st['frame'],clock=st['game_clock'],shotclock=st['shot_clock'],off_team=st['off_team'],def_team=st['def_team'],off=st['off'],defense=st['defense'],ball=st['ball'],carrier=cr['carrier'],options=opts,partners=partners,other=p[0],observed=r['label'],target=cr['targets']['4'],residual={name:r['p'][classes.index(name)] for name in ('none','simultaneous')},coverage=sorted(cov[k],key=lambda x:x['frame']),prior=s[k]['a'] if k in s else None,additive_stability={'top':hr['top'],'stable':hr['stable'],'interval':hr['interval']}))
payload={'meta':meta,'states':data,'coverage_classes':covers,'summary':dict(stats)}
(out/'dashboard_data.json').write_text(json.dumps(payload,sort_keys=True,separators=(',',':'))+'\n');(out/'summary.json').write_text(json.dumps(dict(stats),sort_keys=True,indent=2)+'\n')
html=(pathlib.Path(__file__).parent/'template.html').read_text();(out/'PlayOptix.html').write_text(html.replace('/*__DATA__*/',json.dumps(payload,separators=(',',':')).replace('</','<\\/')));print(json.dumps(dict(stats),indent=2))
