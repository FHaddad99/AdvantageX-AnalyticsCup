import pathlib,sys,json,subprocess,tempfile,collections as C, numpy as np
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
base,root,out=map(pathlib.Path,sys.argv[1:]);out.mkdir(parents=True,exist_ok=True)
read=lambda p:[json.loads(l) for l in p.open()]
ch={(r['game'],r['chance']):r for r in read(root/'PlayOptix_R1/chances.jsonl')}
acts=[a for a in read(root/'PlayOptix_R1/actions.jsonl') if a['family']=='picks' and a['eligible_context'] and ch[a['game'],a['chance']]['usable'] and ch[a['game'],a['chance']]['valid_lineup_interval']]
with tempfile.TemporaryDirectory() as t:
 t=pathlib.Path(t);(t/'configurations.jsonl').write_text(''.join(json.dumps(dict(game=a['game'],chance=a['chance'],decision_frame=a['frame'],family='picks',configuration=a['source']['id'],roles=a['roles']))+'\n' for a in acts));subprocess.run([sys.executable,str(root/'PlayOptix_R2B/build.py'),str(base),str(root/'PlayOptix_R1'),str(t),str(t)],check=True,stdout=subprocess.DEVNULL);sp=read(t/'spatial.jsonl')
# Reuse R4D design implementation, replacing only snapshot input. No tuning on this experiment.
code=(root/'PlayOptix_R4D/build.py').read_text().split('one=np.eye(K)[y];pred=[]')[0];code=code.replace("read(root/'PlayOptix_R2B/spatial.jsonl')","sp").replace("idx={(a['game'],a['chance'],a['frame']):a for a in acts}","idx={(a['game'],a['chance'],a['frame']):a for a in acts}")
old=sys.argv;sys.argv=['build',str(root),str(out)];exec(code,globals());sys.argv=old
# chance scoring target, repeated within chance; explicitly not action-specific causal reward.
T=np.array([np.nan if r['fg'] is None else r['fg'] for r in rows]);pred=[]
for h in games:
 tr=g!=h;te=g==h;valid=tr&np.isfinite(T);mu=T[valid].mean();prior=(np.bincount(y[tr],minlength=K)+1)/(tr.sum()+K);rates=np.array([(T[valid&(y==k)].sum()+20*mu)/((valid&(y==k)).sum()+20) for k in range(K)])
 for name,Z in [('geometry',X),('adaptive',design([h]))]:
  p=fit(tr,te,Z,.01);sc=StandardScaler().fit(Z[tr]);U=sc.transform(Z);direct=Ridge(alpha=1000).fit(U[valid],T[valid]).predict(U[te]);model=Ridge(alpha=1000).fit(np.column_stack([U[valid],np.eye(K)[y[valid]]]),T[valid]);q=sum(p[:,k]*model.predict(np.column_stack([U[te],np.tile(np.eye(K)[k],(te.sum(),1))])) for k in range(K))
  for i,pp,dd,qq in zip(np.flatnonzero(te),p,direct,q):pred.append(dict(game=int(h),id=rows[i]['id'],chance=rows[i]['chance'],model=name,y=int(y[i]),p=pp.tolist(),prior=prior.tolist(),target=rows[i]['fg'],mean=float(mu),direct=float(dd),conditional=float(qq),coverage_only=float(pp@rates)))
summary={'source_picks':len(acts),'snapshot_status':dict(C.Counter(r['snapshots']['pre_action']['status'] for r in sp)),'n':len(rows),'unique_chances':len(set((r['game'],r['chance']) for r in rows)),'target_n':int(np.isfinite(T).sum()),'classes':classes,'counts':np.bincount(y,minlength=K).tolist(),'models':{}}
for name in ['geometry','adaptive']:
 p=[r for r in pred if r['model']==name];q=[r for r in p if r['target'] is not None];b=lambda k:float(np.mean([np.sum((np.array(r[k])-np.eye(K)[r['y']])**2) for r in p]));summary['models'][name]={'coverage_brier':b('p'),'baseline_brier':b('prior'),**{k+'_rmse':float(np.sqrt(np.mean([(r[k]-r['target'])**2 for r in q]))) for k in ['mean','direct','coverage_only','conditional']}}
# Common frontcourt anchor, no requirement for later pick. Candidate handler not inferred here.
anchors=[r for r in read(root/'PlayOptix_R3/decisions.jsonl') if r['status']=='ok'];summary['anchors']={'n':len(anchors),'pick_within_4s':sum(any(a['game']==r['game'] and a['chance']==r['chance'] and r['frame']<a['frame']<=r['frame']+100 for a in acts) for r in anchors)}
(out/'predictions.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in pred));(out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');print(json.dumps(summary,indent=2))
# Short-horizon scoring diagnostic and separately provisional aggregate sensitivity.
import zipfile,csv,math
z=zipfile.ZipFile(base);aliases={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(z.read('player_id_aliases.csv').decode().splitlines())};canon=lambda p:aliases.get(p,p)
shotmap=C.defaultdict(list);touchmap=C.defaultdict(list)
for game in games:
 ev=json.loads(z.read(f'{game}_dynamic_events.json'))
 for s in ev['shots']:shotmap[game,s['chanceId']].append(s)
 for t in ev['touches']:touchmap[game,t['chanceId']].append(t)
aidx={(a['game'],a['source']['id']):a for a in acts};short=[]
for r in rows:
 a=aidx[r['game'],r['id']];c=ch[r['game'],r['chance']];ss=[s for s in shotmap[r['game'],r['chance']] if s['offTeamId']==c['off_team'] and a['frame']<=s['startFrame']<=a['frame']+100 and (not s['fouled'] or s['outcome'])];short.append(None if any(s.get('shotQuality') is None for s in ss) else sum(s['shotQuality']/100*(3 if s['three'] else 2) for s in ss))
res={(r['player'],r['team'],r['table']):r['candidate_residual'] for r in json.loads((root/'PlayOptix_R3B/candidate_residuals.json').read_text())};agg=[]
for r in rows:
 c=ch[r['game'],r['chance']];v=[]
 for j,p in enumerate(r['roles'][:2]):
  for table,fields in [('shots',['two_attempts','three_attempts','two_mades','three_mades']),('drives',['total_drives','blowby_count']),('picks',['handler_total_picks','screener_total_picks'])]:
   q=res.get((p,c['off_team'],table),{});v.extend(math.log1p(max(0,q.get(f,0))) for f in fields);v.append(int(not q))
 agg.append(v)
S=np.array([np.nan if v is None else v for v in short]);spred=[]
for h in games:
 tr=g!=h;te=g==h;valid=tr&np.isfinite(S);mu=S[valid].mean();Z=design([h]);rates=np.array([(S[valid&(y==k)].sum()+20*mu)/((valid&(y==k)).sum()+20) for k in range(K)])
 for name,F in [('geometry',X),('adaptive',Z),('aggregate_provisional',np.column_stack([Z,agg]))]:
  p=fit(tr,te,F,.01);sc=StandardScaler().fit(F[tr]);U=sc.transform(F);direct=Ridge(alpha=1000).fit(U[valid],S[valid]).predict(U[te]);model=Ridge(alpha=1000).fit(np.column_stack([U[valid],np.eye(K)[y[valid]]]),S[valid]);q=sum(p[:,k]*model.predict(np.column_stack([U[te],np.tile(np.eye(K)[k],(te.sum(),1))])) for k in range(K))
  for i,pp,dd,qq in zip(np.flatnonzero(te),p,direct,q):spred.append(dict(game=int(h),id=rows[i]['id'],chance=rows[i]['chance'],model=name,y=int(y[i]),p=pp.tolist(),target=short[i],mean=float(mu),direct=float(dd),conditional=float(qq),coverage_only=float(pp@rates)))
anchorrows=[]
for r in anchors:
 c=ch[r['game'],r['chance']];f=r['frame'];carriers={canon(t['playerId']) for t in touchmap[r['game'],r['chance']] if t['offTeamId']==c['off_team'] and t['startFrame']<=f<t['endFrame'] and str(canon(t['playerId'])) in r['off']};future=[a for a in acts if a['game']==r['game'] and a['chance']==r['chance'] and f<a['frame']<=f+100];carrier=next(iter(carriers)) if len(carriers)==1 else None;candidate=[int(p) for p in sorted(r['off']) if int(p)!=carrier] if carrier is not None else [];observed=min(future,key=lambda a:a['frame']) if future else None
 anchorrows.append(dict(game=r['game'],chance=r['chance'],frame=f,carrier=carrier,candidate_screeners=candidate,pick_within_4s=bool(future),handler_match=bool(observed and carrier is not None and observed['roles']['ballhandlerId']==carrier),observed_screener_in_candidates=bool(observed and observed['roles']['screenerId'] in candidate)))
extra={'horizon_frames':100,'target_n':int(np.isfinite(S).sum()),'positive_target_n':int(np.sum(S>0)),'target_mean':float(np.nanmean(S)),'models':{},'anchor_support':{'n':len(anchorrows),'unique_touch_carrier':sum(r['carrier'] is not None for r in anchorrows),'candidate_pairs':sum(len(r['candidate_screeners']) for r in anchorrows),'pick_4s':sum(r['pick_within_4s'] for r in anchorrows),'carrier_and_pick_4s':sum(r['carrier'] is not None and r['pick_within_4s'] for r in anchorrows),'handler_match':sum(r['handler_match'] for r in anchorrows)}}
for name in ['geometry','adaptive','aggregate_provisional']:
 p=[r for r in spred if r['model']==name];q=[r for r in p if r['target'] is not None];extra['models'][name]={'coverage_brier':float(np.mean([np.sum((np.array(r['p'])-np.eye(K)[r['y']])**2) for r in p])),**{k+'_rmse':float(np.sqrt(np.mean([(r[k]-r['target'])**2 for r in q]))) for k in ['mean','direct','coverage_only','conditional']}}
for name,data in [('short_predictions',spred),('anchor_candidates',anchorrows)]: (out/(name+'.jsonl')).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in data))
(out/'extensions.json').write_text(json.dumps(extra,indent=2,sort_keys=True)+'\n');print(json.dumps(extra,indent=2))
