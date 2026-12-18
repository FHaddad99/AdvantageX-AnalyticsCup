import json,sys,pathlib,collections,statistics
r1,out=map(pathlib.Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
read=lambda n:[json.loads(x) for x in (r1/n).open()]
ch=read('chances.jsonl'); acts=read('actions.jsonl'); groups=collections.defaultdict(list)
for a in acts:
 if a['eligible_context']:groups[(a['game'],a['chance'])].append(a)
rows=[]; counts=collections.Counter(); prefixes=collections.Counter(); regions=collections.Counter(); pairs=collections.Counter()
for c in ch:
 if not c['eligible_initial']:continue
 aa=sorted(groups[c['game'],c['chance']],key=lambda a:(a['frame'],a['source']['id']))
 a=aa[0]; family=a['family']; region=a['location_type'] or a['region'] or 'unknown'; label=family+'|'+region
 counts[label]+=1
 # Full sequences are retrospective; equal-frame order is not assumed.
 blocks=[]
 for x in aa:
  if not blocks or blocks[-1][0]!=x['frame']:blocks.append((x['frame'],[]))
  blocks[-1][1].append(x['family'])
 prefix='>'.join('+'.join(sorted(b)) for _,b in blocks[:2]);prefixes[prefix]+=1
 rel=None
 if len(blocks)>=2 and len(blocks[0][1])==len(blocks[1][1])==1 and aa[0]['family']==aa[1]['family']=='picks':
  x,y=aa[:2]; rel=('same_handler' if x['roles']['ballhandlerId']==y['roles']['ballhandlerId'] else 'different_handler')+'|'+('same_screener' if x['roles']['screenerId']==y['roles']['screenerId'] else 'different_screener');pairs[rel]+=1
 rows.append(dict(game=c['game'],chance=c['chance'],possession=c['possession'],decision_frame=a['frame'],family=family,configuration=label,roles=a['roles'],location=a['source'].get('location'),shot_clock=a['source'].get('shotClock'),off_lineup=c['off_lineup'],def_lineup=c['def_lineup'],prefix=prefix,sequence_blocks=blocks,pick_pair_relation=rel,expected_fg_points=c['expected_fg_points'],actual_points=c['actual_points'],coverage_observed=a['coverage']))
with (out/'configurations.jsonl').open('w') as f:
 for r in rows:f.write(json.dumps(r)+'\n')
summary=dict(n=len(rows),configurations=len(counts),configuration_counts=counts.most_common(),prefixes=len(prefixes),prefix_counts=prefixes.most_common(),pick_pair_relations=pairs,configuration_support=[dict(label=k,n=v,games=len({r['game'] for r in rows if r['configuration']==k})) for k,v in counts.most_common()])
(out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
