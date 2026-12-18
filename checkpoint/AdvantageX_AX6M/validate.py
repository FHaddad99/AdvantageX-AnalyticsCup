"""Independent AX6M acceptance checks from saved outputs, AX5B rows, AX3C states, AX6F outputs and the immutable source."""
import sys,pathlib,json,gzip,zipfile,csv,io,collections
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:])
def arr(p):
 with gzip.open(p,'rb') as f:return np.load(f,allow_pickle=False)
with gzip.open(root/'AdvantageX_AX5B/rows.jsonl.gz','rt') as f:rows=[json.loads(l) for l in f]
N=len(rows);gs=np.array([r['game'] for r in rows]);y=np.array([r['y'] for r in rows]);clock=np.array([r['context'][0] for r in rows])
u,inv,cnt=np.unique([r['chance'] for r in rows],return_inverse=True,return_counts=True);cw=1/cnt[inv]
labels=arr(root/'AdvantageX_AX6F/labels.npy.gz').astype(int);maxq=np.array([3.,2.,2.]);types=['no_shot','three','rim','other_two']
S=json.loads((out/'summary.json').read_text());P=arr(out/'predictions.npy.gz')
F=json.loads((root/'AdvantageX_AX6F/summary.json').read_text());FP=arr(root/'AdvantageX_AX6F/predictions.npy.gz')
pool=lambda k,m:P[:,S['prediction_layout'][k][m]];acc={}
fs=np.isfinite(pool('forward','HLG')[:,0]);assert int(fs.sum())==S['forward_n']==38330
for k in ['held','forward']:
 assert np.allclose(pool(k,'HLG'),FP[:,F['prediction_layout'][k]['hurdle_local_geometry']],atol=1e-10,rtol=0,equal_nan=True)
acc['ax6f_parity']='HLG equal to AX6F hurdle_local_geometry within 1e-10 (held and forward)'
reg=np.select([clock<=5,clock<=10,clock<=16],[0,1,2],3);worst=0.;psum=0.
for k in ['held','forward']:
 sel=np.ones(N,bool) if k=='held' else fs
 for m in S['models']:
  a=pool(k,m);p=a[sel,:4];q=a[sel,4:];assert np.all(np.isnan(a[~sel])) and np.all(p>=0) and np.all((q>=0)&(q<=maxq))
  psum=max(psum,float(np.max(abs(p.sum(1)-1))))
  v=(p[:,1:]*q).sum(1);l=labels[sel];e=(v-y[sel])**2;ll=-np.log(np.maximum(p[np.arange(len(l)),l],1e-15));r=S['results'][k][m]
  for key,val in [('rmse',np.sqrt(e.mean())),('chance_rmse',np.sqrt(np.average(e,weights=cw[sel]))),('logloss',ll.mean()),('bias',np.mean(v-y[sel]))]:worst=max(worst,abs(r['all'][key]-val))
  for i,rn in enumerate(['clock_le5','clock_5_10','clock_10_16','clock_gt16']):
   mm=sel&(reg==i);worst=max(worst,abs(r[rn]['classes']['three']['predicted']-a[mm,1].mean()),abs(r[rn]['classes']['three']['observed']-(labels[mm]==1).mean()))
  # paired vs HLG recomputed
  b=pool(k,'HLG');d=((a[:,1:4]*a[:,4:]).sum(1)-y)**2-((b[:,1:4]*b[:,4:]).sum(1)-y)**2
  worst=max(worst,abs(r['paired_vs_HLG']['state_mse']['delta']-d[sel].mean()))
assert psum<1e-12 and worst<1e-10,(psum,worst);acc['prob_sum_err']=psum;acc['metric_recompute_max_abs']=worst
# Season profile: independent recomputation for every (game, player) from the raw aggregate CSV and the game's shot events.
z=zipfile.ZipFile(base);alias={int(r['player_id']):int(r['canonical_player_id']) for r in csv.DictReader(io.StringIO(z.read('player_id_aliases.csv').decode()))};can=lambda p:alias.get(p,p)
agg=collections.defaultdict(lambda:np.zeros(4))
for r in csv.DictReader(io.StringIO(z.read('acb_shotsaggregates_20252026.csv').decode())):agg[can(int(r['player_id']))]+=[float(r['attempts']),float(r['three_attempts']),float(r['zone_restricted_area_attempts']),float(r['games_played'])]
own=collections.defaultdict(lambda:np.zeros(3))
for g in sorted(set(gs.tolist())):
 for q in json.loads(z.read(f'{g}_dynamic_events.json'))['shots']:own[(g,can(q['shooterId']))]+=[1,bool(q['three']),q['region']=='ra']
tot=np.sum(list(agg.values()),axis=0);L3=tot[1]/tot[0];assert abs(L3-S['season_profile']['league_three_share'])<1e-12
with gzip.open(root/'AdvantageX_AX3C/states.jsonl.gz','rt') as f:keys={(r[0],r[1],r[2]):[can(p) for p in r[4][:5]] for r in map(json.loads,f)}
SP=arr(out/'season_profile.npy.gz');checked=0
for i in range(0,N,97):
 for k,p in enumerate(keys[(rows[i]['game'],rows[i]['chance'],rows[i]['frame'])]):
  a=np.maximum(agg[p][:3]-own[(rows[i]['game'],p)],0);exp=(a[1]+20*L3)/(a[0]+20)-L3
  assert abs(SP[i,k,0]-exp)<1e-12 and abs(SP[i,k,3]-a[0])<1e-12;checked+=1
acc['season_profile_rows_checked']=checked;acc['leave_own_game_out']='verified: own-game shot events subtracted'
# Decision recomputed from summary under the fixed rule.
for m,d in S['decision'].items():
 f=S['results']['forward'][m]['paired_vs_HLG'];h=S['results']['held'][m]['paired_vs_HLG']
 assert d['promote_vs_HLG']==bool(f['state_mse']['ci95'][1]<0 and h['state_mse']['ci95'][1]<=.0025*h['reference_state_mse'])
acc['promoted']=[m for m,d in S['decision'].items() if d['promote_vs_HLG']];acc['result']='PASS'
(out/'acceptance.json').write_text(json.dumps(acc,indent=2,sort_keys=True)+'\n');print('PASS AX6M acceptance',acc)
