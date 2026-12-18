"""Independent AX6L acceptance checks from saved outputs, AX5B rows, AX6F outputs and the immutable source only."""
import sys,pathlib,json,gzip,zipfile,hashlib
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:])
def arr(p):
 with gzip.open(p,'rb') as f:return np.load(f,allow_pickle=False)
with gzip.open(root/'AdvantageX_AX5B/rows.jsonl.gz','rt') as f:rows=[json.loads(l) for l in f]
N=len(rows);gs=np.array([r['game'] for r in rows]);y=np.array([r['y'] for r in rows]);clock=np.array([r['context'][0] for r in rows]);gclock=np.array([r['context'][1] for r in rows])
ch=[r['chance'] for r in rows];u,inv,cnt=np.unique(ch,return_inverse=True,return_counts=True);cw=1/cnt[inv]
labels=arr(root/'AdvantageX_AX6F/labels.npy.gz').astype(int);maxq=np.array([3.,2.,2.])
z=zipfile.ZipFile(base);games=sorted(set(gs.tolist()));dates={g:json.loads(z.read(f'{g}_game_data.json'))['date'] for g in games}
S=json.loads((out/'summary.json').read_text());rec=json.loads((out/'fit_receipts.json').read_text());P=arr(out/'predictions.npy.gz')
F=json.loads((root/'AdvantageX_AX6F/summary.json').read_text());FP=arr(root/'AdvantageX_AX6F/predictions.npy.gz')
acc={}
# Regime reconstruction independent of build code.
reg=np.select([clock<=5,clock<=10,clock<=16],[0,1,2],3);assert np.array_equal(reg,arr(out/'regime.npy.gz'));acc['regime_counts']=np.bincount(reg).tolist()
assert int((gclock<=24).sum())==S['end_period_states']
# Labels consistent with targets.
assert np.all(y[labels==0]==0) and np.all(y<=np.r_[0,maxq][labels]+1e-12)
pool=lambda k,m:P[:,S['prediction_layout'][k][m]]
fs=np.isfinite(pool('forward','HLG')[:,0]);acc['forward_states']=int(fs.sum())
# Exact parity with authenticated AX6F prediction columns.
for k in ['held','forward']:
 for a,b in [('HLG','hurdle_local_geometry'),('JLG','joint_local_geometry'),('HLRS_online','hurdle_local_role_shoot'),('HLRC_online','hurdle_local_role_combined')]:
  assert np.array_equal(pool(k,a),FP[:,F['prediction_layout'][k][b]],equal_nan=True)
acc['ax6f_parity_models']=8
worst=dict(prob_sum=0.,metric=0.)
for k in ['held','forward']:
 sel=np.ones(N,bool) if k=='held' else fs
 for m in S['models']:
  a=pool(k,m);assert np.all(np.isfinite(a[sel])) and np.all(np.isnan(a[~sel]))
  p=a[sel,:4];q=a[sel,4:];assert np.all(p>=0) and np.all((q>=0)&(q<=maxq))
  worst['prob_sum']=max(worst['prob_sum'],float(np.max(abs(p.sum(1)-1))))
  v=(p[:,1:]*q).sum(1);l=labels[sel];e=(v-y[sel])**2;ll=-np.log(np.maximum(p[np.arange(len(l)),l],1e-15))
  r=S['results'][k][m]['all']
  for key,val in [('rmse',np.sqrt(e.mean())),('chance_rmse',np.sqrt(np.average(e,weights=cw[sel]))),('logloss',ll.mean()),('chance_logloss',np.average(ll,weights=cw[sel])),('bias',np.mean(v-y[sel]))]:
   worst['metric']=max(worst['metric'],abs(r[key]-val)/max(1,abs(val)))
  for j,t in enumerate(['no_shot','three','rim','other_two']):
   worst['metric']=max(worst['metric'],abs(r['classes'][t]['predicted']-p[:,j].mean()),abs(r['classes'][t]['observed']-(l==j).mean()))
  for i,rn in enumerate(S['regimes']['names']):
   rr=S['results'][k][m][rn];mm=sel&(reg==i);vv=(a[mm,1:4]*a[mm,4:]).sum(1)
   worst['metric']=max(worst['metric'],abs(rr['rmse']-np.sqrt(np.mean((vv-y[mm])**2))))
assert worst['prob_sum']<1e-12 and worst['metric']<1e-10,worst;acc.update(worst)
# Calibrators fitted only on outer-training games; forward calibrators only on strictly earlier games.
cal=[r for r in rec if 'calibration' in r];assert len(cal)==len(games)+len(set(gs[fs]))
gmax=0.
for r in cal:
 assert r['game'] not in r['training_games']
 if r['kind']=='forward':assert all(dates[g]<dates[r['game']] for g in r['training_games']) and len(r['training_games'])>=3
 else:assert sorted(r['training_games'])==sorted(g for g in games if g!=r['game'])
 for nm in r['calibration'].values():
  for c in nm.values():gmax=max(gmax,c['gradient_inf'])
 assert np.all(np.isfinite(np.array(r['quality_affine'])))
assert gmax<=1e-8;acc['calibration_gradient_inf_max']=gmax;acc['calibration_receipts']=len(cal)
role=[r for r in rec if 'model' in r];acc['role_receipts']=len(role);acc['role_gradient_inf_max']=max(max(r['shot_gradient_inf'],r['conditional_gradient_inf']) for r in role);assert acc['role_gradient_inf_max']<=1e-7
assert S['leakage_audit_rows']==(len(games)+len(set(gs[fs])))*len(games);acc['outgame_profile_audits']=S['leakage_audit_rows']
acc['result']='PASS'
(out/'acceptance.json').write_text(json.dumps(acc,indent=2,sort_keys=True)+'\n');print('PASS AX6L acceptance',acc)
