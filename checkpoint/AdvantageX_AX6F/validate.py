"""Independent source/array/metric/constraint audit for AX6F."""
import sys,pathlib,zipfile,gzip,json,collections
import numpy as np
from sklearn.metrics import roc_auc_score
base,root,out=map(pathlib.Path,sys.argv[1:])
with gzip.open(root/'AdvantageX_AX5B/rows.jsonl.gz','rt') as f:rows=[json.loads(l) for l in f]
def load(p):
 with gzip.open(p,'rb') as f:return np.load(f,allow_pickle=False)
z=zipfile.ZipFile(base);game=np.array([r['game'] for r in rows]);y=np.array([r['y'] for r in rows]);s=np.array([r['shot'] for r in rows]);direct=np.array([r['direct'] for r in rows]);cid=np.array([r['chance'] for r in rows]);n=len(rows);uc,cc=np.unique(cid,return_counts=True);cnt=dict(zip(uc,cc));w=np.array([1/cnt[c] for c in cid])
source={};shots=collections.defaultdict(list);dates={}
for g in sorted(set(game)):
 e=json.loads(z.read(f'{g}_dynamic_events.json'));dates[g]=json.loads(z.read(f'{g}_game_data.json'))['date']
 for c in e['chances']:source[(g,c['id'])]=c
 for q in e['shots']:shots[(g,q['chanceId'])].append(q)
labels=load(out/'labels.npy.gz');verified=[];unknown=0;unknown2=0
for i,r in enumerate(rows):
 k=(r['game'],r['chance']);f=r['frame'];c=source[k]
 options=sorted((q for q in shots[k] if f<q['startFrame']<=f+75 and q['startFrame']<c['endFrame']),key=lambda q:q['startFrame'])
 assert not any(q['startFrame']<=f for q in shots[k])
 q=options[0] if options else None
 if q is None:assert s[i]==0 and y[i]==0;verified.append(0);continue
 assert not q['fouled'] and q['shotQuality'] is not None and type(q['three']) is bool and s[i]==1
 val=(3 if q['three'] else 2)*q['shotQuality']/100
 assert abs(y[i]-val)<1e-12
 j=1 if q['three'] else 2 if q['region']=='ra' else 3;verified.append(j)
 unknown+=q['region'] is None;unknown2+=q['region'] is None and j==3
assert np.array_equal(labels,verified)
spec=json.loads((out/'summary.json').read_text());prev=json.loads((root/'AdvantageX_AX6E/summary.json').read_text());assert spec['unknown_region_states']==unknown and spec['unknown_region_two_states']==unknown2
p=load(out/'predictions.npy.gz');active=load(out/'active.npy.gz');ma=load(root/'AdvantageX_AX6E/masks.npy.gz')
old=load(root/'AdvantageX_AX6D/predictions.npy.gz');prior=load(root/'AdvantageX_AX6E/predictions.npy.gz')
types=spec['types'];chron=sorted(dates,key=dates.get);assert len(chron)==10
total_cohorts=0;total_classes=0;fallback={};max_prob_err=0.;max_ep_err=0.;max_odds_shift=0.;max_q_shift=0.;conditional_shot_parity=0.
def equal(a,b,tol=2e-12):
 if a is None or b is None:assert a is b
 else:assert abs(a-b)<=tol,(a,b)
def odds(p):return np.log(np.maximum(p,1e-300))
for kind in ['held','forward']:
 sel=np.ones(n,bool) if kind=='held' else np.isin(game,chron[3:])
 cohorts={'all':sel,'direct':sel&direct,**{str(g):sel&(game==g) for g in chron if (sel&(game==g)).any()}}
 for name in ['perimeter','drive','rim_receive','creation','potential_screen']:
  cohorts[name]=sel&ma[:,prev['mask_order'].index(name)]
 pool={m:p[:,ii] for m,ii in spec['prediction_layout'][kind].items()}
 ref_old=old[:,2:4] if kind=='held' else old[:,14:16]
 for m,a in pool.items():
  assert np.isnan(a[~sel]).all() and np.isfinite(a[sel]).all()
  ap=a[sel,:4];aq=a[sel,4:];v=(a[:,1:4]*a[:,4:]).sum(1)
  assert (ap>=0).all() and (ap<=1).all() and (aq>=0).all() and (aq<=np.array([3,2,2])).all()
  max_prob_err=max(max_prob_err,float(abs(ap.sum(1)-1).max()));assert max_prob_err<1e-12
  assert np.all((v[sel]>=0)&(v[sel]<=3*(1-ap[:,0])+1e-12))
  for name,mask in cohorts.items():
   if not mask.any():continue
   rec=spec['models'][kind][m][name];l=labels[mask];pr=a[mask,:4];q=a[mask,4:];e=(v[mask]-y[mask])**2;t=np.eye(4)[l];sl=s[mask];sp=1-pr[:,0]
   assert rec['n']==mask.sum() and rec['chances']==len(set(cid[mask])) and rec['games']==len(set(game[mask]))
   equal(rec['rmse'],np.sqrt(e.mean()));equal(rec['chance_rmse'],np.sqrt(np.average(e,weights=w[mask])))
   equal(rec['shot_auc'],roc_auc_score(sl,sp) if len(set(sl))>1 else None);equal(rec['shot_brier'],np.mean((sp-sl)**2));equal(rec['bias'],np.mean(v[mask]-y[mask]))
   loss=-np.log(np.maximum(pr[np.arange(len(l)),l],1e-15));equal(rec['multiclass_logloss'],loss.mean());equal(rec['chance_logloss'],np.average(loss,weights=w[mask]));equal(rec['multiclass_brier'],np.mean(np.sum((pr-t)**2,axis=1)))
   contribution=np.zeros(mask.sum());total_cohorts+=1
   for j,name2 in enumerate(types):
    rr=rec['types'][name2];m2=l==j;z=pr[:,j];assert rr['n']==m2.sum()
    equal(rr['observed'],m2.mean());equal(rr['predicted'],z.mean());equal(rr['brier'],np.mean((z-m2)**2));equal(rr['auc'],roc_auc_score(m2,z) if 0<m2.sum()<len(l) else None)
    if j:
     value=z*q[:,j-1];target=y[mask]*m2;contribution+=value
     equal(rr['contribution_mean'],value.mean());equal(rr['target_mean'],target.mean());equal(rr['contribution_rmse'],np.sqrt(np.mean((value-target)**2)));equal(rr['conditional_quality_rmse'],np.sqrt(np.mean((q[m2,j-1]-y[mask][m2])**2)) if m2.any() else None)
    if name=='all':
     for b in rr['calibration']:
      mm=(z>=b['lo'])&(z<(b['hi'] if b['hi']<1 else 1.00000001));assert mm.sum()==b['n'];equal(b['observed'],m2[mm].mean());equal(b['predicted'],z[mm].mean())
    total_classes+=1
   max_ep_err=max(max_ep_err,float(abs(contribution-v[mask]).max()));assert max_ep_err<1e-12
  if m in ['hurdle_geometry','hurdle_role_shoot','hurdle_role_combined','hurdle_role_quality','hurdle_local_role_shoot','hurdle_local_role_combined']:
   if m=='hurdle_geometry':ref=ref_old
   else:
    prevname={'hurdle_role_shoot':'state_shoot','hurdle_role_combined':'state_combined','hurdle_role_quality':'state_combined','hurdle_local_role_shoot':'local_state_shoot','hurdle_local_role_combined':'local_state_combined'}[m];j=prev['prediction_model_order'].index(prevname)+(0 if kind=='held' else len(prev['prediction_model_order']));ref=prior[:,j*2:j*2+2]
   conditional_shot_parity=max(conditional_shot_parity,float(abs(1-a[sel,0]-ref[sel,1]).max()));assert conditional_shot_parity<1e-12
  if [kind,m] in spec['active_order']:
   am=active[:,spec['active_order'].index([kind,m])];r=pool[spec['matched_reference'][m]];cold=sel&~am
   assert np.array_equal(a[cold],r[cold]);fallback[kind+'_'+m]=int(cold.sum());assert fallback[kind+'_'+m]==spec['models'][kind][m]['exact_fallback_states']
   if m=='hurdle_role_quality':
    max_q_shift=max(max_q_shift,float(abs(a[sel,4:]-r[sel,4:]).max()));assert max_q_shift<=.100000000001 and np.array_equal(a[sel,:4],r[sel,:4])
   else:
    ix=slice(1,4) if m.startswith('hurdle') else slice(0,4)
    d=odds(a[sel,ix])-odds(r[sel,ix]);max_odds_shift=max(max_odds_shift,float(np.max(d.max(1)-d.min(1))));assert max_odds_shift<=.700000000001
    assert np.array_equal(a[sel,4:],r[sel,4:])
receipts=json.loads((out/'fit_receipts.json').read_text());grad=[x[k]['gradient_inf'] for x in receipts for k in ['conditional','joint'] if k in x];normal=[q['normal_residual_inf'] for x in receipts for q in x.get('quality',[])]
assert len(grad)==85 and max(grad)<=1e-7 and max(normal)<1e-8
report=dict(status='PASS',source_rows=len(rows),source_label_counts={t:int((labels==j).sum()) for j,t in enumerate(types)},unknown_region_states=unknown,unknown_region_two_states=unknown2,cohorts_reconciled=total_cohorts,class_cohorts_reconciled=total_classes,max_probability_conservation_error=max_prob_err,max_ep_sum_error=max_ep_err,max_pairwise_logodds_shift=max_odds_shift,max_conditional_ep_shift=max_q_shift,max_shot_probability_parity_error=conditional_shot_parity,exact_fallback_states=fallback,multinomial_residual_fits=len(grad),max_multinomial_gradient_inf=max(grad),max_quality_normal_residual=max(normal))
(out/'acceptance.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');print(json.dumps(report,indent=2))
