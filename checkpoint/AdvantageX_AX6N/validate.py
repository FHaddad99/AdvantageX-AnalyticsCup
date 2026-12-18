"""Independent AX6N acceptance checks from saved outputs, AX5B rows and AX6M outputs."""
import sys,pathlib,json,gzip
import numpy as np
base,root,out=map(pathlib.Path,sys.argv[1:])
def arr(p):
 with gzip.open(p,'rb') as f:return np.load(f,allow_pickle=False)
with gzip.open(root/'AdvantageX_AX5B/rows.jsonl.gz','rt') as f:rows=[json.loads(l) for l in f]
N=len(rows);y=np.array([r['y'] for r in rows]);clock=np.array([r['context'][0] for r in rows]);gs=np.array([r['game'] for r in rows])
labels=arr(root/'AdvantageX_AX6F/labels.npy.gz').astype(int);maxq=np.array([3.,2.,2.])
S=json.loads((out/'summary.json').read_text());P=arr(out/'predictions.npy.gz');H=json.loads((root/'AdvantageX_AX6M/summary.json').read_text());HP=arr(root/'AdvantageX_AX6M/predictions.npy.gz')
pool=lambda k,m:P[:,S['prediction_layout'][k][m]];acc={}
for k in ['held','forward']:assert np.allclose(pool(k,'HLGS'),HP[:,H['prediction_layout'][k]['HLGS']],atol=1e-10,rtol=0,equal_nan=True)
fs=np.isfinite(pool('forward','HLGS')[:,0]);late=clock<=5;worst=0.;psum=0.
for k in ['held','forward']:
 sel=np.ones(N,bool) if k=='held' else fs
 for m in S['models']:
  a=pool(k,m);p=a[sel,:4];q=a[sel,4:];assert np.all(p>=0) and np.all((q>=0)&(q<=maxq)) and np.all(np.isnan(a[~sel]))
  psum=max(psum,float(np.max(abs(p.sum(1)-1))));v=(p[:,1:]*q).sum(1);r=S['results'][k][m]
  worst=max(worst,abs(r['all']['rmse']-np.sqrt(np.mean((v-y[sel])**2))),abs(r['clock_le5']['classes']['three']['predicted']-a[sel&late,1].mean()),abs(r['clock_le5']['classes']['rim']['predicted']-a[sel&late,2].mean()))
  b=pool(k,'HLGS');d=((a[:,1:4]*a[:,4:]).sum(1)-y)**2-((b[:,1:4]*b[:,4:]).sum(1)-y)**2;worst=max(worst,abs(r['paired_vs_HLGS']['state_mse']['delta']-d[sel].mean()))
assert psum<1e-12 and worst<1e-10;acc.update(prob_sum_err=psum,metric_recompute_max_abs=worst,hlgs_parity_with_ax6h=True)
R=S['results'];gap=lambda m,t:R['forward'][m]['clock_le5']['classes'][t]['observed']-R['forward'][m]['clock_le5']['classes'][t]['predicted']
for m,d in S['decision'].items():
 nh=lambda p:p['state_mse']['ci95'][1]<=.0025*p['reference_state_mse']
 exp=bool(nh(R['forward'][m]['paired_vs_HLGS']) and nh(R['held'][m]['paired_vs_HLGS']) and 1-abs(gap(m,'three'))/abs(gap('HLGS','three'))>=.5 and abs(gap(m,'rim'))<=abs(gap('HLGS','rim')))
 assert d['promote']==exp
acc['promoted']=[m for m,d in S['decision'].items() if d['promote']];acc['result']='PASS'
(out/'acceptance.json').write_text(json.dumps(acc,indent=2,sort_keys=True)+'\n');print('PASS AX6N acceptance',acc)
