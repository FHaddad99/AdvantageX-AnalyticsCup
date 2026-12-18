"""Regenerate the AX7 README figures from checkpoint/AdvantageX_AX7E, AX7V and AX7W summaries (needs matplotlib)."""
import json,pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
here=pathlib.Path(__file__).resolve().parent;ck=here.parent/'checkpoint';out=here/'figures';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
C1,C2='#2b6cb0','#dd6b20'
# 1. Recovery curves (AX7E)
E=json.loads((ck/'AdvantageX_AX7E/summary.json').read_text())['results']
fig,ax=plt.subplots(figsize=(7.5,4))
for k,lab,c in [('SEP','Ball handler separation (174 episodes)',C1),('BEAT','Primary defender beaten (903 episodes)',C2)]:
 r=E[k];ax.plot(r['lag_s'],r['R'],'-o',ms=3,color=c,label=f"{lab}: half recovered in {r['T50_s']:.1f} s");ax.fill_between(r['lag_s'],r['R_ci95'][0],r['R_ci95'][1],color=c,alpha=.15)
ax.axhline(.5,ls='--',color='grey',lw=1);ax.set_xlabel('Seconds after the advantage appears');ax.set_ylabel('Share of the advantage left');ax.set_xlim(0,5);ax.legend(frameon=False,fontsize=9)
fig.tight_layout();fig.savefig(out/'recovery_curves.png',dpi=160);plt.close(fig)
# 2. Suppression tests (AX7V windows + AX7W clean test)
Vh=json.loads((ck/'AdvantageX_AX7V/summary.json').read_text())['H1'];W=json.loads((ck/'AdvantageX_AX7W/summary.json').read_text())['cells']
rows=[('AX6Q original (windows overlap)',Vh['forward_V0'],Vh['held_V0']),('AX7V: windows cannot overlap',Vh['forward_V1'],Vh['held_V1']),('AX7V: no overlap + level control',Vh['forward_V3'],Vh['held_V3']),
      ('AX7W clean test, value stifle',W['forward|W1s|S_EP|O1'],W['held|W1s|S_EP|O1']),('AX7W clean test, geometry stifle',W['forward|W1s|S_GEO|O1'],W['held|W1s|S_GEO|O1'])]
fig,ax=plt.subplots(figsize=(8,3.8))
for i,(lab,f,h) in enumerate(rows):
 for d,(r,c,m) in enumerate([(f,C1,'Forward (7 games)'),(h,C2,'Held-out (10 games)')]):
  y=len(rows)-1-i+(.15 if d==0 else -.15);ax.plot(r['ci95'],[y,y],color=c,lw=2);ax.plot(r['estimate'],y,'o',color=c,label=m if i==0 else None)
ax.axvline(0,color='grey',ls='--',lw=1);ax.set_yticks(range(len(rows)));ax.set_yticklabels([r[0] for r in rows][::-1]);ax.set_xlabel('Second-action EP gain after a stifle minus after a success')
ax.legend(frameon=False,fontsize=9,loc='lower right');fig.tight_layout();fig.savefig(out/'suppression_tests.png',dpi=160);plt.close(fig)
print('wrote recovery_curves.png, suppression_tests.png')
