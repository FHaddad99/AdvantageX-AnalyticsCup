"""Regenerate README figures from checkpoint/AdvantageX_AX6L/summary.json (needs matplotlib)."""
import json,pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
here=pathlib.Path(__file__).resolve().parent
S=json.loads((here.parent/'checkpoint/AdvantageX_AX6L/summary.json').read_text());R=S['results']
out=here/'figures';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
OBS,PRED='#2b6cb0','#dd6b20'

# 1. Shot type share by shot clock band, observed vs predicted.
bands=['≤5 s','5–10 s','10–16 s','>16 s']
fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True)
for i,kind in enumerate(['held','forward']):
 for j,(t,name) in enumerate([('three','3PA within 3 s'),('rim','Rim 2PA within 3 s')]):
  ax=axes[i,j];o=[100*R[kind]['HLG'][r]['classes'][t]['observed'] for r in S['regimes']['names']];p=[100*R[kind]['HLG'][r]['classes'][t]['predicted'] for r in S['regimes']['names']]
  ax.plot(bands,o,'-o',color=OBS,label='Observed');ax.plot(bands,p,'--o',color=PRED,mfc='white',label='Predicted')
  for x,v in zip(bands,o):ax.annotate(f'{v:.1f}',(x,v),textcoords='offset points',xytext=(0,7),ha='center',fontsize=8)
  ax.set_title(f"{name} · {'held-out game' if kind=='held' else 'forward (future game)'}",fontsize=10);ax.set_ylabel('% of states');ax.set_ylim(0,None)
axes[0,0].legend(frameon=False);fig.supxlabel('Effective shot clock');fig.tight_layout();fig.savefig(out/'clock_shot_type.png',dpi=160);plt.close(fig)

# 2. Paired test effects (% change vs baseline, 95% game bootstrap).
tests=[('Calibration · EP error','HLG_cal','HLG','state_mse'),('Calibration · log loss','HLG_cal','HLG','state_logloss'),('Clock-band offsets · EP error','HLG_calR','HLG','state_mse'),
 ('Chance-weighted fit · EP error per state','HLG_chance','HLG','state_mse'),('Chance-weighted fit · EP error per chance','HLG_chance','HLG','chance_mse'),
 ('Shooter roles (same game) · EP error','HLRS_online','HLG','state_mse'),('All roles (same game) · EP error','HLRC_online','HLG','state_mse'),('Roles other-game vs same-game · EP error','HLRS_outgame','HLRS_online','state_mse')]
fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for ax,kind in zip(axes,['held','forward']):
 for k,(lab,m,ref,met) in enumerate(tests):
  b=R[kind][ref]['all'];base={'state_mse':b['rmse']**2,'chance_mse':b['chance_rmse']**2,'state_logloss':b['logloss']}[met];p=R[kind][m]['paired_vs_'+ref][met]
  d,lo,hi=(100*v/base for v in (p['delta'],*p['ci95']));c='#2f855a' if hi<0 else '#c53030' if lo>0 else '#a0aec0'
  ax.plot([lo,hi],[k,k],color=c,lw=3,solid_capstyle='round');ax.plot(d,k,'o',color=c)
 ax.axvline(0,color='#4a5568',lw=1);ax.set_title('Held-out game' if kind=='held' else 'Forward (future game)');ax.set_xlabel('% change vs baseline (left = better)')
axes[0].set_yticks(range(len(tests)),[t[0] for t in tests]);axes[0].invert_yaxis();fig.tight_layout();fig.savefig(out/'test_effects.png',dpi=160);plt.close(fig)

# 3. Calibration slopes before/after.
labs=[];before=[];after=[]
for t,n in [('no_shot','P(no shot)'),('three','P(3PA)'),('rim','P(rim 2PA)'),('other_two','P(other 2PA)')]:
 labs.append(n);before.append(R['forward']['HLG']['all']['classes'][t]['slope']);after.append(R['forward']['HLG_cal']['all']['classes'][t]['slope'])
for t,n in [('three','Quality 3PA'),('rim','Quality rim'),('other_two','Quality other 2PA')]:
 labs.append(n);before.append(R['forward']['HLG']['all']['quality'][t]['slope']);after.append(R['forward']['HLG_cal']['all']['quality'][t]['slope'])
fig,ax=plt.subplots(figsize=(7,3.8))
for k,(b,a) in enumerate(zip(before,after)):ax.plot([b,a],[k,k],color='#a0aec0');ax.plot(b,k,'o',mfc='white',color=PRED);ax.plot(a,k,'o',color=OBS)
ax.axvline(1,ls='--',color='#4a5568',lw=1);ax.set_yticks(range(len(labs)),labs);ax.invert_yaxis();ax.set_xlabel('Calibration slope (1 = ideal), forward test')
ax.plot([],[],'o',mfc='white',color=PRED,label='Baseline');ax.plot([],[],'o',color=OBS,label='After training-only recalibration');ax.legend(frameon=False,loc='lower right',fontsize=8)
fig.tight_layout();fig.savefig(out/'calibration_slopes.png',dpi=160);plt.close(fig)
print('wrote',sorted(p.name for p in out.glob('*.png')))
