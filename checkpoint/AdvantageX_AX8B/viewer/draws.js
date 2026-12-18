window.AXV=window.AXV||{play:1,i:0,timer:null,speed:1,game:null,spoil:false};
AXV.T={sep:9.04,gm:0.455};
AXV.plays=()=>AX.rows('plays')||[];
AXV.P=()=>AXV.plays().find(q=>+q.play===AXV.play);
AXV.L=p=>{try{return p&&p.lineup?JSON.parse(p.lineup):[];}catch(e){return [];}};
AXV.S=p=>{try{return p&&p.shot_events?JSON.parse(p.shot_events):[];}catch(e){return [];}};
AXV.OUT={TO:'Turnover','Out of Bounds':'Ball out of bounds',FOU:'Foul drawn (no shot)'};
AXV.shotState=(t,R)=>{const p=AXV.P();if(!p||!R.length)return null;const last=+R[R.length-1].t,E=AXV.S(p),L=AXV.L(p);let st=null;
  E.forEach(e=>{const te=Math.min(e.t_end,last);const who=e.shooter>=0&&L[e.shooter]?'#'+L[e.shooter].jersey+' '+L[e.shooter].name:'';const kind=(e.three?'3-pt ':'2-pt ')+e.type+(AXV.io(e.t)?' · inside-out (after a paint touch)':'');
    if(t>=e.t-1e-9&&t<te-1e-9)st={phase:'air',text:'Shot in the air',sub:[kind,who].filter(Boolean).join(' · '),m:AXV.metrics(e),q:e.quality,at:e.t};
    else if(t>=te-1e-9)st={phase:'done',made:e.made,text:e.made?(e.three?'MADE 3':'MADE 2'):(e.blocked?'BLOCKED':'MISSED'),sub:[kind,who,e.fouled?'fouled':''].filter(Boolean).join(' · '),m:AXV.metrics(e),q:e.quality,at:e.t};});
  if(AXV.spoil&&E.length&&(!st||st.phase!=='done')){const e=E[E.length-1];const who=e.shooter>=0&&L[e.shooter]?'#'+L[e.shooter].jersey+' '+L[e.shooter].name:'';
    st={phase:'done',early:true,made:e.made,text:(e.made?(e.three?'MADE 3':'MADE 2'):(e.blocked?'BLOCKED':'MISSED')),sub:['Final shot at '+e.t.toFixed(1)+' s',(e.three?'3-pt ':'2-pt ')+e.type,who,e.fouled?'fouled':''].filter(Boolean).join(' · '),m:AXV.metrics(e),q:e.quality,at:e.t};}
  if(!E.length&&(AXV.spoil||t>=last-1e-9)&&AXV.OUT[p.outcome])st={phase:'done',made:null,text:AXV.OUT[p.outcome],sub:'No shot in this possession',at:last};
  return st;};
AXV.A=p=>{try{return p&&p.actions?JSON.parse(p.actions):[];}catch(e){return [];}};
AXV.CONT={open:'open',light:'light contest',average:'average contest',plus:'heavy contest',blocked:'blocked'};
AXV.metrics=e=>[e.quality!==null&&e.quality!==undefined?`SkillCorner shot quality ${(+e.quality).toFixed(0)}/100`:'',e.contest?AXV.CONT[e.contest]||e.contest:'',e.closest_def!==null&&e.closest_def!==undefined?`nearest defender ${(+e.closest_def).toFixed(1)} ft`:'',e.catch_shoot?'catch-and-shoot':'',e.assisted?'assisted':''].filter(Boolean).join(' · ');
AXV.PC=['#2b8a3e','#e67700','#5f3dc4','#c2255c','#0b7285'];
AXV.io=t=>{const M=AXV.va(AXV.play);if(!M)return false;const k=Math.round(t/0.2);return [k-1,k,k+1].some(q=>{const r=M.get(q);return !!(r&&+r.io===1);});};AXV.vaCache={};AXV.va=p=>{if(AXV.vaCache[p])return AXV.vaCache[p];const V=AX.rows('va');if(!V)return null;const m=new Map(V.filter(r=>+r.play===p).map(r=>[+r.i,r]));if(m.size)AXV.vaCache[p]=m;return m;};
AXV.fv=v=>(v>0?'+':'')+(+v).toFixed(2);
AXV.slow=t=>AXV.S(AXV.P()).some(e=>t>=e.t-0.6&&t<=e.t_end+0.8);
AXV.W=p=>{try{return p&&p.windows?JSON.parse(p.windows):[];}catch(e){return [];}};
AXV.cache={};
AXV.rowsOf=p=>{if(AXV.cache[p])return AXV.cache[p];const S=AX.rows('states');if(!S)return [];const R=S.filter(r=>+r.play===p).sort((a,b)=>a.i-b.i);if(R.length)AXV.cache[p]=R;return R;};
AXV.f=(v,d=1)=>v===null||v===undefined||v===''?'—':(+v).toFixed(d);
AXV.set=i=>{const R=AXV.rowsOf(AXV.play);if(!R.length)return;AXV.i=Math.max(0,Math.min(R.length-1,i));const r=R[AXV.i],t=+r.t;
  const c=AXV.ctl;if(c){c.scrub.max=R.length-1;c.scrub.value=AXV.i;c.time.textContent=t.toFixed(1)+' s'+(r.sc!==null&&r.sc!==undefined?' · shot clock '+(+r.sc).toFixed(0):'');}
  if(AXV.sx){document.querySelectorAll('.vx-court svg .pl').forEach((el,k)=>{el.setAttribute('cx',AXV.sx(+r['x'+k],+r['y'+k]));el.setAttribute('cy',AXV.sy(+r['x'+k],+r['y'+k]));});
    document.querySelectorAll('.vx-court svg .num').forEach((el,k)=>{el.setAttribute('x',AXV.sx(+r['x'+k],+r['y'+k]));el.setAttribute('y',AXV.sy(+r['x'+k],+r['y'+k]));});
    document.querySelectorAll('.vx-lineup li').forEach(li=>li.classList.toggle('hb',li.dataset.slot!=='d'&&+li.dataset.slot===+r.h));
    {const NV=AXV.net(AXV.play),lim=NV?Math.max(.1,...NV.map(Math.abs)):.1;document.querySelectorAll('.vx-lineup li').forEach(li=>{if(li.dataset.slot==='d')return;const v=NV?NV[+li.dataset.slot]:null;const t2=li.querySelector('.vx-va'),f=li.querySelector('.vx-vabar i');if(!t2)return;
      t2.textContent=v===null?'—':AXV.fv(v);t2.style.color=v>0.005?'#2b8a3e':v<-0.005?'#c62828':'';const w=Math.min(50,Math.abs(v||0)/lim*50);f.style.width=w+'%';f.style.left=(v||0)>=0?'50%':(50-w)+'%';f.style.background=(v||0)>=0?'#2b8a3e':'#c62828';});}
    const h=+r.h,has=h>=0&&r.sep!==null;
    document.querySelectorAll('.vx-court svg .ring').forEach(el=>{el.style.display=h>=0?null:'none';if(h>=0){el.setAttribute('cx',AXV.sx(+r['x'+h],+r['y'+h]));el.setAttribute('cy',AXV.sy(+r['x'+h],+r['y'+h]));}});
    {let best=-1,bd=-1;for(let q=0;q<5;q++){if(q===h)continue;let m=1e9;for(let d=5;d<10;d++){m=Math.min(m,Math.hypot(r['x'+q]-r['x'+d],r['y'+q]-r['y'+d]));}if(m>bd){bd=m;best=q;}}
     document.querySelectorAll('.vx-court svg .openmk').forEach(gq=>{gq.style.display=best>=0?null:'none';if(best>=0){const cx=+AXV.sx(+r['x'+best],+r['y'+best]),cy=+AXV.sy(+r['x'+best],+r['y'+best]);
       gq.querySelector('circle').setAttribute('cx',cx);gq.querySelector('circle').setAttribute('cy',cy);const fs=AXV.ofs||8,y2=cy-2.35*(AXV.scale||8),l1=gq.querySelector('.l1'),l2=gq.querySelector('.l2');l1.setAttribute('x',cx);l1.setAttribute('y',y2-fs*1.1);l2.setAttribute('x',cx);l2.setAttribute('y',y2);}});}
    document.querySelectorAll('.vx-court svg .ball').forEach(el=>{const ok=r.bx!==null&&r.bx!==undefined;el.style.display=ok?null:'none';if(ok){el.setAttribute('cx',AXV.sx(+r.bx,+r.by));el.setAttribute('cy',AXV.sy(+r.bx,+r.by));}});
    document.querySelectorAll('.vx-court svg .link').forEach(el=>{el.style.display=has?null:'none';if(has){let j=5,b=1e9;for(let q=5;q<10;q++){const d=Math.hypot(r['x'+q]-r['x'+h],r['y'+q]-r['y'+h]);if(d<b){b=d;j=q;}}
      el.setAttribute('x1',AXV.sx(+r['x'+h],+r['y'+h]));el.setAttribute('y1',AXV.sy(+r['x'+h],+r['y'+h]));el.setAttribute('x2',AXV.sx(+r['x'+j],+r['y'+j]));el.setAttribute('y2',AXV.sy(+r['x'+j],+r['y'+j]));
      const adv=(+r.sep>=AXV.T.sep)||(+r.gm<=AXV.T.gm);el.style.stroke=adv?'var(--color-warn)':'var(--cds-chart-reference)';el.setAttribute('stroke-width',adv?2.5:1.2);}});}
  {const ss=AXV.shotState(t,R),col=ss&&ss.phase==='done'?(ss.made===true?'#1a7f37':ss.made===false?'#c62828':'#666'):'#666';
   document.querySelectorAll('.vx-result').forEach(d=>{d.classList.toggle('show',!!ss);d.style.background=ss?(ss.phase==='air'?'#555':col):'';d.querySelector('b').textContent=ss?ss.text:'';d.querySelector('span').textContent=ss?ss.sub:'';const mm=d.querySelector('i');if(mm)mm.textContent=ss&&ss.m?ss.m:'';});
   document.querySelectorAll('.vx-court svg .rimflash').forEach(c=>{const on=ss&&ss.phase==='done'&&!ss.early&&ss.made!==null;c.style.display=on?null:'none';if(on)c.style.stroke=col;});
   if(AXV.ro&&AXV.ro.q){AXV.ro.q.textContent=ss&&ss.q!==null&&ss.q!==undefined?(+ss.q).toFixed(0)+' / 100':'—';}
   document.querySelectorAll('.vx-feed li').forEach(li=>{const lt=+li.dataset.t;li.classList.toggle('past',lt<=t+1e-9);li.classList.toggle('now',lt<=t+1e-9&&lt>t-1.0);
     const rs=li.querySelector('.res');if(rs){const show=AXV.spoil||t>=+rs.dataset.te-1e-9;rs.textContent=show?rs.dataset.txt:'result hidden until the shot lands';rs.style.color=show?rs.dataset.c:'';}});
   const last=R.length?+R[R.length-1].t:0;document.querySelectorAll('.vx-live .vx-res').forEach(n=>{n.style.display=(AXV.spoil||t>=Math.min(+n.dataset.te,last)-1e-9)?null:'none';});
   if(AXV.ro&&AXV.ro.shot){AXV.ro.shot.textContent=ss?ss.text:'—';AXV.ro.shot.style.color=ss&&ss.phase==='done'&&ss.made!==null?col:'';}}
  document.querySelectorAll('.vx-court svg .sclock').forEach(gq=>{const v=r.sc;gq.style.display=v===null||v===undefined?'none':null;if(v!==null&&v!==undefined){const tx=gq.querySelector('.scv');const n=+v;
    tx.textContent=n<5?Math.max(0,n).toFixed(1):String(Math.ceil(n-1e-9));tx.style.fill=n<=5?'#ff4d4f':'#ffb020';}});
  document.querySelectorAll('.vx-cursor').forEach(l=>{const x=l.__x;if(x){l.setAttribute('x1',x(t));l.setAttribute('x2',x(t));}});
  if(AXV.vaUpd)AXV.vaUpd(r);
  const ro=AXV.ro;if(ro){
    const w=AXV.W(AXV.P()).filter(w=>t>=w.t0&&t<w.t1+1e-9);ro.state.textContent=w.length?w.map(x=>x.kind==='Separation'?'Space advantage':'Defender beaten').join(' + '):(+r.h>=0?'Defence holding':'Ball not held');
    ro.stateTile.classList.toggle('hot',w.length>0);}};
AXV.stop=()=>{if(AXV.timer){clearTimeout(AXV.timer);AXV.timer=null;}if(AXV.ctl)AXV.ctl.btn.textContent='Play';};
AXV.start=()=>{AXV.stop();const R=AXV.rowsOf(AXV.play);if(AXV.i>=R.length-1)AXV.set(0);if(AXV.ctl)AXV.ctl.btn.textContent='Pause';
  const step=()=>{const R2=AXV.rowsOf(AXV.play);if(AXV.i>=R2.length-1){AXV.stop();return;}AXV.set(AXV.i+1);const tt=+R2[AXV.i].t;AXV.timer=setTimeout(step,(AXV.slow(tt)?2.5:1)*200/AXV.speed);};
  AXV.timer=setTimeout(step,200/AXV.speed);};
AXV.choose=p=>{AXV.stop();AXV.play=p;AXV.i=0;['playbtns','playinfo','court','lineup','live','vachart','feed','wintable','controls','readout','partschart','bdpanel','advstrip','scoreboard'].forEach(k=>dash.draw(k));};
dash.draw('gamesel',{mount(el){el.replaceChildren();const s=document.createElement('select');s.id='vx-game';s.addEventListener('change',e=>{AXV.game=+e.target.value;const p=AXV.plays().find(q=>+q.game===AXV.game);dash.draw('playbtns');if(p)AXV.choose(+p.play);});el.appendChild(s);return {s};},
  update(el,m){const P=AXV.plays();const G=[];P.forEach(p=>{if(!G.find(g=>g.game===+p.game))G.push({game:+p.game,lab:''});});
    G.forEach(g=>{const T=[...new Set(P.filter(p=>+p.game===g.game).flatMap(p=>[p.offence,p.defence]))].sort();g.lab=T.join(' vs ');});
    if(AXV.game===null&&G.length)AXV.game=G[0].game;m.s.replaceChildren(...G.map(g=>new Option(g.lab,g.game)));m.s.value=AXV.game;}});
dash.draw('playbtns',el=>{const P=AXV.plays();if(!P.length){el.textContent='—';return;}el.replaceChildren();
  if(AXV.game===null)AXV.game=+P[0].game;P.filter(p=>+p.game===AXV.game).forEach((p,k)=>{const b=document.createElement('button');b.type='button';b.className='vx-btn'+(+p.play===AXV.play?' on':'');
    b.textContent=`${k+1}. ${p.kind}`;b.setAttribute('aria-pressed',+p.play===AXV.play);b.addEventListener('click',()=>AXV.choose(+p.play));el.appendChild(b);});});
dash.draw('playinfo',el=>{const p=AXV.P();if(!p){el.textContent='—';return;}const n=+p.n_windows;
  el.textContent=`${p.offence} attacking ${p.defence} · period ${p.period} · ${(+p.seconds).toFixed(1)} s in the half court · ${n} advantage window${n===1?'':'s'}`;});
dash.draw('controls',{mount(el){el.replaceChildren();
  const btn=document.createElement('button');btn.type='button';btn.className='vx-btn';btn.textContent='Play';btn.addEventListener('click',()=>AXV.timer?AXV.stop():AXV.start());
  const scrub=document.createElement('input');scrub.type='range';scrub.min=0;scrub.max=1;scrub.step=1;scrub.value=0;scrub.setAttribute('aria-label','Time in possession');scrub.addEventListener('input',e=>{AXV.stop();AXV.set(+e.target.value);});
  const time=document.createElement('span');time.className='cap';time.textContent='0.0 s';
  const sp=document.createElement('select');sp.setAttribute('aria-label','Speed');[['1','1×'],['0.5','0.5×'],['0.25','0.25×'],['2','2×']].forEach(([v,t])=>sp.appendChild(new Option(t,v)));sp.addEventListener('change',e=>{AXV.speed=+e.target.value;if(AXV.timer)AXV.start();});
  const lab=document.createElement('label');lab.className='cap vx-spoil';const cb=document.createElement('input');cb.type='checkbox';cb.checked=AXV.spoil;cb.addEventListener('change',e=>{AXV.spoil=e.target.checked;AXV.set(AXV.i);});
  lab.append(cb,document.createTextNode(' Show shot results from the start'));
  el.append(btn,scrub,time,sp,lab);AXV.ctl={btn,scrub,time};return AXV.ctl;},
  update(el,made){AXV.ctl=made;AXV.set(AXV.i);},unmount(){AXV.stop();AXV.ctl=null;}});
dash.draw('readout',{mount(el){el.replaceChildren();const mk=(lab,cls)=>{const d=document.createElement('div');d.className='vx-tile'+(cls?' '+cls:'');const l=document.createElement('div');l.className='cap';l.textContent=lab;const v=document.createElement('div');v.className='vx-val';v.textContent='—';d.append(l,v);el.appendChild(d);return [d,v];};
  const [st,state]=mk('Right now');const shot=mk('Shot')[1],q=mk('Shot quality (SkillCorner)')[1];AXV.ro={state,stateTile:st,shot,q};return AXV.ro;},
  update(el,m){AXV.ro=m;AXV.set(AXV.i);},unmount(){AXV.ro=null;}});
dash.draw('court',el=>{const R=AXV.rowsOf(AXV.play);if(!R.length)return AX.fail(el,'states');AX.ok(el);el.replaceChildren();
  // head-on view: basket at the top, offence attacking up the screen; attacker's left on screen left
  const Wc=el.clientWidth||340,ymin=-26,ymax=26,xtop=57,xbot=-2,sc=Math.min(Wc/(ymax-ymin),500/(xtop-xbot)),W=(ymax-ymin)*sc,H=(xtop-xbot)*sc;
  AXV.scale=sc;AXV.sx=(x,y)=>((y-ymin)*sc).toFixed(1);AXV.sy=(x,y)=>((xtop-x)*sc).toFixed(1);
  const svg=d3.select(el).append('svg').attr('viewBox',`0 0 ${W.toFixed(1)} ${H.toFixed(1)}`).style('max-width',W.toFixed(0)+'px').style('display','block').style('margin','0 auto').attr('role','img').attr('aria-label','Court animation of the possession, basket at the top');
  const L='var(--cds-chart-grid)',g=svg.append('g').style('fill','none').style('stroke','var(--cds-chart-reference)').attr('stroke-width',1.2);
  const P=(x,y)=>[+AXV.sx(x,y),+AXV.sy(x,y)],rx=41.8,bl=46.97;
  g.append('path').attr('d',`M${P(0,-24.6)} L${P(bl,-24.6)} L${P(bl,24.6)} L${P(0,24.6)} Z`).style('stroke',L);
  g.append('path').attr('d',`M${P(bl,-8.04)} L${P(bl-19.03,-8.04)} L${P(bl-19.03,8.04)} L${P(bl,8.04)}`);
  g.append('path').attr('d',`M${P(bl-19.03,-5.9)} A${5.9*sc} ${5.9*sc} 0 0 0 ${P(bl-19.03,5.9)}`);
  const r3=22.15,cy=21.65,cx=rx-Math.sqrt(r3*r3-cy*cy);
  g.append('path').attr('d',`M${P(bl,-cy)} L${P(cx,-cy)} A${r3*sc} ${r3*sc} 0 0 0 ${P(cx,cy)} L${P(bl,cy)}`);
  g.append('path').attr('d',`M${P(rx,-4.1)} A${4.1*sc} ${4.1*sc} 0 0 0 ${P(rx,4.1)}`).style('opacity',.6);
  g.append('line').attr('x1',P(bl-4,-3)[0]).attr('y1',P(bl-4,-3)[1]).attr('x2',P(bl-4,3)[0]).attr('y2',P(bl-4,3)[1]).attr('stroke-width',2.5);
  g.append('circle').attr('cx',AXV.sx(rx,0)).attr('cy',AXV.sy(rx,0)).attr('r',.75*sc).style('stroke','#e8590c').attr('stroke-width',2);
  g.append('path').attr('d',`M${P(0,-6)} A${6*sc} ${6*sc} 0 0 1 ${P(0,6)}`);
  // shot clock mounted behind the basket, above the baseline: never over the court, the rim or a ball in flight
  const scg=svg.append('g').attr('class','sclock').attr('role','img').attr('aria-label','Shot clock');const bw=12*sc,bh=6.6*sc,bx=+AXV.sx(0,0)-bw/2,by=+AXV.sy(55.9,0);
  scg.append('rect').attr('x',bx).attr('y',by).attr('width',bw).attr('height',bh).attr('rx',.8*sc).style('fill','#111').style('stroke','#444').attr('stroke-width',1);
  scg.append('text').attr('x',bx+bw/2).attr('y',by+1.35*sc).attr('text-anchor','middle').attr('dominant-baseline','central').style('fill','#bbb').style('font-size',Math.max(7,1.05*sc)+'px').style('letter-spacing','.12em').style('font-weight',700).text('SHOT CLOCK');
  scg.append('text').attr('class','scv').attr('x',bx+bw/2).attr('y',by+4.15*sc).attr('text-anchor','middle').attr('dominant-baseline','central').style('font-family','ui-monospace,Menlo,Consolas,monospace').style('font-weight',800).style('font-size',Math.max(14,4*sc)+'px').style('font-variant-numeric','tabular-nums');
  svg.append('line').attr('class','link').style('stroke','var(--cds-chart-reference)');
  const og=svg.append('g').attr('class','openmk').style('pointer-events','none');og.append('circle').attr('r',2.15*sc).style('fill','none').style('stroke',AX.color(0)).attr('stroke-width',2).attr('stroke-dasharray','3 2.5');
  {const fs=Math.max(7,0.9*sc),ot=og.append('text').attr('text-anchor','middle').style('font-size',fs+'px').style('font-weight',700).style('fill',AX.color(0)).style('letter-spacing','.04em').style('line-height',1);ot.append('tspan').attr('class','l1').text('MOST');ot.append('tspan').attr('class','l2').text('OPEN');AXV.ofs=fs;}
  svg.append('circle').attr('class','ring').attr('r',2*sc).style('fill','none').style('stroke','var(--color-fg)').attr('stroke-width',2);
  const LU=AXV.L(AXV.P());for(let k=0;k<10;k++){const c=svg.append('circle').attr('class','pl').attr('r',1.35*sc).style('fill',AX.color(k<5?0:1)).style('stroke','var(--color-panel)').attr('stroke-width',1);if(k<5){c.style('cursor','pointer').on('click',()=>AXV.select(k)).append('title').text('Click to select this attacker');}}
  for(let k=0;k<10;k++)svg.append('text').attr('class','num').text(LU[k]?LU[k].jersey:'').attr('text-anchor','middle').attr('dominant-baseline','central').style('fill','#fff').style('font-size',Math.max(8,1.35*sc)+'px').style('font-weight',700).style('pointer-events','none');
  svg.append('circle').attr('class','rimflash').attr('cx',AXV.sx(rx,0)).attr('cy',AXV.sy(rx,0)).attr('r',2.6*sc).style('fill','none').attr('stroke-width',4).style('display','none');
  svg.append('circle').attr('class','ball').attr('r',.55*sc).style('fill','var(--color-fg)').style('stroke','var(--color-panel)').attr('stroke-width',1);
  AXV.set(AXV.i);});
dash.draw('live',el=>{const R=AXV.rowsOf(AXV.play);if(!R.length)return AX.fail(el,'states');AX.ok(el);el.replaceChildren();
  const H=270,W=el.clientWidth||340,m={t:30,r:12,b:30,l:40},tmax=d3.max(R,r=>+r.t)||1,uid='vxc'+AXV.play;
  const svg=d3.select(el).append('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label','Live chart of separation, goal-side margin and most open teammate');
  const x=d3.scaleLinear().domain([0,tmax]).range([m.l,W-m.r]);
  const lo=Math.min(-2,d3.min(R,r=>r.gm===null?0:+r.gm)),hi=Math.max(12,d3.max(R,r=>Math.max(r.sep===null?0:+r.sep,+r.open)));
  const y=d3.scaleLinear().domain([lo,hi]).nice().range([H-m.b,m.t]);
  svg.append('g').attr('transform',`translate(0,${H-m.b})`).call(d3.axisBottom(x).ticks(8).tickFormat(d=>d+' s')).call(g=>g.select('.domain').remove());
  svg.append('g').attr('transform',`translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(d=>d+' ft')).call(g=>g.select('.domain').remove()).call(g=>g.selectAll('line').attr('x2',W-m.l-m.r).style('stroke','var(--cds-chart-grid)'));
  [[AXV.T.sep,2],[AXV.T.gm,3]].forEach(([v,c])=>svg.append('line').attr('x1',m.l).attr('x2',W-m.r).attr('y1',y(v)).attr('y2',y(v)).style('stroke',AX.color(c)).attr('stroke-dasharray','4 3').style('opacity',.7));
  el.classList.add('vx-live');const g=svg.append('g');const p=AXV.P();
  const AB={'Pick and roll':'PnR','Handoff':'DHO','Off-ball screen':'Screen','Drive':'Drive','Isolation':'Iso','Post-up':'Post','Closeout':'Close'};const lane=svg.append('g');let lastX=-1e9,row=0;
  AXV.A(p).forEach(a=>{const xx=x(Math.min(a.t,tmax));row=xx-lastX<34?(row+1)%2:0;lastX=xx;const yy=4+row*11;
    const gg=lane.append('g').style('cursor','pointer');gg.append('line').attr('x1',xx).attr('x2',xx).attr('y1',yy+8).attr('y2',m.t).style('stroke','var(--color-fg-muted)').attr('stroke-width',1);
    gg.append('text').attr('x',xx+2).attr('y',yy+7).style('font-size','9.5px').style('fill','var(--color-fg)').text(AB[a.kind]||a.kind);gg.append('title').text(`${a.t.toFixed(1)} s · ${a.kind}: ${a.text}`);
    gg.on('click',()=>{AXV.stop();AXV.set(Math.max(0,R.findIndex(r=>+r.t>=a.t-1e-9)));});});
  AXV.W(p).forEach(w=>g.append('rect').attr('x',x(w.t0)).attr('width',Math.max(2,x(w.t1)-x(w.t0))).attr('y',m.t).attr('height',H-m.t-m.b).style('fill',AX.color(w.kind==='Separation'?2:3)).style('opacity',.13));
  AXV.S(p).forEach(e=>{const v=Math.min(e.t,tmax),ve=Math.min(e.t_end,tmax),c=e.made?'#1a7f37':'#c62828';g.append('line').attr('x1',x(v)).attr('x2',x(v)).attr('y1',m.t).attr('y2',H-m.b).style('stroke','var(--color-fg)').attr('stroke-dasharray','3 2').attr('stroke-width',1.5);
    g.append('text').attr('x',x(v)-3).attr('y',m.t+11).attr('text-anchor','end').style('font-size','11px').style('font-weight',700).style('fill','var(--color-fg)').text('Shot');
    g.append('rect').attr('x',x(v)).attr('width',Math.max(1,x(ve)-x(v))).attr('y',m.t).attr('height',H-m.t-m.b).style('fill','var(--color-fg-muted)').style('opacity',.08);
    const rg=g.append('g').attr('class','vx-res').attr('data-te',e.t_end);rg.append('line').attr('x1',x(ve)).attr('x2',x(ve)).attr('y1',m.t).attr('y2',H-m.b).style('stroke',c).attr('stroke-width',2.5);
    rg.append('text').attr('x',Math.min(x(ve)+3,W-m.r-2)).attr('y',m.t+24).attr('text-anchor',x(ve)>W-90?'end':'start').style('fill',c).style('font-weight',700).style('font-size','12px').text(e.made?(e.three?'Made 3 ✓':'Made 2 ✓'):(e.blocked?'Blocked ✗':'Missed ✗'));});
  if(p&&p.passes)String(p.passes).split(';').filter(s=>s!==''&&+s<=tmax).forEach(s=>g.append('line').attr('x1',x(+s)).attr('x2',x(+s)).attr('y1',H-m.b-8).attr('y2',H-m.b).style('stroke','var(--color-fg-muted)').attr('stroke-width',1.5));
  [{k:'open',c:'muted',w:1.6,dash:'5 3'},{k:'gm',c:3,w:2.2},{k:'sep',c:2,w:2.4}].forEach(s=>g.append('path').datum(R).attr('d',d3.line().defined(r=>r[s.k]!==null&&r[s.k]!==undefined).x(r=>x(+r.t)).y(r=>y(+r[s.k])))
    .style('fill','none').style('stroke',s.c==='muted'?'var(--cds-chart-muted)':AX.color(s.c)).attr('stroke-width',s.w).attr('stroke-dasharray',s.dash||null));
  const cur=svg.append('line').attr('class','vx-cursor').attr('y1',m.t).attr('y2',H-m.b).style('stroke','var(--color-fg)').attr('stroke-width',1.5);cur.node().__x=x;
  const near=tt=>R.reduce((a,b)=>Math.abs(b.t-tt)<Math.abs(a.t-tt)?b:a);const tip=AX.tip(el);
  svg.append('rect').attr('x',m.l).attr('y',m.t).attr('width',W-m.l-m.r).attr('height',H-m.t-m.b).style('fill','transparent').style('cursor','pointer')
    .on('mousemove',ev=>{const r=near(x.invert(d3.pointer(ev)[0]));AX.show(el,tip,[`${(+r.t).toFixed(1)} s`,`Separation: ${AXV.f(r.sep)} ft`,`Goal-side margin: ${AXV.f(r.gm,2)} ft`,`Most open teammate: ${AXV.f(r.open)} ft`],ev);})
    .on('mouseleave',()=>{tip.hidden=true;}).on('click',ev=>{const r=near(x.invert(d3.pointer(ev)[0]));AXV.stop();AXV.set(R.indexOf(r));});
  AXV.set(AXV.i);});
dash.draw('wintable',el=>{const p=AXV.P();el.replaceChildren();const W=AXV.W(p);
  if(!W.length){const q=document.createElement('p');q.className='cap';q.textContent='No advantage window in this possession: the defence never let separation reach 9 ft or the defender fall behind.';el.appendChild(q);return;}
  const t=document.createElement('table');const h=t.createTHead().insertRow();['Advantage','Starts','Ends','Lasted','How it ended'].forEach(c=>{const th=document.createElement('th');th.textContent=c;h.appendChild(th);});
  const b=t.createTBody();W.slice().sort((a,c)=>a.t0-c.t0).forEach(w=>{const tr=b.insertRow();[w.kind==='Separation'?'Space (9 ft+)':'Defender beaten',w.t0.toFixed(1)+' s',w.t1.toFixed(1)+' s',w.dur.toFixed(1)+' s',w.how==='defence recovered'?'Defence recovered':w.how==='ball moved'?'Ball moved (pass or shot)':'Possession ended'].forEach(v=>{tr.insertCell().textContent=v;});
    tr.style.cursor='pointer';tr.addEventListener('click',()=>{AXV.selWin=w;AXV.bdS=null;b.querySelectorAll('tr').forEach(z=>z.classList.remove('sel'));tr.classList.add('sel');if(AXV.bdQ!=null)AXV.bdOpen(AXV.bdQ);const R=AXV.rowsOf(AXV.play);AXV.stop();AXV.set(R.findIndex(r=>+r.t>=w.t0-1e-9));});});el.appendChild(t);});
dash.draw('overall',el=>{const P=AXV.plays();if(!P.length){el.textContent='—';return;}el.replaceChildren();const W=P.flatMap(p=>AXV.W(p));
  const med=a=>{if(!a.length)return null;const s=a.slice().sort((x,y)=>x-y),k=s.length>>1;return s.length%2?s[k]:(s[k-1]+s[k])/2;};
  const rec=k=>W.filter(w=>w.kind===k&&w.how==='defence recovered');const sp=W.filter(w=>w.kind==='Separation'),bt=W.filter(w=>w.kind!=='Separation');
  const share=a=>a.length?Math.round(100*a.filter(w=>w.how==='defence recovered').length/a.length)+'%':'—';
  [['Possessions',P.length],['Advantage windows',W.length],['Space windows closed by the defence',share(sp)],['Median length before the defence closed it',AXV.f(med(rec('Separation').map(w=>w.dur)))+' s'],
   ['Beaten-defender windows recovered',share(bt)],['Median length before the defender recovered',AXV.f(med(rec('Beaten defender').map(w=>w.dur)))+' s']].forEach(([l,v])=>{const d=document.createElement('div');d.className='vx-tile';
    const a=document.createElement('div');a.className='cap';a.textContent=l;const b=document.createElement('div');b.className='vx-val';b.textContent=String(v);d.append(a,b);el.appendChild(d);});});

dash.draw('lineup',el=>{const p=AXV.P();el.replaceChildren();if(!p){el.textContent='—';return;}const L=AXV.L(p);
  [['offence',p.offence,0,'On offence'],['defence',p.defence,1,'On defence']].forEach(([side,team,c,lab])=>{const h=document.createElement('div');h.className='vx-team';
    const sw=document.createElement('span');sw.className='vx-dot';sw.style.background=AX.color(c);const tn=document.createElement('b');tn.textContent=team;const cap=document.createElement('span');cap.className='cap';cap.textContent=' · '+lab+(side==='offence'?' · net value, whole possession':'');
    h.append(sw,tn,cap);const box=document.createElement('div');box.appendChild(h);el.appendChild(box);const ul=document.createElement('ul');
    L.filter(x=>x.side===side).slice().sort((a,b)=>(+a.jersey)-(+b.jersey)).forEach(x=>{const li=document.createElement('li');li.dataset.slot=side==='offence'?x.slot:'d';
      const n=document.createElement('span');n.className='vx-num';n.style.background=AX.color(c);n.textContent=x.jersey;const nm=document.createElement('span');nm.className='vx-nm';nm.textContent=x.name;li.append(n,nm);
      if(side==='offence'){const sw2=document.createElement('span');sw2.className='vx-pc';sw2.style.background=AXV.PC[x.slot];const bar=document.createElement('span');bar.className='vx-vabar';const fill=document.createElement('i');bar.appendChild(fill);const v=document.createElement('span');v.className='vx-va';v.textContent='—';li.append(bar,v,sw2);li.title='Net value added over the whole possession (expected points). Click to select this player';li.style.cursor='pointer';li.addEventListener('click',()=>AXV.bdOpen(+x.slot));}
      ul.appendChild(li);});
    box.appendChild(ul);});
  const R=AXV.rowsOf(AXV.play);if(R.length)AXV.set(AXV.i);});

dash.draw('feed',el=>{const p=AXV.P();el.replaceChildren();if(!p)return;const L=AXV.L(p);
  const items=AXV.A(p).map(a=>({t:a.t,k:a.kind,x:a.text})).concat(AXV.S(p).map(e=>({t:e.t,k:'Shot',x:`${e.shooter>=0&&L[e.shooter]?'#'+L[e.shooter].jersey+' ':''}${e.three?'3-pt':'2-pt'} ${e.type} · ${AXV.metrics(e)}`,
    res:{te:e.t_end,txt:(e.made?(e.three?'Made 3 ✓':'Made 2 ✓'):(e.blocked?'Blocked ✗':'Missed ✗'))+(e.fouled?' (fouled)':''),c:e.made?'#1a7f37':'#c62828'}}))).sort((a,b)=>a.t-b.t);
  if(!items.length){const q=document.createElement('p');q.className='cap';q.textContent='SkillCorner marked no actions in this possession.';el.appendChild(q);return;}
  const ul=document.createElement('ul');ul.className='vx-feed';items.forEach(a=>{const li=document.createElement('li');li.dataset.t=a.t;const tt=document.createElement('span');tt.className='cap';tt.textContent=a.t.toFixed(1)+' s';
    const k=document.createElement('b');k.textContent=a.k;const x=document.createElement('span');x.textContent=' '+a.x;li.append(tt,k,x);
    if(a.res){const rs=document.createElement('b');rs.className='res';rs.dataset.te=a.res.te;rs.dataset.txt=a.res.txt;rs.dataset.c=a.res.c;li.appendChild(rs);}
    li.addEventListener('click',()=>{const R=AXV.rowsOf(AXV.play);AXV.stop();AXV.set(Math.max(0,R.findIndex(r=>+r.t>=a.t-1e-9)));});ul.appendChild(li);});el.appendChild(ul);
  const R=AXV.rowsOf(AXV.play);if(R.length)AXV.set(AXV.i);});

if(!window.__vxSpace){window.__vxSpace=1;const isSpace=e=>e.code==='Space'||e.key===' '||e.key==='Spacebar';
  window.addEventListener('keydown',e=>{if(!isSpace(e))return;e.preventDefault();e.stopPropagation();if(e.repeat)return;AXV.timer?AXV.stop():AXV.start();},true);
  window.addEventListener('keyup',e=>{if(isSpace(e)){e.preventDefault();e.stopPropagation();}},true);
  window.addEventListener('keypress',e=>{if(isSpace(e)){e.preventDefault();e.stopPropagation();}},true);}

dash.draw('vachart',el=>{const R=AXV.rowsOf(AXV.play),M=AXV.va(AXV.play);if(!R.length||!M)return AX.fail(el,'va');AX.ok(el);el.replaceChildren();el.classList.add('vx-live');const p=AXV.P(),L=AXV.L(p);
  const RH=46,LW=160,VW=58,W=el.clientWidth||520,m={t:34,b:22},H=m.t+5*RH+m.b,tmax=d3.max(R,r=>+r.t)||1;
  const D=R.map(r=>{const x0=M.get(+r.i);return {t:+r.t,d:x0?+x0.d:0,h:+r.h,v:[0,1,2,3,4].map(q=>x0?+x0['v'+q]:0)};});
  const lim=Math.max(.08,d3.quantile(D.flatMap(d=>d.v.map(Math.abs)),.99)||.08);
  const svg=d3.select(el).append('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label','Value added for each attacker over the last second, one row per player');
  const x=d3.scaleLinear().domain([0,tmax]).range([LW,W-VW]);
  svg.append('g').attr('transform',`translate(0,${m.t+5*RH})`).call(d3.axisBottom(x).ticks(8).tickFormat(t=>t+' s')).call(g=>g.select('.domain').remove());
  const rows=[];
  [0,1,2,3,4].forEach(q=>{const y0=m.t+q*RH,mid=y0+RH/2,y=d3.scaleLinear().domain([-lim,lim]).range([y0+RH-3,y0+3]);const col=AXV.PC[q];
    const g=svg.append('g').attr('class','vx-varow');
    const bg=g.append('rect').attr('x',0).attr('y',y0).attr('width',W).attr('height',RH).style('fill',col).style('opacity',0);
    g.append('line').attr('x1',LW).attr('x2',W-VW).attr('y1',mid).attr('y2',mid).style('stroke','var(--cds-chart-grid)');
    const cl=v=>Math.max(-lim,Math.min(lim,v));const pos=d3.area().x(d=>x(d.t)).y0(mid).y1(d=>y(Math.max(0,cl(d.v[q])))),neg=d3.area().x(d=>x(d.t)).y0(mid).y1(d=>y(Math.min(0,cl(d.v[q]))));
    g.append('path').datum(D).attr('d',pos).style('fill',col).style('opacity',.75);
    g.append('path').datum(D).attr('d',neg).style('fill','#c62828').style('opacity',.45);
    g.append('path').datum(D).attr('d',d3.line().x(d=>x(d.t)).y(d=>y(cl(d.v[q])))).style('fill','none').style('stroke',col).attr('stroke-width',1.2);
    D.forEach((d,k)=>{if(!d.d)return;let hq=-1;for(let j=k;j>=Math.max(0,k-5);j--){if(D[j].h>=0){hq=D[j].h;break;}}if(hq!==q)return;
      g.append('line').attr('class','vx-drib').attr('x1',x(d.t)).attr('x2',x(d.t)).attr('y1',y0+RH-7).attr('y2',y0+RH-1).style('stroke','var(--color-fg)').attr('stroke-width',1.2).style('opacity',.55);});
    g.append('rect').attr('x',4).attr('y',mid-6).attr('width',10).attr('height',12).attr('rx',2).style('fill',col);
    const lj=L[q]?L[q].jersey:'',ln=L[q]?L[q].name:'';const nm=ln.length>15?ln.slice(0,14)+'…':ln;
    const lab=g.append('text').attr('x',19).attr('y',mid).attr('dominant-baseline','central').style('font-size','12px').style('fill','var(--color-fg)').text(`#${lj} ${nm}`);
    lab.append('title').text(`#${lj} ${ln}`);
    const val=g.append('text').attr('x',W-4).attr('y',mid).attr('text-anchor','end').attr('dominant-baseline','central').style('font-size','13px').style('font-weight',700).style('font-variant-numeric','tabular-nums');
    [[0,LW],[W-VW,VW]].forEach(([xa,wa])=>g.append('rect').attr('x',xa).attr('y',y0).attr('width',wa).attr('height',RH).style('fill','transparent').style('cursor','pointer').on('click',()=>AXV.bdOpen(q)).append('title').text('Click for this player\u2019s value breakdown'));
    rows.push({bg,lab,val});});AXV.vaRows=rows;
  {const tmx=tmax,yb=m.t+5*RH,g=svg.append('g'),lane=svg.append('g');
   const AB={'Pick and roll':'PnR','Handoff':'DHO','Off-ball screen':'Screen','Drive':'Drive','Isolation':'Iso','Post-up':'Post','Closeout':'Close'};let lastX=-1e9,row=0;
   AXV.A(p).forEach(a=>{const xx=x(Math.min(a.t,tmx));row=xx-lastX<34?(row+1)%2:0;lastX=xx;const yy=2+row*11;
     const gg=lane.append('g').style('cursor','pointer');gg.append('line').attr('x1',xx).attr('x2',xx).attr('y1',yy+8).attr('y2',m.t).style('stroke','var(--color-fg-muted)').attr('stroke-width',1);
     gg.append('text').attr('x',xx+2).attr('y',yy+7).style('font-size','9.5px').style('fill','var(--color-fg)').text(AB[a.kind]||a.kind);gg.append('title').text(`${a.t.toFixed(1)} s · ${a.kind}: ${a.text}`);
     gg.on('click',()=>{AXV.stop();AXV.set(Math.max(0,R.findIndex(r=>+r.t>=a.t-1e-9)));});});
   AXV.S(p).forEach(e=>{const v=Math.min(e.t,tmx),ve=Math.min(e.t_end,tmx),c=e.made?'#1a7f37':'#c62828';
     g.append('rect').attr('x',x(v)).attr('width',Math.max(1,x(ve)-x(v))).attr('y',m.t).attr('height',yb-m.t).style('fill','var(--color-fg-muted)').style('opacity',.08);
     g.append('line').attr('x1',x(v)).attr('x2',x(v)).attr('y1',m.t).attr('y2',yb).style('stroke','var(--color-fg)').attr('stroke-dasharray','3 2').attr('stroke-width',1.5);
     g.append('text').attr('x',x(v)-3).attr('y',m.t-3).attr('text-anchor','end').style('font-size','10.5px').style('font-weight',700).style('fill','var(--color-fg)').text('Shot');
     const rg=g.append('g').attr('class','vx-res').attr('data-te',e.t_end);rg.append('line').attr('x1',x(ve)).attr('x2',x(ve)).attr('y1',m.t).attr('y2',yb).style('stroke',c).attr('stroke-width',2.5);
     rg.append('text').attr('x',Math.min(x(ve)+3,W-VW-2)).attr('y',m.t+11).attr('text-anchor',x(ve)>W-VW-70?'end':'start').style('fill',c).style('font-weight',700).style('font-size','11px').text(e.made?(e.three?'Made 3 ✓':'Made 2 ✓'):(e.blocked?'Blocked ✗':'Missed ✗'));});
   if(p&&p.passes)String(p.passes).split(';').filter(s=>s!==''&&+s<=tmx).forEach(s=>g.append('line').attr('x1',x(+s)).attr('x2',x(+s)).attr('y1',yb-6).attr('y2',yb+2).style('stroke','var(--color-fg-muted)').attr('stroke-width',1.5));}
  const cur=svg.append('line').attr('class','vx-cursor').attr('y1',m.t).attr('y2',m.t+5*RH).style('stroke','var(--color-fg)').attr('stroke-width',1.5);cur.node().__x=x;
  AXV.vaUpd=r=>{const x0=M.get(+r.i);if(!x0)return;const v=[0,1,2,3,4].map(q=>+x0['v'+q]);let best=-1,bv=0.005;v.forEach((a,q)=>{if(a>bv){bv=a;best=q;}});
    AXV.vaBest=best;rows.forEach((o,q)=>{o.val.text((q===best?'▲ ':'')+(Math.abs(v[q])<0.005?'0.00':AXV.fv(v[q]))).style('fill',v[q]>0.005?'#2b8a3e':v[q]<-0.005?'#c62828':'var(--color-fg-muted)');o.bg.style('opacity',q===AXV.sel?.2:0);o.lab.style('font-weight',q===AXV.sel?700:400);});if(AXV.bdQ!=null&&AXV.bdS==='now')AXV.bdDraw();if(AXV.ptUpd)AXV.ptUpd(r);if(AXV.stripUpd)AXV.stripUpd(r);if(AXV.sbUpd)AXV.sbUpd(r);};
  const tip=AX.tip(el);svg.append('rect').attr('x',LW).attr('y',m.t).attr('width',W-VW-LW).attr('height',5*RH).style('fill','transparent').style('cursor','pointer')
    .on('mousemove',ev=>{const [px,py]=d3.pointer(ev);const tt=x.invert(px),q=Math.max(0,Math.min(4,Math.floor((py-m.t)/RH)));const d=D.reduce((a,b)=>Math.abs(b.t-tt)<Math.abs(a.t-tt)?b:a);
      AX.show(el,tip,[`${d.t.toFixed(1)} s`+(d.d?` · dribble ${d.d} of this touch`:''),`#${L[q]?L[q].jersey:''} ${L[q]?L[q].name:''}: ${AXV.fv(d.v[q])}`],ev);})
    .on('mouseleave',()=>{tip.hidden=true;}).on('click',ev=>{const tt=x.invert(d3.pointer(ev)[0]);AXV.stop();const k=R.findIndex(r=>Math.abs(+r.t-tt)<0.11);AXV.set(k>=0?k:AXV.i);});
  AXV.set(AXV.i);});
/* AX8I: value-added breakdown pop-up (exact split of the kept model into its parts) */
AXV.PN=[['Getting open','space gained from the nearest defender'],['Toward the rim','ground gained toward the basket'],['Space beyond the arc','open space while outside the 3-point line'],['Spacing','distance kept from teammates, stepping out beyond the arc'],['Dribbling','extra value of ground gained on the dribble'],['Passing','advantage handed to a teammate with each pass (credited to the passer)']];
AXV.partsCache={};AXV.parts=p=>{if(AXV.partsCache[p])return AXV.partsCache[p];const V=AX.rows('va');if(!V)return null;const m=new Map();V.forEach(r=>{if(+r.play===+p&&r.c)m.set(+r.i,String(r.c).split(',').map(x=>(+x)/1e5));});AXV.partsCache[p]=m;return m;};
AXV.span=(q,s)=>{const R=AXV.rowsOf(AXV.play),M=AXV.parts(AXV.play),o=[0,0,0,0,0,0];if(!M)return o;R.forEach(r=>{const t=+r.t;if(!(t>s.a+1e-9&&t<=s.b+1e-9))return;const c=M.get(+r.i);if(!c)return;for(let j=0;j<6;j++)o[j]+=c[q*6+j];});return o;};
AXV.spans=()=>{const R=AXV.rowsOf(AXV.play);if(!R.length)return [];const r=R[Math.max(0,Math.min(R.length-1,AXV.i))],t=+r.t,tmax=+R[R.length-1].t,dt=0.2;const S=[{id:'now',lab:'Last second',sub:`${Math.max(0,t-1).toFixed(1)}–${t.toFixed(1)} s, live`,a:t-1+dt/2,b:t+dt/2}];
  AXV.W(AXV.P()).slice().sort((a,c)=>a.t0-c.t0).forEach((w,n)=>S.push({id:'w'+n,w,lab:`${w.kind==='Separation'?'Space (9 ft+)':'Defender beaten'} window`,sub:`${w.t0.toFixed(1)}–${w.t1.toFixed(1)} s`,a:w.t0+dt/2,b:w.t1+dt/2}));
  S.push({id:'all',lab:'Whole possession',sub:`0–${tmax.toFixed(1)} s`,a:-1,b:tmax+1});return S;};
AXV.bdOpen=q=>{AXV.bdQ=q;AXV.sel=q;if(AXV.pq!==q&&AXV.ptRender){AXV.pq=q;AXV.ptRender();}if(AXV.selMark)AXV.selMark();const S=AXV.spans();if(!AXV.bdS||!S.find(s=>s.id===AXV.bdS)){const R=AXV.rowsOf(AXV.play),t=R.length?+R[Math.max(0,AXV.i)].t:0;const sel=AXV.selWin?S.find(s=>s.w&&s.w.t0===AXV.selWin.t0&&s.w.kind===AXV.selWin.kind):null;const cur=S.find(s=>s.w&&t>=s.w.t0-1e-9&&t<=s.w.t1+1e-9);AXV.bdS=(sel||cur||S[0]).id;}AXV.bdDraw();};
AXV.bdClose=()=>{AXV.bdQ=null;const o=document.querySelector('.ax .vx-bd');if(o)o.remove();};
AXV.bdDraw=()=>{const q=AXV.bdQ;if(q==null)return;const p=AXV.P(),L=AXV.L(p),S=AXV.spans(),s=S.find(x=>x.id===AXV.bdS)||S[0];AXV.bdS=s.id;const v=AXV.span(q,s),tot=v.reduce((a,b)=>a+b,0);
  const o=document.querySelector('.ax .vx-bdpanel');if(!o)return;o.replaceChildren();
  const card=document.createElement('div');card.className='vx-bdcard';card.setAttribute('role','dialog');card.setAttribute('aria-label','Value added breakdown');o.appendChild(card);
  const hd=document.createElement('div');hd.className='vx-bdhd';const sw=document.createElement('span');sw.className='vx-bdsw';sw.style.background=AXV.PC[q];const nm=document.createElement('b');nm.textContent=`#${L[q]?L[q].jersey:''} ${L[q]?L[q].name:''}`;
  const pv=document.createElement('button');pv.className='vx-bdnav';pv.textContent='‹';pv.title='Previous attacker';pv.onclick=()=>AXV.select((q+4)%5);const nx=document.createElement('button');nx.className='vx-bdnav';nx.textContent='›';nx.title='Next attacker';nx.onclick=()=>AXV.select((q+1)%5);
  const hint=document.createElement('span');hint.className='cap';hint.textContent='Value breakdown';hd.append(sw,nm,hint,pv,nx);card.appendChild(hd);
  const tabs=document.createElement('div');tabs.className='vx-bdtabs';S.forEach(z=>{const b=document.createElement('button');b.className='vx-bdtab'+(z.id===s.id?' on':'');b.innerHTML='';const l1=document.createElement('span');l1.textContent=z.lab;const l2=document.createElement('small');l2.textContent=z.sub;b.append(l1,l2);b.onclick=()=>{AXV.bdS=z.id;AXV.bdDraw();};tabs.appendChild(b);});card.appendChild(tabs);
  const big=document.createElement('div');big.className='vx-bdtot';const bn=document.createElement('span');bn.className='n';bn.textContent=(tot>0?'+':'')+tot.toFixed(3);bn.style.color=tot>0.0005?'#2b8a3e':tot<-0.0005?'#c62828':'var(--color-fg-muted)';const bl=document.createElement('span');bl.className='cap';bl.textContent=' expected points added, '+s.lab.toLowerCase()+' ('+s.sub+')';big.append(bn,bl);card.appendChild(big);
  const eq=document.createElement('div');eq.className='vx-bdeq';const nz=v.map((a,j)=>[a,j]).filter(([a])=>Math.abs(a)>=0.0005);
  if(!nz.length){eq.textContent='No measurable change in this span.';}else{nz.forEach(([a,j],n)=>{if(n){const op=document.createElement('span');op.className='op';op.textContent=a<0?'−':'+';eq.appendChild(op);}const c=document.createElement('span');c.className='chip '+(a>0?'pos':'neg');c.textContent=`${n===0&&a<0?'−':''}${Math.abs(a).toFixed(3)} ${AXV.PN[j][0].toLowerCase()}`;eq.appendChild(c);});const op=document.createElement('span');op.className='op';op.textContent='=';const c=document.createElement('span');c.className='chip tot';c.textContent=(tot>0?'+':tot<0?'−':'')+Math.abs(tot).toFixed(3);eq.append(op,c);}card.appendChild(eq);
  const lim=Math.max(0.01,...v.map(Math.abs));const tb=document.createElement('div');tb.className='vx-bdbars';
  v.forEach((a,j)=>{const r=document.createElement('div');r.className='vx-bdrow'+(Math.abs(a)<0.0005?' zero':'');const lb=document.createElement('div');lb.className='lb';const t1=document.createElement('b');t1.textContent=AXV.PN[j][0];const t2=document.createElement('small');t2.textContent=AXV.PN[j][1];lb.append(t1,t2);
    const tr=document.createElement('div');tr.className='tr';const mid=document.createElement('i');mid.className='mid';const f=document.createElement('i');f.className='f '+(a>=0?'pos':'neg');const w=Math.abs(a)/lim*50;f.style.width=w+'%';f.style.left=a>=0?'50%':(50-w)+'%';if(a>=0)f.style.background=AXV.PC[q];tr.append(mid,f);
    const vv=document.createElement('div');vv.className='vv';vv.textContent=Math.abs(a)<0.0005?'0.000':(a>0?'+':'−')+Math.abs(a).toFixed(3);vv.style.color=a>0.0005?'#2b8a3e':a<-0.0005?'#c62828':'var(--color-fg-muted)';
    const sh=document.createElement('div');sh.className='sh';const ab=v.reduce((x,y)=>x+Math.abs(y),0);sh.textContent=ab>0.0005&&Math.abs(a)>=0.0005?Math.round(Math.abs(a)/ab*100)+'%':'';r.append(lb,tr,vv,sh);tb.appendChild(r);});card.appendChild(tb);
  const ft=document.createElement('p');ft.className='cap vx-bdft';ft.textContent='Expected points. Each part is the kept model\u2019s weight times the change in that measure, so the parts add up exactly to the total; % is each part\u2019s share of all movement in the value. A pass counts for the passer at the release. Tested on unseen games; not causal and not a player rating.';card.appendChild(ft);};

/* AX8I: continuous parts chart for one attacker (rolling last second, same as the value chart) */
dash.draw('partschart',el=>{const R=AXV.rowsOf(AXV.play),M=AXV.parts(AXV.play);if(!R.length||!M)return AX.fail(el,'va');AX.ok(el);el.classList.add('vx-live');
  const p=AXV.P(),L=AXV.L(p);if(AXV.pq==null)AXV.pq=0;
  const render=()=>{el.replaceChildren();const q=AXV.pq,col=AXV.PC[q];
    const chips=document.createElement('div');chips.className='vx-pchips';[0,1,2,3,4].forEach(i=>{const b=document.createElement('button');b.className='vx-pchip'+(i===q?' on':'');const sw=document.createElement('span');sw.className='vx-bdsw';sw.style.background=AXV.PC[i];const t=document.createElement('span');t.textContent=`#${L[i]?L[i].jersey:''} ${L[i]?L[i].name:''}`;b.append(sw,t);b.onclick=()=>AXV.select(i);chips.appendChild(b);});el.appendChild(chips);
    const steps=R.map(r=>M.get(+r.i)||new Array(30).fill(0));
    const D=R.map((r,k)=>{const v=[0,0,0,0,0,0];if(k>0)for(let j=Math.max(1,k-4);j<=k;j++)for(let c=0;c<6;c++)v[c]+=steps[j][q*6+c];return {t:+r.t,v};});
    const RH=40,LW=170,VW=58,W=el.clientWidth||520,m={t:6,b:22},H=m.t+6*RH+m.b,tmax=d3.max(R,r=>+r.t)||1;
    const lim=Math.max(.02,d3.quantile(D.flatMap(d=>d.v.map(Math.abs)),.995)||.02);
    const svg=d3.select(el).append('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label','Value added by part for the selected attacker, last second, over the possession');
    const x=d3.scaleLinear().domain([0,tmax]).range([LW,W-VW]);
    svg.append('g').attr('transform',`translate(0,${m.t+6*RH})`).call(d3.axisBottom(x).ticks(8).tickFormat(t=>t+' s')).call(g=>g.select('.domain').remove());
    const rows=[];
    AXV.PN.forEach(([nm,ds],c)=>{const y0=m.t+c*RH,mid=y0+RH/2,y=d3.scaleLinear().domain([-lim,lim]).range([y0+RH-3,y0+3]);const g=svg.append('g');
      const bg=g.append('rect').attr('x',0).attr('y',y0).attr('width',W).attr('height',RH).style('fill',col).style('opacity',0);
      g.append('line').attr('x1',LW).attr('x2',W-VW).attr('y1',mid).attr('y2',mid).style('stroke','var(--cds-chart-grid)');
      const cl=v=>Math.max(-lim,Math.min(lim,v));
      g.append('path').datum(D).attr('d',d3.area().x(d=>x(d.t)).y0(mid).y1(d=>y(Math.max(0,cl(d.v[c]))))).style('fill',col).style('opacity',.75);
      g.append('path').datum(D).attr('d',d3.area().x(d=>x(d.t)).y0(mid).y1(d=>y(Math.min(0,cl(d.v[c]))))).style('fill','#c62828').style('opacity',.45);
      g.append('path').datum(D).attr('d',d3.line().x(d=>x(d.t)).y(d=>y(cl(d.v[c])))).style('fill','none').style('stroke',col).attr('stroke-width',1.2);
      const lab=g.append('text').attr('x',4).attr('y',mid-5).style('font-size','12px').style('fill','var(--color-fg)').text(nm);
      g.append('text').attr('x',4).attr('y',mid+9).style('font-size','9.5px').style('fill','var(--color-fg-muted)').text(ds.length>34?ds.slice(0,33)+'…':ds).append('title').text(ds);
      const val=g.append('text').attr('x',W-4).attr('y',mid).attr('text-anchor','end').attr('dominant-baseline','central').style('font-size','13px').style('font-weight',700).style('font-variant-numeric','tabular-nums');
      rows.push({bg,lab,val});});
    AXV.S(p).forEach(e=>{const v=Math.min(e.t,tmax);svg.append('line').attr('x1',x(v)).attr('x2',x(v)).attr('y1',m.t).attr('y2',m.t+6*RH).style('stroke','var(--color-fg)').attr('stroke-dasharray','3 2').attr('stroke-width',1.2).style('opacity',.6);});
    const cur=svg.append('line').attr('class','vx-cursor').attr('y1',m.t).attr('y2',m.t+6*RH).style('stroke','var(--color-fg)').attr('stroke-width',1.5);cur.node().__x=x;
    AXV.ptUpd=r=>{const k=R.findIndex(z=>+z.i===+r.i);if(k<0)return;const v=D[k].v;let best=-1,bv=0.0015;v.forEach((a,c)=>{if(Math.abs(a)>bv){bv=Math.abs(a);best=c;}});
      rows.forEach((o,c)=>{o.val.text(Math.abs(v[c])<0.0005?'0.000':(v[c]>0?'+':'−')+Math.abs(v[c]).toFixed(3)).style('fill',v[c]>0.0005?'#2b8a3e':v[c]<-0.0005?'#c62828':'var(--color-fg-muted)');o.bg.style('opacity',c===best?.14:0);o.lab.style('font-weight',c===best?700:400);});};
    const tip=AX.tip(el);svg.append('rect').attr('x',LW).attr('y',m.t).attr('width',W-VW-LW).attr('height',6*RH).style('fill','transparent').style('cursor','pointer')
      .on('mousemove',ev=>{const [px,py]=d3.pointer(ev);const tt=x.invert(px),c=Math.max(0,Math.min(5,Math.floor((py-m.t)/RH)));const d=D.reduce((a,b)=>Math.abs(b.t-tt)<Math.abs(a.t-tt)?b:a);
        AX.show(el,tip,[`${d.t.toFixed(1)} s · #${L[q]?L[q].jersey:''} ${L[q]?L[q].name:''}`,`${AXV.PN[c][0]}: ${(d.v[c]>0?'+':'')+d.v[c].toFixed(3)}`,`All parts: ${AXV.fv(d.v.reduce((a,b)=>a+b,0))}`],ev);})
      .on('mouseleave',()=>AX.hide&&AX.hide(tip))
      .on('click',ev=>{const [px]=d3.pointer(ev);const tt=x.invert(px);AXV.stop();AXV.set(Math.max(0,R.findIndex(r=>+r.t>=tt-0.1)));});
    const ri=R[Math.max(0,Math.min(R.length-1,AXV.i))];if(ri)AXV.ptUpd(ri);};
  AXV.ptRender=render;render();});

dash.draw('bdpanel',el=>{const R=AXV.rowsOf(AXV.play),M=AXV.parts(AXV.play);if(!R.length||!M)return AX.fail(el,'va');AX.ok(el);if(!el.classList.contains('vx-bdpanel'))el.classList.add('vx-bdpanel');AXV.bdS=null;AXV.selWin=null;AXV.bdOpen(AXV.bdQ==null?(AXV.pq||0):AXV.bdQ);});

AXV.select=q=>{AXV.bdOpen(q);};
AXV.selMark=()=>{const q=AXV.sel;if(q==null)return;
  document.querySelectorAll('.ax .vx-lineup li').forEach(li=>{const on=li.dataset.slot!=='d'&&+li.dataset.slot===q;li.classList.toggle('sel',on);li.style.setProperty('--selc',AXV.PC[+li.dataset.slot]||'var(--color-fg)');});
  if(AXV.vaRows)AXV.vaRows.forEach((o,k)=>{o.bg.style('opacity',k===q?.2:0);o.lab.style('font-weight',k===q?700:400);});
  document.querySelectorAll('.ax .vx-court svg .pl').forEach((c,k)=>{if(k<5){c.style.stroke=k===q?AXV.PC[q]:'var(--color-panel)';c.setAttribute('stroke-width',k===q?3:1);}});
  document.querySelectorAll('.ax .vx-pchip').forEach((b,k)=>b.classList.toggle('on',k===q));};

AXV.netCache={};AXV.net=p=>{if(AXV.netCache[p])return AXV.netCache[p];const M=AXV.parts(p);if(!M||!M.size)return null;const o=[0,0,0,0,0];M.forEach(c=>{for(let q=0;q<5;q++)for(let j=0;j<6;j++)o[q]+=c[q*6+j];});AXV.netCache[p]=o;return o;};

/* compact advantage-window strip under the game picker */
dash.draw('advstrip',el=>{const p=AXV.P();el.replaceChildren();if(!p)return;const W=AXV.W(p).slice().sort((a,c)=>a.t0-c.t0);
  const lab=document.createElement('span');lab.className='vx-slab';lab.textContent=W.length?'Advantage windows':'No advantage window';el.appendChild(lab);
  const chips=[];W.forEach(w=>{const b=document.createElement('button');b.className='vx-wchip';const k=w.kind==='Separation'?'Space':'Defender beaten';
    const how=w.how==='defence recovered'?'defence recovered':w.how==='ball moved'?'ball moved':'possession ended';
    const t=document.createElement('b');t.textContent=`${w.t0.toFixed(1)}–${w.t1.toFixed(1)} s`;const d=document.createElement('span');d.textContent=` ${k} · ${how}`;b.append(t,d);
    b.title=`${k} advantage from ${w.t0.toFixed(1)} s to ${w.t1.toFixed(1)} s (${w.dur.toFixed(1)} s); ${how}. Click to jump there and show it in the breakdown panel.`;
    b.onclick=()=>{AXV.selWin=w;AXV.bdS=null;if(AXV.bdQ!=null)AXV.bdOpen(AXV.bdQ);const R=AXV.rowsOf(AXV.play);AXV.stop();AXV.set(Math.max(0,R.findIndex(r=>+r.t>=w.t0-1e-9)));};
    el.appendChild(b);chips.push([b,w]);});
  const end=document.createElement('span');end.className='vx-wend';el.appendChild(end);
  const S=AXV.S(p),last=S.length?S[S.length-1]:null;const OUT={FOU:'Foul',TO:'Turnover','Out of Bounds':'Out of bounds'};
  AXV.stripUpd=r=>{const t=+r.t;chips.forEach(([b,w])=>b.classList.toggle('now',t>=w.t0-1e-9&&t<=w.t1+1e-9));
    if(last){const RR=AXV.rowsOf(AXV.play),tm=RR.length?+RR[RR.length-1].t:0;const shown=AXV.spoil||t>=Math.min(last.t_end,tm)-1e-9;end.replaceChildren();const a=document.createElement('span');a.className='cap';a.textContent='Ended: ';const v=document.createElement('b');
      if(shown){v.textContent=`${last.made?(last.three?'made 3':'made 2'):(last.blocked?'blocked shot':'missed '+(last.three?'3':'2'))} at ${last.t.toFixed(1)} s`;v.style.color=last.made?'#2b8a3e':'#c62828';}
      else{v.textContent=`shot at ${last.t.toFixed(1)} s`;const h=document.createElement('span');h.className='cap';h.textContent=' (result hidden until it lands)';end.append(a,v,h);return;}
      end.append(a,v);}
    else{end.replaceChildren();const a=document.createElement('span');a.className='cap';a.textContent='Ended: ';const v=document.createElement('b');v.textContent=(OUT[p.outcome]||p.outcome||'no shot').toLowerCase();end.append(a,v);}};
  const R=AXV.rowsOf(AXV.play);if(R.length)AXV.stripUpd(R[Math.max(0,Math.min(R.length-1,AXV.i))]);});

/* scoreboard: score at the start of the possession, period, live game clock (SkillCorner tracking gameClock) */
AXV.gcf=v=>{if(v===null||v===undefined||v==='')return '—';v=+v;if(v<60)return v.toFixed(1);const m=Math.floor(v/60),x=Math.floor(v-m*60);return m+':'+String(x).padStart(2,'0');};
dash.draw('scoreboard',el=>{const p=AXV.P();el.replaceChildren();if(!p)return;const mk=(c,t)=>{const s=document.createElement('span');s.className=c;s.textContent=t;el.appendChild(s);return s;};
  mk('tm',p.offence).title=p.offence+' (offence)';mk('sc',`${p.off_score??'—'} – ${p.def_score??'—'}`);mk('tm',p.defence).title=p.defence+' (defence)';
  mk('pd',+p.period<=4?'Q'+p.period:'OT'+(+p.period-4));const gc=mk('gc','—');gc.title='Game clock (SkillCorner tracking)';
  const sm=document.createElement('small');sm.textContent='Score at the start of the possession · offence first · game clock live';el.appendChild(sm);
  AXV.sbUpd=r=>{gc.textContent=AXV.gcf(r.gc);};const R=AXV.rowsOf(AXV.play);if(R.length)AXV.sbUpd(R[Math.max(0,Math.min(R.length-1,AXV.i))]);});
/* keep the layout's proportions on screens wider than the reference width: scale the whole tool uniformly */
(function(){const REF=1080;const ax=document.querySelector('.ax');if(!ax||!window.ResizeObserver)return;const host=ax.parentElement;
  const fit=()=>{const cs=getComputedStyle(host),W=host.clientWidth-parseFloat(cs.paddingLeft||0)-parseFloat(cs.paddingRight||0);
    if(W>REF+8){const k=Math.min(2,W/REF);ax.style.width=REF+'px';ax.style.maxWidth=REF+'px';ax.style.margin='0';ax.style.transformOrigin='0 0';ax.style.transform=`scale(${k})`;ax.style.marginBottom=(ax.offsetHeight*(k-1))+'px';if(k<W/REF)ax.style.marginLeft=((W-REF*k)/2)+'px';}
    else{ax.style.width='';ax.style.maxWidth='';ax.style.margin='';ax.style.transform='';ax.style.marginBottom='';}};
  let raf=0;const go=()=>{cancelAnimationFrame(raf);raf=requestAnimationFrame(fit);};new ResizeObserver(go).observe(host);new ResizeObserver(go).observe(ax);window.addEventListener('resize',go);go();})();
