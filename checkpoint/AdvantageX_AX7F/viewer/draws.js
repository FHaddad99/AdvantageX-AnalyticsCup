window.AXV=window.AXV||{play:1,i:0,timer:null,speed:1};
AXV.rowsOf=p=>{const E=new Map((AX.rows('expected')||[]).filter(r=>+r.play===p).map(r=>[+r.i,r.exp_sep]));return (AX.rows('states')||[]).filter(r=>+r.play===p).sort((a,b)=>a.i-b.i).map(r=>({...r,exp_sep:E.has(+r.i)?E.get(+r.i):null}));};
AXV.set=i=>{const R=AXV.rowsOf(AXV.play);if(!R.length)return;AXV.i=Math.max(0,Math.min(R.length-1,i));const r=R[AXV.i];
  const c=AXV.ctl;if(c){c.scrub.max=R.length-1;c.scrub.value=AXV.i;c.time.textContent=(+r.t).toFixed(1)+' s · shot clock '+(+r.sc).toFixed(0);}
  document.querySelectorAll('.vx-court svg .pl').forEach((el,k)=>{el.setAttribute('cx',AXV.sx(+r['x'+k]));el.setAttribute('cy',AXV.sy(+r['y'+k]));});
  document.querySelectorAll('.vx-court svg .ring').forEach(el=>{el.setAttribute('cx',AXV.sx(+r['x'+r.c]));el.setAttribute('cy',AXV.sy(+r['y'+r.c]));});
  document.querySelectorAll('.vx-cursor').forEach(l=>{const x=l.__x;if(x){l.setAttribute('x1',x(+r.t));l.setAttribute('x2',x(+r.t));}});};
AXV.stop=()=>{if(AXV.timer){clearInterval(AXV.timer);AXV.timer=null;}if(AXV.ctl)AXV.ctl.btn.textContent='Play';};
AXV.start=()=>{AXV.stop();const R=AXV.rowsOf(AXV.play);if(AXV.i>=R.length-1)AXV.set(0);if(AXV.ctl)AXV.ctl.btn.textContent='Pause';
  AXV.timer=setInterval(()=>{const R2=AXV.rowsOf(AXV.play);if(AXV.i>=R2.length-1){AXV.stop();return;}AXV.set(AXV.i+1);},200/AXV.speed);};
dash.draw('controls',{mount(el){el.replaceChildren();
  const btn=document.createElement('button');btn.type='button';btn.className='vx-btn';btn.textContent='Play';btn.addEventListener('click',()=>AXV.timer?AXV.stop():AXV.start());
  const scrub=document.createElement('input');scrub.type='range';scrub.min=0;scrub.max=1;scrub.step=1;scrub.value=0;scrub.setAttribute('aria-label','Time in possession');scrub.addEventListener('input',e=>{AXV.stop();AXV.set(+e.target.value);});
  const time=document.createElement('span');time.className='cap';time.textContent='0.0 s';
  const sp=document.createElement('select');sp.setAttribute('aria-label','Speed');[['1','1×'],['0.5','0.5×'],['2','2×']].forEach(([v,t])=>sp.appendChild(new Option(t,v)));sp.addEventListener('change',e=>{AXV.speed=+e.target.value;if(AXV.timer)AXV.start();});
  el.append(btn,scrub,time,sp);AXV.ctl={btn,scrub,time};return AXV.ctl;},
  update(el,made){AXV.ctl=made;AXV.set(AXV.i);},unmount(){AXV.stop();AXV.ctl=null;}});
AXV.choose=p=>{AXV.stop();AXV.play=p;AXV.i=0;['playbtns','playinfo','pscore','court','epline','traces','controls'].forEach(k=>dash.draw(k));};
dash.draw('playbtns',el=>{const P=AX.rows('plays');if(!P){el.textContent='—';return;}el.replaceChildren();P.forEach(p=>{const b=document.createElement('button');b.type='button';b.className='vx-btn'+(+p.play===AXV.play?' on':'');b.textContent=`${p.play}. ${p.kind}`;b.addEventListener('click',()=>AXV.choose(+p.play));el.appendChild(b);});});
dash.draw('playinfo',el=>{const P=AX.rows('plays');const p=P&&P.find(q=>+q.play===AXV.play);if(!p){el.textContent='—';return;}
  el.textContent=`${p.offence} attacking ${p.defence} · game ${p.game}, period ${p.period} · ${p.seconds} s tracked · ${p.points} point${+p.points===1?'':'s'} scored`+(p.shots?` · shot at ${String(p.shots).split(';').join(', ')} s`:'');
  const f=document.getElementById('vx-trans');if(f)f.hidden=!(p.transition===true||p.transition==='true');});
dash.draw('court',el=>{const R=AXV.rowsOf(AXV.play);if(!R.length)return AX.fail(el,'states');AX.ok(el);
  const W=el.clientWidth||340,H=Math.round(W*0.62),x0=-2,x1=49,y0=-26,y1=26;
  const sc=Math.min(W/(x1-x0),H/(y1-y0));AXV.sx=v=>((v-x0)*sc).toFixed(1);AXV.sy=v=>((y1-v)*sc).toFixed(1);
  const svg=d3.select(el).append('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label','Court animation');
  const L='var(--cds-chart-grid)',g=svg.append('g').style('fill','none').style('stroke','var(--cds-chart-reference)').attr('stroke-width',1.2);
  const P=(a,b)=>[+AXV.sx(a),+AXV.sy(b)],rx=41.8,bl=46.97;
  g.append('rect').attr('x',AXV.sx(0)).attr('y',AXV.sy(24.6)).attr('width',(bl)*sc).attr('height',49.2*sc).style('stroke',L);
  g.append('rect').attr('x',AXV.sx(bl-19.03)).attr('y',AXV.sy(8.04)).attr('width',19.03*sc).attr('height',16.08*sc);
  const r3=22.15,cy=21.65,cx=rx-Math.sqrt(r3*r3-cy*cy);
  g.append('path').attr('d',`M${P(bl,cy)} L${P(cx,cy)} A${r3*sc} ${r3*sc} 0 0 0 ${P(cx,-cy)} L${P(bl,-cy)}`);
  g.append('circle').attr('cx',AXV.sx(rx)).attr('cy',AXV.sy(0)).attr('r',.75*sc);
  g.append('path').attr('d',`M${P(0,-6)} A${6*sc} ${6*sc} 0 0 1 ${P(0,6)}`);
  const r=R[Math.min(AXV.i,R.length-1)];
  svg.append('circle').attr('class','ring').attr('r',1.6*sc).style('fill','none').style('stroke','var(--color-fg)').attr('stroke-width',2);
  for(let k=0;k<10;k++)svg.append('circle').attr('class','pl').attr('r',1*sc).style('fill',AX.color(k<5?0:1)).style('stroke','var(--color-panel)').attr('stroke-width',1);
  AXV.set(AXV.i);});
AXV.lineChart=(el,series,H,yd,refs,lab)=>{const R=AXV.rowsOf(AXV.play);if(!R.length)return AX.fail(el,'states');AX.ok(el);
  const W=el.clientWidth||340,m={t:8,r:12,b:28,l:40};const svg=d3.select(el).append('svg').attr('viewBox',`0 0 ${W} ${H}`).attr('role','img').attr('aria-label',lab);
  const x=d3.scaleLinear().domain([0,d3.max(R,r=>+r.t)]).range([m.l,W-m.r]),y=d3.scaleLinear().domain(yd(R)).nice().range([H-m.b,m.t]);
  svg.append('g').attr('transform',`translate(0,${H-m.b})`).call(d3.axisBottom(x).ticks(8).tickFormat(d=>d+' s')).call(g=>g.select('.domain').remove());
  svg.append('g').attr('transform',`translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4)).call(g=>g.select('.domain').remove()).call(g=>g.selectAll('line').attr('x2',W-m.l-m.r).style('stroke','var(--cds-chart-grid)'));
  refs.forEach(v=>svg.append('line').attr('x1',m.l).attr('x2',W-m.r).attr('y1',y(v.y)).attr('y2',y(v.y)).style('stroke',AX.color(v.c)).attr('stroke-dasharray','4 3').style('opacity',.8));
  const P=(AX.rows('plays')||[]).find(q=>+q.play===AXV.play);if(P&&P.shots)String(P.shots).split(';').forEach(s=>{if(+s<=x.domain()[1]+.5)svg.append('line').attr('x1',x(Math.min(+s,x.domain()[1]))).attr('x2',x(Math.min(+s,x.domain()[1]))).attr('y1',m.t).attr('y2',H-m.b).style('stroke','var(--color-fg-muted)').attr('stroke-dasharray','2 2');});
  series.forEach(s=>svg.append('path').datum(R).attr('d',d3.line().defined(r=>r[s.k]!==null&&r[s.k]!==undefined).x(r=>x(+r.t)).y(r=>y(+r[s.k]))).style('fill','none').style('stroke',s.c==='muted'?'var(--cds-chart-muted)':AX.color(s.c)).attr('stroke-width',s.dash?1.6:2.2).attr('stroke-dasharray',s.dash?'5 3':null));
  const cur=svg.append('line').attr('class','vx-cursor').attr('y1',m.t).attr('y2',H-m.b).style('stroke','var(--color-fg)').attr('stroke-width',1.5);cur.node().__x=x;
  const t=AX.tip(el);svg.append('rect').attr('x',m.l).attr('y',m.t).attr('width',W-m.l-m.r).attr('height',H-m.t-m.b).style('fill','transparent')
    .on('mousemove',ev=>{const [mx]=d3.pointer(ev);const tt=x.invert(mx);const r=R.reduce((a,b)=>Math.abs(b.t-tt)<Math.abs(a.t-tt)?b:a);AX.show(el,t,[`${(+r.t).toFixed(1)} s`].concat(series.filter(s=>r[s.k]!==null&&r[s.k]!==undefined).map(s=>`${s.n}: ${(+r[s.k]).toFixed(s.d)}`)),ev);})
    .on('mouseleave',()=>{t.hidden=true;}).on('click',ev=>{const [mx]=d3.pointer(ev);const tt=x.invert(mx);AXV.stop();AXV.set(R.findIndex(r=>r===R.reduce((a,b)=>Math.abs(b.t-tt)<Math.abs(a.t-tt)?b:a)));});
  AXV.set(AXV.i);};
dash.draw('epline',el=>AXV.lineChart(el,[{k:'ep',c:0,n:'Expected points, next 3 s',d:3}],170,R=>[0,Math.max(.6,d3.max(R,r=>+r.ep))],[],'Live advantage line'));
dash.draw('traces',el=>AXV.lineChart(el,[{k:'exp_sep',c:'muted',dash:1,n:'Expected separation (ft)',d:1},{k:'sep',c:2,n:'Separation (ft)',d:1},{k:'gm',c:3,n:'Goal-side margin (ft)',d:1}],190,R=>[Math.min(-2,d3.min(R,r=>+r.gm)),Math.max(12,d3.max(R,r=>Math.max(+r.sep,+r.gm)))],[{y:9,c:2},{y:.45,c:3}],'Recovery traces'));
dash.draw('pscore',el=>{const P=AX.rows('pscores');const p=P&&P.find(q=>+q.play===AXV.play);if(!p){el.textContent='—';return;}
  const f=v=>(v>0?'+':'')+(+v).toFixed(2);const parts=[];
  if(p.def_vs_expected!==undefined&&p.def_vs_expected!==null)parts.push(`Defence recovery vs expected: ${f(p.def_vs_expected)} ft/s (percentile ${p.def_pct})`);
  if(p.off_vs_expected!==undefined&&p.off_vs_expected!==null)parts.push(`ball handler edge creation vs expected: ${f(p.off_vs_expected)} EP per second (percentile ${p.off_pct})`);
  el.textContent=parts.length?parts.join(' · '):'No expectation score for this possession';});
