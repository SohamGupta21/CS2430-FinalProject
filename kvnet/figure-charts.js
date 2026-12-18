// All plotted values come from the Python controller or the recorded experiment.
const charts = {decision: null, recorded: null, segments: 1};
const teal = '#077369', blue = '#3569a0', rust = '#a64725';
const formatColors = {doc_text:blue, doc_kv:'#8063aa', doc_kv_int8:'#c06830',
  doc_kv_int4:'#695538', doc_kv_topk:'#8d6d84'};
const num = v => Number(v).toLocaleString('en-US', {maximumFractionDigits:2});
const series = (label, color, points, dotsOnly=false) => ({label,color,points,dotsOnly});

function chart(id, title, xLabel, yLabel, lines, {logX=false, atX=null, atY=null, integral=false}={}) {
  const node = document.getElementById(id);
  node.replaceChildren();
  const points = lines.flatMap(line=>line.points);
  if (!points.length) {node.textContent='Send a document to add the first measured-in-simulation point.';return}
  const svgNS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNS,'svg');
  svg.setAttribute('viewBox','0 0 720 248');svg.setAttribute('role','img');svg.setAttribute('aria-label',title);
  node.append(svg);
  function draw(tag,attrs,value) {
    const e=document.createElementNS(svgNS,tag);
    for(const [k,v] of Object.entries(attrs)) e.setAttribute(k,v);
    if(value!==undefined)e.textContent=value;
    svg.append(e);return e;
  }
  const left=68,right=698,top=16,bottom=190;
  const xs=points.map(p=>p[0]), ys=points.map(p=>p[1]);
  const xmin=Math.min(...xs), xmax=Math.max(xmin+(integral?1:0.001),...xs);
  const ymax=1.08*Math.max(.01,atY||0,...ys);
  const x=v=>left+(right-left)*(logX?Math.log(v/xmin)/Math.log(xmax/xmin):(v-xmin)/(xmax-xmin));
  const y=v=>bottom-(bottom-top)*v/ymax;
  const label=(px,py,txt,anchor='middle')=>draw('text',{x:px,y:py,'text-anchor':anchor,'font-size':12,fill:'#425966'},txt);
  for(let i=0;i<=4;i++){
    const v=ymax*i/4;
    draw('line',{x1:left,x2:right,y1:y(v),y2:y(v),stroke:'#dbe4e5'});
    label(left-8,y(v)+4,num(v),'end');
  }
  const ticks=new Set();
  for(let i=0;i<=4;i++) {
    let v=logX?xmin*(xmax/xmin)**(i/4):xmin+(xmax-xmin)*i/4;
    if(integral)v=Math.round(v);
    if(!ticks.has(v)&&(!integral||v<=Math.max(...xs)))label(x(v),bottom+18,num(v));
    ticks.add(v);
  }
  label((left+right)/2,238,xLabel); label(left,12,yLabel,'start');
  if(atY!==null)draw('line',{x1:left,x2:right,y1:y(atY),y2:y(atY),stroke:'#425966','stroke-dasharray':'5 4'});
  if(atX!==null&&atX>=xmin&&atX<=xmax)draw('line',{x1:x(atX),x2:x(atX),y1:top,y2:bottom,stroke:'#425966','stroke-dasharray':'5 4'});
  const legend=document.createElement('div');legend.className='legend';node.append(legend);
  for(const line of lines) {
    const pts=line.points;
    if(!pts.length)continue;
    if(!line.dotsOnly)draw('polyline',{points:pts.map(([a,b])=>x(a)+','+y(b)).join(' '),fill:'none',stroke:line.color,'stroke-width':line.color===teal?3:2});
    if(pts.length<=72)for(const [a,b] of pts){
      const circle=draw('circle',{cx:x(a),cy:y(b),r:line.dotsOnly?4:2.5,fill:line.color});
      const tip=document.createElementNS(svgNS,'title');tip.textContent=line.label+' · '+num(a)+', '+num(b);circle.append(tip);
    }
    const key=document.createElement('span');key.style.setProperty('--series',line.color);key.textContent=line.label;legend.append(key);
  }
}

function updateFigures(decision) {charts.decision=decision; renderFigures()}
function renderFigures() {
  const d=charts.decision, archive=charts.recorded;
  if(!d||!archive)return;
  const paper=el('figureMode').value==='paper', gpu=paper?el('paperGpu').value:el('gpu').value;
  el('recordedPair').hidden=!paper;el('chartSend').hidden=paper;
  el('nextSegment').hidden=el('allSegments').hidden=!paper;
  el('nextSegment').textContent=charts.segments===6?'Restart replay':'Replay next segment';
  const ratios=archive.ratios.filter(r=>r.label===gpu).map(r=>[+r.goodput_gbps,+r.kv_over_text_time]).sort((a,b)=>a[0]-b[0]);
  const measured=series('Recorded · '+gpu, rust, ratios,true);
  el('figureStatus').textContent=paper?'Recorded GPU runs · Qwen3-1.7B · '+gpu:
    'Simulated hand-offs: '+d.trace.length+' · '+(d.calibration?gpu+' calibrated':'T4 profile')+' · '+el('tokens').value+' tokens';
  if(paper){
    const pts=archive.thresholds.filter(r=>r.gpu===gpu && r.breakeven_gbps_lowcopy && Number.isFinite(+r.breakeven_gbps_lowcopy)).map(r=>[+r.tokens,+r.breakeven_gbps_lowcopy]);
    chart('chart3','Recorded break-even link speeds','Context length (tokens, logarithmic)','Break-even (Gbps)',[series(gpu,blue,pts)],{logX:true});
    el('caption3').textContent='Recorded low-copy benchmarks for this model and GPU. Links faster than the threshold favor sending the cache.';
    chart('chart4','Recorded cache to re-read ratio','Delivered bandwidth (Gbps)','Cache / re-read time',[measured],{atY:1});
    el('caption4').textContent='Measured across documents on this GPU. Below 1 favors full cache.';
    const panel=archive.schedules[gpu], rows=panel.segments.slice(0,charts.segments);
    const lines=panel.formats.filter(f=>f in formatColors).map(f=>series(names[f],formatColors[f],rows.map((r,i)=>[i+1,r['fixed:'+f]])));
    lines.push(series('Recorded controller',teal,rows.map((r,i)=>[i+1,r.live])));
    chart('chart5','Measured time by schedule segment','Schedule segment (12 documents each)','Mean seconds/document',lines,{integral:true});
    const r=rows.at(-1);
    el('caption5').textContent='Segment '+rows.length+' of 6 · '+r.conditions+'. '+(rows.length===6?
      'All 72 documents: controller '+(100*Math.abs(panel.relative)).toFixed(2)+'% '+(panel.relative>0?'slower':'faster')+' than '+names[panel.best]+', the best fixed format within the 0.05 F1 budget.':'Use Replay next segment to reveal the next 12 measured documents.');
    return;
  }
  const pts=d.sweep.points, split=d.sweep.crossover;
  chart('chart3','Predicted time versus bandwidth','Link speed (Gbps, logarithmic)','Predicted seconds',[
    series('Full cache',teal,pts.map(r=>[r.speed,r.cache])),series('Token IDs',blue,pts.map(r=>[r.speed,r.ids]))],{logX:true,atX:d.estimate});
  el('caption3').textContent=(split===null?'No finite cache-win threshold for this profile and length.':'Predicted break-even: '+num(split)+' Gbps.')+' Dashed vertical line: current estimate ('+num(d.estimate)+' Gbps).';
  chart('chart4','Predicted ratio and recorded comparison','Link speed (Gbps, logarithmic)','Cache / re-read time',[
    series('Current prediction',teal,pts.map(r=>[r.speed,r.ratio])),measured],{logX:true,atX:d.estimate,atY:1});
  const current=pts.find(r=>r.speed===d.estimate);
  el('caption4').textContent='At the estimated link: '+num(current.ratio)+'×. Below 1 favors cache. Dots summarize the recorded document set on '+gpu+'; the curve predicts this input.';
  const trace=d.trace;
  const lines=Object.keys(formatColors).map(f=>series(names[f],formatColors[f],trace.map((r,i)=>[i+1,r.fixed[f]])));
  lines.push(series('Simulated controller',teal,trace.map((r,i)=>[i+1,r.total])));
  chart('chart5','Simulated times for the documents sent','Document sent','Simulated seconds',lines,{integral:true});
  if(!trace.length){el('caption5').textContent='Each send adds the selected format and five fixed-format comparisons under the same simulated conditions.';return}
  const means=f=>trace.reduce((s,r)=>s+r.fixed[f],0)/trace.length;
  const best=d.rows.filter(r=>r.f1>=d.cutoff).reduce((a,b)=>means(a.fmt)<=means(b.fmt)?a:b).fmt;
  const avg=trace.reduce((s,r)=>s+r.total,0)/trace.length;
  el('caption5').textContent='Last send: '+names[trace.at(-1).fmt]+'. Mean controller time '+num(avg)+' s, including any re-probe; best eligible fixed format '+names[best]+' ('+num(means(best))+' s). Eligibility uses profiled F1.';
}
