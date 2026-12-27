(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const dialog = el('review');
  const curves = JSON.parse(el('trainingData').textContent);
  const pct = v => Number.isFinite(v) ? (100*v).toFixed(2)+'%' : '—';
  const runs = [...dialog.querySelectorAll('[data-run]')];
  const layers = [...dialog.querySelectorAll('[data-layer]')];
  const colors = {tp:'#52f5c0', fp:'#ffc05c', fn:'#ff647c'};
  const names = {tp:'命中', fp:'误检', fn:'漏检'};
  let report, chart, frame, serial = 0, run = 'lab';
  async function get(url) {
    const response = await fetch('/api/lab/'+url);
    if (!response.ok) throw new Error(url);
    return response.json();
  }
  function plot() {
    const key = el('curveKey').value;
    const loss = key === 'train_box_loss';
    const series = Object.entries(curves).filter(([,c]) => c[key]?.length && c.epochs?.length)
      .map(([seed,c]) => ({name:'Seed '+seed, type:'line', showSymbol:false,
        data:c.epochs.map((n,i) => [n,c[key][i]])}));
    if (!series.length || !window.echarts) {
      el('curvePlot').textContent = '暂无曲线数据';
      return;
    }
    chart ||= echarts.init(el('curvePlot'));
    const axisLabel = {color:'#b7c8da', fontSize:11};
    chart.setOption({
      animation:false, color:['#59e4ca','#91adff','#ffbf75'],
      tooltip:{trigger:'axis',valueFormatter:v=>loss ? Number(v).toFixed(3) : pct(v)},
      legend:{textStyle:{color:'#c4d3e3'},bottom:0,itemWidth:15},
      grid:{top:14,bottom:52,left:48,right:20},
      xAxis:{type:'value',min:1,max:'dataMax',minInterval:1,axisLabel,splitLine:{show:false}},
      yAxis:{type:'value',scale:true,axisLabel:{...axisLabel,formatter:v=>loss?v:Math.round(v*100)+'%'},
        splitLine:{lineStyle:{color:'#283948'}}},series
    },true);
    chart.resize();
  }
  function draw() {
    if (!frame) return;
    const {img,boxes} = frame;
    const canvas = el('caseCanvas');
    canvas.width=img.naturalWidth;
    canvas.height=img.naturalHeight;
    const ctx=canvas.getContext('2d');
    ctx.drawImage(img,0,0);
    ctx.lineWidth=Math.max(2,canvas.width/430);
    for (const button of layers) {
      const kind=button.dataset.layer;
      const group=boxes.filter(b=>b.kind===kind);
      button.textContent=names[kind]+' '+group.length;
      if (button.getAttribute('aria-pressed') !== 'true') continue;
      ctx.strokeStyle=colors[kind];
      ctx.setLineDash(kind==='fn'?[ctx.lineWidth*3,ctx.lineWidth*2]:[]);
      for (const {bbox:[x,y,r,b]} of group) ctx.strokeRect(x,y,r-x,b-y);
    }
  }
  async function sample() {
    const id=encodeURIComponent(el('caseId').value);
    const token=++serial;
    frame=null;
    el('caseCanvas').hidden=true;
    layers.forEach(b=>{b.disabled=true;b.textContent=names[b.dataset.layer]});
    el('caseStatus').textContent='正在加载样本…';
    try {
      const img=new Image();
      img.src='/api/lab/image/'+id;
      const [data]=await Promise.all([get('compare/'+id+'?run='+run+'&conf=0.25&iou=0.5'),img.decode()]);
      if (token!==serial) return;
      frame={img,boxes:data.models.yolov8n};
      draw();
      layers.forEach(b=>b.disabled=false);
      el('caseStatus').textContent='';
      el('caseCanvas').hidden=false;
    } catch {
      if (token===serial) el('caseStatus').textContent='样本读取失败，请切换图片';
    }
  }
  function showRun() {
    runs.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.run===run)));
    const {test,errors:e}=report[run];
    el('protocol').textContent='测试集 '+el('caseId').length+' 张　·　置信度 0.25　·　IoU 0.50　·　'+test.epochs+' 轮　/　仅切换存档评测，不改变实时模型';
    const scores=[['精确率',pct(test.precision)],['召回率',pct(test.recall)],['F1',pct(test.f1)],
      ['mAP50',pct(test.mAP50)],['误检',Number(e.fp)],['漏检',Number(e.fn)]];
    el('scoreRow').innerHTML=scores.map(([label,value])=>'<div>'+label+'<strong>'+value+'</strong></div>').join('');
    const groups=[['小目标','scale','small'],['中目标','scale','medium'],['大目标','scale','large'],
      ['有遮挡','occlusion','occluded'],['无遮挡','occlusion','visible'],['MOT17','dataset','MOT17'],
      ['Penn-Fudan','dataset','Penn-Fudan'],['WiderPerson','dataset','WiderPerson']];
    el('recalls').innerHTML=groups.map(([label,g,k])=>{
      const v=e['recall_by_'+g]?.[k];
      return '<div><span>'+label+'</span><progress aria-label="'+label+'召回率" max="1" value="'+Number(v||0)+'"></progress><b>'+pct(v)+'</b></div>';
    }).join('');
    sample();
  }
  function controls(rows) {
    const table=el('controlsTable');
    if (!rows?.length) {table.textContent='暂无交叉实验数据';return}
    table.innerHTML='<div>权重<span>输入</span><span>F1</span><span>mAP50</span></div>'+rows.map(r=>
      '<div>'+(r.weights==='baseline'?'原始':'实验')+'<span>'+Number(r.size)+'</span><span>'+pct(r.f1)+'</span><span>'+pct(r.mAP50)+'</span></div>').join('');
    const score=(w,s)=>rows.find(r=>r.weights===w && r.size===s)?.f1;
    const a=score('baseline',416),b=score('baseline',640),c=score('lab_yolo640',640);
    const delta=v=>(v>=0?'+':'')+(100*v).toFixed(2);
    if ([a,b,c].every(Number.isFinite)) el('controlNote').textContent='原始权重从 416 到 640，F1 '+delta(b-a)+' 个百分点。固定 640 更换权重，F1 '+delta(c-b)+' 个百分点。';
  }
  el('openReview').onclick=async()=>{
    dialog.showModal();
    plot();
    if (report) return;
    runs.forEach(b=>b.disabled=true);
    try {
      const [data,items]=await Promise.all([get('runs'),get('samples')]);
      const models=data.report?.models?.yolov8n;
      if (!models?.baseline || !items.length) throw new Error('missing');
      run=data.available && models.lab?'lab':'baseline';
      el('caseId').replaceChildren(...items.map(s=>new Option(s.dataset+' · '+s.id+' · '+s.count+' 人',s.id)));
      controls(data.controls?.matrix);
      report=models;
      showRun();
      runs.forEach(b=>b.disabled=b.dataset.run==='lab' && run!=='lab');
    } catch {
      report=null;
      el('protocol').textContent='无法读取存档，请检查评测文件和测试集后重新打开。';
    }
  };
  el('closeReview').onclick=()=>dialog.close();
  el('curveKey').onchange=plot;
  el('caseId').onchange=sample;
  runs.forEach(b=>b.onclick=()=>{run=b.dataset.run;showRun()});
  layers.forEach(b=>b.onclick=()=>{
    b.setAttribute('aria-pressed',String(b.getAttribute('aria-pressed')!=='true'));
    draw();
  });
  new ResizeObserver(()=>{if(dialog.open)chart?.resize()}).observe(el('curvePlot'));
})();
