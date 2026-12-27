// Data and match outcomes are exported by Python. The browser only filters
// descending-score prefixes and counts their matches at the selected IoU.
(() => {
  const payload = document.getElementById('replay-data');
  const {samples, images, truth, predictions, runs, overview} = JSON.parse(payload.textContent);
  payload.remove();
  const names = ['yolov8n', 'ssdlite', 'hog_svm'];
  const source = (run, m, id) => predictions[m === 'hog_svm' ? 'baseline' : run][m][id];
  const codes = ['重复检测', '定位偏差', '未与标注重叠'];

  function compare(id, run, iou) {
    const models = {};
    for (const m of names) {
      models[m] = source(run, m, id).map(([bbox, score, outcomes], i) => {
        const [j, overlap] = outcomes[iou];
        return {bbox, score, kind:j < 0 ? 'fp' : 'tp', reason:j < 0 ? codes[-j-1] : '匹配成功',
          target:j < 0 ? null : j, iou:overlap};
      });
    }
    return {models, truth:truth[id], iou:(iou+1)/20};
  }
  function counts(id, run, m, iou, threshold) {
    let tp=0, fp=0;
    for (const [, score, outcomes] of source(run,m,id)) {
      if (score < threshold) break;
      if (outcomes[iou][0] >= 0) tp++;
      else fp++;
    }
    return [tp, fp, truth[id].length-tp];
  }
  function sweep(run,iou) {
    const totals={};
    for (const {id,dataset} of samples) {
      for (const m of names) {
        for (let t=0; t<19; t++) {
          const row=counts(id,run,m,iou,(t+1)/20);
          for (const scope of [dataset,'all']) {
            totals[scope] ??= {};
            totals[scope][m] ??= [];
            const sum=totals[scope][m][t] ??= [0,0,0];
            row.forEach((n,i)=>sum[i]+=n);
          }
        }
      }
    }
    return totals;
  }
  function query(raw) {
    const {pathname,searchParams:q}=new URL(raw,'https://offline.invalid');
    const run=q.get('run')||'baseline';
    const index=Math.round(Number(q.get('iou'))*20)-1;
    if (pathname.startsWith('/api/lab/compare/')) return compare(pathname.split('/').pop(),run,index);
    if (pathname==='/api/lab/samples') return samples;
    if (pathname==='/api/lab/runs') return runs;
    if (pathname==='/api/overview') return overview;
    if (pathname==='/api/lab/sweep') return sweep(run,Number(q.get('iou'))/5-1);
    if (pathname==='/api/lab/errors') return samples.map(s=>{
      const [,fp,fn]=counts(s.id,run,q.get('model'),index,Number(q.get('conf')));
      return {...s,fp,fn};
    });
    throw Error('此功能需要启动完整版');
  }
  window.replay = {query,images};
})();