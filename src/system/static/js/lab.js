import {
  $,
  models,
  api,
  toast,
  slider,
  chart,
  openDialog
} from './ui.js';
import {
  buildCards,
  showLayers,
  drawCard
} from './boxes.js';
import {
  initLive,
  stopLive,
  report
} from './workspace.js';

let run = 'baseline',
  lastFile = null;
const conf = () => $('conf').value / 100,
  iou = () => $('iou').value / 100;
let samples = [],
  filtered = [],
  offset = 0,
  current = null,
  raw = null,
  src = '',
  serial = 0,
  active = '',
  records = [],
  uploadId = 0,
  loading = false;
const columns = () => innerWidth <= 610 ? 4 : innerWidth <= 840 ? 6 : innerWidth <= 1180 ? 8 : 10;
const cohorts = new Map();
const isGroup = () => $('scopeSelect').value !== 'image';
const curveKey = () => run + ':' + $('iou').value;
const group = () => cohorts.get(curveKey())?.[$('scopeSelect').value];
const imageURL = id => window.replay ? window.replay.images[id] : '/api/lab/image/' + encodeURIComponent(id);
const curated = ['pf_PennPed00043', 'wp_012401', 'mot17_02_000290', 'pf_PennPed00052', 'wp_020303',
  'pf_PennPed00044', 'mot17_02_000220', 'pf_FudanPed00074'
];

function rail() {
  const size = columns();
  offset = Math.min(Math.floor(offset / size) * size, Math.max(0, Math.ceil(filtered.length / size) - 1) * size);
  $('rail').style.setProperty('--cols', size);
  $('rail').innerHTML = filtered.slice(offset, offset + size).map(s => `<button class="thumb ${s===current?'chosen':''}" data-id="${s.id}" title="${s.dataset} · ${s.id} · 标注 ${s.count} 人">
    <img alt="${s.id}" src="${imageURL(s.id)}"><span>${s.count} 人</span></button>`).join('');
  $('page').textContent = (offset + 1) + '–' + Math.min(filtered.length, offset + size) + ' / ' + filtered.length;
  $('prev').disabled = offset === 0;
  $('next').disabled = offset + size >= filtered.length;
}
$('prev').onclick = () => {
  offset -= columns();
  rail()
};
$('next').onclick = () => {
  offset += columns();
  rail()
};
$('dataset').onchange = () => {
  filtered = samples.filter(s => !$('dataset').value || s.dataset === $('dataset').value);
  offset = 0;
  load(filtered[0]);
};
$('rail').onclick = e => {
  const id = e.target.closest('button')?.dataset.id;
  if (id) load(samples.find(s => s.id === id));
};

function busy(value) {
  loading = value;
  for (const id of ['export', 'save', 'iou', 'upload', 'conf', 'reset', 'version', 'scopeSelect', 'measure',
      'browse'
    ]) $(id).disabled = value;
  $('scopeSelect').disabled = value || !!current?.custom;
  $('models').inert = value;
  $('history').inert = value;
  if (!value && isGroup() && !group()) $('save').disabled = true;
  $('expConf').disabled = value;
  $('expIou').disabled = value || !!current?.custom;
  $('models').style.opacity = value ? '.55' : '1';
  $('iou').disabled = value || !!current?.custom;
}
async function load(sample, file) {
  const id = ++serial;
  busy(true);
  try {
    const selected = $('version').value;
    let result;
    if (file) {
      const body = new FormData();
      body.append('file', file);
      toast('正在运行三个模型，首次加载可能需要一些时间…');
      result = await api('/api/lab/upload?run=' + selected, {
        method: 'POST',
        body
      });
    } else {
      result = await api('/api/lab/compare/' + sample.id + '?run=' + selected + '&conf=0.05&iou=' + iou());
    }
    if (id !== serial) return;
    current = sample;
    raw = result;
    run = selected;
    lastFile = file;
    $('yolov8n').querySelector('.type').textContent = run === 'lab' ? '640 · 20 轮' : '416 · 16 轮';
    $('ssdlite').querySelector('.type').textContent = run === 'lab' ? '320 · 15 轮' : '320 · 10 轮';
    if (sample.custom) $('scopeSelect').value = 'image';

    src = result.image || imageURL(sample.id);
    $('source').textContent = sample.custom ? sample.id + '　·　本机推理　·　无标注' :
      sample.dataset + '　/　' + sample.id + '　·　标注 ' + sample.count + ' 人　·　测试集回放';
    showLayers(!sample.custom, render);
    rail();
    render();
    if (file) toast('三模型推理完成');
  } catch (e) {
    if (id !== serial) return;
    $('version').value = run;
    if (raw?.iou) {
      $('iou').value = raw.iou * 100;
      slider($('iou'));
      render()
    }
    toast(e.message);
    if (!raw) $('source').textContent = '未能加载测试集，可尝试上传图片';
  } finally {
    if (id === serial) busy(false)
  }
}
// Filtering the score-sorted prefix leaves the assignments of higher scores unchanged.
function evaluate(preds, threshold) {
  const boxes = preds.filter(b => b.score >= threshold);
  const total = boxes.length;
  if (!raw.truth) return {
    boxes,
    total
  };
  const found = new Set(boxes.filter(b => b.kind === 'tp').map(b => b.target));
  raw.truth.forEach((bbox, target) => {
    if (!found.has(target)) boxes.push({
      kind: 'fn',
      bbox,
      target,
      reason: '未匹配的标注'
    });
  });
  const tp = found.size,
    fp = total - tp,
    fn = raw.truth.length - tp;
  return {
    boxes,
    total,
    tp,
    fp,
    fn,
    p: tp / total || 0,
    r: tp / raw.truth.length || 0,
    f1: 2 * tp / (total + raw.truth.length) || 0
  };
}

function groupResult(key, t) {
  const [tp, fp, fn] = group()[key][Math.round(t * 20) - 1];
  return {
    tp,
    fp,
    fn,
    total: tp + fp,
    p: tp / (tp + fp) || 0,
    r: tp / (tp + fn) || 0,
    f1: 2 * tp / (2 * tp + fp + fn) || 0
  };
}
let pending;
async function loadGroup() {
  const key = curveKey();
  if (pending === key) return;
  pending = key;
  try {
    const data = await api('/api/lab/sweep?run=' + run + '&iou=' + $('iou').value);
    cohorts.set(key, data);
    if (key === curveKey()) render();
  } catch (e) {
    if (key === curveKey()) {
      $('scopeSelect').value = 'image';
      toast(e.message);
      render()
    }
  } finally {
    if (pending === key) pending = null
  }
}
$('scopeSelect').onchange = render;
const results = () => models.map(m => evaluate(raw.models[m.key], conf()));

function render() {
  if (!raw || active !== 'compare') return;
  const rows = results();
  models.forEach((m, i) => drawCard(m, src, rows[i], raw.truth, raw.timings?.[m.key]));
  const metric = raw.truth ? $('measure').selectedOptions[0].text : '检测人数';
  $('measure').hidden = !raw.truth;
  $('expConf').value = $('conf').value;
  slider($('expConf'));
  $('expIou').value = $('iou').value;
  slider($('expIou'));
  $('save').disabled = loading || (isGroup() && !group());
  if (isGroup() && !group()) {
    $('scope').textContent = '正在计算…';
    $('curve').style.visibility = 'hidden';
    $('experimentScores').replaceChildren();
    $('history').replaceChildren();
    loadGroup();
    return;
  }
  $('curve').style.visibility = 'visible';
  $('scope').textContent = (raw.truth ? '' : metric + ' · ') + '置信度 ' + conf().toFixed(2) + (raw.truth ?
    ' · IoU ' + iou().toFixed(2) : '');
  $('note').textContent = raw.truth ? '点击曲线上的点调整置信度。点击记录可恢复本图参数。' : '没有人工标注，曲线展示不同置信度下的预测人数。';
  if (isGroup()) $('note').textContent = '下方数据按所选范围汇总，顶部三张图始终对应当前样本。点击记录恢复参数。';
  const summary = isGroup() ? models.map(m => groupResult(m.key, conf())) : rows;
  $('experimentScores').innerHTML = raw.truth ? '<table><thead><tr>' + ['模型', '精确率', '召回率', 'F1', '误检', '漏检'].map(
      x => '<th>' + x + '</th>').join('') + '</tr></thead><tbody>' +
    summary.map((r, i) => '<tr><td>' + models[i].name + '</td>' + [r.p.toFixed(3), r.r.toFixed(3), r.f1.toFixed(3),
      r.fp, r.fn
    ].map(v => '<td>' + v + '</td>').join('') + '</tr>').join('') + '</tbody></table>' : '';
  const ticks = Array.from({
    length: 19
  }, (_, i) => ((i + 1) / 20).toFixed(2));
  const c = chart($('curve'), {
    grid: {
      left: 38,
      right: 20,
      top: 46,
      bottom: 32
    },
    legend: {
      left: 12,
      itemWidth: 17,
      itemHeight: 9
    },
    xAxis: {
      type: 'category',
      data: ticks,
      boundaryGap: false,
      axisLine: {
        lineStyle: {
          color: '#d3dcec'
        }
      },
      axisLabel: {
        color: '#738095'
      }
    },
    yAxis: {
      type: 'value',
      min: 0,
      max: raw.truth ? 1 : undefined,
      splitLine: {
        lineStyle: {
          color: '#eef1f7'
        }
      }
    },
    tooltip: {
      trigger: 'axis',
      renderMode: 'richText'
    },
    series: models.map((m, i) => ({
      name: m.name,
      type: 'line',
      symbol: 'circle',
      symbolSize: 6,
      data: ticks.map(t => {
        const r = isGroup() ? groupResult(m.key, Number(t)) : evaluate(raw.models[m.key], Number(t));
        return raw.truth ? Number(r[$('measure').value].toFixed(3)) : r.total;
      }),
      markLine: i ? undefined : {
        silent: true,
        label: {
          show: false
        },
        symbol: 'none',
        data: [{
          xAxis: conf().toFixed(2)
        }]
      }
    }))
  });
  c.resize();
  c.off('click');
  c.on('click', p => {
    if (p.componentType !== 'series' || $('conf').disabled) return;
    $('conf').value = Number(p.name) * 100;
    slider($('conf'));
    render();
  });
  historyList();
}

function snapshot() {
  const rows = isGroup() ? models.map(m => groupResult(m.key, conf())) : results().map(({
    boxes,
    ...r
  }) => r);
  return {
    sample: isGroup() ? $('scopeSelect').selectedOptions[0] : current,
    run,
    conf: conf(),
    iou: raw.truth ? iou() : null,
    rows
  };
}

function historyList() {
  const list = $('history');
  list.replaceChildren();
  for (const rec of records.filter(r => r.sample === (isGroup() ? $('scopeSelect').selectedOptions[0] :
    current))) {
    const b = document.createElement('button');
    b.textContent = (rec.iou ? 'F1　' : '人数　') + (rec.run === 'lab' ? '实验 · ' : '原始 · ') + '置信度 ' + rec.conf
      .toFixed(2) + (rec.iou ? ' · IoU ' + rec.iou.toFixed(2) : '') + '　' + rec.rows.map(r => rec.iou ? r.f1
        .toFixed(2) : r.total).join(' / ');
    b.title = '依次为 YOLOv8n、SSDLite、HOG + SVM 的 ' + (rec.iou ? 'F1' : '预测人数');
    b.onclick = () => {
      $('conf').value = rec.conf * 100;
      slider($('conf'));
      if (rec.run !== run || (rec.iou && iou() !== rec.iou)) {
        $('version').value = rec.run;
        if (rec.iou) {
          $('iou').value = rec.iou * 100;
          slider($('iou'))
        }
        load(current, lastFile);
      } else render();
    };
    list.append(b);
  }
  if (!list.children.length) list.innerHTML = '<p>暂无记录</p>';
}
$('save').onclick = () => {
  if (!raw) return;
  const rec = snapshot();
  if (records.some(r => r.sample === rec.sample && r.run === run && r.conf === rec.conf && r.iou === rec.iou))
    return toast('该组参数已记录');
  records.unshift(rec);
  historyList();
};
$('export').onclick = () => {
  if (!raw) return;
  const lines = [
    ['图片', '数据集', '版本', '置信度', '匹配IoU', '模型', '检测人数', 'TP', 'FP', 'FN', '精确率', '召回率', 'F1']
  ];
  if (isGroup() && !group()) return toast('请等待计算完成');
  const now = snapshot();
  const all = [now, ...records.filter(r => r.sample !== now.sample || r.run !== run || r.conf !== now.conf || r
    .iou !== now.iou)];
  all.forEach(r => r.rows.forEach((row, i) => lines.push([r.sample.id || '汇总', r.sample.id ? r.sample.dataset : r
    .sample.text, r.run, r.conf, r.iou, models[i].name, row.total, row.tp, row.fp, row.fn, row.p, row.r,
    row.f1
  ])));
  const quote = v => '"' + String(v ?? '').replace(/^[\s]*[=+@-]/, "'$&").replaceAll('"', '""') + '"';
  const csv = lines.map(line => line.map(quote).join(',')).join('\r\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob(['\ufeff', csv], {
    type: 'text/csv;charset=utf-8'
  }));
  link.download = '行人检测实验.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 3000);
};
$('version').onchange = () => {
  if (current) load(current, lastFile)
};
$('upload').onclick = () => $('file').click();
$('file').onchange = e => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file) return;
  if (file.size > 16 * 1024 * 1024) return toast('图片须小于 16 MB');
  load({
    id: file.name,
    custom: ++uploadId,
    dataset: '本机上传'
  }, file);
};
$('measure').onchange = render;
$('expConf').oninput = () => {
  $('conf').value = $('expConf').value;
  $('conf').oninput();
};
$('expIou').oninput = () => slider($('expIou'));
$('expIou').onchange = () => {
  $('iou').value = $('expIou').value;
  slider($('iou'));
  load(current);
};
$('conf').oninput = () => {
  slider($('conf'));
  render()
};
$('iou').oninput = () => slider($('iou'));
$('iou').onchange = () => {
  if (current) load(current)
};
$('reset').onclick = () => {
  $('conf').value = $('conf').defaultValue;
  $('iou').value = $('iou').defaultValue;
  slider($('conf'));
  slider($('iou'));
  if (current && !current.custom) load(current);
  else render();
};
async function init() {
  buildCards();
  slider($('conf'));
  slider($('iou'));
  try {
    samples = await api('/api/lab/samples');
    samples.sort((a, b) => (curated.indexOf(a.id) + 1 || 100) - (curated.indexOf(b.id) + 1 || 100));
    filtered = samples;
    for (const ds of new Set(samples.map(s => s.dataset))) {
      $('dataset').add(new Option(ds, ds));
      $('scopeSelect').add(new Option(ds, ds));
    }
    await load(samples[0]);
  } catch (e) {
    toast(e.message);
    $('source').textContent = '样本不可用，请检查测试集和预测文件'
  }
}
const query = new URLSearchParams(location.search);
let initialized = false;

function route() {
  const tab = location.hash.slice(1);
  active = ['live', 'report', 'compare'].includes(tab) ? tab : query.get('autostart') === '1' ? 'live' : 'compare';
  if (window.replay && active === 'live') active = 'compare';
  document.querySelectorAll('main>section').forEach(el => el.hidden = el.id !== active);
  document.querySelectorAll('nav a').forEach(el => el.classList.toggle('active', el.hash === '#' + active));
  if (active !== 'live') stopLive();
  if (active === 'compare') {
    if (!initialized) {
      initialized = true;
      init()
    } else render();
  }
  if (active === 'report') report().catch(e => toast(e.message));
  window.scrollTo(0, 0);
}
window.onhashchange = route;
window.addEventListener('resize', () => {
  if (current && active === 'compare') {
    rail();
    render()
  }
});
if (window.replay) $('device').textContent = '离线回放';
else api('/api/health').then(d => $('device').textContent = d.device === 'cuda' ? 'GPU · CUDA' : 'CPU 推理').catch(() => {
  $('device').textContent = '离线'
});
api('/api/lab/runs').then(d => {
  $('version').hidden = $('versionLabel').hidden = !d.available;
}).catch(() => {});
if (!window.replay) initLive(query);
route();
$('browse').onclick = () => {
  if (!samples.length || loading) return;
  openDialog('查找测试样本', `<div class="finder">
    <input id="keyword" type="search" placeholder="样本编号或数据集" aria-label="搜索样本">
    <select id="findModel" aria-label="选择检测模型">${models.map(m=>'<option value="'+m.key+'">'+m.name+'</option>').join('')}</select>
    <select id="order" aria-label="排序方式"><option value="fn">漏检最多</option><option value="fp">误检最多</option></select>
    <span>${run==='lab'?'实验模型':'原始模型'} · 置信度 ${conf().toFixed(2)} · IoU ${iou().toFixed(2)}</span></div>
    <div id="gallery"></div>`);
  const gallery = $('gallery');
  let rows = [],
    ticket = 0;

  function show() {
    const keyword = $('keyword').value.trim().toLowerCase();
    const field = $('order').value;
    const visible = rows.filter(s => (s.id + ' ' + s.dataset).toLowerCase().includes(keyword));
    visible.sort((a, b) => b[field] - a[field]);
    gallery.innerHTML = visible.map(s => `<button data-id="${s.id}"><img loading="lazy" src="${imageURL(s.id)}" alt="">
      <b>${s.id}</b><span>漏检 ${s.fn}　误检 ${s.fp}</span></button>`).join('') || '<p>未找到样本</p>';
    gallery.scrollTop = 0;
  }
  async function refresh() {
    const id = ++ticket;
    gallery.textContent = '正在分析错误…';
    rows = [];
    try {
      const data = await api('/api/lab/errors?' + new URLSearchParams({
        run,
        model: $('findModel').value,
        conf: conf(),
        iou: iou()
      }));
      if (id !== ticket || !gallery.isConnected) return;
      rows = data;
      show();
    } catch (e) {
      gallery.textContent = e.message
    }
  }
  $('keyword').oninput = show;
  $('findModel').onchange = refresh;
  $('order').onchange = show;
  gallery.onclick = e => {
    const id = e.target.closest('button')?.dataset.id;
    if (!id) return;
    $('detail').close();
    $('dataset').value = '';
    filtered = samples;
    offset = filtered.findIndex(s => s.id === id);
    load(filtered[offset]);
    window.scrollTo(0, 0);
  };
  refresh();
};
