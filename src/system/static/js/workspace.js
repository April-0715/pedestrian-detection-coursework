import {
  $,
  models,
  api,
  toast,
  slider,
  chart
} from './ui.js';
let live = null,
  loaded = false;

function stats(s = {}) {
  $('toLeft').textContent = s.crossings?.left ?? 0;
  $('toRight').textContent = s.crossings?.right ?? 0;
  $('passNumber').textContent = '第 ' + (s.pass_number || 1) + ' 轮越线';
  $('liveStats').innerHTML = [
      ['当前人数', s.count],
      ['帧率 FPS', s.fps],
      ['推理耗时 ms', s.inference_ms]
    ]
    .map(([k, v]) => `<div><p>${k}</p><b>${v??'—'}</b></div>`).join('');
}

function trend(points) {
  chart($('trend'), {
    grid: {
      left: 35,
      top: 30,
      bottom: 25,
      right: 18
    },
    title: {
      text: '人数变化',
      textStyle: {
        fontSize: 13,
        fontWeight: 500,
        color: '#66738a'
      }
    },
    xAxis: {
      type: 'category',
      data: points.map(p => p[0]),
      axisLabel: {
        hideOverlap: true
      }
    },
    yAxis: {
      type: 'value',
      minInterval: 1,
      splitNumber: 3
    },
    series: [{
      type: 'line',
      data: points.map(p => p[1]),
      areaStyle: {
        opacity: .08
      },
      symbol: 'none'
    }]
  });
}

function state(running) {
  $('btnStart').hidden = running;
  $('btnStop').hidden = !running;
  $('modelSelect').disabled = running;
  $('sourceSelect').disabled = running;
  for (const id of ['line', 'track', 'clip', 'liveVersion']) $(id).disabled = running;
  $('clipBox').hidden = $('sourceSelect').value !== 'clip';
  $('play').hidden = running;
  $('poster').hidden = false;
  $('liveImg').hidden = !running;
  $('status').textContent = running ? '正在连接检测器…' : $('sourceSelect').selectedOptions[0].text;
}
export function stopLive(notifyServer = true) {
  if (!live) return;
  const s = live;
  live = null;
  clearTimeout(s.timer);
  $('liveImg').onerror = null;
  $('liveImg').removeAttribute('src');
  state(false);
  $('confHint').textContent = '播放中可调节阈值';
  s.controller.abort();
  if (notifyServer && s.generation != null) fetch('/api/live/stop?generation=' + s.generation, {
    method: 'POST',
    keepalive: true
  }).catch(() => {});
}
async function update(s) {
  if (!s || s !== live || s.generation == null || s.busy || s.pending == null) return;
  s.busy = true;
  const conf = s.pending;
  s.pending = null;
  try {
    await api('/api/live/conf', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        generation: s.generation,
        conf
      })
    });
  } catch (e) {
    if (s === live) toast(e.message)
  } finally {
    s.busy = false;
    if (s.pending != null) update(s)
  }
}
async function poll(session) {
  if (session !== live) return;
  try {
    const s = await api('/api/live/status');
    if (session !== live) return;
    if (s.error) throw Error(s.error);
    if (s.running) {
      if (session.generation == null) session.generation = s.generation;
      if (session.generation !== s.generation) throw Error('其他页面已接管视频流');
      update(session);
      if (s.frames > 0) {
        $('poster').hidden = true;
        stats(s);
        if (s.conf === $('confRange').value / 100) $('confHint').textContent = '当前画面阈值 ' + s.conf.toFixed(2);
        if (!session.last || Date.now() - session.last >= 950) {
          session.last = Date.now();
          session.points.push([new Date().toTimeString().slice(0, 8), s.count]);
          if (session.points.length > 30) session.points.shift();
          trend(session.points);
        }
      }
    } else if (session.generation != null || s.frames > 0) {
      if (s.generation === session.generation || session.generation == null) stats(s);
      stopLive(false);
      $('status').textContent = '播放完成 · 共 ' + s.frames + ' 帧';
      toast('视频流已结束');
      return;
    } else if (Date.now() - session.start > 45000) throw Error('视频流连接超时');
  } catch (e) {
    if (session === live) {
      stopLive();
      toast(e.message)
    }
    return
  }
  session.timer = setTimeout(() => poll(session), 500);
}
async function start() {
  if (live) return;
  const file = $('clip').files[0],
    isClip = $('sourceSelect').value === 'clip';
  if (isClip && !file) return toast('请选择本地视频文件');
  if (isClip && file.size > 128 * 1024 * 1024) return toast('视频不能超过 128 MB');
  const s = live = {
    points: [],
    start: Date.now(),
    controller: new AbortController()
  };
  state(true);
  stats();
  trend([]);
  try {
    let token;
    if (isClip) {
      const body = new FormData();
      body.append('file', file);
      $('status').textContent = '正在读取本地视频…';
      token = (await api('/api/live/clip', {
        method: 'POST',
        body,
        signal: s.controller.signal
      })).token;
      if (s !== live) return;
    }
    await api('/api/live/stop', {
      method: 'POST',
      signal: s.controller.signal
    });
    if (live !== s) return;
    const params = new URLSearchParams({
      model: $('modelSelect').value,
      source: $('sourceSelect').value,
      conf: $('confRange').value / 100,
      _t: s.start
    });
    params.set('run', $('liveVersion').value);
    if (token) params.set('token', token);
    if ($('track').checked) params.set('line', $('line').value / 100);
    $('liveImg').onerror = async () => {
      if (s !== live) return;
      const state = await api('/api/live/status').catch(() => null);
      if (s !== live || state?.running) return;
      if (state?.frames) stats(state);
      stopLive(false);
      if (state?.frames) $('status').textContent = '播放完成 · 共 ' + state.frames + ' 帧';
      toast(state?.error || (state?.frames ? '视频流已结束' : '无法启动检测，请检查权重或视频格式'));
    };
    $('liveImg').src = '/api/live/stream?' + params;
    s.timer = setTimeout(() => poll(s), 300);
  } catch (e) {
    if (live === s) {
      stopLive();
      toast(e.message)
    }
  }
}
export function initLive(query) {
  const model = query.get('model')?.toLowerCase();
  const key = ({
    yolo: 'yolov8n',
    ssd: 'ssdlite',
    hog: 'hog_svm',
    yolov8: 'yolov8n',
    ssdlite320: 'ssdlite',
    'hog+svm': 'hog_svm'
  })[model] || model;
  if (models.some(m => m.key === key)) $('modelSelect').value = key;
  const conf = Number(query.get('conf'));
  if (conf >= .05 && conf <= .95) $('confRange').value = conf * 100;
  slider($('confRange'));
  stats();
  $('sourceSelect').onchange = () => {
    state(false);
    stats();
    trend([])
  };
  $('track').onchange = () => {
    $('lineLabel').hidden = $('crossings').hidden = !$('track').checked
  };
  $('line').oninput = () => {
    slider($('line'));
    $('line').nextElementSibling.value = $('line').value + '%'
  };
  $('line').oninput();
  $('btnStart').onclick = $('play').onclick = start;
  $('btnStop').onclick = stopLive;
  $('confRange').oninput = () => slider($('confRange'));
  $('confRange').onchange = () => {
    if (live) {
      live.pending = $('confRange').value / 100;
      $('confHint').textContent = '正在更新阈值…';
      update(live)
    }
  };
  $('expandVideo').onclick = () => $('stage').requestFullscreen();
  window.addEventListener('pagehide', stopLive);
  if (query.get('autostart') === '1' && !['#report', '#compare'].includes(location.hash)) setTimeout(() => {
    if (!$('live').hidden) start()
  }, 120);
}

export async function report() {
  if (loaded) {
    window.dispatchEvent(new Event('resize'));
    return
  }
  const d = await api('/api/overview'),
    proto = d.eval_protocol;
  $('protocol').textContent =
    `固定测试集 ${proto.test_images} 张　·　置信度 ${proto.conf_threshold}　·　IoU ${proto.iou_threshold}　·　耗时为原 CPU 评测`;
  const rows = models.map(m => d.models.find(r => r.key === m.key));
  $('scores').innerHTML = '<table><thead><tr>' + ['模型', '训练秒数', '精确率', '召回率', 'F1', 'mAP@0.5', '外部 F1', '耗时 ms']
    .map(x => '<th>' + x + '</th>').join('') + '</tr></thead><tbody>' +
    rows.map((r, i) => '<tr><td>' + models[i].name + '</td><td>' + r.train_time_sec.toFixed(1) + '</td>' + [r
      .precision, r.recall, r.f1, r.mAP50, d.external?.models?.[r.key]?.f1, r.inference_ms
    ].map(n => '<td>' + (n?.toFixed(3) ?? '—') + '</td>').join('') + '</tr>').join('') + '</tbody></table>';
  const plots = [
    ['精确率与召回率', models.map(m => m.name), [
      ['精确率', rows.map(r => r.precision)],
      ['召回率', rows.map(r => r.recall)]
    ]],
    ['标注人数', d.datasets.map(x => x.dataset), [
      ['人数', d.datasets.map(x => x.pedestrians)]
    ]],
    ['MOT17 每帧人数 · 标注', d.flow.trend.map(t => t.frame), [
      ['人数', d.flow.trend.map(t => t.count)]
    ]]
  ];
  $('plots').innerHTML = plots.map(([label], i) =>
    `<div class="panel plot"><h2>${label}</h2><div id="plot${i}"></div></div>`).join('');
  plots.forEach(([, x, sets], i) => chart($('plot' + i), {
    grid: {
      left: 46,
      right: 15,
      top: 55,
      bottom: 34
    },
    legend: {
      top: 12
    },
    tooltip: {
      trigger: 'axis',
      renderMode: 'richText'
    },
    xAxis: {
      type: 'category',
      data: x,
      axisLabel: {
        hideOverlap: true
      }
    },
    yAxis: {
      type: 'value',
      splitLine: {
        lineStyle: {
          color: '#ecf0f6'
        }
      }
    },
    series: sets.map(([name, data]) => ({
      name,
      data,
      type: i === 2 ? 'line' : 'bar',
      symbol: 'none',
      barMaxWidth: 32,
      itemStyle: {
        borderRadius: [4, 4, 0, 0]
      }
    }))
  }));
  if (!window.replay) $('figures').innerHTML = ['error_analysis', 'scale_distribution', 'stability', 'external_eval',
    'training_curves', 'per_dataset_metrics', 'pedestrian_flow', 'augmentation_samples'
  ].map(f => {
    const url = '/figures/fig_' + f + '.png';
    return `<a target="_blank" rel="noopener" href="${url}"><img loading="lazy" src="${url}" alt="${f}"></a>`;
  }).join('');
  const categories = {
    pedestrian: '行人',
    rider: '骑行者',
    'partially-visible-person': '部分可见',
    crowd: '人群'
  };
  const types = Object.keys(categories);
  $('types').innerHTML = '<table><thead><tr><th>数据集</th><th>图片</th><th>标注总数</th><th>每图平均</th>' +
    Object.values(categories).map(k => '<th>' + k + '</th>').join('') + '</tr></thead><tbody>' +
    d.datasets.map(ds => '<tr><td>' + ds.dataset + '</td><td>' + ds.images + '</td><td>' + ds.pedestrians +
      '</td><td>' + ds.avg_per_image.toFixed(2) + '</td>' +
      types.map(t => '<td>' + (d.pedestrian_types.find(r => r.dataset === ds.dataset && r.category === t)
        ?.count ?? '—') + '</td>').join('') + '</tr>').join('') + '</tbody></table>';
  const {
    report: validation,
    controls
  } = await api('/api/lab/runs');
  if (validation) showValidation(validation);
  if (controls && validation) showControls(controls);
  loaded = true;
}

function showValidation(validation) {
  const rows = [],
    notes = [];
  const percent = x => (100 * x).toFixed(1) + '%';
  const interval = range => range.map(x => (x * 100).toFixed(2)).join(' 至 ');
  for (const m of models.slice(0, 2)) {
    const pair = validation.models[m.key];
    for (const k of ['baseline', 'lab']) {
      const r = pair[k];
      const values = [m.name + (k === 'lab' ? ' 实验' : ' 原始'), r.test.input_size + ' / ' + r.test.epochs,
        r.test.precision.toFixed(4), r.test.recall.toFixed(4), r.test.f1.toFixed(4),
        r.test.mAP50.toFixed(4), percent(r.errors.recall_by_scale.small),
        percent(r.errors.recall_by_occlusion.occluded), r.external.f1.toFixed(4), r.latency_median_ms.toFixed(2)
      ];
      rows.push('<tr>' + values.map(v => '<td>' + v + '</td>').join('') + '</tr>');
    }
    notes.push(m.name + '　测试集 ' + interval(pair.test_delta_ci) + '，外部集 ' + interval(pair.external_delta_ci) +
      ' 个百分点。');
  }
  $('validation').hidden = false;
  $('variants').innerHTML = '<table><thead><tr>' + ['模型', '输入 / 轮次', '精确率', '召回率', 'F1', 'mAP@0.5', '小目标召回',
    '遮挡召回', '外部 F1', '耗时 ms'
  ].map(t => '<th>' + t + '</th>').join('') + '</tr></thead><tbody>' + rows.join('') + '</tbody></table>';
  $('findings').innerHTML = '<h3>F1 差值的 95% 置信区间</h3><p>实验版减原始版，按图片配对重采样 2,000 次。区间跨过零时，无法确认提升。相邻视频帧可能相关。</p>' +
    notes.map(t => '<p>' + t + '</p>').join('');
}

function showControls({
  matrix,
  seeds,
  summary
}) {
  const headers = ['训练权重', '推理输入', '精确率', '召回率', 'F1', 'mAP@0.5', 'mAP@0.5:0.95'];
  const cells = matrix.map(row => [
    row.weights === 'baseline' ? '原始 · 416' : '实验 · 640', row.size,
    ...['precision', 'recall', 'f1', 'mAP50', 'mAP50_95'].map(k => row[k].toFixed(4))
  ]);
  $('controlReport').innerHTML = '<h3>YOLOv8n · 固定权重改变推理尺寸</h3>' +
    '<p>四组均使用 CUDA、同一测试集与阈值。先纵向比较同一套权重的两行，再按相同推理尺寸比较训练版本。</p>' +
    '<table><thead><tr>' + headers.map(x => '<th>' + x + '</th>').join('') + '</tr></thead><tbody>' +
    cells.map(c => '<tr>' + c.map(x => '<td>' + x + '</td>').join('') + '</tr>').join('') + '</tbody></table>' +
    '<h3>随机种子的影响</h3><p>保持数据划分、20 轮训练和 640 输入不变。' +
    seeds.map(r => '种子 ' + r.seed + ' 的 F1 为 ' + r.f1.toFixed(4)).join('，') +
    '。均值 ' + summary.f1.mean.toFixed(4) + '，样本标准差 ' + summary.f1.sample_std.toFixed(4) + '。</p>';
}
