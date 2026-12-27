/* ==========================================================================
   智能辅助驾驶 · 行人检测智慧大屏  ——  前端交互与可视化
   所有图表数据来自 /api/overview，实时流来自 /api/live/stream + /api/live/status
   ========================================================================== */
(function () {
  'use strict';

  var COLORS = {
    cyan: '#2ee6d6',
    cyanStrong: '#6ff7ec',
    amber: '#ffb547',
    rose: '#ff5c7a',
    blue: '#4aa8ff',
    mint: '#35d6a4',
    violet: '#8b7bff'
  };
  var FONT = "'Microsoft YaHei','PingFang SC','Noto Sans SC','Segoe UI',sans-serif";
  var MONO = "'Bahnschrift','DIN Alternate','Consolas','Microsoft YaHei',monospace";
  var WEEKDAYS = ['周日', '周一', '周二', '周三', '周四', '周五', '周六'];
  var TYPE_ORDER = ['pedestrian', 'rider', 'partially-visible-person', 'crowd'];
  var TYPE_LABEL = {
    pedestrian: '行人',
    rider: '骑行者',
    'partially-visible-person': '部分可见',
    crowd: '人群'
  };
  var TYPE_COLOR = {
    pedestrian: COLORS.cyan,
    rider: COLORS.blue,
    'partially-visible-person': COLORS.amber,
    crowd: COLORS.rose
  };
  var MODEL_SHORT = { yolov8n: 'YOLOv8n', ssdlite: 'SSDLite320', hog_svm: 'HOG+SVM' };
  var MODEL_COLORS = { yolov8n: COLORS.cyan, ssdlite: COLORS.amber, hog_svm: COLORS.violet };
  var MODEL_COLOR_FALLBACK = [COLORS.cyan, COLORS.amber, COLORS.violet, COLORS.blue, COLORS.rose, COLORS.mint];
  var DATASET_F1_ORDER = ['Penn-Fudan', 'MOT17', 'WiderPerson'];
  var CONF_MIN = 0.05;
  var CONF_MAX = 0.95;
  var CONF_STEP = 0.05;
  var CONF_DEFAULT = 0.25;
  var FLOW_TREND_MAX = 100;
  var CSV_HEADER = ['label', 'score', 'x1', 'y1', 'x2', 'y2', 'model', 'inference_ms'];
  var METRIC_DEFS = [
    { key: 'precision', name: 'Precision', color: COLORS.cyan },
    { key: 'recall', name: 'Recall', color: COLORS.blue },
    { key: 'f1', name: 'F1', color: COLORS.amber },
    { key: 'mAP50', name: 'mAP@0.5', color: COLORS.rose },
    { key: 'mAP50_95', name: 'mAP@0.5:0.95', color: COLORS.violet }
  ];
  var MODEL_ALIASES = {
    yolo: 'yolov8n',
    yolov8: 'yolov8n',
    yolov8n: 'yolov8n',
    ssd: 'ssdlite',
    ssdlite: 'ssdlite',
    ssdlite320: 'ssdlite',
    hog: 'hog_svm',
    'hog+svm': 'hog_svm',
    hog_svm: 'hog_svm'
  };

  var state = {
    overview: null,
    charts: {},
    resizeObservers: [],
    models: [],
    availableModels: [],
    samples: [],
    videos: [],
    streaming: false,
    streamStartedAt: 0,
    statusTimer: null,
    trend: [],
    detectAbort: null,
    hasResult: false,
    resultData: null,
    resultLabel: '',
    lastFile: null,
    toastTimer: null,
    overviewFailures: 0,
    pollBusy: false,
    bottomTab: 'flow',
    metricsTab: 'metrics',
    flow: null,
    flowTag: '',
    galleryTag: '',
    overviewLoaded: false,
    autoModel: '',
    autoStartPending: false,
    streamGeneration: null,
    pendingConf: null,
    confBusy: false,
    external: null,
    stability: null,
    device: ''
  };

  // ------------------------------------------------------------------ 基础工具
  function $(id) { return document.getElementById(id); }

  function pad2(n) { return n < 10 ? '0' + n : '' + n; }

  function escapeHtml(value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, function (ch) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch];
    });
  }

  function fmtInt(n) {
    var v = Number(n);
    return isFinite(v) ? Math.round(v).toLocaleString('en-US') : '0';
  }

  function fmtNum(n, d) {
    var v = Number(n);
    if (!isFinite(v)) return '--';
    return v.toFixed(d == null ? 2 : d);
  }

  function safeNum(v) {
    if (v === null || v === undefined || v === '' || typeof v === 'boolean') return null;
    var n = Number(v);
    return isFinite(n) ? n : null;
  }

  function fmtDelta(v) {
    var n = safeNum(v);
    if (n == null) return '--';
    return (n >= 0 ? '+' : '−') + Math.abs(n).toFixed(3);
  }

  function fmtModelNum(v, digits) {
    var n = safeNum(v);
    if (n == null) return '--';
    if (n > 1 && n <= 100) n = n / 100; // 容错：兼容百分比形式（如 62.5）
    return n.toFixed(digits == null ? 3 : digits);
  }

  function setText(id, text) {
    var node = $(id);
    if (node) node.textContent = text;
  }

  function showToast(message, type, duration) {
    var t = $('toast');
    if (!t) return;
    t.textContent = message;
    t.className = 'toast show' + (type ? ' ' + type : '');
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(function () {
      t.className = 'toast' + (type ? ' ' + type : '');
    }, duration || 4200);
  }

  function apiGet(url, timeoutMs) {
    var ctrl = new AbortController();
    var timer = setTimeout(function () { try { ctrl.abort(); } catch (e) {} }, timeoutMs || 8000);
    return fetch(url, { cache: 'no-store', signal: ctrl.signal })
      .then(function (resp) {
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        return resp.json();
      })
      .catch(function (err) {
        if (err && err.name === 'AbortError') throw new Error('请求超时');
        throw err;
      })
      .finally(function () { clearTimeout(timer); });
  }

  // ------------------------------------------------------------------ 置信度阈值
  function getConf() {
    var el = $('confRange');
    var v = el ? parseFloat(el.value) : CONF_DEFAULT;
    if (!isFinite(v)) v = CONF_DEFAULT;
    v = Math.min(CONF_MAX, Math.max(CONF_MIN, v));
    return Math.round(v * 100) / 100;
  }

  function setConf(value) {
    var v = Number(value);
    if (!isFinite(v) || v < CONF_MIN || v > CONF_MAX) return false;
    v = Math.round(v / CONF_STEP) * CONF_STEP;
    v = Math.min(CONF_MAX, Math.max(CONF_MIN, v));
    v = Math.round(v * 100) / 100;
    var el = $('confRange');
    if (el) {
      el.value = String(v);
      var pct = ((v - CONF_MIN) / (CONF_MAX - CONF_MIN)) * 100;
      el.style.setProperty('--fill', Math.max(0, Math.min(100, pct)).toFixed(1) + '%');
      el.setAttribute('aria-valuetext', v.toFixed(2));
    }
    setText('confVal', v.toFixed(2));
    return true;
  }

  function markConfPending(text) {
    var hint = $('confHint');
    if (!hint) return;
    hint.textContent = text;
    hint.classList.add('pending');
  }

  function resetConfHint() {
    var hint = $('confHint');
    if (!hint) return;
    hint.textContent = '视频实时生效 · 单图需重测';
    hint.classList.remove('pending');
  }

  async function applyLiveConf() {
    if (!state.streaming || state.streamGeneration == null ||
        state.confBusy || state.pendingConf == null) return;
    var generation = state.streamGeneration;
    var value = state.pendingConf;
    state.pendingConf = null;
    state.confBusy = true;
    try {
      var response = await fetch('/api/live/conf', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ generation: generation, conf: value }),
        signal: AbortSignal.timeout(5000)
      });
      if (!response.ok) throw new Error();
    } catch (e) {
      if (state.streaming && state.streamGeneration === generation && state.pendingConf == null) {
        markConfPending('更新失败，请重试');
        showToast('阈值更新失败，请重新调整滑块', 'warn');
      }
    } finally {
      state.confBusy = false;
      if (state.pendingConf != null) applyLiveConf();
    }
  }

  // ------------------------------------------------------------------ 时钟
  function tickClock() {
    var now = new Date();
    setText('clockTime', pad2(now.getHours()) + ':' + pad2(now.getMinutes()) + ':' + pad2(now.getSeconds()));
    setText('clockDate', now.getFullYear() + '/' + pad2(now.getMonth() + 1) + '/' + pad2(now.getDate()) + ' ' + WEEKDAYS[now.getDay()]);
  }

  // ------------------------------------------------------------------ ECharts 基础
  function initChart(id) {
    var node = $(id);
    if (!node) return null;
    if (state.charts[id]) return state.charts[id];
    if (!window.echarts) return null;
    try {
      var chart = window.echarts.init(node, null, { renderer: 'canvas' });
      state.charts[id] = chart;
      if (window.ResizeObserver) {
        var ro = new ResizeObserver(function () {
          try { chart.resize(); } catch (e) {}
        });
        ro.observe(node);
        state.resizeObservers.push(ro);
      }
      return chart;
    } catch (err) {
      console.warn('[dashboard] ECharts init failed for', id, err);
      return null;
    }
  }

  function setEmpty(chartId, emptyId, isEmpty, text) {
    var em = $(emptyId);
    var chart = $(chartId);
    if (em) {
      em.classList.toggle('show', !!isEmpty);
      if (text) {
        var label = em.querySelector('span:last-child');
        if (label) label.textContent = text;
      }
    }
    if (chart) chart.style.visibility = isEmpty ? 'hidden' : 'visible';
  }

  function tooltipBase() {
    return {
      backgroundColor: 'rgba(6,17,31,.95)',
      borderColor: 'rgba(46,230,214,.35)',
      borderWidth: 1,
      padding: [7, 10],
      textStyle: { color: '#eaf4ff', fontSize: 11, fontFamily: FONT },
      extraCssText: 'box-shadow:0 8px 24px rgba(0,0,0,.45);border-radius:4px;'
    };
  }

  function legendBase(extra) {
    var base = {
      top: 0,
      right: 2,
      icon: 'roundRect',
      itemWidth: 9,
      itemHeight: 5,
      itemGap: 9,
      textStyle: { color: '#9db3c8', fontSize: 9.5, fontFamily: FONT }
    };
    if (extra) {
      for (var k in extra) {
        if (Object.prototype.hasOwnProperty.call(extra, k)) base[k] = extra[k];
      }
    }
    return base;
  }

  // ------------------------------------------------------------------ 顶部状态与 KPI
  function setPills(data, offline) {
    var pillData = $('pillData');
    var pillModel = $('pillModel');
    if (!pillData || !pillModel) return;
    if (offline) {
      pillData.className = 'status-chip err';
      pillData.querySelector('.chip-text').textContent = '数据离线';
      pillModel.className = 'status-chip err';
      pillModel.querySelector('.chip-text').textContent = '服务离线';
      return;
    }
    var ready = !!(data && data.data_ready !== false && data.totals && Number(data.totals.images) > 0);
    pillData.className = 'status-chip ' + (ready ? 'ok' : 'warn');
    pillData.querySelector('.chip-text').textContent = ready ? '数据就绪' : '数据待生成';
    pillData.title = ready ? 'summary.json 已加载，统计可视化就绪' : '等待数据预处理产物 summary.json';

    var avail = (data && data.available_models) || [];
    var online = avail.length > 0;
    pillModel.className = 'status-chip ' + (online ? 'ok' : 'warn');
    pillModel.querySelector('.chip-text').textContent = online ? '模型在线' : '模型待命';
    var devTxt = data && data.device ? ' · 推理设备 ' + String(data.device).toUpperCase() : '';
    pillModel.title = online ? '可用检测器：' + avail.join(' / ') + devTxt : '暂无可用检测模型';
  }

  function renderKpis(data) {
    var t = data.totals || {};
    setText('kpiDatasets', fmtInt(t.datasets));
    setText('kpiImages', fmtInt(t.images));
    setText('kpiPedestrians', fmtInt(t.pedestrians));
    setText('kpiAvg', fmtNum(t.avg_per_image, 2));
    var avail = data.available_models || [];
    setText('kpiModels', String(avail.length));

    var dsNames = (data.datasets || []).map(function (d) { return d.dataset; }).filter(Boolean);
    setText('kpiDatasetsSub', dsNames.length ? dsNames.join(' · ') : '开源行人数据集');
    var testN = data.splits && data.splits.test && data.splits.test.total;
    setText('kpiImagesSub', testN ? '清洗入库 · 测试集 ' + fmtInt(testN) + ' 张' : '清洗后统一入库');
    setText('kpiPedestriansSub', '统一 person 检测类别');
    setText('kpiAvgSub', '标注框总数 / 图像总数');
    setText('kpiModelsSub', '已评测 ' + (data.models || []).length + ' 个 · 可用 ' + avail.length + ' 个' +
      (data.device ? ' · ' + String(data.device).toUpperCase() : ''));
  }

  // ------------------------------------------------------------------ 外部样本 / 稳定性（新指标，缺失时优雅降级）
  function canonicalKey(rawKey) {
    var k = String(rawKey || '').trim().toLowerCase();
    return MODEL_ALIASES[k] || k;
  }

  function normalizeRate(v) {
    var n = safeNum(v);
    if (n == null) return null;
    if (n > 1 && n <= 100) n = n / 100;
    return Math.max(0, Math.min(1, n));
  }

  function modelEntries(container) {
    var out = [];
    if (!container || typeof container !== 'object') return out;
    if (Array.isArray(container)) {
      container.forEach(function (item, i) {
        if (!item || typeof item !== 'object') return;
        var key = canonicalKey(item.key || item.model || item.model_key || item.name || ('model_' + i));
        out.push({ key: key, data: item });
      });
    } else {
      Object.keys(container).forEach(function (k) {
        var item = container[k];
        if (!item || typeof item !== 'object' || Array.isArray(item)) return;
        out.push({ key: canonicalKey(k), data: item });
      });
    }
    var order = { yolov8n: 0, ssdlite: 1, hog_svm: 2 };
    out.sort(function (a, b) {
      var oa = Object.prototype.hasOwnProperty.call(order, a.key) ? order[a.key] : 9;
      var ob = Object.prototype.hasOwnProperty.call(order, b.key) ? order[b.key] : 9;
      return oa - ob;
    });
    return out;
  }

  function normalizeMetricRow(key, data) {
    var d = data || {};
    var p = normalizeRate(d.precision != null ? d.precision : d.P);
    var r = normalizeRate(d.recall != null ? d.recall : d.R);
    var f1 = normalizeRate(d.f1 != null ? d.f1 : d.F1);
    if (f1 == null && p != null && r != null && (p + r) > 0) f1 = 2 * p * r / (p + r);
    var map50 = normalizeRate(d.mAP50 != null ? d.mAP50 : (d.map50 != null ? d.map50 : d['mAP@0.5']));
    var map5095 = normalizeRate(d.mAP50_95 != null ? d.mAP50_95 : (d.map50_95 != null ? d.map50_95 : d['mAP@0.5:0.95']));
    return {
      key: key,
      name: MODEL_SHORT[key] || String(d.name || d.label || key),
      precision: p,
      recall: r,
      f1: f1,
      mAP50: map50,
      mAP50_95: map5095,
      images: safeNum(d.images),
      n_gt: safeNum(d.n_gt != null ? d.n_gt : d.gt_boxes)
    };
  }

  function normalizeExternal(raw) {
    if (!raw || typeof raw !== 'object' || raw.available === false) return null;
    var entries = modelEntries(raw.models || raw.external_models || null);
    if (!entries.length) return null;
    var models = entries.map(function (e) { return normalizeMetricRow(e.key, e.data); });
    var testMap = {};
    modelEntries(raw.widerperson_test || raw.internal_test || raw.test || null).forEach(function (e) {
      testMap[e.key] = normalizeMetricRow(e.key, e.data);
    });
    var meta = raw.external && typeof raw.external === 'object' ? raw.external : {};
    var dataset = String(meta.dataset || raw.dataset || 'WiderPerson-external');
    return {
      generated_at: raw.generated_at || '',
      dataset: dataset,
      datasetShort: dataset.replace(/\s*\([^)]*\)\s*/g, ' ').trim() || dataset,
      images: safeNum(meta.images != null ? meta.images : raw.images),
      gt_boxes: safeNum(meta.gt_boxes != null ? meta.gt_boxes : raw.gt_boxes),
      models: models,
      testMap: testMap,
      note: raw.note || ''
    };
  }

  function normalizeStability(raw) {
    if (!raw || typeof raw !== 'object' || raw.available === false) return null;
    var boot = raw.bootstrap && typeof raw.bootstrap === 'object' ? raw.bootstrap : {};
    var entries = modelEntries(boot.models || raw.bootstrap_models || null);
    var f1 = [];
    var detail = [];
    entries.forEach(function (e) {
      var d = e.data || {};
      var f1d = d.f1 && typeof d.f1 === 'object' ? d.f1 : null;
      if (!f1d) return;
      var mean = normalizeRate(f1d.mean);
      var lo = normalizeRate(f1d.ci_low != null ? f1d.ci_low : f1d.low);
      var hi = normalizeRate(f1d.ci_high != null ? f1d.ci_high : f1d.high);
      if (lo == null) lo = mean;
      if (hi == null) hi = mean;
      if (lo == null && mean == null) return;
      f1.push({ key: e.key, name: MODEL_SHORT[e.key] || e.key, mean: mean, lo: lo, hi: hi });
      var parts = [String(MODEL_SHORT[e.key] || e.key) + ' F1 ' + (mean != null ? mean.toFixed(3) : '--') +
        ' [' + (lo != null ? lo.toFixed(3) : '--') + ', ' + (hi != null ? hi.toFixed(3) : '--') + ']'];
      ['precision', 'recall', 'mAP50'].forEach(function (mk) {
        var md = d[mk] && typeof d[mk] === 'object' ? d[mk] : null;
        if (!md) return;
        var m = normalizeRate(md.mean);
        var l = normalizeRate(md.ci_low != null ? md.ci_low : md.low);
        var h = normalizeRate(md.ci_high != null ? md.ci_high : md.high);
        if (m == null && l == null) return;
        parts.push(mk + ' ' + (m != null ? m.toFixed(3) : '--') + ' [' + (l != null ? l.toFixed(3) : '--') + ', ' + (h != null ? h.toFixed(3) : '--') + ']');
      });
      detail.push(parts.join(' · '));
    });
    var seeds = null;
    if (raw.seed_runs && typeof raw.seed_runs === 'object') {
      var counts = [];
      if (Array.isArray(raw.seed_runs)) {
        if (raw.seed_runs.length) counts.push(raw.seed_runs.length);
      } else {
        Object.keys(raw.seed_runs).forEach(function (k) {
          var arr = raw.seed_runs[k];
          if (Array.isArray(arr) && arr.length) counts.push(arr.length);
        });
      }
      if (counts.length) seeds = { n: Math.max.apply(null, counts) };
    }
    return {
      generated_at: raw.generated_at || '',
      f1: f1,
      seeds: seeds,
      detail: detail.join('\n'),
      note: raw.note || ''
    };
  }

  function renderStabilityStrip() {
    var strip = $('stabilityStrip');
    var items = $('stabilityItems');
    if (!strip || !items) return;
    var st = state.stability;
    var ext = state.external;
    if (!st || (!st.f1.length && !ext)) {
      strip.hidden = true;
      items.innerHTML = '';
      return;
    }
    var html = [];
    var genNote = st.generated_at ? ' · 生成于 ' + st.generated_at : '';
    if (st.f1.length) {
      html.push('<span class="ss-group"><span class="ss-label">F1 95%CI</span>');
      st.f1.forEach(function (it) {
        var color = MODEL_COLORS[it.key] || COLORS.cyan;
        var tip = it.name + ' F1 均值 ' + (it.mean != null ? it.mean.toFixed(3) : '--') +
          ' · 95% CI [' + (it.lo != null ? it.lo.toFixed(3) : '--') + ', ' + (it.hi != null ? it.hi.toFixed(3) : '--') + ']' +
          genNote + (st.detail ? '\n' + st.detail : '');
        html.push('<span class="ss-chip" style="--dot:' + color + '" title="' + escapeHtml(tip) + '">' +
          '<i class="ss-dot"></i><span class="ss-name">' + escapeHtml(it.name) + '</span>' +
          '<b>' + (it.lo != null ? it.lo.toFixed(2) : '--') + '–' + (it.hi != null ? it.hi.toFixed(2) : '--') + '</b></span>');
      });
      html.push('</span>');
    }
    if (ext && ext.models.length) {
      var valid = ext.models.filter(function (m) { return m.f1 != null; });
      if (valid.length) {
        var best = valid.slice().sort(function (a, b) { return b.f1 - a.f1; })[0];
        var allTip = valid.map(function (m) { return m.name + ' F1 ' + m.f1.toFixed(3); }).join(' · ');
        if (html.length) html.push('<span class="ss-sep" aria-hidden="true"></span>');
        html.push('<span class="ss-group"><span class="ss-label">外部 ' + (ext.images != null ? Math.round(ext.images) : '--') + ' 图（训练未见）F1</span>' +
          '<span class="ss-chip" style="--dot:' + (MODEL_COLORS[best.key] || COLORS.amber) + '" title="' + escapeHtml(allTip + (ext.generated_at ? ' · 生成于 ' + ext.generated_at : '')) + '">' +
          '<i class="ss-dot"></i><span class="ss-name">' + escapeHtml(best.name) + '</span><b>' + best.f1.toFixed(3) + '</b></span></span>');
      }
    }
    if (st.seeds && st.seeds.n > 1) {
      if (html.length) html.push('<span class="ss-sep" aria-hidden="true"></span>');
      html.push('<span class="ss-group"><span class="ss-label">多种子重训</span><span class="ss-chip ss-chip-quiet"><b>' + st.seeds.n + '</b> seeds</span></span>');
    }
    if (!html.length) {
      strip.hidden = true;
      items.innerHTML = '';
      return;
    }
    items.innerHTML = html.join('');
    strip.hidden = false;
  }

  function renderDevice(data) {
    var dev = String((data && data.device) || '').toUpperCase();
    state.device = dev;
    var badge = $('deviceBadge');
    if (badge) {
      if (dev) {
        badge.textContent = dev;
        badge.title = '实时推理设备：' + dev + (dev === 'CUDA' ? '（GPU 加速）' : '（CPU）');
        badge.hidden = false;
      } else {
        badge.hidden = true;
      }
    }
    var foot = $('tableFootNote');
    if (foot) {
      var proto = (data && data.eval_protocol) || {};
      var evalDev = String(proto.device || '').toUpperCase();
      foot.textContent = '参数 M / 训练 s / 推理 ms · 单张端到端' + (evalDev ? '（评测 ' + evalDev + '）' : '') +
        (dev ? ' · 实时推理 ' + dev : '');
    }
  }

  // ------------------------------------------------------------------ 图表：数据集对比
  function renderDatasetChart(datasets) {
    var chart = initChart('chartDataset');
    if (!chart) { setEmpty('chartDataset', 'emptyDataset', true, '图表组件加载失败'); return; }
    if (!Array.isArray(datasets) || !datasets.length) {
      chart.clear();
      setEmpty('chartDataset', 'emptyDataset', true, '等待数据');
      return;
    }
    setEmpty('chartDataset', 'emptyDataset', false);
    var names = datasets.map(function (d) { return d.dataset; });
    var images = datasets.map(function (d) { return Number(d.images) || 0; });
    var peds = datasets.map(function (d) { return Number(d.pedestrians) || 0; });

    chart.setOption({
      animationDuration: 650,
      tooltip: Object.assign(tooltipBase(), {
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(46,230,214,.06)' } },
        formatter: function (params) {
          if (!Array.isArray(params)) params = [params];
          var dsName = params[0] ? params[0].axisValue : '';
          var ds = datasets.filter(function (d) { return d.dataset === dsName; })[0];
          var rows = params.map(function (p) {
            return '<div style="display:flex;justify-content:space-between;gap:18px;line-height:1.7">' +
              '<span>' + p.marker + ' ' + escapeHtml(p.seriesName) + '</span>' +
              '<b style="font-family:' + MONO + '">' + fmtInt(p.value) + '</b></div>';
          }).join('');
          var extra = ds ? '<div style="margin-top:4px;color:#8fb2cc;font-size:10px">均 ' + fmtNum(ds.avg_per_image, 2) +
            ' 人/图 · 最多 ' + fmtInt(ds.max_per_image) + ' 人 · 遮挡 ' + fmtInt(ds.occluded_boxes) + ' 框</div>' : '';
          return '<div style="font-weight:600;margin-bottom:3px">' + escapeHtml(dsName) + '</div>' + rows + extra;
        }
      }),
      legend: legendBase({ data: ['图像数', '行人标注数'] }),
      grid: { left: 42, right: 44, top: 28, bottom: 22 },
      xAxis: {
        type: 'category',
        data: names,
        axisLine: { lineStyle: { color: 'rgba(130,170,200,.32)' } },
        axisTick: { show: false },
        axisLabel: { color: '#a9c2d8', fontSize: 10, interval: 0, margin: 9, fontFamily: FONT }
      },
      yAxis: [
        {
          type: 'value',
          name: '图像',
          nameTextStyle: { color: '#5f7d96', fontSize: 9, padding: [0, 0, 0, 0] },
          splitLine: { lineStyle: { color: 'rgba(120,160,200,.1)' } },
          axisLabel: {
            color: '#7f98b0', fontSize: 9,
            formatter: function (v) { return v >= 1000 ? (v / 1000).toFixed(v >= 10000 ? 0 : 1) + 'k' : v; }
          }
        },
        {
          type: 'value',
          name: '行人',
          nameTextStyle: { color: '#5f7d96', fontSize: 9, padding: [0, 0, 0, 0] },
          splitLine: { show: false },
          axisLabel: {
            color: '#7f98b0', fontSize: 9,
            formatter: function (v) { return v >= 1000 ? (v / 1000).toFixed(v >= 10000 ? 0 : 1) + 'k' : v; }
          }
        }
      ],
      series: [
        {
          name: '图像数',
          type: 'bar',
          data: images,
          yAxisIndex: 0,
          barWidth: '21%',
          barMaxWidth: 26,
          barGap: '22%',
          itemStyle: {
            borderRadius: [3, 3, 0, 0],
            color: new window.echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: '#63f7ec' },
              { offset: 1, color: 'rgba(46,230,214,.2)' }
            ])
          },
          emphasis: { itemStyle: { color: '#8dfff5' } }
        },
        {
          name: '行人标注数',
          type: 'bar',
          data: peds,
          yAxisIndex: 1,
          barWidth: '21%',
          barMaxWidth: 26,
          itemStyle: {
            borderRadius: [3, 3, 0, 0],
            color: new window.echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: '#ffd07f' },
              { offset: 1, color: 'rgba(255,181,71,.2)' }
            ])
          },
          emphasis: { itemStyle: { color: '#ffe0a8' } }
        }
      ]
    }, true);
  }

  // ------------------------------------------------------------------ 图表：行人类型
  function renderTypesChart(wpTypes) {
    var chart = initChart('chartTypes');
    var legend = $('typeLegend');
    var src = wpTypes && typeof wpTypes === 'object' ? wpTypes : {};
    var keys = TYPE_ORDER.slice();
    Object.keys(src).forEach(function (k) { if (keys.indexOf(k) === -1) keys.push(k); });
    var items = [];
    keys.forEach(function (k) {
      if (!Object.prototype.hasOwnProperty.call(src, k)) return;
      var val = Number(src[k]);
      if (!isFinite(val)) return;
      items.push({ key: k, name: TYPE_LABEL[k] || k, value: val });
    });
    var total = items.reduce(function (a, b) { return a + b.value; }, 0);
    var empty = items.length === 0 || total <= 0;
    setText('tagTypes', empty ? 'WiderPerson 全量' : '全量 ' + fmtInt(total) + ' 框');

    if (!chart) {
      if (legend) legend.innerHTML = '';
      setEmpty('chartTypes', 'emptyTypes', true, '图表组件加载失败');
      return;
    }
    setEmpty('chartTypes', 'emptyTypes', empty, '等待数据');
    if (empty) {
      if (legend) legend.innerHTML = '';
      chart.clear();
      return;
    }

    if (legend) {
      legend.innerHTML = items.map(function (it) {
        var color = TYPE_COLOR[it.key] || COLORS.cyan;
        var pct = (it.value / total * 100).toFixed(1);
        return '<div class="type-row" title="' + escapeHtml(it.name) + ' · ' + fmtInt(it.value) + ' 框 · ' + pct + '%">' +
          '<span class="type-dot" style="color:' + color + '"></span>' +
          '<span class="type-name">' + escapeHtml(it.name) + '</span>' +
          '<span class="type-count">' + fmtInt(it.value) + '</span>' +
          '<span class="type-pct">' + pct + '%</span></div>';
      }).join('');
    }

    var chartW = 0;
    try { chartW = chart.getWidth(); } catch (e) { chartW = 0; }
    var small = chartW > 0 && chartW < 235;
    var innerR = small ? '42%' : '39%';
    var titleFs = small ? 12 : 15;
    var titleTop = small ? '38%' : '36%';

    chart.setOption({
      animationDuration: 700,
      tooltip: Object.assign(tooltipBase(), {
        trigger: 'item',
        formatter: function (p) {
          return '<div style="font-weight:600;margin-bottom:2px">' + escapeHtml(p.name) + '</div>' +
            '<div>' + p.marker + ' 标注框：<b style="font-family:' + MONO + '">' + fmtInt(p.value) + '</b>（' + p.percent + '%）</div>';
        }
      }),
      title: {
        text: fmtInt(total),
        subtext: '全量标注',
        left: 'center',
        top: titleTop,
        textAlign: 'center',
        textStyle: { color: '#f2fbff', fontSize: titleFs, fontWeight: 700, fontFamily: MONO },
        subtextStyle: { color: '#8fb2cc', fontSize: 8, fontFamily: FONT, lineHeight: 12 },
        itemGap: 2
      },
      series: [{
        type: 'pie',
        roseType: 'radius',
        radius: [innerR, '80%'],
        center: ['50%', '52%'],
        startAngle: 100,
        itemStyle: { borderRadius: 3, borderColor: 'rgba(8,22,40,.92)', borderWidth: 2 },
        label: { show: false },
        labelLine: { show: false },
        emphasis: {
          scale: true,
          scaleSize: 4,
          itemStyle: { shadowBlur: 14, shadowColor: 'rgba(46,230,214,.35)' }
        },
        data: items.map(function (it) {
          return { name: it.name, value: it.value, itemStyle: { color: TYPE_COLOR[it.key] || COLORS.cyan } };
        })
      }]
    }, true);
  }

  // ------------------------------------------------------------------ 图表：堆叠百分比（尺度 / 密度）
  function renderStackedChart(chartId, emptyId, rows, opts) {
    var chart = initChart(chartId);
    if (!chart) { setEmpty(chartId, emptyId, true, '图表组件加载失败'); return; }
    if (!Array.isArray(rows) || !rows.length) {
      chart.clear();
      setEmpty(chartId, emptyId, true, '等待数据');
      return;
    }
    setEmpty(chartId, emptyId, false);

    var dsList = [];
    rows.forEach(function (r) {
      if (r && r.dataset && dsList.indexOf(r.dataset) === -1) dsList.push(r.dataset);
    });
    var lookup = {};
    rows.forEach(function (r) {
      if (!r || !r.dataset) return;
      lookup[r.dataset + '|' + r[opts.dimKey]] = r;
    });

    var series = opts.categories.map(function (cat, idx) {
      var color = opts.colors[idx];
      var data = dsList.map(function (ds) {
        var r = lookup[ds + '|' + cat.key];
        return r ? +(Number(r.ratio || 0) * 100).toFixed(1) : 0;
      });
      var borderRadius = [0, 0, 0, 0];
      if (idx === 0) borderRadius = [2, 0, 0, 2];
      if (idx === opts.categories.length - 1) borderRadius = [0, 2, 2, 0];
      return {
        name: cat.label,
        type: 'bar',
        stack: 'total',
        data: data,
        barWidth: '46%',
        barMaxWidth: 22,
        itemStyle: { color: color, borderRadius: borderRadius },
        label: {
          show: true,
          position: 'inside',
          formatter: function (p) { return p.value >= 9 ? Math.round(p.value) + '%' : ''; },
          color: (idx === 1 || idx === 2) ? '#04131f' : '#eaf6ff',
          fontSize: 8.5,
          fontWeight: 600,
          fontFamily: MONO
        },
        emphasis: { focus: 'series' }
      };
    });

    chart.setOption({
      animationDuration: 600,
      tooltip: Object.assign(tooltipBase(), {
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(46,230,214,.05)' } },
        formatter: function (params) {
          if (!Array.isArray(params)) params = [params];
          var ds = params[0] ? params[0].axisValue : '';
          var lines = params.map(function (p) {
            var cat = opts.categories.filter(function (c) { return c.label === p.seriesName; })[0];
            var r = cat ? lookup[ds + '|' + cat.key] : null;
            var extra = r ? ' · ' + fmtInt(r[opts.valueField]) + ' ' + opts.valueLabel : '';
            return '<div style="display:flex;justify-content:space-between;gap:14px;line-height:1.65">' +
              '<span>' + p.marker + ' ' + escapeHtml(p.seriesName) + '</span>' +
              '<span style="font-family:' + MONO + '"><b>' + Number(p.value).toFixed(1) + '%</b>' +
              '<span style="color:#7f98b0">' + extra + '</span></span></div>';
          }).join('');
          return '<div style="font-weight:600;margin-bottom:3px">' + escapeHtml(ds) + '</div>' + lines;
        }
      }),
      legend: legendBase({ data: opts.categories.map(function (c) { return c.label; }) }),
      grid: { left: 4, right: 12, top: 25, bottom: 2, containLabel: true },
      xAxis: {
        type: 'value',
        min: 0,
        max: 100,
        splitNumber: 2,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { lineStyle: { color: 'rgba(120,160,200,.09)' } },
        axisLabel: { color: '#7f98b0', fontSize: 8.5, formatter: '{value}%' }
      },
      yAxis: {
        type: 'category',
        data: dsList,
        inverse: true,
        axisLine: { lineStyle: { color: 'rgba(130,170,200,.28)' } },
        axisTick: { show: false },
        axisLabel: { color: '#a9c2d8', fontSize: 10, fontFamily: FONT, margin: 7 }
      },
      series: series
    }, true);
  }

  function renderScaleChart(rows) {
    renderStackedChart('chartScale', 'emptyScale', rows, {
      dimKey: 'scale',
      categories: [
        { key: 'small', label: '小目标' },
        { key: 'medium', label: '中目标' },
        { key: 'large', label: '大目标' }
      ],
      colors: [COLORS.blue, COLORS.cyan, COLORS.amber],
      valueField: 'count',
      valueLabel: '框'
    });
  }

  function renderDensityChart(rows) {
    renderStackedChart('chartDensity', 'emptyDensity', rows, {
      dimKey: 'density',
      categories: [
        { key: 'single', label: '单人' },
        { key: 'few', label: '少人' },
        { key: 'crowd', label: '拥挤' }
      ],
      colors: [COLORS.cyan, COLORS.amber, COLORS.rose],
      valueField: 'images',
      valueLabel: '图'
    });
  }

  // ------------------------------------------------------------------ 表格：算法性能对比
  function shortModelName(m) {
    var key = String((m && m.key) || '').toLowerCase();
    if (MODEL_SHORT[key]) return MODEL_SHORT[key];
    var name = String((m && m.name) || key || '--');
    return name.length > 13 ? name.slice(0, 13) : name;
  }

  function shortFamily(family) {
    var f = String(family || '');
    if (/anchor-free/i.test(f)) return '无锚CNN';
    if (/anchor-based/i.test(f)) return '锚框CNN';
    if (/classical/i.test(f)) return '传统ML';
    if (/transformer/i.test(f)) return 'Transformer';
    return f ? f.slice(0, 7) : '—';
  }

  function fmtPerfOne(v) {
    var n = Number(v);
    if (!isFinite(n) || n <= 0) return '--';
    if (n >= 10000) return (n / 1000).toFixed(0) + 'k';
    if (n >= 1000) return (n / 1000).toFixed(2) + 'k';
    return n.toFixed(1);
  }

  function fmtParams(v) {
    var n = Number(v);
    if (!isFinite(n)) return '--';
    if (n > 0 && n < 0.01) return n.toFixed(3);
    return n.toFixed(2);
  }

  function renderModelsTable(models) {
    var tbody = $('modelTbody');
    var tag = $('tagModels');
    if (!tbody) return;
    if (!Array.isArray(models) || !models.length) {
      tbody.innerHTML = '<tr><td colspan="9" class="table-empty">等待评测数据</td></tr>';
      if (tag) tag.textContent = '待评测';
      return;
    }
    if (tag) tag.textContent = models.length + ' 个模型';

    var best = {};
    var bestDefs = [
      ['precision', 'max'], ['recall', 'max'], ['f1', 'max'], ['mAP50', 'max'], ['mAP50_95', 'max'],
      ['inference_ms', 'min'], ['train_time_sec', 'min'], ['params_M', 'min']
    ];
    bestDefs.forEach(function (def) {
      var key = def[0];
      var dir = def[1];
      var vals = models.map(function (m) { return Number(m[key]); }).filter(function (v) { return isFinite(v) && v > 0; });
      if (!vals.length) { best[key] = null; return; }
      best[key] = dir === 'max' ? Math.max.apply(null, vals) : Math.min.apply(null, vals);
    });

    function isBest(key, value) {
      var b = best[key];
      var v = Number(value);
      return b != null && isFinite(v) && Math.abs(v - b) < 1e-9;
    }

    function metricCell(m, key, label) {
      var raw = safeNum(m[key]);
      var ok = raw != null;
      var v = ok ? Math.max(0, Math.min(1, raw)) : 0;
      var b = ok && isBest(key, raw);
      return '<td class="cell-metric' + (b ? ' best' : '') + '" title="' + label + ' ' + (ok ? fmtNum(raw, 4) : '--') + '">' +
        '<div class="metric-top"><span class="mv">' + (ok ? fmtNum(raw, 3) : '--') + '</span>' +
        (b ? '<span class="best-star" aria-label="最优">★</span>' : '') + '</div>' +
        '<div class="mbar"><i style="width:' + (v * 100).toFixed(1) + '%"></i></div></td>';
    }

    tbody.innerHTML = models.map(function (m) {
      var bestP = isBest('params_M', m.params_M);
      var bestT = isBest('train_time_sec', m.train_time_sec);
      var bestI = isBest('inference_ms', m.inference_ms);
      var title = String(m.name || '') + (m.backbone ? ' · ' + m.backbone : '') +
        (m.family ? '\n' + m.family : '');
      return '<tr>' +
        '<td class="cell-model" title="' + escapeHtml(title) + '">' +
          '<div class="m-name">' + escapeHtml(shortModelName(m)) + '</div>' +
          '<div class="m-sub"><span class="m-key">' + escapeHtml(m.key || '') + '</span>' +
          '<span class="m-sep">·</span><span class="m-family">' + escapeHtml(shortFamily(m.family)) + '</span></div></td>' +
        '<td class="cell-num' + (bestP ? ' best' : '') + '" title="参数量 ' + fmtNum(m.params_M, 4) + ' M">' +
          fmtParams(m.params_M) + (bestP ? '<span class="best-star">★</span>' : '') + '</td>' +
        '<td class="cell-num' + (bestT ? ' best' : '') + '" title="训练耗时 ' + fmtNum(m.train_time_sec, 1) + ' s">' +
          fmtPerfOne(m.train_time_sec) + (bestT ? '<span class="best-star">★</span>' : '') + '</td>' +
        '<td class="cell-num' + (bestI ? ' best' : '') + '" title="单张推理 ' + fmtNum(m.inference_ms, 2) + ' ms">' +
          fmtPerfOne(m.inference_ms) + (bestI ? '<span class="best-star">★</span>' : '') + '</td>' +
        metricCell(m, 'precision', 'Precision') +
        metricCell(m, 'recall', 'Recall') +
        metricCell(m, 'f1', 'F1') +
        metricCell(m, 'mAP50', 'mAP@0.5') +
        metricCell(m, 'mAP50_95', 'mAP@0.5:0.95') +
        '</tr>';
    }).join('');
  }

  // ------------------------------------------------------------------ 图表：算法指标对比
  function setMetricsNote(text, title) {
    var box = $('metricsChartBox');
    var note = $('metricsNote');
    var noteText = $('metricsNoteText');
    var show = !!text;
    if (box) box.classList.toggle('has-note', show);
    if (note) {
      note.hidden = !show;
      note.title = title || text || '';
    }
    if (noteText) noteText.textContent = text || '';
  }

  function renderMetricsChart(models) {
    var chart = initChart('chartMetrics');
    if (!chart) { setMetricsNote(''); setEmpty('chartMetrics', 'emptyMetrics', true, '图表组件加载失败'); return; }
    setMetricsNote('');
    if (!Array.isArray(models) || !models.length) {
      chart.clear();
      setEmpty('chartMetrics', 'emptyMetrics', true, '等待数据');
      return;
    }
    setEmpty('chartMetrics', 'emptyMetrics', false);
    var names = models.map(function (m) { return shortModelName(m); });
    var byName = {};
    models.forEach(function (m) { byName[shortModelName(m)] = m; });

    chart.setOption({
      animationDuration: 650,
      tooltip: Object.assign(tooltipBase(), {
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(46,230,214,.06)' } },
        formatter: function (params) {
          if (!Array.isArray(params)) params = [params];
          var name = params[0] ? params[0].axisValue : '';
          var m = byName[name];
          var rows = params.map(function (p) {
            return '<div style="display:flex;justify-content:space-between;gap:18px;line-height:1.65">' +
              '<span>' + p.marker + ' ' + escapeHtml(p.seriesName) + '</span>' +
              '<b style="font-family:' + MONO + '">' + Number(p.value).toFixed(1) + '%</b></div>';
          }).join('');
          var extra = m ? '<div style="margin-top:4px;color:#8fb2cc;font-size:10px">参数量 ' + fmtNum(m.params_M, 2) +
            ' M · 推理 ' + fmtNum(m.inference_ms, 1) + ' ms · ' + fmtNum(m.fps, 1) + ' FPS</div>' : '';
          return '<div style="font-weight:600;margin-bottom:3px">' + escapeHtml(name) + '</div>' + rows + extra;
        }
      }),
      legend: legendBase({ data: METRIC_DEFS.map(function (d) { return d.name; }) }),
      grid: { left: 34, right: 8, top: 29, bottom: 20 },
      xAxis: {
        type: 'category',
        data: names,
        axisLine: { lineStyle: { color: 'rgba(130,170,200,.32)' } },
        axisTick: { show: false },
        axisLabel: { color: '#a9c2d8', fontSize: 9.5, interval: 0, margin: 8, fontFamily: FONT }
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 100,
        interval: 25,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { lineStyle: { color: 'rgba(120,160,200,.1)' } },
        axisLabel: { color: '#7f98b0', fontSize: 8.5, formatter: '{value}%' }
      },
      series: METRIC_DEFS.map(function (def) {
        return {
          name: def.name,
          type: 'bar',
          barWidth: '13%',
          barMaxWidth: 16,
          barGap: '15%',
          data: models.map(function (m) { return +(Number(m[def.key] || 0) * 100).toFixed(1); }),
          itemStyle: { color: def.color, borderRadius: [2, 2, 0, 0] },
          emphasis: { focus: 'series' }
        };
      })
    }, true);
  }

  function modelColor(model, index) {
    var key = String((model && model.key) || '').toLowerCase();
    return MODEL_COLORS[key] || MODEL_COLOR_FALLBACK[index % MODEL_COLOR_FALLBACK.length];
  }

  // ------------------------------------------------------------------ 图表：分数据集 F1
  function renderDatasetF1Chart(models) {
    var chart = initChart('chartMetrics');
    if (!chart) { setMetricsNote(''); setEmpty('chartMetrics', 'emptyMetrics', true, '图表组件加载失败'); return; }
    setMetricsNote('');
    if (!Array.isArray(models) || !models.length) {
      chart.clear();
      setEmpty('chartMetrics', 'emptyMetrics', true, '暂无分数据集指标');
      return;
    }

    var seen = {};
    models.forEach(function (m) {
      var pd = m && m.per_dataset;
      if (pd && typeof pd === 'object') {
        Object.keys(pd).forEach(function (ds) { seen[ds] = true; });
      }
    });
    var datasets = DATASET_F1_ORDER.filter(function (ds) { return seen[ds]; });
    Object.keys(seen).forEach(function (ds) {
      if (datasets.indexOf(ds) === -1) datasets.push(ds);
    });

    function f1Of(m, ds) {
      var pd = m && m.per_dataset && m.per_dataset[ds];
      if (!pd) return null;
      var v = Number(pd.f1);
      return isFinite(v) ? v : null;
    }

    var seriesModels = models.filter(function (m) {
      return datasets.some(function (ds) { return f1Of(m, ds) != null; });
    });
    if (!datasets.length || !seriesModels.length) {
      chart.clear();
      setEmpty('chartMetrics', 'emptyMetrics', true, '暂无分数据集指标');
      return;
    }
    setEmpty('chartMetrics', 'emptyMetrics', false);

    var series = seriesModels.map(function (m, idx) {
      var color = modelColor(m, idx);
      return {
        name: shortModelName(m),
        type: 'bar',
        barWidth: '18%',
        barMaxWidth: 24,
        barGap: '14%',
        data: datasets.map(function (ds) {
          var v = f1Of(m, ds);
          return v == null ? null : +(v * 100).toFixed(1);
        }),
        itemStyle: { color: color, borderRadius: [2, 2, 0, 0] },
        emphasis: { focus: 'series' }
      };
    });

    chart.setOption({
      animationDuration: 650,
      tooltip: Object.assign(tooltipBase(), {
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(46,230,214,.06)' } },
        formatter: function (params) {
          if (!Array.isArray(params)) params = [params];
          var ds = params[0] ? params[0].axisValue : '';
          var rows = params.map(function (p) {
            var m = seriesModels[p.seriesIndex];
            var pd = m && m.per_dataset && m.per_dataset[ds];
            var val = p.value;
            var valueHtml = (val == null || !isFinite(Number(val)))
              ? '<span style="color:#6f8aa2">暂无</span>'
              : '<b style="font-family:' + MONO + '">' + Number(val).toFixed(1) + '%</b>';
            var extra = pd ? '<span style="color:#7f98b0;font-size:9.5px;margin-left:8px">P ' + fmtNum(pd.precision, 2) +
              ' · R ' + fmtNum(pd.recall, 2) + ' · mAP ' + fmtNum(pd.mAP50, 2) + '</span>' : '';
            return '<div style="display:flex;justify-content:space-between;align-items:center;gap:16px;line-height:1.75">' +
              '<span>' + p.marker + ' ' + escapeHtml(p.seriesName) + extra + '</span>' + valueHtml + '</div>';
          }).join('');
          return '<div style="font-weight:600;margin-bottom:3px">' + escapeHtml(ds) + ' · F1</div>' + rows;
        }
      }),
      legend: legendBase({ data: seriesModels.map(function (m) { return shortModelName(m); }) }),
      grid: { left: 34, right: 8, top: 29, bottom: 20 },
      xAxis: {
        type: 'category',
        data: datasets,
        axisLine: { lineStyle: { color: 'rgba(130,170,200,.32)' } },
        axisTick: { show: false },
        axisLabel: { color: '#a9c2d8', fontSize: 9.5, interval: 0, margin: 8, fontFamily: FONT }
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 100,
        interval: 25,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { lineStyle: { color: 'rgba(120,160,200,.1)' } },
        axisLabel: { color: '#7f98b0', fontSize: 8.5, formatter: '{value}%' }
      },
      series: series
    }, true);
  }

  // ------------------------------------------------------------------ 图表：外部未见样本（external_eval.json）
  function renderExternalChart() {
    var chart = initChart('chartMetrics');
    if (!chart) { setMetricsNote(''); setEmpty('chartMetrics', 'emptyMetrics', true, '图表组件加载失败'); return; }
    var ext = state.external;
    if (!ext || !ext.models || !ext.models.length) {
      chart.clear();
      setMetricsNote('');
      setEmpty('chartMetrics', 'emptyMetrics', true, '等待外部样本评估数据');
      return;
    }
    setEmpty('chartMetrics', 'emptyMetrics', false);

    var items = ext.models;
    var names = items.map(function (m) { return m.name; });
    var byName = {};
    items.forEach(function (m) { byName[m.name] = m; });

    var internalByKey = {};
    (state.models || []).forEach(function (m) { if (m && m.key) internalByKey[m.key] = m; });
    var gaps = [];
    items.forEach(function (m) {
      var row = internalByKey[m.key];
      var testRow = ext.testMap && ext.testMap[m.key] ? ext.testMap[m.key] : null;
      var inF1 = row ? safeNum(row.f1) : null;
      if (inF1 == null && testRow) inF1 = safeNum(testRow.f1);
      if (inF1 != null && m.f1 != null) {
        gaps.push({ key: m.key, name: m.name, inF1: inF1, extF1: m.f1, delta: m.f1 - inF1 });
      }
    });

    var noteParts = ['外部样本 ' + (ext.images != null ? Math.round(ext.images) : '--') + ' 图（训练未见）'];
    if (ext.datasetShort) noteParts.push(ext.datasetShort);
    var detailLines = [];
    var f1Vals = items.map(function (m) { return m.f1; }).filter(function (v) { return v != null; });
    if (gaps.length) {
      var sumIn = 0, sumExt = 0;
      gaps.forEach(function (g) { sumIn += g.inF1; sumExt += g.extF1; });
      var meanIn = sumIn / gaps.length;
      var meanExt = sumExt / gaps.length;
      noteParts.push('内部测试均值 F1 ' + meanIn.toFixed(3) + ' → 外部 ' + meanExt.toFixed(3) + '（Δ ' + fmtDelta(meanExt - meanIn) + '）');
      detailLines = gaps.map(function (g) {
        return g.name + '：内部测试 F1 ' + g.inF1.toFixed(3) + ' → 外部 ' + g.extF1.toFixed(3) + '（Δ ' + fmtDelta(g.delta) + '）';
      });
    } else if (f1Vals.length) {
      var meanOnly = f1Vals.reduce(function (a, b) { return a + b; }, 0) / f1Vals.length;
      noteParts.push('平均 F1 ' + meanOnly.toFixed(3));
    }
    var noteText = noteParts.join(' · ');
    var titleLines = [
      ext.dataset + (ext.images != null ? ' · ' + Math.round(ext.images) + ' 图' : '') +
        (ext.gt_boxes != null ? ' · ' + Math.round(ext.gt_boxes) + ' 标注框' : '') +
        (ext.generated_at ? ' · 生成于 ' + ext.generated_at : '')
    ].concat(detailLines);
    if (ext.note) titleLines.push(String(ext.note));
    setMetricsNote(noteText, titleLines.join('\n'));

    function barLabel(color) {
      return {
        show: true,
        position: 'top',
        distance: 2,
        formatter: function (p) {
          var v = Number(p.value);
          return (p.value == null || !isFinite(v)) ? '' : v.toFixed(1);
        },
        color: color,
        fontSize: 8,
        fontFamily: MONO
      };
    }

    chart.setOption({
      animationDuration: 650,
      tooltip: Object.assign(tooltipBase(), {
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(46,230,214,.06)' } },
        formatter: function (params) {
          if (!Array.isArray(params)) params = [params];
          var name = params[0] ? params[0].axisValue : '';
          var m = byName[name];
          if (!m) return '';
          var rows = params.map(function (p) {
            var val = p.value;
            var ok = val != null && isFinite(Number(val));
            return '<div style="display:flex;justify-content:space-between;gap:18px;line-height:1.65">' +
              '<span>' + p.marker + ' ' + escapeHtml(p.seriesName) + '</span>' +
              '<b style="font-family:' + MONO + '">' + (ok ? Number(val).toFixed(1) + '%' : '暂无') + '</b></div>';
          }).join('');
          var extra = '<div style="margin-top:4px;color:#8fb2cc;font-size:10px">P ' + fmtModelNum(m.precision, 3) +
            ' · R ' + fmtModelNum(m.recall, 3) + ' · F1 ' + fmtModelNum(m.f1, 3) +
            ' · mAP@0.5 ' + fmtModelNum(m.mAP50, 3) + ' · mAP@0.5:0.95 ' + fmtModelNum(m.mAP50_95, 3) + '</div>';
          var gap = gaps.filter(function (g) { return g.key === m.key; })[0];
          if (gap) {
            extra += '<div style="margin-top:2px;color:#9db9cf;font-size:10px">内部测试 F1 ' + gap.inF1.toFixed(3) +
              ' → 外部 ' + gap.extF1.toFixed(3) + '（Δ ' + fmtDelta(gap.delta) + '）</div>';
          }
          if (m.images != null) {
            extra += '<div style="margin-top:2px;color:#7f98b0;font-size:9.5px">外部样本 ' + fmtInt(m.images) + ' 图' +
              (m.n_gt != null ? ' · ' + fmtInt(m.n_gt) + ' 标注框' : '') + '</div>';
          }
          return '<div style="font-weight:600;margin-bottom:3px">' + escapeHtml(name) + ' · 外部未见样本</div>' + rows + extra;
        }
      }),
      legend: legendBase({ data: ['F1', 'mAP@0.5'] }),
      grid: { left: 34, right: 8, top: 27, bottom: 20 },
      xAxis: {
        type: 'category',
        data: names,
        axisLine: { lineStyle: { color: 'rgba(130,170,200,.32)' } },
        axisTick: { show: false },
        axisLabel: { color: '#a9c2d8', fontSize: 9.5, interval: 0, margin: 8, fontFamily: FONT }
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: 100,
        interval: 25,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { lineStyle: { color: 'rgba(120,160,200,.1)' } },
        axisLabel: { color: '#7f98b0', fontSize: 8.5, formatter: '{value}%' }
      },
      series: [
        {
          name: 'F1',
          type: 'bar',
          barWidth: '15%',
          barMaxWidth: 20,
          barGap: '18%',
          data: items.map(function (m) { return m.f1 == null ? null : +(m.f1 * 100).toFixed(1); }),
          itemStyle: { color: COLORS.cyan, borderRadius: [3, 3, 0, 0] },
          label: barLabel('#b9d9e8'),
          emphasis: { focus: 'series' }
        },
        {
          name: 'mAP@0.5',
          type: 'bar',
          barWidth: '15%',
          barMaxWidth: 20,
          data: items.map(function (m) { return m.mAP50 == null ? null : +(m.mAP50 * 100).toFixed(1); }),
          itemStyle: { color: COLORS.amber, borderRadius: [3, 3, 0, 0] },
          label: barLabel('#e6c291'),
          emphasis: { focus: 'series' }
        }
      ]
    }, true);
  }

  function renderMetricsCard() {
    if (state.metricsTab === 'dataset') renderDatasetF1Chart(state.models);
    else if (state.metricsTab === 'external') renderExternalChart();
    else renderMetricsChart(state.models);
  }

  function switchMetricsTab(tab) {
    if (tab !== 'metrics' && tab !== 'dataset' && tab !== 'external') return;
    state.metricsTab = tab;
    document.querySelectorAll('[data-metrics-tab]').forEach(function (btn) {
      var on = btn.getAttribute('data-metrics-tab') === tab;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    renderMetricsCard();
  }

  // ------------------------------------------------------------------ 行人流量监测
  function deriveRolling(points, fps) {
    var win = Math.max(1, Math.round(Number(fps) > 0 ? Number(fps) : 30));
    var buf = [];
    return points.map(function (pt) {
      var c = Number(pt && pt.count) || 0;
      buf.push(c);
      if (buf.length > win) buf.shift();
      var roll = Number(pt && pt.count_rolling_1s);
      if (!isFinite(roll)) {
        roll = buf.reduce(function (a, b) { return a + b; }, 0) / buf.length;
      }
      return {
        frame: Number(pt && pt.frame) || 0,
        time_sec: Number(pt && pt.time_sec) || 0,
        count: c,
        count_rolling_1s: Math.round(roll * 100) / 100,
        entered: Number(pt && pt.entered) || 0,
        exited: Number(pt && pt.exited) || 0,
        mean_speed_px_sec: Number(pt && pt.mean_speed_px_sec) || 0,
        density_person_per_mpx: Number(pt && pt.density_person_per_mpx) || 0
      };
    });
  }

  function downsamplePoints(points, limit) {
    if (points.length <= limit || limit <= 1) return points.slice();
    var last = points.length - 1;
    var out = [];
    var seenIdx = {};
    for (var i = 0; i < limit; i++) {
      var idx = Math.round(i * last / (limit - 1));
      if (!seenIdx[idx]) { seenIdx[idx] = true; out.push(points[idx]); }
    }
    return out;
  }

  function adaptFlowRaw(raw) {
    if (!raw || raw.available === false || !Array.isArray(raw.per_frame)) return null;
    var all = deriveRolling(raw.per_frame, raw.fps);
    if (!all.length) return null;
    var out = {};
    Object.keys(raw).forEach(function (k) { if (k !== 'per_frame') out[k] = raw[k]; });
    out.available = true;
    out.trend = downsamplePoints(all, FLOW_TREND_MAX);
    return out;
  }

  function updateBottomTag() {
    var tag = $('tagBottom');
    if (!tag) return;
    if (state.bottomTab === 'gallery') {
      tag.textContent = state.galleryTag || '--';
      tag.title = '检测样本图库（点击缩略图使用当前模型检测）';
      return;
    }
    var f = state.flow;
    tag.textContent = state.flowTag || '--';
    tag.title = (f && f.available !== false)
      ? ('流量序列 ' + (f.sequence || '') + ' · ' + fmtInt(f.frames) + ' 帧 / ' + fmtNum(f.duration_sec, 1) +
         ' s · 平均 ' + fmtNum(f.avg_pedestrians_per_frame, 2) + ' 人/帧 · 进入 ' + fmtInt(f.entries) + ' / 离开 ' + fmtInt(f.exits))
      : '暂无流量数据';
  }

  function switchBottomTab(tab) {
    if (tab !== 'flow' && tab !== 'gallery') return;
    state.bottomTab = tab;
    document.querySelectorAll('[data-bottom-tab]').forEach(function (btn) {
      var on = btn.getAttribute('data-bottom-tab') === tab;
      btn.classList.toggle('active', on);
      btn.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    var panelFlow = $('panelFlow');
    var panelGallery = $('panelGallery');
    if (panelFlow) panelFlow.hidden = tab !== 'flow';
    if (panelGallery) panelGallery.hidden = tab !== 'gallery';
    updateBottomTag();
    if (tab === 'flow') {
      requestAnimationFrame(function () {
        var chart = state.charts['chartFlow'];
        if (chart) { try { chart.resize(); } catch (e) {} }
      });
    }
  }

  function renderFlow(flow) {
    state.flow = flow && flow.available !== false ? flow : null;
    var f = state.flow;
    var trend = f && Array.isArray(f.trend) ? f.trend : [];

    setText('fkUnique', f ? fmtInt(f.unique_pedestrians) : '--');
    setText('fkAvg', f ? fmtNum(f.avg_pedestrians_per_frame, 2) : '--');
    setText('fkPeak', f ? fmtInt(f.max_pedestrians_in_frame) : '--');
    setText('fkSpeed', f ? fmtNum(f.avg_speed_px_per_sec, 1) : '--');
    setText('fkEvents', f ? (fmtInt(f.entries) + ' / ' + fmtInt(f.exits)) : '--');

    var peakCard = $('fkCardPeak');
    if (peakCard) {
      peakCard.title = f
        ? ('单帧峰值 ' + fmtInt(f.max_pedestrians_in_frame) + ' 人 · 第 ' + fmtInt(f.peak_frame) + ' 帧 / ' +
           fmtNum(f.peak_time_sec, 1) + ' s · 最少 ' + fmtInt(f.min_pedestrians_in_frame) + ' 人')
        : '峰值人数';
    }
    var eventsCard = $('fkCardEvents');
    if (eventsCard) {
      eventsCard.title = f
        ? ('进入 ' + fmtInt(f.entries) + ' 次 / 离开 ' + fmtInt(f.exits) + ' 次 · 总标注 ' + fmtInt(f.total_annotations) + ' 框')
        : '进入 / 离开画面事件数';
    }
    var avgCard = $('fkCardAvg');
    if (avgCard) {
      avgCard.title = f ? ('平均 ' + fmtNum(f.avg_pedestrians_per_frame, 2) + ' 人/帧 · 中位速度 ' + fmtNum(f.median_speed_px_per_frame, 2) + ' px/帧') : '平均每帧行人数';
    }

    var seq = f && f.sequence ? String(f.sequence) : '';
    var shortSeq = seq ? seq.replace(/-FRCNN$/i, '') : 'MOT17-02';
    var fpsVal = f ? Number(f.fps) : 0;
    state.flowTag = f ? (shortSeq + ' · ' + (fpsVal > 0 ? Math.round(fpsVal) : '--') + 'fps') : '--';
    updateBottomTag();

    var chart = initChart('chartFlow');
    if (!chart) {
      setEmpty('chartFlow', 'emptyFlow', true, '图表组件加载失败');
      return;
    }
    if (!f || !trend.length) {
      chart.clear();
      setEmpty('chartFlow', 'emptyFlow', true, '暂无流量数据（flow_mot17_02.json）');
      return;
    }
    setEmpty('chartFlow', 'emptyFlow', false);

    var countData = trend.map(function (p) {
      return [Number(p.time_sec) || 0, Number(p.count) || 0];
    });
    var rollData = trend.map(function (p) {
      return [Number(p.time_sec) || 0, Number(p.count_rolling_1s) || 0];
    });
    var maxT = trend.length ? Number(trend[trend.length - 1].time_sec) || 0 : 10;
    var xMax = Math.max(1, Math.ceil(Number(f.duration_sec) > 0 ? Number(f.duration_sec) : maxT));

    function tipRow(color, label, value) {
      return '<div style="display:flex;justify-content:space-between;gap:18px;line-height:1.65">' +
        '<span><span style="display:inline-block;width:7px;height:7px;border-radius:2px;background:' + color + ';margin-right:5px"></span>' +
        escapeHtml(label) + '</span><b style="font-family:' + MONO + '">' + value + '</b></div>';
    }

    chart.setOption({
      animationDuration: 650,
      tooltip: Object.assign(tooltipBase(), {
        trigger: 'axis',
        axisPointer: { type: 'line', lineStyle: { color: 'rgba(46,230,214,.45)', width: 1 } },
        formatter: function (params) {
          if (!Array.isArray(params)) params = [params];
          var idx = params[0] ? params[0].dataIndex : -1;
          var p = trend[idx];
          if (!p) return '';
          return '<div style="font-weight:600;margin-bottom:3px">t = ' + fmtNum(p.time_sec, 2) + ' s · 第 ' + fmtInt(p.frame) + ' 帧</div>' +
            tipRow(COLORS.cyan, '每帧人数', fmtInt(p.count)) +
            tipRow(COLORS.amber, '1s 滚动均值', fmtNum(p.count_rolling_1s, 2)) +
            tipRow('#9db3c8', '进入 / 离开', fmtInt(p.entered) + ' / ' + fmtInt(p.exited)) +
            tipRow(COLORS.cyan, '平均速度', fmtNum(p.mean_speed_px_sec, 1) + ' px/s') +
            '<div style="margin-top:4px;color:#8fb2cc;font-size:9.5px">密度 ' + fmtNum(p.density_person_per_mpx, 2) + ' 人/Mpx</div>';
        }
      }),
      legend: legendBase({ data: ['每帧人数', '1s 滚动均值'], itemGap: 10 }),
      grid: { left: 30, right: 12, top: 24, bottom: 18 },
      xAxis: {
        type: 'value',
        min: 0,
        max: xMax,
        splitNumber: 5,
        axisLine: { lineStyle: { color: 'rgba(130,170,200,.32)' } },
        axisTick: { show: false },
        splitLine: { show: false },
        axisLabel: {
          color: '#7f98b0', fontSize: 8.5, margin: 7,
          formatter: function (v) { return v + 's'; }
        }
      },
      yAxis: {
        type: 'value',
        min: function (v) { return Math.max(0, Math.floor(v.min - 3)); },
        max: function (v) { return Math.ceil(v.max + 2); },
        minInterval: 1,
        splitNumber: 3,
        axisLine: { show: false },
        axisTick: { show: false },
        splitLine: { lineStyle: { color: 'rgba(120,160,200,.1)' } },
        axisLabel: { color: '#7f98b0', fontSize: 8.5 }
      },
      series: [
        {
          name: '每帧人数',
          type: 'line',
          smooth: 0.25,
          symbol: 'none',
          data: countData,
          lineStyle: { color: COLORS.cyan, width: 2, shadowColor: 'rgba(46,230,214,.45)', shadowBlur: 8 },
          itemStyle: { color: COLORS.cyan },
          areaStyle: {
            color: new window.echarts.graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: 'rgba(46,230,214,.34)' },
              { offset: 1, color: 'rgba(46,230,214,.02)' }
            ])
          },
          emphasis: { focus: 'series' },
          z: 3
        },
        {
          name: '1s 滚动均值',
          type: 'line',
          smooth: 0.35,
          symbol: 'none',
          data: rollData,
          lineStyle: { color: COLORS.amber, width: 1.8, shadowColor: 'rgba(255,181,71,.35)', shadowBlur: 6 },
          itemStyle: { color: COLORS.amber },
          emphasis: { focus: 'series' },
          z: 4
        }
      ]
    }, true);
  }

  // ------------------------------------------------------------------ 样本图库
  function renderGallery(images) {
    var grid = $('sampleGrid');
    var empty = $('emptySamples');
    if (!grid) return;
    grid.innerHTML = '';
    if (!Array.isArray(images) || !images.length) {
      if (empty) empty.classList.add('show');
      grid.style.display = 'none';
      state.galleryTag = '0 图 · ' + state.videos.length + ' 视频';
      if (state.bottomTab === 'gallery') updateBottomTag();
      return;
    }
    if (empty) empty.classList.remove('show');
    grid.style.display = 'flex';
    images.forEach(function (name) {
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sample-item';
      btn.dataset.name = name;
      btn.title = '点击使用当前模型检测：' + name;

      var thumb = document.createElement('div');
      thumb.className = 'sample-thumb';
      var img = document.createElement('img');
      img.loading = 'lazy';
      img.alt = name;
      img.src = '/samples/' + encodeURIComponent(name);
      img.addEventListener('error', function () {
        img.style.display = 'none';
        thumb.textContent = '预览不可用';
        thumb.style.display = 'flex';
        thumb.style.alignItems = 'center';
        thumb.style.justifyContent = 'center';
        thumb.style.fontSize = '9px';
        thumb.style.color = '#6f8aa2';
      });
      thumb.appendChild(img);

      var nm = document.createElement('span');
      nm.className = 'sample-name';
      nm.textContent = name;

      var go = document.createElement('span');
      go.className = 'sample-go';
      go.textContent = '检测';

      btn.appendChild(thumb);
      btn.appendChild(nm);
      btn.appendChild(go);
      btn.addEventListener('click', function () { detectSample(name, btn); });
      grid.appendChild(btn);
    });
    state.galleryTag = images.length + ' 图 · ' + state.videos.length + ' 视频';
    if (state.bottomTab === 'gallery') updateBottomTag();
  }

  // ------------------------------------------------------------------ 下拉框
  function renderModelSelect() {
    var sel = $('modelSelect');
    if (!sel) return;
    var prev = sel.value;
    var list = [];
    var metaByKey = {};
    var metaList = (state.overview && state.overview.available_models_meta) || [];
    metaList.forEach(function (m) { if (m && m.key) metaByKey[m.key] = m; });

    var avail = state.availableModels.length
      ? state.availableModels
      : state.models.map(function (m) { return m.key; });
    avail.forEach(function (key) {
      if (!key || list.some(function (x) { return x.key === key; })) return;
      var model = state.models.filter(function (m) { return m.key === key; })[0];
      var meta = metaByKey[key];
      var label = MODEL_SHORT[key] || (model && shortModelName(model)) || (meta && meta.label) || key;
      list.push({ key: key, label: label, fallback: !!(meta && meta.using_fallback) });
    });
    if (!list.length) {
      list.push({ key: 'yolov8n', label: 'YOLOv8n', fallback: false });
      list.push({ key: 'ssdlite', label: 'SSDLite320', fallback: false });
    }
    sel.innerHTML = list.map(function (x) {
      return '<option value="' + escapeHtml(x.key) + '">' + escapeHtml(x.label) + (x.fallback ? ' (回退)' : '') + '</option>';
    }).join('');
    if (prev && list.some(function (x) { return x.key === prev; })) {
      sel.value = prev;
    } else if (state.autoModel && list.some(function (x) { return x.key === state.autoModel; })) {
      sel.value = state.autoModel;
    } else if (list.some(function (x) { return x.key === 'yolov8n'; })) {
      sel.value = 'yolov8n';
    }
    var curMeta = metaByKey[sel.value];
    sel.title = curMeta
      ? (curMeta.label + '：' + (curMeta.note || curMeta.description || ''))
      : '选择检测模型';
  }

  function renderVideoSelect() {
    var sel = $('videoSelect');
    if (!sel) return;
    var prev = sel.value;
    var vids = state.videos || [];
    if (!vids.length) {
      sel.innerHTML = '<option value="">暂无示例视频</option>';
      sel.disabled = true;
      sel.title = 'data/samples 下暂无视频，可改用本地上传图片或摄像头';
    } else {
      sel.disabled = false;
      sel.innerHTML = vids.map(function (v) {
        return '<option value="' + escapeHtml(v) + '">' + escapeHtml(v) + '</option>';
      }).join('');
      if (prev && vids.indexOf(prev) !== -1) sel.value = prev;
      else if (vids.indexOf('demo_pedestrians.mp4') !== -1) sel.value = 'demo_pedestrians.mp4';
      sel.title = '选择示例视频';
    }
    updateSourceUI();
  }

  function updateSourceUI() {
    var sourceSel = $('sourceSelect');
    if (!sourceSel) return;
    var source = sourceSel.value;
    var videoCtrl = $('videoCtrl');
    var uploadCtrl = $('uploadCtrl');
    if (videoCtrl) videoCtrl.hidden = source !== 'video';
    if (uploadCtrl) uploadCtrl.hidden = source !== 'upload';
    var idleSub = $('idleSub');
    if (idleSub && !state.streaming && !state.hasResult) {
      if (source === 'video') {
        idleSub.textContent = '选择模型与示例视频后点击「开始检测」，或切换到「检测样本图库」点击样本快速体验';
      } else if (source === 'upload') {
        idleSub.textContent = '点击「选择图片」或「开始检测」上传本地图片（≤16MB），单图检测结果将在此展示';
      } else {
        idleSub.textContent = '点击「开始检测」调用本机摄像头（index 0），实时叠加检测框与 FPS 指标';
      }
    }
  }

  // ------------------------------------------------------------------ 页脚
  function renderFooterFiles() {
    var files = ['summary.json', 'comparison.json'];
    if (state.external) files.push('external_eval.json');
    if (state.stability) files.push('stability.json');
    setText('sbFiles', files.join(' · '));
  }

  function renderFooter(data) {
    var ds = (data.datasets || []).map(function (d) { return d.dataset; }).filter(Boolean);
    setText('sbSources', ds.length ? ds.join(' · ') : 'Penn-Fudan · MOT17 · WiderPerson');
    var p = data.eval_protocol || {};
    var iou = isFinite(Number(p.iou_threshold)) ? Number(p.iou_threshold) : 0.5;
    var conf = isFinite(Number(p.conf_threshold)) ? Number(p.conf_threshold) : 0.25;
    var nTest = Number(p.test_images) || 0;
    setText('sbProtocol', '评测协议：IoU=' + iou.toFixed(2) + ' · conf=' + conf.toFixed(2) + ' · 测试集 ' + nTest + ' 张');
    setText('sbUpdated', '更新时间：' + (data.generated_at || '--'));
    renderFooterFiles();
  }

  function renderTagDatasets(data) {
    var n = (data.datasets || []).length;
    var imgs = data.totals ? data.totals.images : 0;
    setText('tagDatasets', n ? n + ' 数据集 · ' + fmtInt(imgs) + ' 图' : '--');
  }

  // ------------------------------------------------------------------ 空状态
  function renderEmptyAll(text) {
    [['chartDataset', 'emptyDataset'], ['chartTypes', 'emptyTypes'], ['chartScale', 'emptyScale'],
     ['chartMetrics', 'emptyMetrics'], ['chartDensity', 'emptyDensity'], ['chartFlow', 'emptyFlow']].forEach(function (pair) {
      var chart = state.charts[pair[0]];
      if (chart) { try { chart.clear(); } catch (e) {} }
      setEmpty(pair[0], pair[1], true, text);
    });
    var legend = $('typeLegend');
    if (legend) legend.innerHTML = '';
    var tbody = $('modelTbody');
    if (tbody) tbody.innerHTML = '<tr><td colspan="9" class="table-empty">' + escapeHtml(text) + '</td></tr>';
    var grid = $('sampleGrid');
    if (grid) { grid.innerHTML = ''; grid.style.display = 'none'; }
    var emptySamples = $('emptySamples');
    if (emptySamples) {
      emptySamples.classList.add('show');
      var lbl = emptySamples.querySelector('span:last-child');
      if (lbl) lbl.textContent = text;
    }
    ['fkUnique', 'fkAvg', 'fkPeak', 'fkSpeed', 'fkEvents'].forEach(function (id) { setText(id, '--'); });
    state.flow = null;
    state.flowTag = '--';
    state.galleryTag = '--';
    updateBottomTag();
    setText('kpiDatasets', '--');
    setText('kpiImages', '--');
    setText('kpiPedestrians', '--');
    setText('kpiAvg', '--');
    setText('kpiModels', '--');
    setText('tagDatasets', '--');
    setText('tagTypes', 'WiderPerson 全量');
    setText('tagModels', '--');
    setMetricsNote('');
    var strip = $('stabilityStrip');
    if (strip) strip.hidden = true;
  }

  // ------------------------------------------------------------------ 补充数据（兼容旧版 overview）
  function ensureAuxData(data) {
    var needExt = !Object.prototype.hasOwnProperty.call(data, 'external');
    var needStab = !Object.prototype.hasOwnProperty.call(data, 'stability');
    if (!needExt && !needStab) return;
    var jobs = [];
    if (needExt) {
      jobs.push(apiGet('/api/external', 8000).then(function (x) {
        state.external = normalizeExternal(x);
      }).catch(function () {}));
    }
    if (needStab) {
      jobs.push(apiGet('/api/stability', 8000).then(function (x) {
        state.stability = normalizeStability(x);
      }).catch(function () {}));
    }
    Promise.all(jobs).then(function () {
      renderStabilityStrip();
      renderMetricsCard();
      renderFooterFiles();
    });
  }

  // ------------------------------------------------------------------ 概览加载
  function renderOverview(data) {
    state.overview = data;
    state.models = Array.isArray(data.models) ? data.models : [];
    state.availableModels = Array.isArray(data.available_models) ? data.available_models : [];
    state.samples = data.samples && Array.isArray(data.samples.images) ? data.samples.images : [];
    state.videos = data.samples && Array.isArray(data.samples.videos) ? data.samples.videos : [];
    state.external = normalizeExternal(data.external);
    state.stability = normalizeStability(data.stability);

    renderKpis(data);
    renderDevice(data);
    renderStabilityStrip();
    renderTagDatasets(data);
    renderDatasetChart(data.datasets || []);
    renderTypesChart(data.widerperson_types || {});
    renderScaleChart(data.scale_distribution || []);
    renderDensityChart(data.density_distribution || []);
    renderModelsTable(state.models);
    renderMetricsCard();
    renderFlow(data.flow || null);
    renderGallery(state.samples);
    renderModelSelect();
    renderVideoSelect();
    renderFooter(data);

    // 兼容旧版 overview 未携带 flow 的情况：回退读取 /api/flow
    if (!Object.prototype.hasOwnProperty.call(data, 'flow')) {
      apiGet('/api/flow', 8000).then(function (raw) {
        renderFlow(adaptFlowRaw(raw));
      }).catch(function () { renderFlow(null); });
    }
    ensureAuxData(data);
  }

  function loadOverview(opts) {
    opts = opts || {};
    return apiGet('/api/overview', 10000).then(function (data) {
      if (!data || typeof data !== 'object') throw new Error('返回数据格式异常');
      state.overviewFailures = 0;
      state.overviewLoaded = true;
      setPills(data, false);
      renderOverview(data);
      maybeRunAutoStart();
    }).catch(function (err) {
      state.overviewFailures += 1;
      state.overviewLoaded = true;
      setPills(null, true);
      if (!state.overview) renderEmptyAll('数据接口不可用，等待重试');
      if (!opts.silent || state.overviewFailures === 1) {
        showToast('概览数据加载失败：' + (err && err.message ? err.message : err) + '（已降级显示）', 'error');
      }
      maybeRunAutoStart();
    });
  }

  // ------------------------------------------------------------------ 实时流 UI
  function setBadge(mode) {
    var badge = $('liveBadge');
    if (!badge) return;
    var txt = badge.querySelector('span');
    badge.className = 'live-badge';
    if (mode === 'live') {
      badge.classList.add('live');
      if (txt) txt.textContent = 'LIVE';
    } else if (mode === 'starting') {
      badge.classList.add('starting');
      if (txt) txt.textContent = 'CONNECTING';
    } else if (mode === 'error') {
      badge.classList.add('error');
      if (txt) txt.textContent = 'ERROR';
    } else if (mode === 'result') {
      if (txt) txt.textContent = 'RESULT';
    } else {
      if (txt) txt.textContent = 'STANDBY';
    }
  }

  function setHud(text, active) {
    var node = $('hudMode');
    if (node) node.textContent = text;
    var chip = node ? node.closest('.stage-hud') : null;
    if (chip) chip.classList.toggle('active', !!active);
  }

  function resetMetrics() {
    setText('mFps', '--');
    setText('mCount', '--');
    setText('mMs', '--');
  }

  function setMetrics(s) {
    setText('mFps', isFinite(Number(s.fps)) ? Number(s.fps).toFixed(1) : '--');
    setText('mCount', s.count != null ? String(s.count) : '--');
    setText('mMs', isFinite(Number(s.inference_ms)) ? Number(s.inference_ms).toFixed(1) : '--');
  }

  function showBusy(text) {
    var idle = $('stageIdle');
    if (idle) idle.hidden = true;
    var img = $('liveImg');
    if (img) img.hidden = true;
    var rimg = $('resultImg');
    if (rimg) rimg.hidden = true;
    var busy = $('stageBusy');
    if (busy) busy.hidden = false;
    setText('busyText', text || '正在检测…');
  }

  function hideBusy() {
    var busy = $('stageBusy');
    if (busy) busy.hidden = true;
  }

  function showIdle(show, subText) {
    var idle = $('stageIdle');
    if (!idle) return;
    if (show) {
      var live = $('liveImg');
      if (live) live.hidden = true;
      var rimg = $('resultImg');
      if (rimg) rimg.hidden = true;
      var meta = $('resultMeta');
      if (meta) meta.hidden = true;
      idle.hidden = false;
      if (subText) setText('idleSub', subText);
    } else {
      idle.hidden = true;
    }
  }

  function setResultActionsVisible(visible, rows) {
    var actions = $('resultActions');
    var btn = $('btnExportCsv');
    var stage = $('liveStage');
    var show = !!visible;
    var count = Number(rows) || 0;
    if (actions) actions.hidden = !show;
    if (stage) stage.classList.toggle('has-actions', show);
    if (btn) {
      btn.disabled = !(show && count > 0);
      btn.title = show && count > 0
        ? ('导出当前 ' + count + ' 条检测框为 CSV')
        : '当前结果无检测框可导出';
    }
  }

  function clearResult() {
    state.hasResult = false;
    state.resultData = null;
    state.resultLabel = '';
    var img = $('resultImg');
    if (img) { img.hidden = true; img.removeAttribute('src'); img.dataset.caption = ''; }
    var meta = $('resultMeta');
    if (meta) meta.hidden = true;
    setResultActionsVisible(false, 0);
    resetConfHint();
    resetMetrics();
    setBadge('standby');
    setHud('STANDBY', false);
    if (!state.streaming) $('btnStop').disabled = true;
  }

  function showResult(data, label) {
    state.hasResult = true;
    state.resultData = data;
    state.resultLabel = label || '单图检测';
    var confUsed = data.conf != null ? Number(data.conf) : getConf();
    var detCount = Array.isArray(data.detections) ? data.detections.length : 0;
    var img = $('resultImg');
    if (img) {
      img.src = data.image_base64;
      img.hidden = false;
      img.alt = state.resultLabel + ' 检测结果';
      img.dataset.caption = state.resultLabel + ' · ' + data.width + '×' + data.height +
        ' · 检测到 ' + data.count + ' 人 · conf ' + fmtNum(confUsed, 2) + ' · ' +
        fmtNum(data.inference_ms, 1) + ' ms · ' + data.model;
    }
    var live = $('liveImg');
    if (live) { live.hidden = true; live.removeAttribute('src'); }
    var idle = $('stageIdle');
    if (idle) idle.hidden = true;
    var meta = $('resultMeta');
    if (meta) {
      meta.textContent = '检测到 ' + data.count + ' 人 · conf ' + fmtNum(confUsed, 2) + ' · 推理 ' +
        fmtNum(data.inference_ms, 1) + ' ms · ' + data.model +
        (data.using_fallback ? ' (预训练回退)' : '');
      meta.hidden = false;
    }
    setResultActionsVisible(true, detCount);
    resetConfHint();
    setBadge('result');
    setHud('DETECTED', false);
    setText('mFps', '--');
    setText('mCount', String(data.count));
    setText('mMs', fmtNum(data.inference_ms, 1));
    $('btnStart').disabled = false;
    $('btnStop').disabled = false;
  }

  // ---------------------------------------------------------------- 导出检测结果 CSV
  function csvEscape(value) {
    var s = value == null ? '' : String(value);
    if (/[",\r\n]/.test(s)) return '"' + s.replace(/"/g, '""') + '"';
    return s;
  }

  function buildDetectionsCsv(data) {
    var model = data && data.model != null ? data.model : '';
    var ms = data && data.inference_ms != null && isFinite(Number(data.inference_ms))
      ? Number(data.inference_ms).toFixed(2)
      : '';
    var dets = data && Array.isArray(data.detections) ? data.detections : [];
    var lines = [CSV_HEADER.join(',')];
    dets.forEach(function (det) {
      var b = det && Array.isArray(det.bbox) ? det.bbox : [];
      var row = [
        det && det.label != null ? det.label : 'person',
        det && det.score != null && isFinite(Number(det.score)) ? Number(det.score).toFixed(4) : '',
        b.length > 0 ? b[0] : '',
        b.length > 1 ? b[1] : '',
        b.length > 2 ? b[2] : '',
        b.length > 3 ? b[3] : '',
        model,
        ms
      ];
      lines.push(row.map(csvEscape).join(','));
    });
    return String.fromCharCode(0xFEFF) + lines.join('\r\n') + '\r\n';
  }

  function downloadDetectionsCsv() {
    var data = state.resultData;
    var dets = data && Array.isArray(data.detections) ? data.detections : [];
    if (!data || !dets.length) {
      showToast('当前没有可导出的检测框', 'warn');
      return;
    }
    var model = String(data.model || 'model').replace(/[^a-zA-Z0-9_-]/g, '_');
    var now = new Date();
    var stamp = now.getFullYear() + pad2(now.getMonth() + 1) + pad2(now.getDate()) + '_' +
      pad2(now.getHours()) + pad2(now.getMinutes()) + pad2(now.getSeconds());
    var filename = 'detections_' + model + '_' + stamp + '.csv';
    var blob = new Blob([buildDetectionsCsv(data)], { type: 'text/csv;charset=utf-8' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.style.display = 'none';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { try { URL.revokeObjectURL(url); } catch (e) {} }, 1600);
    showToast('已导出 ' + dets.length + ' 条检测结果：' + filename, '', 3600);
  }

  // ---------------------------------------------------------------- 趋势图
  function initTrendChart() {
    var chart = initChart('chartTrend');
    if (!chart) return null;
    chart.setOption({
      animationDuration: 240,
      grid: { left: 28, right: 18, top: 5, bottom: 14 },
      tooltip: Object.assign(tooltipBase(), {
        trigger: 'axis',
        axisPointer: { type: 'line', lineStyle: { color: 'rgba(46,230,214,.45)', width: 1 } },
        formatter: function (params) {
          var p = params && params[0];
          if (!p) return '';
          return '<div style="font-size:10px;color:#9db3c8;margin-bottom:2px">' + escapeHtml(p.axisValue) + '</div>' +
            '<div style="font-family:' + MONO + '">帧内人数：<b style="color:#2ee6d6">' + p.value + '</b></div>';
        }
      }),
      xAxis: {
        type: 'category',
        data: [],
        boundaryGap: false,
        axisLine: { lineStyle: { color: 'rgba(130,170,200,.24)' } },
        axisTick: { show: false },
        axisLabel: {
          color: '#6f8aa2', fontSize: 8, interval: 'auto',
          formatter: function (v) { return String(v).slice(3, 8); }
        }
      },
      yAxis: {
        type: 'value',
        min: 0,
        minInterval: 1,
        splitNumber: 2,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: '#6f8aa2', fontSize: 8 },
        splitLine: { lineStyle: { color: 'rgba(120,160,200,.09)' } }
      },
      series: [{
        name: '帧内人数',
        type: 'line',
        smooth: 0.35,
        symbol: 'none',
        data: [],
        lineStyle: { color: '#2ee6d6', width: 1.8, shadowColor: 'rgba(46,230,214,.45)', shadowBlur: 8 },
        areaStyle: {
          color: new window.echarts.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: 'rgba(46,230,214,.34)' },
            { offset: 1, color: 'rgba(46,230,214,.02)' }
          ])
        }
      }]
    });
    return chart;
  }

  function updateTrendChart() {
    var chart = state.charts['chartTrend'];
    var empty = $('trendEmpty');
    var hasData = state.trend.length > 0;
    if (empty) {
      empty.hidden = hasData;
      empty.textContent = '等待开始检测';
    }
    if (!chart) {
      if (empty) { empty.hidden = false; empty.textContent = '图表组件加载失败'; }
      return;
    }
    chart.setOption({
      xAxis: { data: state.trend.map(function (p) { return p.label; }) },
      series: [{ data: state.trend.map(function (p) { return p.count; }) }]
    });
  }

  function pushTrend(count, ts) {
    var d = ts ? new Date(Number(ts) * 1000) : new Date();
    if (isNaN(d.getTime())) d = new Date();
    var label = pad2(d.getHours()) + ':' + pad2(d.getMinutes()) + ':' + pad2(d.getSeconds());
    var last = state.trend[state.trend.length - 1];
    if (last && last.label === label) last.count = count;
    else state.trend.push({ label: label, count: count });
    if (state.trend.length > 24) state.trend.shift();
    updateTrendChart();
  }

  // ---------------------------------------------------------------- 流控制
  function buildStreamUrl() {
    var model = $('modelSelect').value || state.autoModel || 'yolov8n';
    var source = $('sourceSelect').value || 'video';
    var params = new URLSearchParams();
    params.set('model', model);
    params.set('source', source);
    if (source === 'video') {
      var v = $('videoSelect').value;
      if (v) params.set('video', v);
    }
    params.set('conf', String(getConf()));
    params.set('_t', String(Date.now()));
    return '/api/live/stream?' + params.toString();
  }

  function stopStatusPolling() {
    resetConfHint();
    if (state.statusTimer) {
      clearInterval(state.statusTimer);
      state.statusTimer = null;
    }
  }

  function startStatusPolling() {
    stopStatusPolling();
    state.statusTimer = setInterval(pollLiveStatus, 1000);
    setTimeout(pollLiveStatus, 350);
  }

  async function startStream() {
    if (state.streaming) return;
    var source = $('sourceSelect').value;
    if (source === 'upload') {
      if (state.lastFile) {
        runDetect(state.lastFile, '上传图片 · ' + state.lastFile.name);
      } else {
        var fi = $('fileInput');
        if (fi) fi.click();
      }
      return;
    }
    if (source === 'video' && !$('videoSelect').value && state.overviewLoaded) {
      showToast('暂无示例视频，请切换到「本地上传图片」或「摄像头」', 'warn');
      return;
    }
    if (state.detectAbort) { try { state.detectAbort.abort(); } catch (e) {} }
    clearResult();
    resetConfHint();
    hideLightbox();
    hideBusy();
    $('btnStart').disabled = true;
    $('btnStop').disabled = false;

    // 先清理旧流状态，避免旧状态/旧错误被首个轮询误读
    try { await fetch('/api/live/stop', { method: 'POST', cache: 'no-store' }); } catch (e) {}

    state.streamGeneration = null;
    state.pendingConf = null;
    state.streaming = true;
    state.streamStartedAt = Date.now();
    state.trend = [];
    updateTrendChart();
    setBadge('starting');
    setHud('CONNECTING', false);
    resetMetrics();
    showIdle(false);
    var live = $('liveImg');
    if (live) {
      live.hidden = false;
      live.src = buildStreamUrl();
    }
    startStatusPolling();
  }

  function stopUrl() {
    return '/api/live/stop?generation=' + state.streamGeneration;
  }

  async function onStopClick() {
    if (state.streaming) {
      var was = true;
      state.streaming = false;
      stopStatusPolling();
      var live = $('liveImg');
      if (live) { live.hidden = true; live.removeAttribute('src'); }
      resetMetrics();
      setBadge('standby');
      setHud('STANDBY', false);
      $('btnStart').disabled = false;
      $('btnStop').disabled = true;
      showIdle(true);
      if (was) {
        try { await fetch(stopUrl(), { method: 'POST', cache: 'no-store' }); } catch (e) {}
      }
      return;
    }
    if (state.hasResult) {
      clearResult();
      showIdle(true);
      updateSourceUI();
    }
  }

  function stopStreamUI(opts) {
    opts = opts || {};
    var wasStreaming = state.streaming;
    state.streaming = false;
    stopStatusPolling();
    var live = $('liveImg');
    if (live) { live.hidden = true; live.removeAttribute('src'); }
    resetMetrics();
    $('btnStart').disabled = false;
    $('btnStop').disabled = state.hasResult ? false : true;
    if (!opts.keepBadge) {
      setBadge('standby');
      setHud(state.hasResult ? 'DETECTED' : 'STANDBY', false);
    }
    if (!opts.localOnly && (wasStreaming || opts.notifyServer)) {
      fetch(stopUrl(), { method: 'POST', cache: 'no-store' }).catch(function () {});
    }
    if (!state.hasResult && !opts.keepIdle) {
      showIdle(true, opts.idleSub);
    }
  }

  function handleStreamError(message) {
    state.streaming = false;
    stopStatusPolling();
    var live = $('liveImg');
    if (live) { live.hidden = true; live.removeAttribute('src'); }
    resetMetrics();
    setBadge('error');
    setHud('ERROR', false);
    $('btnStart').disabled = false;
    $('btnStop').disabled = true;
    state.hasResult = false;
    state.resultData = null;
    setResultActionsVisible(false, 0);
    showIdle(true, '启动失败：' + message);
    showToast('实时检测失败：' + message, 'error', 6000);
  }

  function maybeTimeoutStream() {
    if (!state.streaming) return;
    var elapsed = Date.now() - state.streamStartedAt;
    if (elapsed > 30000) {
      stopStreamUI({ keepIdle: true });
      handleStreamError('视频流启动超时（模型加载较慢或输入源不可用）');
    }
  }

  async function pollLiveStatus() {
    if (!state.streaming || state.pollBusy) return;
    var startedAt = state.streamStartedAt;
    state.pollBusy = true;
    try {
      var s;
      try {
        s = await apiGet('/api/live/status', 5000);
      } catch (e) {
        return;
      }
      if (!state.streaming) return;
      if (startedAt !== state.streamStartedAt || !s || typeof s !== 'object') return;

      if (s.error && !s.running) {
        handleStreamError(String(s.error));
        return;
      }
      if (s.running) {
        if (state.streamGeneration == null) state.streamGeneration = s.generation;
        if (state.streamGeneration !== s.generation) {
          stopStreamUI({ localOnly: true });
          return;
        }
        if (state.pendingConf != null) applyLiveConf();
        if (s.frames > 0 && s.conf === getConf() && !state.confBusy) resetConfHint();
        setMetrics(s);
        pushTrend(Number(s.count) || 0, s.ts);
        setBadge('live');
        setHud('LIVE', true);
        return;
      }
      if ((Number(s.frames) || 0) > 0) {
        // 流自然结束（如视频播放结束且无法循环）
        stopStreamUI({});
        return;
      }
      maybeTimeoutStream();
    } finally {
      state.pollBusy = false;
    }
  }

  function onLiveImgError() {
    if (!state.streaming) return;
    var img = $('liveImg');
    if (!img || img.hidden || !img.getAttribute('src')) return;
    setTimeout(async function () {
      if (!state.streaming) return;
      var msg = '视频流启动失败，请检查模型权重、示例视频或摄像头';
      try {
        var s = await apiGet('/api/live/status', 4000);
        if (s && s.running) return; // 新流已成功运行，忽略旧事件误报
        if (s && !s.error && (Number(s.frames) || 0) > 0) return; // 流自然结束，由轮询复位
        if (s && s.error) msg = String(s.error);
      } catch (e) {}
      if (!state.streaming) return;
      handleStreamError(msg);
    }, 350);
  }

  // ---------------------------------------------------------------- 单图检测
  async function runDetect(file, sourceLabel) {
    if (!file) return;
    var isImage = (file.type && file.type.indexOf('image/') === 0) ||
      /\.(jpe?g|png|webp|bmp)$/i.test(file.name || '');
    if (!isImage) {
      showToast('请选择有效的图片文件（JPG / PNG / WEBP / BMP）', 'warn');
      return;
    }
    if (file.size > 16 * 1024 * 1024) {
      showToast('图片超过 16MB 限制，请压缩后重试', 'warn');
      return;
    }
    if (state.streaming) stopStreamUI({ notifyServer: true });
    if (state.detectAbort) { try { state.detectAbort.abort(); } catch (e) {} }
    state.detectAbort = new AbortController();
    state.hasResult = false;
    hideLightbox();
    hideBusy();
    resetMetrics();
    setBadge('starting');
    setHud('DETECTING', false);
    $('btnStart').disabled = true;
    $('btnStop').disabled = false;
    var detectModel = $('modelSelect').value || state.autoModel || 'yolov8n';
    var detectConf = getConf();
    showBusy('正在运行 ' + detectModel + ' 检测…');

    var fd = new FormData();
    fd.append('file', file, file.name || 'upload.jpg');
    fd.append('model', detectModel);
    fd.append('conf', String(detectConf));
    try {
      var resp = await fetch('/api/detect', {
        method: 'POST',
        body: fd,
        signal: state.detectAbort.signal,
        cache: 'no-store'
      });
      var data = null;
      try { data = await resp.json(); } catch (e) { data = null; }
      if (!resp.ok || !data || !data.ok) {
        throw new Error((data && data.error) || ('检测服务返回异常 HTTP ' + resp.status));
      }
      showResult(data, sourceLabel || '单图检测');
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      showToast('检测失败：' + (err && err.message ? err.message : err), 'error');
      state.hasResult = false;
      setBadge('standby');
      setHud('STANDBY', false);
      showIdle(true, '检测失败，请重试或更换模型');
      $('btnStop').disabled = true;
    } finally {
      hideBusy();
      $('btnStart').disabled = false;
      if (!state.hasResult) $('btnStop').disabled = true;
    }
  }

  async function detectSample(name, btn) {
    if (!name) return;
    if (btn) btn.classList.add('busy');
    try {
      var resp = await fetch('/samples/' + encodeURIComponent(name), { cache: 'no-store' });
      if (!resp.ok) throw new Error('样本图片加载失败 HTTP ' + resp.status);
      var blob = await resp.blob();
      var file = new File([blob], name, { type: blob.type || 'image/jpeg' });
      await runDetect(file, '样本图 · ' + name);
    } catch (err) {
      showToast('样本检测失败：' + (err && err.message ? err.message : err), 'error');
    } finally {
      if (btn) btn.classList.remove('busy');
    }
  }

  // ---------------------------------------------------------------- 弹层
  function openLightbox(src, caption) {
    var box = $('lightbox');
    var img = $('lightboxImg');
    if (!box || !img || !src) return;
    img.src = src;
    setText('lightboxCaption', caption || '');
    box.hidden = false;
  }

  function hideLightbox() {
    var box = $('lightbox');
    var img = $('lightboxImg');
    if (box) box.hidden = true;
    if (img) img.removeAttribute('src');
  }

  // ---------------------------------------------------------------- 事件绑定
  function bindEvents() {
    var sourceSel = $('sourceSelect');
    if (sourceSel) {
      sourceSel.addEventListener('change', function () {
        if (state.streaming) stopStreamUI({ notifyServer: true });
        if (state.hasResult) clearResult();
        hideBusy();
        updateSourceUI();
        showIdle(true);
        setBadge('standby');
        setHud('STANDBY', false);
      });
    }
    var btnStart = $('btnStart');
    if (btnStart) btnStart.addEventListener('click', function () { startStream(); });
    var btnStop = $('btnStop');
    if (btnStop) btnStop.addEventListener('click', function () { onStopClick(); });

    var btnPick = $('btnPick');
    var fileInput = $('fileInput');
    if (btnPick && fileInput) {
      btnPick.addEventListener('click', function () { fileInput.click(); });
      fileInput.addEventListener('change', function () {
        var f = fileInput.files && fileInput.files[0];
        if (!f) return;
        state.lastFile = f;
        runDetect(f, '上传图片 · ' + f.name);
      });
    }

    var confRange = $('confRange');
    if (confRange) {
      confRange.addEventListener('input', function () {
        setConf(confRange.value);
        if (state.streaming) markConfPending('松开后应用到视频');
        else if (state.hasResult) markConfPending('重新检测图片后生效');
        else resetConfHint();
      });
      confRange.addEventListener('change', function () {
        if (!state.streaming) return;
        state.pendingConf = getConf();
        markConfPending('正在更新阈值…');
        applyLiveConf();
      });
    }

    var btnExport = $('btnExportCsv');
    if (btnExport) btnExport.addEventListener('click', downloadDetectionsCsv);

    document.querySelectorAll('[data-bottom-tab]').forEach(function (btn) {
      btn.addEventListener('click', function () { switchBottomTab(btn.getAttribute('data-bottom-tab')); });
    });
    document.querySelectorAll('[data-metrics-tab]').forEach(function (btn) {
      btn.addEventListener('click', function () { switchMetricsTab(btn.getAttribute('data-metrics-tab')); });
    });

    var live = $('liveImg');
    if (live) live.addEventListener('error', onLiveImgError);

    var resultImg = $('resultImg');
    if (resultImg) {
      resultImg.addEventListener('click', function () {
        if (state.resultData && state.resultData.image_base64) {
          openLightbox(state.resultData.image_base64, resultImg.dataset.caption || '');
        }
      });
    }

    var lightbox = $('lightbox');
    var closeBtn = $('lightboxClose');
    if (closeBtn) closeBtn.addEventListener('click', hideLightbox);
    if (lightbox) {
      lightbox.addEventListener('click', function (e) {
        if (e.target === lightbox) hideLightbox();
      });
    }
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' || e.keyCode === 27) hideLightbox();
    });

    window.addEventListener('resize', function () {
      Object.keys(state.charts).forEach(function (id) {
        try { state.charts[id].resize(); } catch (e) {}
      });
    });

    window.addEventListener('beforeunload', function () {
      if (state.streaming && navigator.sendBeacon) {
        try { navigator.sendBeacon(stopUrl(), new Blob([], { type: 'application/json' })); } catch (e) {}
      }
    });
  }

  // ---------------------------------------------------------------- 启动
  function applyAutoModel() {
    if (!state.autoModel) return;
    var sel = $('modelSelect');
    if (!sel) return;
    var exists = false;
    for (var i = 0; i < sel.options.length; i++) {
      if (sel.options[i].value === state.autoModel) { exists = true; break; }
    }
    if (exists) sel.value = state.autoModel;
  }

  function maybeRunAutoStart() {
    if (!state.autoStartPending) return;
    state.autoStartPending = false;
    applyAutoModel();
    setTimeout(function () { startStream(); }, 280);
  }

  function init() {
    tickClock();
    setInterval(tickClock, 1000);
    bindEvents();
    initTrendChart();
    updateTrendChart();
    renderEmptyAll('等待数据');
    updateSourceUI();
    setConf(getConf());

    var auto = false;
    try {
      var qp = new URLSearchParams(window.location.search);
      if (qp.get('conf') != null && qp.get('conf') !== '') {
        var qc = parseFloat(qp.get('conf'));
        if (isFinite(qc) && qc >= CONF_MIN && qc <= CONF_MAX) setConf(qc);
      }
      // Optional auto-start for demos/screenshots:
      // /?autostart=1&model=yolov8n&conf=0.3
      if (qp.get('autostart') === '1') {
        auto = true;
        var mk = String(qp.get('model') || '').trim().toLowerCase();
        mk = MODEL_ALIASES[mk] || mk;
        if (mk) state.autoModel = mk;
        state.autoStartPending = true;
        applyAutoModel();
      }
    } catch (e) {}

    loadOverview({ silent: false });
    setInterval(function () { loadOverview({ silent: true }); }, 30000);
    if (auto) setTimeout(maybeRunAutoStart, 1600);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
