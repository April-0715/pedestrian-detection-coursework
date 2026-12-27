import {
  $,
  icon,
  models,
  openDialog
} from './ui.js';

export const kinds = {
  tp: '正确',
  fp: '误检',
  fn: '漏检',
  gt: '标注',
  pred: '预测'
};
const colors = {
  tp: '#22f3a4',
  fp: '#ff9b28',
  fn: '#ff405c',
  gt: '#83d8ff',
  pred: '#3ef6c6'
};
const colorStyle = k => 'style="--color:var(--' + k + ')"';
export const layers = new Set(['tp', 'fp', 'fn', 'pred']);
export function showLayers(hasGT, redraw) {
  $('layers').innerHTML = (hasGT ? ['tp', 'fp', 'fn', 'gt'] : ['pred']).map(kind =>
    `<button data-kind="${kind}" ${colorStyle(kind)} aria-pressed="${layers.has(kind)}"><span class="swatch"></span>${kinds[kind]}</button>`
    ).join('');
  $('layers').onclick = e => {
    const b = e.target.closest('button');
    if (!b) return;
    const k = b.dataset.kind;
    layers.has(k) ? layers.delete(k) : layers.add(k);
    b.setAttribute('aria-pressed', layers.has(k));
    redraw();
  };
}
// The same image-to-canvas transform is used for drawing and hit testing.
function transform(frame) {
  const img = frame.querySelector('img'),
    w = frame.clientWidth,
    h = frame.clientHeight;
  const scale = Math.min(w / img.naturalWidth, h / img.naturalHeight);
  return {
    w,
    h,
    scale,
    x: (w - img.naturalWidth * scale) / 2,
    y: (h - img.naturalHeight * scale) / 2
  };
}

function paint(frame, boxes, focus = -1, truth) {
  if (!frame.querySelector('img').naturalWidth) return;
  const {
    w,
    h,
    scale,
    x,
    y
  } = transform(frame);
  const canvas = frame.querySelector('canvas'),
    dpr = window.devicePixelRatio;
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);
  ctx.translate(x, y);

  function draw(b, highlight) {
    const [x1, y1, x2, y2] = b.bbox.map(v => v * scale);
    ctx.setLineDash(b.kind === 'fn' ? [6, 3] : b.kind === 'gt' ? [2, 3] : []);
    ctx.lineWidth = highlight ? 3 : 1.8;
    ctx.strokeStyle = colors[b.kind];
    ctx.shadowBlur = 2;
    ctx.shadowColor = '#0008';
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    if (highlight) {
      ctx.fillStyle = colors[b.kind] + '30';
      ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    }
    if (highlight || (focus < 0 && b.score && boxes.length <= 7 && b.kind !== 'gt')) {
      const label = b.score != null ? b.score.toFixed(2) : kinds[b.kind];
      ctx.shadowBlur = 0;
      ctx.font = 'bold 11px Segoe UI';
      const tw = ctx.measureText(label).width + 7,
        top = y1 >= 16 ? y1 - 16 : y1,
        left = Math.min(x1, w - x - tw);
      ctx.fillStyle = colors[b.kind];
      ctx.fillRect(left, top, tw, 16);
      ctx.fillStyle = '#111c2c';
      ctx.fillText(label, left + 3, top + 12);
    }
  }
  if (focus >= 0) {
    const b = boxes[focus];
    ctx.fillStyle = '#07142155';
    ctx.fillRect(-x, -y, w, h);
    if (b.kind === 'tp') draw({
      kind: 'gt',
      bbox: truth[b.target]
    }, false);
    draw(b, true);
  } else boxes.forEach(b => draw(b, false));
}
const frameHtml = '<img alt=""><canvas></canvas>';

function attach(frame, src, boxes) {
  const img = frame.querySelector('img');
  img.onload = () => paint(frame, boxes);
  img.alt = '当前检测样本';
  if (img.getAttribute('src') !== src) {
    const canvas = frame.querySelector('canvas');
    canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
    img.src = src;
  } else paint(frame, boxes);
}

function inspect(model, src, boxes, truth, filter) {
  const items = filter ? boxes.filter(b => b.kind === filter) : boxes;
  openDialog(model.name + ' · ' + (filter ? kinds[filter] : '检测详情'), `<div class="inspector">
    <div class="frame" id="zoom">${frameHtml}</div><aside id="items">
    <button data-i="-1" class="active">显示全部 <strong>${items.length}</strong></button>
    <p>点击画面或列表，查看单个框</p>
    ${items.map((b,i)=>`<button data-i="${i}" ${colorStyle(b.kind)}><b>${i+1} · ${b.reason}</b>
    ${b.score!=null?b.score.toFixed(2):'标注 '+(b.target+1)} ${b.iou!=null?' / IoU '+b.iou.toFixed(2):''}</button>`).join('')}
    </aside></div>`);
  const frame = $('zoom'),
    side = $('items');
  let focus = -1;

  function select(i) {
    focus = i === focus ? -1 : i;
    paint(frame, items, focus, truth);
    side.querySelector('.active').classList.remove('active');
    const row = side.querySelector('[data-i="' + focus + '"]');
    row.classList.add('active');
    row.scrollIntoView({
      block: 'nearest'
    });
  }
  attach(frame, src, items);
  side.onclick = e => {
    const b = e.target.closest('button');
    if (b) select(Number(b.dataset.i));
  };
  frame.onclick = e => {
    const {
      x,
      y,
      scale
    } = transform(frame), rect = frame.getBoundingClientRect();
    const px = (e.clientX - rect.left - x) / scale,
      py = (e.clientY - rect.top - y) / scale;
    const hits = items.map(({
        bbox: [l, t, r, b]
      }, i) => ({
        i,
        area: (r - l) * (b - t),
        hit: px >= l && px <= r && py >= t && py <= b
      }))
      .filter(o => o.hit).sort((a, b) => a.area - b.area);
    select(hits[(hits.findIndex(o => o.i === focus) + 1) % hits.length]?.i ?? -1);
  };
  const observer = new ResizeObserver(() => paint(frame, items, focus, truth));
  observer.observe(frame);
  $('detail').addEventListener('close', () => observer.disconnect(), {
    once: true
  });
}

export function buildCards() {
  $('models').innerHTML = models.map(m => `<article class="panel model" id="${m.key}" style="--accent:${m.color}">
    <div class="line"><div class="mark">${icon(m.icon)}</div><h2>${m.name}</h2><span class="type">${m.type}</span>
    <div class="spacer"></div><button class="plain" aria-label="放大 ${m.name}">${icon('expand')}</button></div>
    <button class="frame" aria-label="查看 ${m.name} 详情">${frameHtml}</button>
    <div class="metric"></div><div class="counts"></div></article>`).join('');
}
export function drawCard(m, src, r, truth, ms) {
  const card = $(m.key),
    frame = card.querySelector('.frame');
  const boxes = r.boxes.filter(b => layers.has(b.kind));
  if (truth && layers.has('gt')) truth.forEach((bbox, target) => boxes.push({
    bbox,
    kind: 'gt',
    target,
    reason: '人工标注'
  }));
  attach(frame, src, boxes);
  frame.onclick = card.querySelector('.plain').onclick = () => inspect(m, src, boxes, truth);
  card.querySelector('.metric').innerHTML = `检测人数 <b>${r.total}</b><span class="spacer"></span>` +
    (truth ? `F1 <b>${r.f1.toFixed(3)}</b><span class="bar" style="--value:${100*r.f1}%"></span>` :
      `推理耗时 <b>${ms.toFixed(1)}</b> ms`);
  const counts = card.querySelector('.counts');
  counts.innerHTML = truth ? ['tp', 'fp', 'fn'].map(k =>
    `<button ${colorStyle(k)} data-kind="${k}" ${r[k]?'':'disabled'}>${kinds[k]} <b>${r[k]}</b></button>`).join(
    '') : '<p>无人工标注 · 仅展示预测框</p>';
  counts.onclick = e => {
    const kind = e.target.closest('button')?.dataset.kind;
    if (kind) inspect(m, src, r.boxes, truth, kind);
  };
}
