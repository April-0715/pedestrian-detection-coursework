export const $ = id => document.getElementById(id);
export const models = [{
  key: 'yolov8n',
  name: 'YOLOv8n',
  type: '单阶段检测',
  color: '#345fee',
  icon: 'cube'
}, {
  key: 'ssdlite',
  name: 'SSDLite',
  type: '轻量检测',
  color: '#8552d9',
  icon: 'layers'
}, {
  key: 'hog_svm',
  name: 'HOG + SVM',
  type: '传统机器学习',
  color: '#078c91',
  icon: 'scan'
}];
const paths = {
  grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  video: 'M4 5h10q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V7q0-2 2-2ZM16 10l6-4v12l-6-4',
  chart: 'M4 20v-8m8 8V4m8 16V9',
  help: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2.3q-2 1.2-2 2.7m0 3h.01',
  upload: 'M12 16V3m-5 5 5-5 5 5M3 15v4q0 2 2 2h14q2 0 2-2v-4',
  download: 'M12 3v13m5-5-5 5-5-5M3 16v3q0 2 2 2h14q2 0 2-2v-3',
  reset: 'M3 4v6h6M3 10a9 9 0 1 1 2 8',
  images: 'M4 3h16q1 0 1 1v16q0 1-1 1H4q-1 0-1-1V4q0-1 1-1M3 18l6-6 4 4 3-3 5 5M16 8a1.5 1.5 0 1 1-3 0 1.5 1.5 0 1 1 3 0',
  left: 'm15 6-6 6 6 6',
  right: 'm9 6 6 6-6 6',
  plus: 'M12 4v16M4 12h16',
  cube: 'M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10M8 4l9 5',
  layers: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  scan: 'M3 8V3h5M16 3h5v5M21 16v5h-5M8 21H3v-5M3 12h18M8 8v8m4-8v8m4-8v8',
  expand: 'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  close: 'M6 6l12 12M6 18 18 6',
  stop: 'M5 5h14v14H5z',
  play: 'M6 4l13 8-13 8z',
  adjust: 'M3 6h3m4 0h11M3 18h11m4 0h3M8 3v6m8 6v6'
};
export const icon = name =>
  `<svg class="i" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
document.querySelectorAll('[data-icon]').forEach(el => el.insertAdjacentHTML('afterbegin', icon(el.dataset.icon)));
let timer;
export function toast(message) {
  $('toast').textContent = message;
  $('toast').hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => $('toast').hidden = true, 4200);
}
export function slider(el) {
  el.style.setProperty('--fill', 100 * (el.value - el.min) / (el.max - el.min) + '%');
  el.nextElementSibling.value = (el.value / 100).toFixed(2);
}
export async function api(url, options = {}) {
  if (window.replay) return window.replay.query(url);
  const res = await fetch(url, {
    signal: AbortSignal.timeout(60000),
    ...options
  });
  const data = await res.json().catch(() => ({
    error: '接口返回异常'
  }));
  if (!res.ok || data.error && !('running' in data)) throw Error(data.error || '请求失败');
  return data;
}
export function openDialog(title, html) {
  $('detailTitle').textContent = title;
  $('content').innerHTML = html;
  $('detail').showModal();
}
$('close').onclick = () => $('detail').close();
$('detail').onclick = e => {
  if (e.target === $('detail')) $('detail').close()
};
$('detail').onclose = () => $('content').replaceChildren();
$('help').onclick = () => openDialog('实验指南',
`<div class="guide">
<h3>01　同一张图，为什么人数不同？</h3>
<p>测试样本使用原项目保存的预测，每个模型按分数取前 100 个框。点击图片放大，选择右侧条目定位单个框。点击图例可以单独隐藏某一类框，统计值保持不变。测试样本旁的九宫格按钮可按漏检、误检数查找图片。</p>
<h3>02　改变置信度和 IoU</h3>
<p>置信度决定哪些预测留下。IoU 是预测框和标注框的交集面积除以并集面积。评测按置信度从高到低，将预测与尚未使用、IoU 最高且达标的标注一对一匹配。这里的 IoU 不改变模型内部的去重参数。</p>
<h3>03　观察误检与漏检</h3>
<p>绿色实线是正确检测 TP，橙色是误检 FP，红色虚线是漏检 FN。精确率 P = TP / (TP + FP)，召回率 R = TP / (TP + FN)，F1 = 2PR / (P + R)。分母为零时按项目约定计零。</p>
<h3>04　记录实验</h3>
<p>试着把置信度从 0.25 调到 0.75，每次点击「记录参数」，对比同一张图的结果。在置信度实验中选择全部测试集或某一数据集，可以观察汇总的 F1、精确率与召回率。记录仅保留在当前页面，可导出 CSV。固定测试集报告采用置信度 0.25、IoU 0.50，单图无法代表整体表现。</p>
<p>实验模型使用重新训练的 YOLO 与 SSD，HOG 保持不变。</p>
<p>${window.replay ? '离线版内置全部测试图与逐框评测数据。上传图片与实时视频请使用完整版。' : '自选图片在本机推理，没有人工标注，仅显示预测和耗时。摄像头需主动启动。实时画面的颜色表示分数高低，不能据此判断误检。'}</p></div>`);
export function chart(element, option) {
  const instance = echarts.getInstanceByDom(element) || echarts.init(element);
  instance.setOption({
    animation: false,
    color: models.map(m => m.color),
    textStyle: {
      fontFamily: 'Segoe UI, Microsoft YaHei',
      color: '#65748b'
    },
    ...option
  }, true);
  return instance;
}
window.addEventListener('resize', () => document.querySelectorAll('[_echarts_instance_]').forEach(el => {
  if (el.clientWidth) echarts.getInstanceByDom(el)?.resize();
}));
