# 行人检测实验室 v4.0

`/` 为新版首页，`/#live` 为实时检测，`/#report` 为评测分析。原大屏在 `/classic`。用法见[项目说明](../../README.md)。脚本 `scripts/run_dashboard.py --open` 在浏览器中打开本机服务。

| 接口 | 用途 |
|---|---|
| GET /api/lab/runs | 是否有实验模型，以及配对验证与输入尺寸、种子实验结果 |
| GET /api/lab/samples、/api/lab/image/样本编号 | 固定测试集索引与白名单内的原图 |
| GET /api/lab/compare/样本编号 | run 取 baseline 或 lab，conf 和 iou 为 0.05 到 0.95 的小数。响应包括标注和带判定原因的框 |
| GET /api/lab/errors | 指定 run、model、conf、iou，返回每张图的误检数和漏检数 |
| GET /api/lab/sweep | 指定 run 及整数百分数 iou（5 至 95，步长 5）。每个数据集与 all 下给出三模型的 19 档 [TP, FP, FN] |
| POST /api/lab/upload | multipart 字段 file，查询参数 run。返回同向 JPEG、三个模型的预测与端到端推理耗时。truth 为 null |
| POST /api/live/clip | 临时本地视频。生成一次性 token，2 分钟未使用时清理 |
| GET /api/live/stream | 可加 run、line（0.1 至 0.9），本地视频选 source=clip 并带 token。示例与摄像头沿用原协议 |
| POST /api/live/conf | JSON 请求包含当前 generation 和 conf。过期代次返回 409 |
| POST /api/live/stop | 可携带查询参数 generation 防止旧流意外停止新流 |

匹配逻辑在 src/evaluation/metrics.py。lab.py 负责数据回放，tracking.py 负责短时关联与越线，clips.py 管理临时文件。前端位于 templates/lab.html 和 static/js/ 下的 lab.js、ui.js、boxes.js、workspace.js 与 replay.js。下文是经典大屏的历史说明，原文首页路径均对应现在的 `/classic`。

# 经典行人检测智慧大屏（v2.1 界面）

> 课程实训项目「智能辅助驾驶 · 行人检测系统」的系统设计与实现层（`src/system/`，v2.1）。
> 以 Flask 为后端、原生 HTML/CSS/JS + 本地化 ECharts 5.5.1 为前端，整合数据统计、多模型横向对比、外部未见样本评估、稳定性评估、行人流量监测与实时行人检测。

## 1. 功能概览

| 模块 | 说明 |
|---|---|
| 顶部 KPI | 数据集数量、标注图像总数、行人标注总数、平均每图行人数、在线模型数（副标题显示推理设备 CPU/CUDA） |
| 稳定性摘要条（v2.1） | 位于 KPI 行下方的紧凑信息条：来自 `results/metrics/stability.json` 的 Bootstrap F1 95%CI（如 `YOLOv8n 0.58–0.67`）与外部样本 F1 摘要；文件缺失时整条隐藏、不占用布局高度 |
| 多数据集横向对比 | MOT17 / Penn-Fudan / WiderPerson 图像数与行人标注数双轴柱状图 |
| 行人类型分布 | WiderPerson 全量 1000 张标注的 4 类行人属性（pedestrian / rider / partially-visible-person / crowd）玫瑰环形图 + 图例数量 |
| 行人尺度分布 | 各数据集 小(<10%) / 中(10%–30%) / 大(>30%) 目标 100% 堆叠条形图 |
| 实时行人检测 | MJPEG 实时流：示例视频循环 / 本地上传图片 / 摄像头；框 + label + score + 顶部 `FPS / Persons / model / conf / Inference` 叠加；**置信度阈值滑块 0.05–0.95（步长 0.05，默认 0.25）**（v2.1 带实时填充进度条），开始流与上传/样本检测均携带当前 `conf`；LIVE/CONNECTING/ERROR 徽标与 `CPU/CUDA` 设备徽标；每 1s 轮询 `/api/live/status` 绘制帧内人数趋势 |
| 行人流量监测（中列底部标签页，默认） | 来自 `data/processed/stats/flow_mot17_02.json`：5 个 KPI 小卡（独立行人数、平均人数/帧、峰值人数、平均速度 px/s、进入/离开事件）+ ECharts 面积/折线图（x=time_sec；青色每帧人数 + 琥珀色 1s 滚动均值；tooltip 显示人数 / 1s 滚动均值 / 进入 / 离开 / 平均速度 / 密度） |
| 检测样本图库（中列底部标签页） | 原「目标检测样本秀」保留为同一卡片的第二个标签页：`data/samples/` 样本图库，点击即用当前模型与当前 `conf` 做单图检测（结果展示在面板内，可点击放大） |
| 实时检测结果导出 | 单图检测（上传图片 / 样本图）完成后，画面左下角出现「导出检测结果 CSV」按钮：导出 `label,score,x1,y1,x2,y2,model,inference_ms` 为 `detections_<model>_<YYYYMMDD_HHMMSS>.csv`（UTF-8 BOM）；无结果时隐藏/禁用 |
| 算法性能对比（v2.1 重排） | 模型（副标题展示 key · 架构类型）/ 参数量 M / 训练 s / 推理 ms / P / R / F1 / mAP@.5 / mAP@.5:.95；**指标统一显示 3 位小数**（如 `0.620` / `0.361`），最优值 ★ 高亮 + 进度条；训练/推理统一 1 位小数（≥1000 自动 k 缩写）；合并「类型」列释放宽度，1920/1440/1366 下均不截断 |
| 算法指标对比 | 带标签切换（v2.1 扩展为 3 个）：**五项指标**（Precision / Recall / F1 / mAP@0.5 / mAP@0.5:0.95 分组柱状图）、**分数据集 F1**（x=Penn-Fudan / MOT17 / WiderPerson，系列=模型，y=F1%）、**外部样本**（来自 `results/metrics/external_eval.json`：x=模型，F1 与 mAP@0.5 分组柱状图；顶部小字展示「外部样本 600 图（训练未见）· WiderPerson-external · 内部测试均值 F1 → 外部（Δ）」；数据缺失时显示「等待外部样本评估数据」占位） |
| 场景密度分布 | 单(1人) / 少(2–4人) / 拥挤(≥5人) 100% 堆叠条形图 |
| 底部状态栏 | 数据来源、评测协议（IoU=0.5, conf=0.25, 测试集 N 张）、已加载数据文件（`summary.json · comparison.json · stability.json · external_eval.json`，按实际存在动态显示）、更新时间、版本 `v2.1` |

- 视觉：深色科技风（`#07111f` / `#0b1b2f` 背景，青色 `#2ee6d6` 主强调，琥珀 `#ffb547` 次强调，红色 `#ff5c7a` 告警），v2.1 统一卡片标题层级/间距、表头与单元格留白、全局 `tabular-nums` 数字对齐，并收敛发光与强调色；中文字体使用系统字体栈（`Microsoft YaHei` / `PingFang SC`），**不依赖任何外网字体或 CDN**。
- 适配：主设计分辨率 1920×1080，已在 1440×900 与 1366×768 下验证无重叠、无横向滚动；<1180px 自动切换为纵向滚动布局。
- 数据驱动：所有图表来自 `/api/overview`（流量明细由 `/api/flow` 提供，外部样本/稳定性缺失时也可由 `/api/external`、`/api/stability` 兜底读取），页面加载即刷新，之后每 30s 自动刷新；接口/数据文件异常时优雅降级为「等待数据 / 暂无流量数据 / 等待外部样本评估数据 / 数据离线」，稳定性摘要条在数据缺失时隐藏，不白屏、不抛未捕获异常。
- 演示自动启动：`/?autostart=1&model=yolov8n&conf=0.35` 会在概览数据就绪后自动以指定模型和置信度阈值开始实时检测（`model` 支持别名；`conf` 超出 0.05–0.95 时忽略并保持默认 0.25）。

## 2. 目录结构

```text
src/system/
├── app.py                     # Flask 后端（统计聚合 / 单图检测 / MJPEG 实时流）
├── detector.py                # 统一检测器接口 Detector + get_available_models()
├── README.md                  # 本文件
├── templates/
│   └── index.html             # 智慧大屏页面
├── static/
│   ├── css/app.css            # 深色科技风样式与响应式布局
│   ├── js/app.js              # 数据加载、ECharts 图表、实时流与交互逻辑
│   └── vendor/echarts.min.js  # 本地化 ECharts 5.5.1（Apache-2.0）
└── .cache/                    # 仅用于缓存回退用的 yolov8n.pt（首次回退时自动下载）
```

本模块只读 `data/`、`results/`、`models/`，不会修改它们；上传图片在内存中处理，不落盘。
唯一写入的额外文件是 v2.1 验收截图 `results/figures/dashboard_preview_v3.png`（由人工截图命令生成，不属于运行时行为）；旧版 `dashboard_preview.png` / `dashboard_preview_v2.png` 保留。前端「导出检测结果 CSV」仅在浏览器端生成文件，不写服务器磁盘。
外部样本评估 `results/metrics/external_eval.json`、稳定性评估 `results/metrics/stability.json` 由离线评测脚本生成；大屏在每次 `/api/overview`（30s 刷新）时动态读取，文件缺失/损坏时返回 `available:false` 并优雅降级，不会写入或补造这些文件。

## 3. 启动方式

依赖：`flask`、`opencv-python`、`numpy`、`torch`、`torchvision`、`ultralytics`（见项目根目录 `requirements.txt`）。

```powershell
# 在项目根目录执行
python src\system\app.py
# 浏览器访问
# http://127.0.0.1:5000
```

- 监听地址固定 `127.0.0.1:5000`，`debug=False`，`threaded=True`，`use_reloader=False`。
- 也可从包方式导入：`python -m src.system.app`。
- 页面不依赖外网；ECharts 已本地化到 `static/vendor/echarts.min.js`。

## 4. 模型与回退策略

模型权重目录默认为项目 `models/`（`Detector(model_key, models_dir)` 可传入自定义路径）。

| key | 展示名 | 微调权重 | 加载方式 | 微调权重缺失时的回退 |
|---|---|---|---|---|
| `yolov8n` | YOLOv8n | `models/yolo_ped/weights/best.pt` | Ultralytics `YOLO`，`imgsz=640`，`conf=0.25`，`device=cpu`，仅保留 class 0 (person) | 回退 Ultralytics 预训练 `yolov8n.pt`（优先使用 `src/system/.cache/yolov8n.pt`，缺失时自动下载到该缓存目录），仅保留 COCO class 0 person |
| `ssdlite` | SSDLite320-MobileNetV3 | `models/ssd_ped/best.pt` | torchvision `ssdlite320_mobilenet_v3_large`：规范优先 `weights=None, weights_backbone=None, num_classes=2`；运行时根据 checkpoint 元信息/张量形状自动适配 reduced-tail / full-tail backbone 与 2 类 / 91 类（COCO_V1 预训练 91 类头微调，person=1）结构。输入 320 预处理（RGB、0–1，`model.transform` 内部归一化/resize），输出 `label==1 & score>=conf` 的框并映射回原图坐标 | 回退 torchvision COCO 预训练 `ssdlite320_mobilenet_v3_large(weights='DEFAULT')`，仅保留 COCO label 1 person |
| `hog_svm` | HOG+SVM | `models/hog_svm/hog_svm.pkl` | OpenCV `HOGDescriptor` 多尺度滑窗 + 校准 SVM（`predict_proba`）+ NMS；读取 pkl 中 `win / hog_params / stride / scales / max_side` | 文件不存在时抛出清晰的 `FileNotFoundError`（HTTP 503），提示先运行 `python src/algorithms/hog_svm/train_hog_svm.py` |

说明：

- **SSDLite checkpoint 结构兼容**：torchvision 在 `weights_backbone=None` 时会启用 MobileNetV3 `reduced_tail`（尾部通道减半，backbone 通道 80）；而使用 ImageNet 预训练 backbone 构建时为 `full-tail`（通道 160）。此外训练脚本当前版本使用 `SSDLite320 COCO_V1` 预训练权重（91 类检测头，person=1）微调，早期基线为 2 类检测头。`Detector` 会从 checkpoint 的 `num_classes` 元信息与张量形状推断实际结构（reduced/full-tail × 2/91 类），优先按匹配结构构建并加载，必要时回退尝试其余结构与 COCO_V1 结构。已实测同时兼容：
  - 当前 `best.pt`：COCO_V1 91 类头微调（reduced-tail，3.44M 参数）；
  - 早期基线 `best_imagenet_init.pt`：ImageNet backbone + 2 类头（full-tail，3.71M 参数）；
  - 规范默认：`weights=None, weights_backbone=None, num_classes=2`。
  
  加载逻辑同时兼容 `{'model_state_dict': ...}`、`{'state_dict': ...}`、`{'model': ...}` 与直接 `state_dict`，并自动剥离 `module.` 前缀。
- `Detector.detect(image_bgr, conf=0.25)` 返回 `(detections, elapsed_ms)`，其中每个检测结果为：
  ```json
  {"label": "person", "score": 0.9435, "bbox": [166.92, 180.09, 304.46, 433.57]}
  ```
  `bbox` 为原图坐标 `[x1, y1, x2, y2]`，已裁剪到图像范围；`elapsed_ms` 为端到端耗时（含预处理 / 推理 / 后处理，毫秒）。`conf` 由调用方传入（Web 层限制在 0.05–0.95，默认 0.25），三个模型均按此阈值过滤检测框。
- `get_available_models(models_dir=None)` 返回可加载模型列表与元信息：
  ```json
  [{"key": "yolov8n", "label": "YOLOv8n", "class_label": "person", "family": "ultralytics",
    "available": true, "using_fallback": false, "weights": ".../best.pt", "status": "finetuned",
    "note": "已加载微调权重 ...", "description": "..."}]
  ```
  `yolov8n` / `ssdlite` 始终可加载（缺失微调权重时 `using_fallback=true`，`status="fallback"`）；`hog_svm` 仅在 `hog_svm.pkl` 存在时返回。`get_available_model_keys()` 返回纯 key 列表。
- 检测器在 Flask 进程中**懒加载并缓存**（每 key 一个实例，线程安全锁；单模型推理加锁）。
- 回退权重仅用于保证系统在训练产物缺失时仍可演示，前端模型下拉框会对回退模型标注 `(回退)`，接口响应中带 `using_fallback` 字段。

## 5. API 文档

所有 `/api/*` 响应均为 UTF-8 JSON（实时流除外），带 `Cache-Control: no-store`。
错误统一返回 `{"ok": false, "error": "说明"}` 并配合合理 HTTP 状态码。

### 5.1 `GET /api/health`

```json
{
  "ok": true,
  "version": "v2.1",
  "time": 1797942609.01,
  "device": "cpu",
  "available_models": ["yolov8n", "ssdlite", "hog_svm"],
  "model_devices": {"yolov8n": "cpu", "ssdlite": "cpu", "hog_svm": "cpu"}
}
```

`device` 为当前推理设备（`cuda` / `cpu`，规则同 `Detector`，支持 `PEDESTRIAN_DEVICE=cpu` 覆盖）；`model_devices` 优先取已缓存 `Detector.meta["device"]`，`hog_svm` 固定 `cpu`。v2.0 的 `ok/version/time` 字段保持兼容。

### 5.2 `GET /api/overview`

聚合 `data/processed/stats/summary.json`、`results/metrics/comparison.json`、`flow_mot17_02.json`、`error_analysis.json` 与 v2.1 新增的 `external_eval.json` / `stability.json`（任一缺失时优雅降级；若 `comparison.json` 缺失，会尝试汇总 `results/metrics/{yolov8n,ssdlite,hog_svm}.json`）。

返回字段：

| 字段 | 说明 |
|---|---|
| `title`, `version`, `generated_at` | 标题、版本 `v2.1`、数据生成时间（取 summary / comparison / external / stability 中较新且可解析的时间） |
| `device` | v2.1：当前推理设备 `cuda` / `cpu` |
| `totals` | `{datasets, images, pedestrians, avg_per_image}` |
| `datasets` | 来自 `summary.overview`：`dataset, images, pedestrians, avg_per_image, max_per_image, single_images, few_images, crowd_images, occluded_boxes` |
| `pedestrian_types` | 采样分割的类别计数：`[{dataset, category, count}]` |
| `widerperson_types` | 来自 `summary.widerperson_full_split.types`：`{pedestrian, rider, partially-visible-person, crowd}` |
| `scale_distribution` | `[{dataset, scale, count, ratio}]` |
| `density_distribution` | `[{dataset, density, images, ratio}]` |
| `cleaning`, `splits` | 清洗统计与 train/val/test 划分 |
| `models` | `comparison.models` 每项裁剪为：`key, name, family, backbone, params_M, model_size_MB, input_size, epochs, train_images, train_time_sec, inference_ms, fps, precision, recall, f1, mAP50, mAP50_95, per_dataset`；**每次请求动态读取**，模型更新后自动生效 |
| `eval_protocol` | 评测协议（`iou_threshold, conf_threshold, test_images, max_dets, ...`）；`test_images` 缺失时用 `splits.test.total` 兜底 |
| `figures` | `results/figures/*.png` 文件名列表 |
| `samples` | `{images: [...], videos: [...]}`（`data/samples/` 下的图片与视频文件名） |
| `available_models` | 可加载模型 key 列表（来自 `get_available_models()`） |
| `available_models_meta` | v2.1：每项新增 `device` 字段（优先 `Detector.meta["device"]`） |
| `flow` | 行人流量标量摘要（`available, sequence, fps, frames, duration_sec, unique_pedestrians, total_annotations, avg_pedestrians_per_frame, max_pedestrians_in_frame, peak_frame, peak_time_sec, min_pedestrians_in_frame, entries, exits, avg_speed_px_per_frame, median_speed_px_per_frame, avg_speed_px_per_sec, density_peak_person_per_mpx, ...`）+ 降采样趋势 `trend`（**≤100 点**，每点含 `frame, time_sec, count, count_rolling_1s, entered, exited, mean_speed_px_sec, mean_speed_px_frame, density_person_per_mpx`）；**不含完整 `per_frame`**。`flow_mot17_02.json` 缺失时返回 `{"available": false, "error": "...", "trend": []}` |
| `error_analysis` | `results/metrics/error_analysis.json` 内容 + `available: true`；文件缺失时 `{"available": false}` |
| `external` | v2.1：`external_eval.json` 摘要，结构同 `/api/external`（含 `available`；缺失时 `{"available": false}`） |
| `stability` | v2.1：`stability.json` 摘要（`available, generated_at, protocol, bootstrap, seed_runs, threshold_sweep, note`；`threshold_sweep` 每模型等间隔裁剪到 **≤40 点**以控制 overview 体积；缺失时 `{"available": false}`） |
| 额外字段 | `data_ready`, `models_ready`, `definitions` |

降级行为：`summary.json` / `comparison.json` 均不存在或损坏时，返回 HTTP 200 与全零 totals / 空数组 / 默认协议，不抛 500。`flow` 的 `count_rolling_1s` 优先取数据文件字段；若文件未提供（当前 `flow_mot17_02.json` 即为此情况），后端按 `round(fps)` 帧窗口（30fps → 30 帧）计算**尾部 1s 滚动均值**后写入 `trend`。

### 5.3 `GET /api/dataset_comparison`

返回 overview 中数据集相关片段：`generated_at, totals, datasets, pedestrian_types, widerperson_types, scale_distribution, density_distribution, cleaning, splits, definitions`。

### 5.4 `GET /api/models`

返回 `{generated_at, eval_protocol, models, available_models, available_models_meta, device}`（v2.1 新增 `available_models_meta` 与 `device`，其余字段兼容）。

### 5.5 `GET /api/flow`

返回 `data/processed/stats/flow_mot17_02.json` 的完整内容（原始字段 + `per_frame` 全部帧，附加 `available: true`）。文件缺失或损坏时返回 HTTP 200：

```json
{"available": false, "error": "流量数据 flow_mot17_02.json 不存在或无法解析", "per_frame": []}
```

### 5.6 `POST /api/detect`

- `Content-Type: multipart/form-data`；字段：`file`（图片，必填）、`model`（`yolov8n` | `ssdlite` | `hog_svm`，默认 `yolov8n`）、`conf`（可选，`0.05–0.95`，默认 `0.25`；也可用 query `?conf=`；非数字/越界/缺失均回退 `0.25`，不会 400/500）。
- 上传大小限制 **16MB**（超限返回 413 JSON）。
- 成功返回（新增 `conf` 字段，其余字段与 v1.0 兼容）：

```json
{
  "ok": true,
  "model": "yolov8n",
  "model_name": "YOLOv8n",
  "using_fallback": false,
  "conf": 0.25,
  "inference_ms": 133.27,
  "count": 3,
  "width": 559,
  "height": 536,
  "detections": [{"label": "person", "score": 0.9435, "bbox": [166.92, 180.09, 304.46, 433.57]}],
  "image_base64": "data:image/jpeg;base64,/9j/4AAQ..."
}
```

- `image_base64` 为已绘制检测框、标签、分数和顶部状态条的 JPEG data URL；顶部状态条含 `conf x.xx`，并按图像宽度自动缩放字号避免裁切。
- 错误：缺文件 / 非图片 / 未知模型 → 400；模型不可用（如 hog_svm 缺失）→ 503；超过 16MB → 413；检测异常 → 500，均返回 `{ok:false, error}`。

### 5.7 `GET /api/live/stream?model=yolov8n&source=video&video=demo_pedestrians.mp4&conf=0.4`

- `model`：`yolov8n` | `ssdlite` | `hog_svm`，默认 `yolov8n`。
- `source`：`video`（默认，循环读取 `data/samples/<video>`，缺省 `demo_pedestrians.mp4`，若无则取首个视频）| `camera`（`cv2.VideoCapture(0)`）| `upload`（最近一次 `/api/detect` 上传的图片；或 `video` 参数指定 `data/samples` 下示例图片）。
- `conf`：可选，`0.05–0.95`，默认 `0.25`；非法值/越界回退 `0.25`。传入 `Detector.detect(image, conf)`，并写入实时状态与画面顶部状态条。
- 响应：`multipart/x-mixed-replace; boundary=frame` 的 MJPEG 流；每帧 JPEG 上绘制检测框、`person score` 标签，并在左上角叠加：
  `FPS: xx | Persons: n | model | conf x.xx | Inference xx ms`
- 同一时刻只允许一个流：新请求会通知旧流停止并等待其释放视频/摄像头句柄，旧请求随即结束；`/api/live/stop` 或客户端断开（生成器 close）也会释放资源。
- 参数非法 / 不支持 → 400；视频不存在 → 404；模型加载失败、摄像头不可用或视频无法解码 → 503 JSON（在流开始前返回）。

### 5.8 `GET /api/live/status`

```json
{
  "running": true,
  "model": "yolov8n",
  "source": "video",
  "conf": 0.4,
  "fps": 11.1,
  "count": 23,
  "inference_ms": 34.0,
  "frames": 2,
  "ts": 1797937697.84,
  "error": null
}
```

`ts` 为 Unix 秒级时间戳；`error` 为最近一次流错误信息（成功/空闲时为 `null`）；`conf` 为当前/最近一次流使用的置信度阈值（空闲时为默认 0.25 或上次流的值）。前端每 1s 轮询用于更新 FPS / 人数 / 推理耗时与趋势迷你折线图。

### 5.9 `POST /api/live/stop`

通知当前流停止并复位状态，返回 `{"ok": true, "stopped": true, "running": false}`。

### 5.10 静态资源与媒体

| 路由 | 说明 |
|---|---|
| `GET /` | 智慧大屏页面 `templates/index.html` |
| `GET /static/<path>` | `static/` 下的 CSS / JS / 本地 ECharts |
| `GET /figures/<path:filename>` | `results/figures/` 下的图片（`send_from_directory`，防目录穿越） |
| `GET /samples/<path:filename>` | `data/samples/` 下的样本图（供样本图库预览与点击检测） |

### 5.11 `GET /api/external`（v2.1）

返回 `results/metrics/external_eval.json` 完整内容并附加 `available: true`（每次请求动态读取）。典型结构：

```json
{
  "available": true,
  "generated_at": "2026-12-22 20:45:00",
  "external": {"dataset": "WiderPerson-external (600 unseen images)", "images": 600, "gt_boxes": 14321},
  "models": {
    "yolov8n": {"precision": 0.53, "recall": 0.46, "f1": 0.49, "mAP50": 0.47, "mAP50_95": 0.25, "images": 600, "n_gt": 14321}
  },
  "widerperson_test": {"yolov8n": {"precision": 0.69, "recall": 0.61, "f1": 0.65, "mAP50": 0.65, "mAP50_95": 0.38}},
  "note": "..."
}
```

文件缺失/损坏时返回 HTTP 200 与：

```json
{"available": false, "error": "外部样本评估数据 external_eval.json 尚未生成或无法解析"}
```

### 5.12 `GET /api/stability`（v2.1）

返回 `results/metrics/stability.json` 完整内容并附加 `available: true`（每次请求动态读取）。典型结构：`{generated_at, protocol, bootstrap:{models:{yolov8n:{precision:{point,mean,ci_low,ci_high,std}, recall:{...}, f1:{...}, mAP50:{...}}, ...}}, threshold_sweep:{yolov8n:[{conf,precision,recall,f1}, ...], ...}, seed_runs:{...}, note}`。文件缺失/损坏时返回 HTTP 200：

```json
{"available": false, "error": "稳定性评估数据 stability.json 尚未生成或无法解析"}
```

## 6. 前端交互说明

- **模型选择**：下拉框根据 `overview.available_models` 生成，回退模型带 `(回退)` 标记；切换后对下一次开始检测 / 样本点击生效。
- **置信度阈值滑块**：范围 0.05–0.95，步长 0.05，默认 0.25。视频和摄像头播放时，松开滑块后新阈值用于后续帧，视频进度与人数趋势保留。单图结果保留原阈值，调整后需重新检测。
- **视频源**：
  - 示例视频：点击「开始检测」→ 设置 `liveImg.src = /api/live/stream?model=...&source=video&video=...&conf=...` → 进入 CONNECTING → 轮询到首帧后变为 LIVE。
  - 本地上传图片：点击「选择图片」或「开始检测」选择图片（≤16MB），立即调用 `/api/detect`（带当前模型与 `conf`），结果显示在检测面板内，可点击放大（Lightbox），也可再次点击「开始检测」重跑。
  - 摄像头：调用 `source=camera`；不可用时后端返回 503 JSON，前端捕获 `<img>` 错误并读取 `/api/live/status.error` 给出中文提示。
- **停止**：实时流中点击「停止」立即复位 UI 并调用 `/api/live/stop`；结果展示状态下点击「停止」清空结果并恢复待命。
- **导出检测结果 CSV**：单图检测（上传图片 / 样本图）完成后，画面左下角显示「导出检测结果 CSV」按钮（无结果时隐藏，0 个检测框时禁用）。点击后浏览器生成 `detections_<model>_<YYYYMMDD_HHMMSS>.csv`，内容为 UTF-8 BOM + 表头 `label,score,x1,y1,x2,y2,model,inference_ms` + 每个检测框一行；坐标取原图 `bbox`，分数 4 位小数。
- **中列底部标签页**：
  - 「行人流量监测」（默认）：展示 `/api/overview` 的 `flow` 摘要（`flow_mot17_02.json`，MOT17-02 30fps 299 帧 / 10s）。5 个 KPI 小卡 + ECharts 面积/折线图（每帧人数青色面积线 + 1s 滚动均值琥珀色线，x=time_sec）。切换标签或窗口变化时会 `resize()` 图表，保证 1920×1080 / 1440×900 / 1366×768 下清晰不溢出。
  - 「检测样本图库」：点击缩略图会拉取 `/samples/<name>` 并通过 `/api/detect` 以当前模型与当前 `conf` 检测；检测结果中带检测框与统计信息，可导出 CSV。
  - 若 `flow` 数据缺失，KPI 显示 `--`、图表区显示「暂无流量数据（flow_mot17_02.json）」占位，不影响其它模块。
- **算法指标对比标签页**：
  - 「五项指标」（默认）：Precision / Recall / F1 / mAP@0.5 / mAP@0.5:0.95 分组柱状图，数值动态读取 `models[]`。
  - 「分数据集 F1」：分组柱状图，x=Penn-Fudan / MOT17 / WiderPerson（动态补充其它数据集），系列=模型，y=F1%（来自 `models[].per_dataset`）；tooltip 同时显示该数据集 P / R / mAP@0.5；全部缺失时显示「暂无分数据集指标」占位。
  - 「外部样本」（v2.1）：分组柱状图，x=模型（YOLOv8n / SSDLite320 / HOG+SVM），系列=F1（青）与 mAP@0.5（琥珀），y=百分比；顶部小字展示「外部样本 600 图（训练未见）· WiderPerson-external · 内部测试均值 F1 0.xxx → 外部 0.xxx（Δ ±0.xxx）」（对比基线优先取 `models[].f1`，缺失时回退 `widerperson_test[].f1`，悬停可看逐模型差值）；tooltip 同时显示外部 P / R / F1 / mAP@0.5 / mAP@0.5:0.95 与内部测试 F1。`external_eval.json` 缺失时显示「等待外部样本评估数据」占位，不报 JS 错误；30s 自动刷新后数据出现即自动渲染。
- **稳定性摘要条（v2.1）**：位于 KPI 行下方，展示 `stability.json` bootstrap 的模型级 F1 95%CI（两位小数区间，如 `YOLOv8n 0.58–0.67`）；外部样本数据存在时追加「外部 600 图（训练未见）F1」最佳模型摘要；`seed_runs` 有效时追加多种子次数。悬停显示均值、区间与 precision / recall / mAP50 的 95%CI。`stability.json` 缺失时整条 `hidden`，不占用布局高度。
- **推理设备透出（v2.1）**：实时检测标题旁显示 `CPU` / `CUDA` 徽标（来自 `overview.device`），KPI 在线模型副标题与 `/api/health` 同步透出；性能表脚注区分「评测 CPU」与「实时推理 CPU/CUDA」。
- **趋势图**：实时流每 1s 采样 `/api/live/status`，记录最近 24 个点（HH:MM:SS），开始新流时清空。
- **演示自动启动**：URL 支持 `?autostart=1&model=yolov8n&conf=0.35`（`conf` 可省略；`model=ssd` / `hog` 等别名会归一化）；前端会等待首次 `/api/overview` 返回（最多约 1.6s 兜底）后自动选择模型并开始实时流。
- **健壮性**：`fetch` 失败、接口非 200、错误 JSON、模型不可用、ECharts 缺失（页面降级提示）均有处理；`overview` 失败时保留上次数据或显示「等待数据」。

## 7. 验收与测试

```powershell
# 1) 编译检查（不产生外部目录字节码）
$py = "python"
& $py -c "import pathlib; [compile(p.read_text(encoding='utf-8'), str(p), 'exec') for p in pathlib.Path('src/system').rglob('*.py')]; print('compile ok')"

# 2) Flask test_client 冒烟（不启动长驻服务）
$env:PYTHONDONTWRITEBYTECODE = "1"
& $py scripts/smoke_test.py
```

已实测（v2.1 结果见交付汇报）：

- `src/system/*.py` 与 `scripts/smoke_test.py` 通过 `py_compile` 编译检查。
- `python scripts/smoke_test.py`：保留原有全部检查，并新增 `/api/health` 版本 `v2.1` + `device`/`available_models`、overview `device`/`available_models_meta[].device`、`/api/external` 与 `/api/stability` 的 200 + `available` 布尔容错检查（缺失时不依赖文件存在），以及存在时的基本结构检查，全部 PASS。
- 短时启动 Flask + `requests`：`/api/health`、`/api/overview`、`/api/models`、`/api/dataset_comparison`、`/api/flow` 200；`/api/external` 在文件缺失时 200 且 `available:false`；`/api/stability`（真实 `stability.json`）200 且结构完整；测试后已停止服务并释放 5000 端口。
- 短时启动 Flask + Edge headless（CDP 驱动）：`?autostart=1&model=yolov8n&conf=0.35` 正常进入 LIVE；版本徽标 `v2.1`、推理设备徽标 `CPU`；性能表全部指标 3 位小数完整显示无截断；外部样本 tab 在临时测试数据下正确渲染分组柱与顶部对比注释（测试后已移除临时文件，未留存假数据），缺失时显示「等待外部样本评估数据」占位；稳定性摘要条在真实 `stability.json` 下正常显示（缺失时隐藏）；1920×1080 / 1440×900 / 1366×768 下无 JS 错误、无横向滚动、无卡片重叠、无单元格/徽标截断。
- 1920×1080 最终预览图保存于 `results/figures/dashboard_preview_v3.png`（1440×900 与 1366×768 临时截图检查后已删除）。

## 8. 已知限制

1. **推理设备与耗时**：推理设备由 `Detector` 自动选择（`PEDESTRIAN_DEVICE=cpu` 可强制 CPU）；YOLOv8n（`imgsz=320`）单帧耗时受 CPU/GPU 负载影响，实时帧率随分辨率与模型变化；HOG+SVM 为传统滑窗基线（固定 CPU，模型本身指标也较低，仅作对照）。
2. **SSDLite 首次加载**：首次加载需导入 torch/torchvision（约数秒）；之后缓存复用。当前 91 类 checkpoint 直接构建 reduced-tail 结构即可加载，无需下载 COCO 权重；仅回退到 COCO 预训练或 full-tail 基线且本机无缓存时才需联网读取/下载权重（约 13–22MB）。YOLO 回退预训练权重约 6.2MB（缓存在 `src/system/.cache/`）。
3. **单流限制**：同一时刻仅服务一个实时流；新请求会替换旧流。多个浏览器标签同时打开时后打开的会接管画面。
4. **摄像头的可用性依赖运行环境**：无摄像头设备时返回 503 及中文错误提示；部分 Windows 环境首次打开摄像头可能需要数秒。
5. **上传仅内存处理**：不保存用户上传图片；`source=upload` 流使用最近一次上传的图片或样本图，重启进程后清空。CSV 导出仅在浏览器本地生成，不落服务器磁盘。
6. **模型指标来自测试集实测**：`/api/overview` 的模型表使用 `comparison.json`（缺失时降级汇总单模型 json）；若训练/评测尚未完成，模型区会显示「等待评测数据」或「暂无分数据集指标」。
7. **`available_models` 语义**：`yolov8n` / `ssdlite` 永远列为可用（可能处于预训练回退状态），`hog_svm` 仅在权重文件存在时列出；真实权重状态见 `available_models_meta[].using_fallback`。
8. **ECharts 本地文件体积**：`echarts.min.js` 约 1.03MB，首次加载稍慢但完全离线可用；若文件损坏丢失，页面会显示「图表组件加载失败」占位而不会空白。
9. **流量滚动均值来源**：当前 `flow_mot17_02.json` 的 `per_frame` 未包含 `count_rolling_1s` 字段，后端按 30 帧（1s）尾部窗口实时计算；若后续数据文件补齐该字段则优先使用文件值。
10. **实时调节**：使用 `GET /api/live/status` 返回的 `generation`，向 `POST /api/live/conf` 发送 JSON，例如 `{"generation":2,"conf":0.6}`。参数错误返回 400，已停止或被替换的流返回 409。更新成功后以新帧上显示的阈值为准。
11. **CSV 导出范围**：仅针对当前单图检测结果（上传图片 / 样本图）；MJPEG 实时流不提供逐帧 CSV 导出。
12. **外部样本 / 稳定性数据为异步生成**：`external_eval.json` 与 `stability.json` 由离线评测脚本生成，未生成时 `/api/external`、`/api/stability` 返回 200 + `available:false`；前端外部样本 tab 显示占位、稳定性摘要条隐藏，页面每 30s 刷新一次 overview，数据落盘后会自动出现（也可手动刷新页面）。`overview.stability.threshold_sweep` 为控制响应体积每模型最多保留 40 点，完整 19 点级别数据见 `/api/stability`。
13. **外部样本对比口径**：外部样本 tab 顶部「内部测试均值 F1」对内部 `models[].f1` 取与外部模型 key 交集后的算术平均（缺失时回退 `widerperson_test[].f1`）；该均值仅用于概览对比，逐模型差值请在 tooltip 中查看；若外部 JSON 字段缺失/命名变化，前端会跳过缺失项并显示占位或 `暂无`，不会抛错。

## 9. 版本

- `v1.0`：完成统一检测器接口（3 模型 + 预训练回退）、Flask API、MJPEG 实时流、智慧大屏全部模块与响应式适配、本地化 ECharts、测试与预览截图。
- `v1.2`：新增 `/api/flow`、overview 流量摘要（≤100 点降采样趋势）与 error_analysis；`/api/detect`、`/api/live/stream` 支持 `conf`（0.05–0.95，默认 0.25，非法回退），状态含 `conf`；中列底部改为「行人流量监测 / 检测样本图库」标签页（流量 KPI + 面积折线图）；实时检测新增置信度滑块与结果 CSV 导出；算法指标对比新增「五项指标 / 分数据集 F1」标签；支持 `?autostart=1&model=...&conf=...`；冒烟测试扩展；1920×1080 预览图更新为 `dashboard_preview_v2.png`。
- `v2.0`：中列底部标签页、实时检测面板与整体视觉/响应式进一步打磨；版本仍沿用既有 API 字段；1920×1080 截图见 `dashboard_screenshot.png`。
- `v2.1`（当前）：版本号 `v2.1`，`/api/health`/`/api/overview`/`/api/models` 透出推理设备 `device`；新增 `GET /api/external`、`GET /api/stability`（缺失时 200 + `available:false`）；overview 增加 `external` 与 `stability` 摘要（`threshold_sweep` 每模型 ≤40 点）；性能表重构为「模型/类型」合并列 + 3 位小数指标 + mAP@.5:.95 列，彻底修复数值截断；算法指标对比新增「外部样本」标签与顶部对比注释；KPI 下方新增稳定性摘要条（缺失隐藏）；全局统一标题层级/间距/`tabular-nums`，优化 CONF 滑块、LIVE 与设备徽标；冒烟测试扩展缺失容错检查；1920×1080 预览图更新为 `dashboard_preview_v3.png`。
