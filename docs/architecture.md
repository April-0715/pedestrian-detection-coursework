# 系统架构与工程设计说明（v4.0）

## 1. 总体架构

```
┌────────────────────────────── 浏览器端 ───────────────────────────────┐
│  /（行人检测实验室，lab.html + lab.js / workspace.js / boxes.js / ui.js）│
│    · 同图对比：94 测试样本 × 三模型 × conf/IoU 阈值 × TP/FP/FN 定位      │
│    · 实时检测：示例/本地视频/摄像头 × 模型版本 × 实时阈值 × 跟踪越线     │
│    · 评测分析：原始模型、GPU 实验（版本/分辨率/种子）、误差与统计        │
│  /classic（经典智慧大屏，index.html + app.js + 本地 ECharts）            │
│  results/行人检测离线实验.html（自包含数据 + replay.js 本地复算）         │
└───────────────▲───────────────────────────▲──────────────────▲────────┘
                │ /api/lab/*, /api/overview │ /api/live/*      │ /api/detect
┌───────────────┴───────────────────────────┴──────────────────┴────────┐
│                      Flask 后端（src/system/app.py, 127.0.0.1, 单活动流）  │
│  经典路由 + 实时流（MJPEG/画框/阈值/generation）+ 上传图片检测              │
│  lab Blueprint（src/system/lab.py）：样本/比较/错误索引/曲线/上传           │
│  clips.py（临时视频 TTL 清理）  tracking.py（IoU 跟踪 + 双向越线）          │
└───────────────┬────────────────────────────────────────────────────────┘
                │ Detector(model_key, run="baseline" | "lab").detect(image, conf)
     ┌──────────┼──────────────────────────┐
     ▼          ▼                          ▼
 YOLOv8n    SSDLite320-MobileNetV3     HOG+SVM（CPU）
 baseline: models/yolo_ped  baseline: models/ssd_ped   models/hog_svm
 lab:      models/lab_yolo640（640） lab: models/lab_ssd15 + ssd_inference.py CUDA 优化后处理
                                        （自动选择 CUDA；PEDESTRIAN_DEVICE=cpu 可强制 CPU）

离线数据 / 训练 / 评估链路：
 data/raw/{penn_fudan,mot17,widerperson}
   → prepare_datasets.py（清洗/统一 YOLO/划分/统计/增强/图表）+ analyze_flow.py
   → data/processed/（629 图 / 13,467 框 / 划分 440-95-94 / stats）
   → algorithms/{yolo,ssd,hog_svm}/train_*.py
   → models/{yolo_ped,ssd_ped,hog_svm}（原始） 与 models/{lab_yolo640*,lab_ssd15}（实验）
   → algorithms/*/eval_*.py + evaluation/{compare_models,analyze_errors,build_iteration,
     measure_latency,eval_external,stability,validate_lab}.py
   → results/metrics/*.json  → results/figures/*.png  → 页面 / 报告 / 离线回放
```

## 2. 模块职责

| 模块 | 路径 | 职责 |
|---|---|---|
| 公共配置 | `src/common/config.py` | 路径、数据源、随机种子（42）、划分比例、训练/评估默认超参 |
| 数据工程 | `src/preprocessing/prepare_datasets.py` | 三数据集读取、清洗、YOLO 转换、去重、分层划分、统计、图表、离线增强 |
| 流量分析 | `src/preprocessing/analyze_flow.py` | MOT17-02 全 299 帧轨迹：人数、进入/离开、独立行人、速度、密度 |
| 外部评估集 | `src/preprocessing/prepare_external_eval.py` | 以相同抽样种子取补集，生成 600 张未见 WiderPerson 外部集 |
| 检测算法 | `src/algorithms/{yolo,ssd,hog_svm}/` | 训练、评估脚本；支持 `--device`、`--seed`、`--tag`、`--out-name` 等参数 |
| 统一指标 | `src/evaluation/metrics.py` | IoU、`match_boxes` 贪心匹配、P/R/F1、全点插值 AP、mAP@0.5:0.95、推理计时 |
| 模型对比 | `src/evaluation/compare_models.py` | 汇总 `comparison.{json,csv,md}` 与对比图 |
| 错误/迭代分析 | `src/evaluation/{analyze_errors,build_iteration}.py` | 尺度/遮挡/数据集召回与 FP 三分类；v1.0→v1.2 迭代对照与负结果记录 |
| 稳定性/外部 | `src/evaluation/{eval_external,stability}.py` | 外部 600 图泛化；Bootstrap 95% CI 与阈值扫描 |
| 实验验证 | `src/evaluation/validate_lab.py` | 对比原始/实验权重的测试集、外部 600 图与部署接口延迟 |
| 统一推理 | `src/system/detector.py` | `Detector(key, run)`；设备自动选择；SSD 结构自适应；CUDA 后处理优化入口 |
| CUDA 后处理 | `src/system/ssd_inference.py` | 与 torchvision 等价的 SSDLite 后处理（合并 top-k，减少同步；`PEDESTRIAN_SSD_NATIVE=1` 回退） |
| 系统后端 | `src/system/app.py` | 实验室首页 `/`、经典页 `/classic`、实时流/上传/统计 API、lab Blueprint 注册 |
| 实验室后端 | `src/system/lab.py` | 测试样本回放、三模型比较、误差索引、阈值曲线、图像上传推理 |
| 视频与跟踪 | `src/system/{clips,tracking}.py` | 临时本地视频生命周期管理；短时 IoU 跟踪与双向越线计数 |
| 前端页面 | `src/system/templates/{lab,index}.html`、`static/{css,js}` | 实验室（浅色教学风）与经典大屏（深色科技风）；ECharts 本地化 |
| 测试 | `tests/`（36 项） | `test_metrics` 14、`test_system_contract` 9、`test_lab` 8、`test_tracking` 5 |
| 运维/复现 | `scripts/` | 启动、环境安装、实验、基准、离线导出、打包、冒烟、校验、快照、管线 |
| 版本记录 | `snapshots/`、`CHANGELOG.md` | 14 个版本快照（v0.1–v4.0）与变更记录；本地 Git 2 次提交 |

## 3. 页面与接口清单

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 行人检测实验室首页（同图对比 / 实时检测 / 评测分析三个视图） |
| GET | `/classic` | 经典智慧大屏（数据统计、稳定性、流量、实时检测、算法对比） |
| GET | `/api/health` | 健康检查：版本、设备、模型与设备映射 |
| GET | `/api/overview`、`/api/models`、`/api/dataset_comparison`、`/api/flow`、`/api/external`、`/api/stability` | 经典大屏与报告所需聚合数据 |
| POST | `/api/detect` | 上传图片检测（file、model、可选 conf），返回检测框与画框 Base64 |
| GET | `/api/live/stream` | MJPEG 实时流：`model`、`source=video\|camera\|clip`、`video`、`token`、`conf`、`line`、`run=baseline\|lab` |
| GET | `/api/live/status` | 流状态：running/model/source/fps/count/frames/conf/generation/crossings/pass_number |
| POST | `/api/live/conf` | 运行中更新阈值（JSON：generation、conf；旧代次返回 409） |
| POST | `/api/live/stop` | 停止流（可带 generation，旧代次返回 409） |
| POST | `/api/live/clip` | 上传临时本地视频（≤128 MB，返回一次性 token，未使用约 2 分钟清理） |
| GET | `/api/lab/runs` | 实验模型是否可用，以及配对验证/分辨率/种子结果摘要 |
| GET | `/api/lab/samples`、`/api/lab/image/<key>` | 94 测试样本索引与白名单原图 |
| GET | `/api/lab/compare/<key>?run=&conf=&iou=` | 三模型逐框结果与 TP/FP/FN 原因 |
| GET | `/api/lab/errors?run=&model=&conf=&iou=` | 各图误检数/漏检数索引（检索与排序） |
| GET | `/api/lab/sweep?run=&iou=` | 19 档置信度 × 3 模型 × 数据集的 TP/FP/FN 累计 |
| POST | `/api/lab/upload?run=` | 上传图片三模型推理（JPG/PNG/WEBP/BMP，≤1600 万像素，请求 ≤16 MB） |
| GET | `/figures/<name>`、`/samples/<name>` | 图表与示例素材 |

## 4. 实时检测流程

1. 前端选择页面（实验室/经典）、模型、版本（baseline/lab）、视频源与阈值；`<img src="/api/live/stream?...">` 建立长连接。
2. 后端懒加载并缓存 `Detector(key, run)`；示例视频循环播放，本地视频先 `POST /api/live/clip` 换取 token，摄像头用本机设备 0。
3. 每帧：读取当前流阈值（`/api/live/conf` 只改共享状态，下一帧生效）→ 推理 → 可选跟踪/越线 → 画框与状态叠加 → JPEG → `multipart/x-mixed-replace` 推送；状态接口供前端每秒轮询。
4. 同一时刻只保留一个活动流；新流递增 `generation`，旧流停止/阈值请求被拒绝（409）；流自然结束（本地视频播完）保留最终统计。
5. 上传图片：实验室 `/api/lab/upload` 返回三模型预测与耗时（无真值，不展示 FP/FN）；经典 `/api/detect` 返回单模型与画框图；上传图片仅在内存处理，不落盘。

## 5. 统一评测与实验协议

- **测试集**：`data/processed/splits/test.txt` 固定 94 图（Penn-Fudan 25、MOT17 9、WiderPerson 60），GT 共 1,863 框；原始模型与实验模型共用划分，无测试集调参。
- **匹配**：按置信度降序贪心匹配，每个 GT 仅匹配一次，IoU ≥ 0.5 记 TP；每图取前 100 个预测；conf=0.25 统计 P/R/F1；AP@0.5 与 mAP@0.5:0.95（IoU 0.50–0.95 步长 0.05，全点插值）使用低阈值预测（YOLO/SSD ≥0.001，HOG ≥0.02）。
- **误差分析**：尺度按框高/图高（<0.10 小、0.10–0.30 中、≥0.30 大）；遮挡为 MOT17 visibility<0.6 或 WiderPerson partially-visible；FP 按与 GT 最大 IoU 分为背景（<0.1）、定位偏差（0.1–0.5）、重复框（≥0.5 且 GT 已匹配）。
- **稳定性/外部**：外部集为 WiderPerson 未参与主语料的 600 图 / 16,767 框；Bootstrap 按图重采样（2000 次，seed=42）给出 F1 等 95% 区间；分辨率/权重四组交叉对照与种子 42/123/2026 对照。
- **计时**：训练耗时 = 脚本墙钟；部署接口延迟 = 预热后 94 图逐张端到端中位数；SSD CUDA 后处理基准在 CUDA 同步后计时并与 torchvision 逐框核对一致。
- **说明**：SSD 实验版验证阶段改为冻结子模块 BatchNorm/dropout（仅保留根模块损失），与早期归档实验不可完全直接归因于训练轮次。

## 6. 版本管理与质量保障

- **版本记录**：本地 Git（2 次提交：课堂前基线、v4.0 实验室）；`snapshots/v0.1…v4.0` 共 14 份（仅源码/配置/文档/结果摘要，manifest 记录大文件 SHA256）；`CHANGELOG.md` 记录各版变更。历史内部过程文档（原 ROADMAP/WORK_PLAN/TIME_LOG 等）已不再单独保留，副本存于对应历史快照。
- **测试与校验**：单元测试 36 项；冒烟测试（主接口 + 实验页三模型上传/实时越线）；`verify_reproducibility.py` 覆盖环境、数据哈希、处理不变量、权重、指标、图表、报告、快照、单元测试与实验产物（结果见 `logs/verification_report.txt`）。
- **安全与边界**：服务仅监听 127.0.0.1；上传图片用 PIL 校验格式/像素并限制请求 16 MB；视频上限 128 MB、最高 4K，使用一次性 token 与定时清理；不接收客户端文件路径；不修改 `data/`、`results/`、`models/`（只读）。
- **定位**：教学与课堂展示用途，未做道路/车载部署验证；短时跟踪与越线计数未以人工标注评估精度。
