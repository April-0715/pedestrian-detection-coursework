# 行人检测与 YOLOv8n 微调实验

> 本科课程作业 · 大数据应用综合实训 · 计算机视觉

针对街景和密集人群场景，完成多源数据清洗、目标检测模型训练、统一评测和可交互的行人检测实验室。这里整理的是课程项目的源码、可复现实验配置和既有实验结果，不是商业辅助驾驶系统。

![三模型评测](results/figures/fig_model_comparison.png)

## 实验内容

- **数据工程**：Penn-Fudan、MOT17-02、WiderPerson 三个数据源统一为 YOLO 单类别标注，629 张图像、13,467 个框；按数据集分层划分 440 / 95 / 94 张。
- **模型对照**：YOLOv8n、SSDLite320-MobileNetV3、HOG+SVM。
- **微调与消融**：输入分辨率 416/640、训练轮数调整、权重与分辨率交叉对照、3 个随机种子以及 Bootstrap 置信区间。
- **实验室**：Flask + JavaScript；同图对照、误检/漏检分析、置信度与 IoU 阈值实验、视频检测、短时跟踪和双向越线计数；经典统计大屏位于 /classic。

## 已有实验结果

固定测试集 94 图 / 1,863 个真值框；Precision、Recall 和 F1 在 conf=0.25、匹配 IoU=0.5 下统计；AP 按置信度排序计算。

| 模型 | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|
| YOLOv8n (416, 16 epochs) | .6866 | .5738 | .6251 | .6198 | .3611 |
| YOLOv8n (640, 20 epochs) | .6955 | .6253 | **.6586** | **.6831** | **.4094** |
| SSDLite (10 epochs) | .6218 | .3521 | .4496 | .3843 | .1620 |
| SSDLite (15 epochs) | .5676 | .3967 | .4670 | .4096 | .1794 |
| HOG+SVM | .0933 | .2448 | .1351 | .0731 | .0192 |

YOLO 微调实验版的小目标召回率由 11.58% 提升至 24.91%，遮挡召回率由 20.29% 提升至 28.37%；WiderPerson 同源未见 600 图 F1 由 0.6037 提升至 0.6496。

在相同 CUDA 评测设置下：

| 权重 | 416 F1 | 640 F1 |
|---|---:|---:|
| 原始实验权重 | .6259 | .6548 |
| 640 微调权重 | .6231 | .6586 |

这说明提升不应全归因于重新训练：输入分辨率本身有明显影响。三个随机种子（42、123、2026）的 F1 均值 0.6660、样本标准差 0.0064。

![训练曲线](results/figures/fig_training_curves.png)

原始记录：[基础模型指标](results/metrics/comparison.csv)、[交叉对照与种子](results/metrics/lab_controls.json)、[详细实验验证](docs/实验室验证记录.md)。

## 运行与复现

本仓库随附一份 YOLOv8n 实验权重，不含原始数据集、逐图标注/预测、其他权重或本机虚拟环境。评测 JSON/CSV 和训练曲线是历史实验产物；重新训练会写入 results，建议在独立工作副本运行。

历史实验使用 Windows、Python 3.13、PyTorch 2.7.1 / torchvision 0.22.1；CUDA 需选与你的 GPU 兼容的 PyTorch 版本。精确历史依赖见 requirements.txt 和 requirements.lock.txt。创建独立环境并安装兼容的 PyTorch 后：

```powershell
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m src.preprocessing.prepare_datasets
python -m src.preprocessing.prepare_external_eval
python -m src.preprocessing.analyze_flow
```

### 使用随附的 YOLOv8n 权重

[实验版 best.pt](models/lab_yolo640/weights/best.pt) 对应 640 输入、20 轮、batch 6、seed 42。保留全部模型张量，将训练机的绝对路径改为项目相对路径。检查点标注 [Ultralytics AGPL-3.0](https://ultralytics.com/license)。仅加载可信来源的检查点。

完成环境配置后，可在仓库根目录执行以下 PowerShell 命令。单图推理只需自备一张图片。复测 94 张图另需完成上方的数据准备，CPU 可将 cuda 换成 cpu。

```powershell
$pt = "models/lab_yolo640/weights/best.pt"
if ((Get-FileHash $pt -Algorithm SHA256).Hash -ne "4a5650a726e76d543aad3f62048d88692f0a2924d5ab3792ca715d1f9ab34c91") { throw "权重校验失败" }
yolo predict model=$pt source="example.jpg" imgsz=640 conf=0.25 device=cpu
python -m src.algorithms.yolo.eval_yolo --weights $pt --imgsz 640 --device cuda --train-info lab_yolo640_train.json --out-name lab_yolo640_recheck
```

将 example.jpg 替换为本机图片路径。历史 CUDA 参考值为 F1 0.6586、mAP@0.5 0.6831。实验室实时检测选择「实验模型」和 YOLOv8n。完整三模型对照仍需其他模型和预测文件。以下重新训练步骤可能覆盖随附权重，请另用工作副本。

### 微调 YOLOv8n

```powershell
python -m src.algorithms.yolo.train_yolo --model yolov8n.pt --tag yolo_ped --epochs 16 --imgsz 416 --device 0
python -m src.algorithms.yolo.eval_yolo --device cuda
python -m src.algorithms.yolo.train_yolo --model yolov8n.pt --tag lab_yolo640 --epochs 20 --imgsz 640 --batch 6 --seed 42 --device 0 --workers 0 --info-name lab_yolo640_train.json
python -m src.algorithms.yolo.eval_yolo --weights models/lab_yolo640/weights/best.pt --imgsz 640 --device cuda --train-info lab_yolo640_train.json --out-name lab_yolo640
```

CPU 可把设备改为 cpu（训练明显较慢）。训练会生成对应 best.pt，初始权重可由 Ultralytics 下载。其他算法：

```powershell
python -m src.algorithms.ssd.train_ssd --device cuda
python -m src.algorithms.ssd.eval_ssd --device cuda
python -m src.algorithms.hog_svm.train_hog_svm
python -m src.algorithms.hog_svm.eval_hog_svm
python -m src.evaluation.compare_models
```

完整 CUDA 对照脚本 scripts/lab_experiments.py 需要 models/yolov8n.pt（官方初始权重）以及上述基础模型、数据和逐图预测，支持 --controls。详情见实验验证记录。

### 实验室与测试

```powershell
python scripts/fetch_frontend_assets.py
python scripts/run_dashboard.py --open
python scripts/run_dashboard.py --check
python -m unittest discover -s tests -v
```

本机页面： http://127.0.0.1:5000/ 。ECharts 5.6.0 由脚本单独获取并做 SHA256 校验。数据依赖型测试在缺少夹具时跳过。完整同图对照及实时推理需要先复现数据、模型和预测；缺少资源时只能浏览部分页面与历史汇总。默认只监听本机。

## 源码结构

| 路径 | 内容 |
|---|---|
| src/preprocessing | 数据解析、清洗、增强与划分 |
| src/algorithms | YOLO、SSD、HOG+SVM 训练/评测 |
| src/evaluation | IoU/AP、误差分析、稳定性与外部评估 |
| src/system | Flask 服务、检测、跟踪与可视化 |
| scripts | 下载、实验运行、仪表盘与回放工具 |
| results | 已有汇总指标、训练配置、曲线与统计图 |
| tests | 指标、跟踪与 API 契约测试 |

## 局限与来源

- MOT17 同一序列的帧按样本分层划分，时序相关性可能高估泛化；后续宜按序列分组或使用独立场景测试。
- 外部 600 张来自 WiderPerson 同一来源，不能代表跨摄像机、跨域泛化；没有真实车载验证。
- 计数与跟踪只是课堂演示，尚未进行独立人工真值评估。SSD 的精确率有所下降。
- 数据来源与适用条件见 [数据集卡](docs/dataset_card.md)。Ultralytics、PyTorch、OpenCV、Apache ECharts 等上游组件适用各自许可；请在再分发前核实上游许可与数据集使用条件。
- 课程作业整理自既有实验，使用 AI 辅助实现、调试与文档整理；未声称新训练或商业部署认证。
