# 行人检测与 YOLOv8n 微调实验

> 本科课程作业 · 大数据应用综合实训 · 计算机视觉

针对街景和密集人群场景，完成多源数据清洗、目标检测模型训练、统一评测和可交互的行人检测实验室。这里整理的是课程项目的源码、可复现实验配置和既有实验结果，不是商业辅助驾驶系统。

![三模型评测](results/figures/fig_model_comparison.png)

## 免训练启动实验室

[下载 lab-v4.0.1 发布包](https://github.com/April-0715/pedestrian-detection-coursework/releases/tag/lab-v4.0.1) · [文件校验清单](scripts/lab-assets.json)

在 Windows 64 位电脑上安装 Python 3.12（也支持 3.13）或 uv。第一次部署需要联网安装依赖，默认使用 CPU，无须显卡。私有仓库需要先获得访问权限。请使用新的项目目录，避免与已有训练结果混用。

**已安装 GitHub CLI** 的同学，首次使用先执行 `gh auth login`。在 PowerShell 运行以下命令，也可以克隆后双击 **一键部署实验室.cmd**。

```powershell
gh repo clone April-0715/pedestrian-detection-coursework
cd pedestrian-detection-coursework
.\一键部署实验室.cmd
```

**没有 GitHub CLI** 时，登录 GitHub，在发布页下载 Source code (zip) 并解压。在含 README 的根目录新建 `release-assets` 文件夹，把下面两个 ZIP 原样放进去，再双击 **一键部署实验室.cmd**。无需自己解压资源包。

| 下载文件 | 内容 |
|---|---|
| [pedestrian-weights.zip](https://github.com/April-0715/pedestrian-detection-coursework/releases/download/lab-v4.0.1/pedestrian-weights.zip) | 7 份训练好的模型权重，约 50 MB |
| [pedestrian-lab.zip](https://github.com/April-0715/pedestrian-detection-coursework/releases/download/lab-v4.0.1/pedestrian-lab.zip) | 94 张测试图片、测试划分、全量 13,467 条标注、10 份逐图预测、统计与图表、ECharts 5.6.0、示例图片及视频，约 31 MB |
| [replay.html](https://github.com/April-0715/pedestrian-detection-coursework/releases/download/lab-v4.0.1/replay.html) | 可选。单独下载后用 Edge 打开，无需 Python，可离线查看同图对比和阈值实验。上传推理、实时视频和经典大屏需要完整部署 |

脚本对压缩包和每个文件校验 SHA-256，在项目内创建独立的 `.venv` 并安装依赖，随后执行真实推理验收。通过后浏览器自动打开，默认地址为 http://127.0.0.1:5000/ ，端口被占用时以控制台打印的地址为准。按 Ctrl+C 停止。**以后双击「启动实验室.cmd」即可**，无需重新部署。

### 怎样确认复现成功

1. 同图对比页应显示 94 张样本。保持原始版、置信度 0.55、匹配 IoU 0.50，第一张样本中 YOLO 命中 5 人，SSD 漏检 1 人，HOG 误检 12 次。
2. 切换实验版，在全部测试集上调整阈值、保存记录、导出 CSV。上传本地图片可调用三个模型实时推理。无标注的上传图不计算 F1。
3. 实时检测选择示例视频，开启跟踪和计数线。评测分析页提供训练曲线、种子与分辨率对照。访问 `/classic` 查看统计大屏。

### 模型清单

| 模型 | 训练或配置 | 历史测试 F1 | 安装路径 |
|---|---|---:|---|
| YOLOv8n 原始版 | 416，16 轮 | 0.6251 | `models/yolo_ped/weights/best.pt` |
| YOLOv8n 实验版 | 640，20 轮，种子 42 | 0.6586 | `models/lab_yolo640/weights/best.pt` |
| YOLOv8n 对照 | 640，种子 123 | 0.6704 | `models/lab_yolo640_seed123/weights/best.pt` |
| YOLOv8n 对照 | 640，种子 2026 | 0.6690 | `models/lab_yolo640_seed2026/weights/best.pt` |
| SSDLite 原始版 | 320，10 轮 | 0.4496 | `models/ssd_ped/best.pt` |
| SSDLite 实验版 | 320，15 轮 | 0.4670 | `models/lab_ssd15/best.pt` |
| HOG+SVM | 两版共用 | 0.1351 | `models/hog_svm/hog_svm.pkl` |

源码树保留种子 42 的单份权重。Release 提供全部七份。界面切换原始版与实验版，另外两个种子用于对照分析，可单独指定权重推理。预测回放来自存档，实时推理受设备和依赖版本影响。外部 600 张验证集只提供汇总结果。训练集、验证集图像和外部评测原图不随包分发，运行实验室无需下载这些原图。数据来源与使用范围见[数据集卡](docs/dataset_card.md)，课程资源仅供获授权的教学和研究使用。

### 部署选项和故障排查

- 只安装并验收可运行 `.\一键部署实验室.cmd --no-open`。需要兼容 CUDA 12.6 的环境时可追加 `--device cu126`。默认 CPU 最方便。
- 使用已安装依赖的独立环境可执行 `python scripts/deploy_lab.py --current-env --no-open`。已有压缩包还可用 `--assets 目录` 指定存放位置。
- 下载返回 404 或 403 时，检查 `gh auth status` 和仓库权限。也可改用上面的浏览器下载方式。不要将令牌写入项目文件。
- 校验失败时换用全新目录，重新下载对应版本。脚本会跳过相同文件，遇到同名但内容不同的本地文件会停止。仅加载可信检查点。
- 依赖安装失败时检查 64 位 Python 版本及 PyPI 和 download.pytorch.org 的网络连接。安装成功后可单独执行 `.\.venv\Scripts\python.exe scripts/verify_lab.py`，检查七份权重、两版回放、上传推理和视频解码。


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

## 可选：从原始数据重新训练

以下步骤仅供重新训练或重建数据使用。请另建工作副本，避免覆盖演示数据。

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

完成环境配置后，可在仓库根目录执行以下 PowerShell 命令。单图推理只需自备一张图片。已部署实验包的同学可以直接复测 94 张图，CPU 可将 cuda 换成 cpu。

```powershell
$pt = "models/lab_yolo640/weights/best.pt"
if ((Get-FileHash $pt -Algorithm SHA256).Hash -ne "4a5650a726e76d543aad3f62048d88692f0a2924d5ab3792ca715d1f9ab34c91") { throw "权重校验失败" }
yolo predict model=$pt source="example.jpg" imgsz=640 conf=0.25 device=cpu
python -m src.algorithms.yolo.eval_yolo --weights $pt --imgsz 640 --device cuda --train-info lab_yolo640_train.json --out-name lab_yolo640_recheck
```

将 example.jpg 替换为本机图片路径。历史 CUDA 参考值为 F1 0.6586、mAP@0.5 0.6831。实验室实时检测选择「实验模型」和 YOLOv8n。完整部署已包含三模型对照需要的文件。以下重新训练步骤可能覆盖随附权重，请另用工作副本。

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

本机页面： http://127.0.0.1:5000/ 。部署包已含 ECharts 5.6.0，单独获取时由脚本校验。数据依赖型测试在缺少夹具时跳过。如未安装资源包，部分页面仅能浏览历史汇总。默认只监听本机。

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
