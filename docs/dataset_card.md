# 数据集卡片（Dataset Card）

## 1. 选源过程与结论

项目要求参考开源行人数据集（Caltech、KAIST、SCUT-FIR 等）。实际可达性探测结果（2026-12-22）：

| 候选 | 探测结果 | 处理 |
|---|---|---|
| Caltech Pedestrian | 官网 `vision.caltech.edu` 404；Oracle 对象存储 / Amazon S3 镜像 / Google Drive 镜像均 404 或不可下载 | 放弃，保留扩展接口 |
| SCUT-FIR | 官方仓库仅提供 Google Drive / 百度网盘链接，命令行不可达 | 放弃，保留扩展接口 |
| KAIST Multispectral | HuggingFace 镜像仅含图像文件，无目标框标注 | 未纳入训练/评测 |
| Penn-Fudan | 官网 zip 53.7 MB 可直接下载 | **采用** |
| MOT17 | HuggingFace 镜像 `Lekim89/MOT17` 可直接下载（含 `gt.txt` 真值） | **采用**（MOT17-02 序列） |
| WiderPerson | HuggingFace 镜像 `finedet/widerperson` 提供 parquet（含 4 类行人标注） | **采用**（validation 划分） |

三者均为真实、公开、带人工真值框的行人检测数据集，覆盖单/多人街景、车载视频帧、密集人群三类场景，满足“开源数据集 + 多样行人类型 + 多数据集横向比较”。

## 2. 数据集详情

### 2.1 Penn-Fudan Pedestrian Database
- 来源：https://www.cis.upenn.edu/~jshi/ped_html/
- 规模：170 张 PNG 图像（Penn 校园 96 张 + 复旦校园 74 张），PASCAL 风格 txt 标注。
- 本工程解析结果：170 张图像、423 个行人框（标注文件 `Objects with ground truth` 合计与解析一致；部分文献给出的 345 与其他子集统计有关）。
- 特点：行人尺度大、背景较干净、多为 1–8 人街景，适合作为“易场景”基线。
- 许可：研究用途公开数据集。

### 2.2 MOT17（MOT17-02-FRCNN 序列）
- 来源：https://motchallenge.net/ （HuggingFace 镜像 `Lekim89/MOT17`，固定 commit `f9390846…`）
- 原始序列：MOT17-02 共 **299 帧**（`seqinfo.ini`：seqLength=299、30 fps、1920×1080）；本工程每 5 帧抽取 1 帧（帧 5, 10, …, 295），实得 59 帧，并保留真值中 `class=1` 且 `conf=1` 的行人框，共 1954 个。
- 特点：车载视角、行人普遍偏小（56.7% 为 small）、人群密集（100% 为 crowd≥5 人/帧）、含遮挡（visibility<0.6 记为遮挡，共 1319/1954）。
- 用途：训练/评测 + 生成 `data/samples/demo_pedestrians.mp4`（150 帧实时流演示）+ **行人流量监测分析**（`src/preprocessing/analyze_flow.py` 基于全 299 帧真值轨迹：53 个独立行人、平均 33.04 人/帧、峰值 36 人@2.3 s、进入 20/离开 25、平均位移速度 46.7 px/s）。
- 许可：MOTChallenge 公开基准（CC BY-NC-SA 3.0）。

### 2.3 WiderPerson（validation 划分）
- 来源：CVPR 2020 WiderPerson Benchmark；HuggingFace 镜像 `finedet/widerperson`。
- 全验证集：1000 张图像、28,014 个标注实例，4 类行人：
  | 类别 | 实例数 | 占比 |
  |---|---:|---:|
  | pedestrian（普通行人） | 17,833 | 63.66% |
  | partially-visible-person（部分可见/遮挡行人） | 9,335 | 33.32% |
  | crowd（人群） | 661 | 2.36% |
  | rider（骑行/乘载人） | 185 | 0.66% |
- 建模子集：从 1000 张中固定随机种子抽 400 张（seed=42），共 11,090 个框；保留原始类别字段用于类型统计，检测训练时统一映射为单类别 `person`。
- 特点：密集场景（99.5% 为 crowd）、小/中目标混合（small 32.8%、medium 42.9%、large 24.4%）、大量部分可见行人。
- 许可：公开学术基准。

## 3. 统一与清洗

- 统一格式：图像统一转存 JPG（质量 95）到 `data/processed/images/{image_id}.jpg`；标注写为 YOLO 格式 `data/processed/labels/{image_id}.txt`（`0 cx cy w h`，归一化）；同时保留逐框明细 `data/processed/annotations/pedestrian_annotations.csv`（18 字段，含源数据集、类别、遮挡、尺度、密度）。
- 清洗规则：
  1. 解码失败的图像丢弃（本次 0 张）；
  2. 框裁剪到图像范围（MOT17 裁剪 58 个越界框）；
  3. 过滤极小框：宽<4px 或 高<8px 或面积<16px²（WiderPerson 过滤 72 个）；
  4. 32×32 灰度缩略图 MD5 精确去重（本次 0 张重复）；
  5. 类别映射：全部映射为 `person`（id=0），原始类别保留在 CSV。
- 划分：各数据集内部按 70% / 15% / 15% 分层抽样（seed=42）：

| 划分 | 总数 | Penn-Fudan | MOT17 | WiderPerson |
|---|---:|---:|---:|---:|
| train | 440 | 119 | 41 | 280 |
| val | 95 | 26 | 9 | 60 |
| test | 94 | 25 | 9 | 60 |

- 合计：629 张图像、13,467 个行人框、平均 21.41 框/图。

## 4. 统计口径

- **尺度**：边界框高度 / 图像高度：small < 0.10；medium ∈ [0.10, 0.30)；large ≥ 0.30。
- **密度**：单图行人数：single = 1；few = 2–4；crowd ≥ 5。
- **遮挡**：MOT17 visibility < 0.6；WiderPerson 类别为 partially-visible-person；Penn-Fudan 无可见度标注，记为未遮挡。
- 说明：`dataset_overview` 等建模统计基于 629 张建模语料；`widerperson_full_split` 类型统计基于 1000 张完整验证集。

## 5. 数据增强

- 在线增强（YOLO 训练启用）：HSV 扰动 (h=0.015, s=0.7, v=0.4)、水平翻转 0.5、随机平移 0.1、随机缩放 0.5、Mosaic=1.0。
- 离线增强样例（`data/augmented/`，共 180 张 = 60 源图 × 3 操作）：水平翻转、光度变换（亮度/对比度+高斯模糊）、随机缩放+灰边填充；标注同步几何变换并写回 YOLO 标签，日志见 `data/augmented/augmentation_log.csv`，效果见 `results/figures/fig_augmentation_samples.png`。

## 6. 扩展新数据集

在 `src/preprocessing/prepare_datasets.py` 中新增 `read_xxx()` 返回统一记录结构：
```python
{"image_id": "xx_001", "dataset": "XX", "source_file": "...",
 "image_path": Path(...) | "image_array": np.ndarray,
 "boxes": [{"x1","y1","x2","y2","category","occluded","visibility"}]}
```
加入 `all_records` 即可自动完成清洗、YOLO 转换、分层划分、统计与图表更新。
