"""统一行人检测器接口（YOLOv8n / SSDLite320 / HOG+SVM）。

对外只暴露一个类 :class:`Detector`::

    det = Detector("yolov8n", models_dir)
    detections, ms = det.detect(image_bgr, conf=0.25)

``detections`` 中每个元素形如::

    {"label": "person", "score": 0.87, "bbox": [x1, y1, x2, y2]}

以及一个辅助函数 :func:`get_available_models`，返回当前可加载的模型 key 与元信息。
本模块只读取 ``models/`` 下的权重文件，不写任何数据/结果文件（YOLOv8 预训练回退权重
会缓存到本目录的 ``.cache/`` 中，避免污染仓库其它目录）。
"""
from __future__ import annotations

import logging
import os
import math
import pickle
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SYSTEM_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = SYSTEM_DIR.parents[1] / "models"
FALLBACK_CACHE_DIR = SYSTEM_DIR / ".cache"

YOLO_IMGSZ = 416  # aligned with training/evaluation of the v1.2 improved model (imgsz=416)
YOLO_CONF = 0.25
SSD_IMGSZ = 320
HOG_NMS_IOU = 0.45
HOG_TOP_K = 100

# 展示名 / 前端元信息
MODEL_META: dict[str, dict[str, Any]] = {
    "yolov8n": {
        "label": "YOLOv8n",
        "class_label": "person",
        "family": "ultralytics",
        "description": "一阶段 anchor-free 行人检测器（Ultralytics YOLOv8n）",
    },
    "ssdlite": {
        "label": "SSDLite320-MobileNetV3",
        "class_label": "person",
        "family": "torchvision",
        "description": "一阶段 anchor-based 轻量检测器（torchvision SSDLite320）",
    },
    "hog_svm": {
        "label": "HOG+SVM",
        "class_label": "person",
        "family": "classical",
        "description": "传统 HOG 特征 + 线性 SVM 滑窗基线",
    },
}

SUPPORTED_KEYS = tuple(MODEL_META.keys())


def _resolve_device() -> str:
    """Return 'cuda' when CUDA PyTorch is available and not disabled by env var."""
    pref = os.environ.get("PEDESTRIAN_DEVICE", "auto").strip().lower()
    if pref in ("cpu", "0", "false", "no"):
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _normalize_key(model_key: str) -> str:
    key = str(model_key or "").strip().lower()
    aliases = {
        "yolo": "yolov8n",
        "yolov8": "yolov8n",
        "yolov8n": "yolov8n",
        "ssd": "ssdlite",
        "ssdlite": "ssdlite",
        "ssdlite320": "ssdlite",
        "hog": "hog_svm",
        "hog+svm": "hog_svm",
        "hog_svm": "hog_svm",
    }
    return aliases.get(key, key)


def _as_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """基础输入校验，兼容灰度 / BGRA 输入。"""
    if image_bgr is None:
        raise ValueError("输入图像为空 (None)")
    img = np.asarray(image_bgr)
    if img.size == 0 or img.ndim not in (2, 3):
        raise ValueError("输入图像格式无效，需为 BGR numpy 数组")
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    elif img.shape[2] != 3:
        raise ValueError(f"不支持的图像通道数: {img.shape[2]}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def _clamp_box(bbox: Any, width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def _short_err(exc: Any, limit: int = 180) -> str:
    msg = " ".join(str(exc).split())
    return msg[:limit] + ("..." if len(msg) > limit else "")


def _infer_ssd_arch(ckpt: Any, state: dict[str, Any]) -> tuple[int, bool]:
    """从 checkpoint 元信息/张量形状推断 SSDLite 结构: (num_classes, full_tail)。

    - torchvision 在 ``weights_backbone=None`` 时启用 reduced_tail（特征通道减半），
      使用预训练 backbone 时为 full-tail。
    - 分类头每个锚点位置 6 个 anchor，输出通道 = 6 * num_classes（2 或 91）。
    """
    nc: int | None = None
    full: bool | None = None
    if isinstance(ckpt, dict):
        raw_nc = ckpt.get("num_classes")
        if isinstance(raw_nc, (int, float)) and int(raw_nc) in (2, 91):
            nc = int(raw_nc)
    try:
        for k, v in state.items():
            shape = getattr(v, "shape", None)
            if shape is None or len(shape) != 4:
                continue
            if k.endswith("backbone.features.1.0.3.0.weight"):
                # reduced_tail: 80 channels; full-tail (ImageNet backbone): 160 channels
                full = int(shape[0]) >= 120
            elif "classification_head" in k and nc is None:
                out_ch = int(shape[0])
                if out_ch % 6 == 0 and out_ch // 6 in (2, 91):
                    nc = out_ch // 6
    except Exception:
        pass
    return (nc if nc in (2, 91) else 2, bool(full) if full is not None else False)


def _torch_load(path: Path) -> Any:
    """兼容不同 torch 版本的 checkpoint 加载。"""
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        # 项目自产 checkpoint（仅包含张量/基础类型）在旧格式下回退非严格模式
        return torch.load(str(path), map_location="cpu", weights_only=False)


def _extract_state_dict(ckpt: Any, model: Any | None = None) -> dict[str, Any]:
    """从 checkpoint 中兼容提取 state_dict。"""
    if model is not None and hasattr(ckpt, "state_dict") and not isinstance(ckpt, dict):
        ckpt = ckpt.state_dict()
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
            ckpt = ckpt["state_dict"]
        elif "model_state_dict" in ckpt and isinstance(ckpt["model_state_dict"], dict):
            ckpt = ckpt["model_state_dict"]
        elif "model" in ckpt and isinstance(ckpt["model"], dict):
            ckpt = ckpt["model"]
        elif "model" in ckpt and hasattr(ckpt["model"], "state_dict"):
            ckpt = ckpt["model"].state_dict()
    if not isinstance(ckpt, dict):
        raise ValueError("checkpoint 中未找到 state_dict / model_state_dict")
    cleaned: dict[str, Any] = {}
    for k, v in ckpt.items():
        if not isinstance(k, str):
            continue
        nk = k
        while nk.startswith("module."):
            nk = nk[len("module."):]
        cleaned[nk] = v
    return cleaned


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------
class Detector:
    """统一检测器：加载指定模型并对单张 BGR 图像执行行人检测。

    Parameters
    ----------
    model_key:
        ``"yolov8n"`` | ``"ssdlite"`` | ``"hog_svm"``
    models_dir:
        权重根目录，通常为项目 ``models/``。
    """

    def __init__(self, model_key: str, models_dir: str | Path | None = None, *, run="baseline"):
        if run not in ("baseline", "lab"):
            raise ValueError("未知实验版本")
        self.run = run
        self.imgsz = 640 if run == "lab" else YOLO_IMGSZ
        self.requested_key = str(model_key)
        self.model_key = _normalize_key(model_key)
        if self.model_key not in MODEL_META:
            raise ValueError(
                f"不支持的模型 key: {model_key!r}；可选: {', '.join(SUPPORTED_KEYS)}"
            )
        self.models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        self.meta = dict(MODEL_META[self.model_key])
        self.label = self.meta["label"]
        self.class_label = self.meta["class_label"]
        self.using_fallback = False
        self.weights_path: str | None = None
        self.backend = self.meta["family"]
        # Inference device: 'auto' uses CUDA when available (override via PEDESTRIAN_DEVICE=cpu).
        # HOG+SVM is a CPU-only OpenCV/sklearn pipeline.
        self.device = _resolve_device() if self.model_key in ("yolov8n", "ssdlite") else "cpu"
        self.meta["device"] = self.device
        self._lock = threading.Lock()
        self._loaded = False
        self.load_error: str | None = None

        if self.model_key == "yolov8n":
            self._init_yolo()
        elif self.model_key == "ssdlite":
            self._init_ssdlite()
        elif self.model_key == "hog_svm":
            self._init_hog()
        self._loaded = True

    # ------------------------------------------------------------------ 加载
    def _init_yolo(self) -> None:
        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover - 环境缺包
            raise RuntimeError(f"无法导入 ultralytics: {exc}") from exc

        tag = "lab_yolo640" if self.run == "lab" else "yolo_ped"
        finetuned = self.models_dir / tag / "weights" / "best.pt"
        if self.run == "lab" and (not finetuned.is_file() or not finetuned.stat().st_size):
            raise FileNotFoundError("缺少实验版 YOLO 权重")
        if finetuned.is_file() and finetuned.stat().st_size > 0:
            self.weights_path = str(finetuned)
            self.using_fallback = False
            try:
                self.model = YOLO(str(finetuned))
            except Exception as exc:
                raise RuntimeError(f"加载 YOLOv8 微调权重失败 ({finetuned}): {exc}") from exc
            logger.info("[detector] YOLOv8n 已加载微调权重: %s", finetuned)
            return

        # 微调权重不存在 -> 回退 Ultralytics 预训练 yolov8n.pt（仅保留 COCO person）
        self.using_fallback = True
        pretrained = self._resolve_yolov8_pretrained()
        self.weights_path = str(pretrained)
        try:
            self.model = YOLO(str(pretrained))
        except Exception as exc:
            raise RuntimeError(
                f"未找到微调权重 {finetuned}，回退预训练 yolov8n.pt 加载失败: {exc}"
            ) from exc
        logger.warning(
            "[detector] 未找到 %s，回退 Ultralytics 预训练 yolov8n.pt（仅保留 class 0 person）",
            finetuned,
        )

    def _resolve_yolov8_pretrained(self) -> Path:
        """查找或下载预训练 yolov8n.pt，缓存到 src/system/.cache 内。"""
        cache_path = FALLBACK_CACHE_DIR / "yolov8n.pt"
        candidates = [
            self.models_dir / "yolov8n.pt",
            FALLBACK_CACHE_DIR / "yolov8n.pt",
            Path.cwd() / "yolov8n.pt",
            self.models_dir.parent / "yolov8n.pt",
        ]
        for cand in candidates:
            try:
                if cand.is_file() and cand.stat().st_size > 1_000_000:
                    return cand
            except OSError:
                continue

        # 尝试从 Ultralytics 官方 release 下载（会打印进度到 stderr，属于正常现象）
        FALLBACK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            from ultralytics.utils.downloads import attempt_download_asset

            downloaded = attempt_download_asset(str(cache_path))
            p = Path(downloaded)
            if p.is_file() and p.stat().st_size > 1_000_000:
                return p
        except Exception as exc:
            raise RuntimeError(
                "未找到 models/yolo_ped/weights/best.pt，且预训练 yolov8n.pt 下载失败: "
                f"{exc}。请先训练 YOLOv8n 或手动将 yolov8n.pt 放入 "
                f"{FALLBACK_CACHE_DIR}"
            ) from exc
        raise RuntimeError(
            f"未找到 models/yolo_ped/weights/best.pt，且预训练 yolov8n.pt 下载失败 "
            f"(目标路径 {cache_path})"
        )

    def _init_ssdlite(self) -> None:
        try:
            import torch
            from torchvision.models.detection import ssdlite320_mobilenet_v3_large
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"无法导入 torch/torchvision: {exc}") from exc

        tag = "lab_ssd15" if self.run == "lab" else "ssd_ped"
        finetuned = self.models_dir / tag / "best.pt"
        if self.run == "lab" and (not finetuned.is_file() or not finetuned.stat().st_size):
            raise FileNotFoundError("缺少实验版 SSD 权重")
        if finetuned.is_file() and finetuned.stat().st_size > 0:
            self.weights_path = str(finetuned)
            self.using_fallback = False
            try:
                ckpt = _torch_load(finetuned)
                state = _extract_state_dict(ckpt)
            except Exception as exc:
                raise RuntimeError(f"加载 SSDLite 权重文件失败 ({finetuned}): {exc}") from exc

            # torchvision SSDLite 存在两种 backbone 宽度：
            #   - weights_backbone=None        -> reduced_tail（尾部通道减半）
            #   - weights_backbone=IMAGENET    -> full-tail
            # 训练脚本可能输出 num_classes=2（从零检测头）或 num_classes=91
            # （COCO_V1 91 类头微调，person=1，见当前 train_ssd.py）。
            # 依据 checkpoint 元信息/张量形状先推断结构并优先匹配，避免重复构建。
            hinted_nc, hinted_full = _infer_ssd_arch(ckpt, state)
            order: list[tuple[int, bool]] = [(hinted_nc, hinted_full)]
            for cand in ((2, False), (91, False), (2, True), (91, True)):
                if cand not in order:
                    order.append(cand)

            attempts: list[str] = []
            model = None
            for num_classes, full_tail in order:
                tag = f"{'full-tail' if full_tail else 'reduced-tail'}/{num_classes}cls"
                try:
                    if full_tail:
                        from torchvision.models import MobileNet_V3_Large_Weights

                        candidate = ssdlite320_mobilenet_v3_large(
                            weights=None,
                            weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1,
                            num_classes=num_classes,
                        )
                    else:
                        candidate = ssdlite320_mobilenet_v3_large(
                            weights=None, weights_backbone=None, num_classes=num_classes
                        )
                except Exception as exc:
                    attempts.append(f"{tag} -> 构建失败: {_short_err(exc)}")
                    continue
                try:
                    candidate.load_state_dict(state, strict=True)
                    model = candidate
                    break
                except RuntimeError as exc:
                    # 仅当是键名包装差异（无缺失键）时才允许 strict=False
                    try:
                        missing, unexpected = candidate.load_state_dict(state, strict=False)
                        if not missing:
                            logger.warning(
                                "[detector] SSDLite 权重包含多余键(已忽略): %s",
                                list(unexpected)[:5],
                            )
                            model = candidate
                            break
                        attempts.append(f"{tag} -> 缺少键: {list(missing)[:3]}")
                    except Exception as exc2:
                        attempts.append(f"{tag} -> {_short_err(exc2 or exc)}")
                except Exception as exc:
                    attempts.append(f"{tag} -> {_short_err(exc)}")

            if model is None:
                # 兜底：直接加载 torchvision COCO_V1 预训练结构（91 类头）
                try:
                    from torchvision.models.detection import (
                        SSDLite320_MobileNet_V3_Large_Weights,
                    )

                    candidate = ssdlite320_mobilenet_v3_large(
                        weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
                    )
                    candidate.load_state_dict(state, strict=True)
                    model = candidate
                except Exception as exc:
                    attempts.append("coco-91 -> " + _short_err(exc))

            if model is None:
                raise RuntimeError(
                    f"SSDLite checkpoint 与模型结构不匹配 ({finetuned}): "
                    + "; ".join(attempts)
                )
            model.eval()
            if self.device != "cpu":
                model = model.to(self.device)
            self.model = model
            logger.info("[detector] SSDLite 已加载微调权重: %s (device=%s)", finetuned, self.device)
            return

        # 微调权重不存在 -> 回退 torchvision COCO 预训练（只保留 COCO label 1 person）
        self.using_fallback = True
        try:
            model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
        except Exception as first_exc:
            try:
                from torchvision.models.detection import (
                    SSDLite320_MobileNet_V3_Large_Weights,
                )

                model = ssdlite320_mobilenet_v3_large(
                    weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
                )
            except Exception as exc:
                raise RuntimeError(
                    f"未找到微调权重 {finetuned}，且加载 torchvision COCO 预训练 "
                    f"SSDLite320 失败（首次使用需联网下载 ~13MB 权重）: {exc or first_exc}"
                ) from exc
        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
        self.model = model
        self.weights_path = "torchvision ssdlite320_mobilenet_v3_large (COCO DEFAULT)"
        logger.warning(
            "[detector] 未找到 %s，回退 torchvision COCO 预训练 SSDLite320（仅保留 label 1 person）",
            finetuned,
        )

    def _init_hog(self) -> None:
        try:
            import cv2
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"无法导入 OpenCV: {exc}") from exc

        pkl_path = self.models_dir / "hog_svm" / "hog_svm.pkl"
        if not pkl_path.is_file():
            raise FileNotFoundError(
                f"HOG+SVM 模型文件不存在: {pkl_path}。若需使用该基线，请先训练: "
                "python src/algorithms/hog_svm/train_hog_svm.py"
            )
        try:
            with pkl_path.open("rb") as f:
                bundle = pickle.load(f)
        except Exception as exc:
            raise RuntimeError(f"加载 HOG+SVM 模型失败 ({pkl_path}): {exc}") from exc

        # 兼容训练脚本的 bundle 格式 {"clf":..., "win":..., "hog_params":..., ...}
        # 以及直接保存 estimator 的格式
        if isinstance(bundle, dict):
            clf = (
                bundle.get("clf")
                or bundle.get("svm")
                or bundle.get("model")
                or bundle.get("classifier")
                or bundle.get("estimator")
            )
            win = bundle.get("win") or bundle.get("win_size") or (64, 128)
            params = bundle.get("hog_params") or bundle.get("hog") or {}
            self._stride = int(bundle.get("stride", 24) or 24)
            scales = bundle.get("scales") or [0.75, 1.0, 1.25]
            self._scales = [float(s) for s in scales]
            self._max_side = int(bundle.get("max_side", 640) or 640)
        else:
            clf = bundle
            win = (64, 128)
            params = {}
            self._stride = 24
            self._scales = [0.75, 1.0, 1.25]
            self._max_side = 640

        if clf is None:
            raise RuntimeError(f"HOG+SVM 模型文件 {pkl_path} 中未找到分类器 (clf/svm/model)")
        if not isinstance(params, dict):
            params = {}
        try:
            win_w, win_h = int(win[0]), int(win[1])
        except Exception:
            win_w, win_h = 64, 128
        self._win = (win_w, win_h)
        block_size = tuple(int(v) for v in params.get("blockSize", (16, 16)))
        block_stride = tuple(int(v) for v in params.get("blockStride", (8, 8)))
        cell_size = tuple(int(v) for v in params.get("cellSize", (8, 8)))
        nbins = int(params.get("nbins", 9))
        try:
            self._hog = cv2.HOGDescriptor(
                self._win, block_size, block_stride, cell_size, nbins
            )
        except Exception as exc:
            raise RuntimeError(f"初始化 OpenCV HOGDescriptor 失败: {exc}") from exc
        self.clf = clf
        self.weights_path = str(pkl_path)
        self._feature_dim = int(self._hog.getDescriptorSize())
        logger.info(
            "[detector] HOG+SVM 已加载: %s (win=%s, stride=%d, scales=%s, dim=%d)",
            pkl_path,
            self._win,
            self._stride,
            self._scales,
            self._feature_dim,
        )

    # ------------------------------------------------------------------ 推理
    def detect(self, image_bgr: np.ndarray, conf: float = YOLO_CONF) -> tuple[list[dict], float]:
        """对单张 BGR 图像执行检测。

        Returns
        -------
        (detections, elapsed_ms)
            detections: ``[{"label": "person", "score": float, "bbox": [x1,y1,x2,y2]}]``
            elapsed_ms: 端到端耗时（含预处理 / 推理 / 后处理，毫秒）
        """
        if not self._loaded:
            raise RuntimeError("Detector 尚未完成初始化")
        img = _as_bgr(image_bgr)
        conf = float(conf)
        conf = min(max(conf, 0.0), 1.0)
        t0 = time.perf_counter()
        if self.model_key == "yolov8n":
            dets = self._detect_yolo(img, conf)
        elif self.model_key == "ssdlite":
            dets = self._detect_ssdlite(img, conf)
        else:
            dets = self._detect_hog(img, conf)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return dets, round(elapsed_ms, 2)

    def _detect_yolo(self, img: np.ndarray, conf: float) -> list[dict]:
        h, w = img.shape[:2]
        with self._lock:
            res = self.model.predict(
                img,
                conf=conf,
                imgsz=self.imgsz,
                device=(0 if self.device == "cuda" else "cpu"),
                iou=0.7,
                max_det=300,
                verbose=False,
            )[0]
        names = getattr(self.model, "names", None) or {}
        dets: list[dict] = []
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return dets
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        for b, s, c in zip(xyxy, confs, clss):
            name = names.get(int(c), "") if isinstance(names, dict) else ""
            # 微调单类模型 class 0 == person；COCO 回退时仅保留 class 0 == person
            if int(c) != 0 and str(name).lower() != "person":
                continue
            score = float(s)
            if score < conf:
                continue
            dets.append(
                {
                    "label": self.class_label,
                    "score": round(score, 4),
                    "bbox": _clamp_box(b, w, h),
                }
            )
        dets.sort(key=lambda d: d["score"], reverse=True)
        return dets

    def _detect_ssdlite(self, img: np.ndarray, conf: float) -> list[dict]:
        import cv2
        import torch

        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float() / 255.0
        if self.device != "cpu":
            tensor = tensor.to(self.device)
        with self._lock:
            with torch.inference_mode():
                if self.device == "cuda" and os.environ.get("PEDESTRIAN_SSD_NATIVE") != "1":
                    if __package__:
                        from .ssd_inference import infer_cuda
                    else:
                        from ssd_inference import infer_cuda
                    out = infer_cuda(self.model, tensor)
                else:
                    out = self.model([tensor])[0]
        if isinstance(out, (list, tuple)):
            out = out[0]
        boxes = out["boxes"].detach().cpu().numpy()
        scores = out["scores"].detach().cpu().numpy()
        labels = out["labels"].detach().cpu().numpy().astype(int)
        # 微调模型（2 类头或 COCO 91 类头，person 均为 label 1）与 COCO 回退
        # 都只保留 label==1 的 person 框，并应用调用方置信度阈值。
        keep = (labels == 1) & (scores >= conf)
        dets: list[dict] = []
        for b, s in zip(boxes[keep], scores[keep]):
            dets.append(
                {
                    "label": self.class_label,
                    "score": round(float(s), 4),
                    "bbox": _clamp_box(b, w, h),
                }
            )
        dets.sort(key=lambda d: d["score"], reverse=True)
        return dets

    def _score_hog_batch(self, feats: np.ndarray) -> np.ndarray:
        """将 HOG 特征批量映射为 [0, 1] 置信度。"""
        clf = self.clf
        if hasattr(clf, "predict_proba"):
            try:
                proba = np.asarray(clf.predict_proba(feats))
                if proba.ndim == 2 and proba.shape[1] >= 2:
                    return proba[:, 1].astype(np.float32)
            except Exception:
                pass
        if hasattr(clf, "decision_function"):
            raw = np.asarray(clf.decision_function(feats), dtype=np.float32).reshape(-1)
            raw = np.clip(raw, -60.0, 60.0)
            return (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)
        pred = np.asarray(clf.predict(feats)).reshape(-1)
        return np.where(pred > 0, 0.9, 0.05).astype(np.float32)

    def _detect_hog(self, img: np.ndarray, conf: float) -> list[dict]:
        import cv2

        h0, w0 = img.shape[:2]
        win_w, win_h = self._win
        stride = max(1, self._stride)
        # 限制基准图最大边长，控制滑窗开销
        scale0 = min(1.0, float(self._max_side) / max(h0, w0))
        if scale0 < 1.0:
            base = cv2.resize(img, (max(1, int(w0 * scale0)), max(1, int(h0 * scale0))))
        else:
            base = img
        gray0 = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)

        boxes: list[list[float]] = []
        scores: list[float] = []
        for s in self._scales:
            if abs(s - 1.0) < 1e-6:
                gray, sc = gray0, scale0
            else:
                nw = max(int(gray0.shape[1] * s), win_w)
                nh = max(int(gray0.shape[0] * s), win_h)
                gray = cv2.resize(gray0, (nw, nh))
                sc = scale0 * (nw / float(gray0.shape[1]))
            H, W = gray.shape[:2]
            if H < win_h or W < win_w:
                continue
            feats: list[np.ndarray] = []
            wboxes: list[list[float]] = []
            for y in range(0, H - win_h + 1, stride):
                for x in range(0, W - win_w + 1, stride):
                    crop = gray[y : y + win_h, x : x + win_w]
                    feats.append(self._hog.compute(crop).ravel())
                    wboxes.append(
                        [x / sc, y / sc, (x + win_w) / sc, (y + win_h) / sc]
                    )
            if not feats:
                continue
            X = np.asarray(feats, dtype=np.float32)
            probs = self._score_hog_batch(X)
            keep = probs >= conf
            if keep.any():
                kept_boxes = np.asarray(wboxes, dtype=np.float32)[keep]
                kept_scores = probs[keep]
                boxes.extend(kept_boxes.tolist())
                scores.extend(kept_scores.tolist())

        if not boxes:
            return []
        b_arr = np.asarray(boxes, dtype=np.float32)
        s_arr = np.asarray(scores, dtype=np.float32)
        # NMS 前截断候选数量，避免极大图像上 NMS 过慢
        if len(s_arr) > 1500:
            top = np.argsort(-s_arr)[:1500]
            b_arr, s_arr = b_arr[top], s_arr[top]
        xywh = [
            [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
            for b in b_arr
        ]
        try:
            idx = cv2.dnn.NMSBoxes(
                xywh,
                s_arr.astype(float).tolist(),
                score_threshold=float(max(0.0, conf)),
                nms_threshold=HOG_NMS_IOU,
            )
            idx = np.asarray(idx).reshape(-1)[:HOG_TOP_K] if len(idx) else np.array([], dtype=int)
        except Exception:
            idx = np.array([], dtype=int)
        dets: list[dict] = []
        for i in idx:
            b = b_arr[int(i)]
            sc = float(s_arr[int(i)])
            if sc < conf:
                continue
            dets.append(
                {
                    "label": self.class_label,
                    "score": round(sc, 4),
                    "bbox": _clamp_box(b, w0, h0),
                }
            )
        dets.sort(key=lambda d: d["score"], reverse=True)
        return dets

    # ------------------------------------------------------------------ 元信息
    def info(self) -> dict[str, Any]:
        return {
            "key": self.model_key,
            "label": self.label,
            "class_label": self.class_label,
            "family": self.backend,
            "weights": self.weights_path,
            "using_fallback": self.using_fallback,
            "status": "fallback" if (self.using_fallback and self.model_key != "hog_svm") else "finetuned",
        }


# ---------------------------------------------------------------------------
# 可用模型发现
# ---------------------------------------------------------------------------
def get_available_models(models_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """返回当前可加载的模型列表与元信息。

    每项包含 ``key``、``label``（展示名）、``class_label``（检测类别，固定 person）、
    ``using_fallback``、``weights``、``description`` 等字段。
    ``yolov8n`` / ``ssdlite`` 永远可加载（微调权重缺失时回退预训练权重）；
    ``hog_svm`` 仅在 ``models/hog_svm/hog_svm.pkl`` 存在时返回。
    """
    md = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
    out: list[dict[str, Any]] = []

    yolo_w = md / "yolo_ped" / "weights" / "best.pt"
    if yolo_w.is_file():
        yolo_state = {
            "using_fallback": False,
            "weights": str(yolo_w),
            "status": "finetuned",
            "note": "已加载微调权重 models/yolo_ped/weights/best.pt",
        }
    else:
        cache_pt = FALLBACK_CACHE_DIR / "yolov8n.pt"
        yolo_state = {
            "using_fallback": True,
            "weights": str(cache_pt) if cache_pt.is_file() else "yolov8n.pt",
            "status": "fallback",
            "note": "未找到微调权重，运行时回退 Ultralytics 预训练 yolov8n.pt（仅保留 person）",
        }
    out.append(
        {
            "key": "yolov8n",
            "label": MODEL_META["yolov8n"]["label"],
            "class_label": MODEL_META["yolov8n"]["class_label"],
            "family": MODEL_META["yolov8n"]["family"],
            "available": True,
            "description": MODEL_META["yolov8n"]["description"],
            **yolo_state,
        }
    )

    ssd_w = md / "ssd_ped" / "best.pt"
    if ssd_w.is_file():
        ssd_state = {
            "using_fallback": False,
            "weights": str(ssd_w),
            "status": "finetuned",
            "note": "已加载微调权重 models/ssd_ped/best.pt",
        }
    else:
        ssd_state = {
            "using_fallback": True,
            "weights": "torchvision:ssdlite320_mobilenet_v3_large:DEFAULT",
            "status": "fallback",
            "note": "未找到微调权重，运行时回退 torchvision COCO 预训练 SSDLite320（仅保留 person）",
        }
    out.append(
        {
            "key": "ssdlite",
            "label": MODEL_META["ssdlite"]["label"],
            "class_label": MODEL_META["ssdlite"]["class_label"],
            "family": MODEL_META["ssdlite"]["family"],
            "available": True,
            "description": MODEL_META["ssdlite"]["description"],
            **ssd_state,
        }
    )

    hog_w = md / "hog_svm" / "hog_svm.pkl"
    if hog_w.is_file():
        out.append(
            {
                "key": "hog_svm",
                "label": MODEL_META["hog_svm"]["label"],
                "class_label": MODEL_META["hog_svm"]["class_label"],
                "family": MODEL_META["hog_svm"]["family"],
                "available": True,
                "using_fallback": False,
                "weights": str(hog_w),
                "status": "finetuned",
                "note": "已加载传统 HOG+SVM 基线模型",
                "description": MODEL_META["hog_svm"]["description"],
            }
        )
    return out


def get_available_model_keys(models_dir: str | Path | None = None) -> list[str]:
    """仅返回可用模型 key 列表。"""
    return [m["key"] for m in get_available_models(models_dir)]


__all__ = [
    "Detector",
    "get_available_models",
    "get_available_model_keys",
    "MODEL_META",
    "YOLO_IMGSZ",
    "YOLO_CONF",
    "SSD_IMGSZ",
]
