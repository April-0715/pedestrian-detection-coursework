"""行人检测智慧大屏 —— Flask 后端。

启动::

    python src/system/app.py

路由概览::

    GET  /                       行人检测实验室
    GET  /classic                原智慧大屏
    GET  /api/lab/*              样本、误差索引、实验曲线与版本评测
    POST /api/lab/upload         三模型同图检测
    POST /api/live/clip          临时本地视频
    GET  /api/overview           聚合统计 + 模型对比 + 流量摘要 + 误差分析 + 样本/图表清单
    GET  /api/dataset_comparison 数据集统计片段
    GET  /api/models             模型评测片段
    GET  /api/flow               行人流量分析完整数据（MOT17-02）
    GET  /api/external           外部未见样本评估（external_eval.json，缺失时 available=false）
    GET  /api/stability          稳定性评估（bootstrap / 阈值扫描 / 多种子，缺失时 available=false）
    GET  /api/live/stream        MJPEG 实时检测流（支持 conf=0.05–0.95）
    GET  /api/live/status        实时流状态（含 conf）
    POST /api/live/conf          更新正在播放的流的置信度阈值
    POST /api/live/stop          停止实时流
    POST /api/detect             单张图片检测（multipart: file, model, conf）
    GET  /api/health             健康检查（含推理设备与可用模型）
    GET  /figures/<name>         results/figures 下的图片
    GET  /samples/<name>         data/samples 下的样本图片

本模块只读取 data/ 与 results/、models/，不会修改它们；上传图片不归档，视频临时文件在播放结束或超时后清理。
"""
from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

try:  # 作为包导入 (src.system.app)
    from .detector import Detector, get_available_models, get_available_model_keys
except ImportError:  # 直接运行 python src/system/app.py
    from detector import Detector, get_available_models, get_available_model_keys  # type: ignore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 路径与常量（不依赖 src.common，避免对其它目录产生任何写入）
# ---------------------------------------------------------------------------
SYSTEM_DIR = Path(__file__).resolve().parent
ROOT = SYSTEM_DIR.parents[1]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
STATS_DIR = PROCESSED_DIR / "stats"
SAMPLES_DIR = DATA_DIR / "samples"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"
MODELS_DIR = ROOT / "models"
FLOW_FILE = STATS_DIR / "flow_mot17_02.json"
ERROR_ANALYSIS_FILE = METRICS_DIR / "error_analysis.json"
EXTERNAL_EVAL_FILE = METRICS_DIR / "external_eval.json"
STABILITY_FILE = METRICS_DIR / "stability.json"

VERSION = "v4.0"
APP_TITLE = "智能辅助驾驶 · 行人检测智慧大屏"
DEFAULT_MODEL = "yolov8n"
DEFAULT_CONF = 0.25
CONF_MIN = 0.05
CONF_MAX = 0.95
FLOW_TREND_MAX_POINTS = 100
MAX_UPLOAD_BYTES = 16 * 1024 * 1024  # 16MB
SUPPORTED_MODEL_KEYS = ("yolov8n", "ssdlite", "hog_svm")
MODEL_KEY_ALIASES = {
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
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".webm", ".avi", ".mov", ".mkv"}
MJPEG_BOUNDARY = "frame"
STREAM_MAX_FPS = 20.0

# ---------------------------------------------------------------------------
# Flask 应用
# ---------------------------------------------------------------------------
app = Flask(
    __name__,
    static_folder=str(SYSTEM_DIR / "static"),
    template_folder=str(SYSTEM_DIR / "templates"),
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
try:
    app.json.ensure_ascii = False
except Exception:  # pragma: no cover
    pass

# ---------------------------------------------------------------------------
# 全局运行时状态（全部加锁访问）
# ---------------------------------------------------------------------------
_STATE_LOCK = threading.RLock()
_DETECTOR_LOCK = threading.Lock()
_DETECTORS: dict[str, Detector] = {}
_DETECTOR_ERRORS: dict[str, str] = {}

_LIVE_STATE: dict[str, Any] = {
    "running": False,
    "model": None,
    "source": None,
    "conf": DEFAULT_CONF,
    "fps": 0.0,
    "count": 0,
    "inference_ms": 0.0,
    "frames": 0,
    "ts": time.time(),
    "error": None,
}

_STREAM: dict[str, Any] = {
    "gen": 0,
    "stop_event": None,
    "done_event": None,
    "source": None,
    "model": None,
    "conf": DEFAULT_CONF,
}

_LAST_UPLOAD: dict[str, Any] = {"jpeg": None, "filename": None, "ts": 0.0}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or isinstance(value, bool):
            return default
        f = float(value)
        if f != f or f in (float("inf"), float("-inf")):
            return default
        return f
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or isinstance(value, bool):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _read_json(path: Path) -> Any:
    """安全读取 JSON；文件缺失或损坏返回 None，绝不抛异常。"""
    try:
        if not path.is_file():
            return None
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return None
        return json.loads(text)
    except Exception as exc:
        logger.warning("[system] 读取 %s 失败: %s", path, exc)
        return None


def _validate_model_key(raw: Any) -> str:
    key = str(raw if raw is not None else DEFAULT_MODEL).strip().lower()
    key = MODEL_KEY_ALIASES.get(key, key)
    if key not in SUPPORTED_MODEL_KEYS:
        raise ValueError(
            f"不支持的模型 '{raw}'；可选: {', '.join(SUPPORTED_MODEL_KEYS)}"
        )
    return key


def _parse_conf(raw: Any, default: float = DEFAULT_CONF) -> float:
    """解析置信度阈值：仅接受 [0.05, 0.95]；缺失/非法/越界均回退默认 0.25。"""
    if raw is None or isinstance(raw, bool):
        return default
    try:
        text = str(raw).strip()
        if not text:
            return default
        value = float(text)
    except (TypeError, ValueError):
        return default
    if value != value or value in (float("inf"), float("-inf")):
        return default
    if value < CONF_MIN or value > CONF_MAX:
        return default
    return round(value, 4)


def _error(message: str, status: int, **extra: Any):
    payload: dict[str, Any] = {"ok": False, "error": message}
    payload.update(extra)
    return jsonify(payload), status


def _list_samples() -> dict[str, list[str]]:
    images: list[str] = []
    videos: list[str] = []
    try:
        if SAMPLES_DIR.is_dir():
            for p in sorted(SAMPLES_DIR.iterdir(), key=lambda x: x.name.lower()):
                if not p.is_file():
                    continue
                suf = p.suffix.lower()
                if suf in IMAGE_EXTS:
                    images.append(p.name)
                elif suf in VIDEO_EXTS:
                    videos.append(p.name)
    except OSError as exc:
        logger.warning("[system] 扫描 samples 目录失败: %s", exc)
    return {"images": images, "videos": videos}


def _list_figures() -> list[str]:
    try:
        if FIGURES_DIR.is_dir():
            return sorted(
                p.name for p in FIGURES_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".png"
            )
    except OSError as exc:
        logger.warning("[system] 扫描 figures 目录失败: %s", exc)
    return []


# ---------------------------------------------------------------------------
# 推理设备探测（与 Detector 保持一致的规则，带缓存）
# ---------------------------------------------------------------------------
_DEVICE_PROBE: dict[str, Any] = {"value": None}


def _detect_device() -> str:
    """返回当前推理设备 'cuda' 或 'cpu'（规则同 Detector._resolve_device）。"""
    cached = _DEVICE_PROBE.get("value")
    if cached:
        return str(cached)
    pref = os.environ.get("PEDESTRIAN_DEVICE", "auto").strip().lower()
    device = "cpu"
    if pref not in ("cpu", "0", "false", "no"):
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                device = "cuda"
        except Exception:
            device = "cpu"
    _DEVICE_PROBE["value"] = device
    return device


def _model_device(model_key: str, default: str) -> str:
    """优先使用已缓存 Detector.meta 中的 device，否则按模型类型推断。"""
    key = str(model_key or "")
    try:
        with _DETECTOR_LOCK:
            det = _DETECTORS.get(key)
    except Exception:
        det = None
    if det is not None:
        meta = getattr(det, "meta", None)
        if isinstance(meta, dict) and meta.get("device"):
            return str(meta["device"])
    if key == "hog_svm":
        return "cpu"
    return default


# ---------------------------------------------------------------------------
# 数据聚合（带优雅降级）
# ---------------------------------------------------------------------------
_MODEL_FIELDS = (
    "key",
    "name",
    "family",
    "backbone",
    "params_M",
    "model_size_MB",
    "input_size",
    "epochs",
    "train_images",
    "train_time_sec",
    "inference_ms",
    "fps",
    "precision",
    "recall",
    "f1",
    "mAP50",
    "mAP50_95",
    "per_dataset",
)


def _normalize_model(raw: Any, index: int = 0) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    key = str(raw.get("key") or raw.get("model_key") or f"model_{index + 1}")
    name = str(raw.get("name") or raw.get("display_name") or key)
    per_ds = raw.get("per_dataset")
    if not isinstance(per_ds, dict):
        per_ds = {}
    per_ds_norm: dict[str, dict[str, Any]] = {}
    for ds_name, ds_val in per_ds.items():
        if not isinstance(ds_val, dict):
            continue
        per_ds_norm[str(ds_name)] = {
            "precision": round(_safe_float(ds_val.get("precision")), 4),
            "recall": round(_safe_float(ds_val.get("recall")), 4),
            "f1": round(_safe_float(ds_val.get("f1")), 4),
            "mAP50": round(_safe_float(ds_val.get("mAP50", ds_val.get("map50"))), 4),
            "images": _safe_int(ds_val.get("images")),
            "n_gt": _safe_int(ds_val.get("n_gt")),
        }
    epochs_raw = raw.get("epochs", 0)
    if isinstance(epochs_raw, (int, float)) and not isinstance(epochs_raw, bool):
        epochs_val: Any = int(epochs_raw)
    else:
        epochs_val = str(epochs_raw) if epochs_raw is not None else "-"
    out = {
        "key": key,
        "name": name,
        "family": str(raw.get("family") or ""),
        "backbone": str(raw.get("backbone") or ""),
        "params_M": round(_safe_float(raw.get("params_M", raw.get("params_m"))), 4),
        "model_size_MB": round(
            _safe_float(raw.get("model_size_MB", raw.get("model_size_mb"))), 2
        ),
        "input_size": str(raw.get("input_size") or ""),
        "epochs": epochs_val,
        "train_images": _safe_int(raw.get("train_images")),
        "train_time_sec": round(
            _safe_float(raw.get("train_time_sec", raw.get("train_time"))), 1
        ),
        "inference_ms": round(
            _safe_float(raw.get("inference_ms", raw.get("infer_ms"))), 2
        ),
        "fps": round(_safe_float(raw.get("fps")), 2),
        "precision": round(_safe_float(raw.get("precision")), 4),
        "recall": round(_safe_float(raw.get("recall")), 4),
        "f1": round(_safe_float(raw.get("f1")), 4),
        "mAP50": round(_safe_float(raw.get("mAP50", raw.get("map50"))), 4),
        "mAP50_95": round(
            _safe_float(raw.get("mAP50_95", raw.get("map50_95", raw.get("mAP50-95")))), 4
        ),
        "per_dataset": per_ds_norm,
    }
    return {k: out[k] for k in _MODEL_FIELDS}


def _normalize_protocol(raw: Any) -> dict[str, Any]:
    proto: dict[str, Any] = {
        "iou_threshold": 0.5,
        "conf_threshold": 0.25,
        "test_images": 0,
        "max_dets": 100,
    }
    if isinstance(raw, dict):
        if "iou_threshold" in raw or "iou" in raw:
            proto["iou_threshold"] = _safe_float(
                raw.get("iou_threshold", raw.get("iou")), 0.5
            )
        if "conf_threshold" in raw or "conf" in raw:
            proto["conf_threshold"] = _safe_float(
                raw.get("conf_threshold", raw.get("conf")), 0.25
            )
        if "test_images" in raw or "images" in raw:
            proto["test_images"] = _safe_int(
                raw.get("test_images", raw.get("images")), 0
            )
        if "max_dets" in raw:
            proto["max_dets"] = _safe_int(raw.get("max_dets"), 100)
        for k in ("device", "timing_note", "input_size"):
            if raw.get(k) is not None:
                proto[k] = raw[k]
    return proto


def _load_comparison_data() -> tuple[list[dict[str, Any]], dict[str, Any], str | None]:
    """读取 comparison.json；缺失时尝试聚合 results/metrics/*.json 作为降级。"""
    comparison = _read_json(METRICS_DIR / "comparison.json")
    generated_at: str | None = None
    raw_models: list[Any] = []
    raw_protocol: Any = None

    if isinstance(comparison, dict):
        generated_at = comparison.get("generated_at") if isinstance(comparison.get("generated_at"), str) else None
        raw_protocol = comparison.get("eval_protocol")
        m = comparison.get("models")
        if isinstance(m, list):
            raw_models = m
        elif isinstance(m, dict):
            raw_models = list(m.values())
    elif isinstance(comparison, list):
        raw_models = comparison

    if not raw_models:
        # 降级：直接汇总单模型指标文件（如评测脚本已完成但 comparison 尚未生成）
        for key in SUPPORTED_MODEL_KEYS:
            item = _read_json(METRICS_DIR / f"{key}.json")
            if isinstance(item, dict):
                raw_models.append(item)
                if raw_protocol is None and isinstance(item.get("eval_protocol"), dict):
                    raw_protocol = item.get("eval_protocol")

    models: list[dict[str, Any]] = []
    for i, item in enumerate(raw_models):
        norm = _normalize_model(item, i)
        if norm is not None:
            models.append(norm)
    protocol = _normalize_protocol(raw_protocol)
    return models, protocol, generated_at


# ---------------------------------------------------------------------------
# 行人流量 / 误差分析（新数据，缺失时优雅降级）
# ---------------------------------------------------------------------------
_FLOW_SCALAR_FIELDS = (
    "sequence",
    "source",
    "fps",
    "frames",
    "duration_sec",
    "unique_pedestrians",
    "total_annotations",
    "avg_pedestrians_per_frame",
    "max_pedestrians_in_frame",
    "peak_frame",
    "peak_time_sec",
    "min_pedestrians_in_frame",
    "entries",
    "exits",
    "avg_speed_px_per_frame",
    "median_speed_px_per_frame",
    "avg_speed_px_per_sec",
    "density_peak_person_per_mpx",
)
_FLOW_INT_FIELDS = {
    "frames",
    "unique_pedestrians",
    "total_annotations",
    "max_pedestrians_in_frame",
    "peak_frame",
    "min_pedestrians_in_frame",
    "entries",
    "exits",
}


def _load_flow_raw() -> dict[str, Any] | None:
    raw = _read_json(FLOW_FILE)
    return raw if isinstance(raw, dict) else None


def _downsample_points(points: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """等间隔降采样（含首尾），保证返回点数 <= limit。"""
    n = len(points)
    if n <= limit or limit <= 1:
        return list(points)
    last = n - 1
    indices = sorted({int(round(i * last / (limit - 1))) for i in range(limit)})
    return [points[i] for i in indices if 0 <= i < n]


def _build_flow_summary(raw: Any) -> dict[str, Any]:
    """从 flow_mot17_02.json 提取标量指标 + <=100 点降采样趋势（不含完整 per_frame）。"""
    if not isinstance(raw, dict):
        return {
            "available": False,
            "error": "流量数据 flow_mot17_02.json 不存在或无法解析",
            "trend": [],
        }

    out: dict[str, Any] = {"available": True}
    for key in _FLOW_SCALAR_FIELDS:
        val = raw.get(key)
        if key in ("sequence", "source"):
            out[key] = str(val) if val is not None else ""
        elif key in _FLOW_INT_FIELDS:
            out[key] = _safe_int(val)
        else:
            out[key] = round(_safe_float(val), 4)

    raw_frames = raw.get("per_frame")
    per_frame = raw_frames if isinstance(raw_frames, list) else []
    fps = _safe_float(raw.get("fps"), 30.0)
    window = max(1, int(round(fps))) if fps > 0 else 30

    trend_all: list[dict[str, Any]] = []
    count_window: list[float] = []
    for idx, pt in enumerate(per_frame):
        if not isinstance(pt, dict):
            continue
        count = _safe_int(pt.get("count"))
        count_window.append(float(count))
        if len(count_window) > window:
            count_window.pop(0)

        rolling: float | None = None
        if "count_rolling_1s" in pt:
            cand = _safe_float(pt.get("count_rolling_1s"), float("nan"))
            if cand == cand and cand not in (float("inf"), float("-inf")):
                rolling = cand
        if rolling is None:
            rolling = sum(count_window) / len(count_window)

        trend_all.append(
            {
                "frame": _safe_int(pt.get("frame"), idx + 1),
                "time_sec": round(_safe_float(pt.get("time_sec")), 3),
                "count": count,
                "count_rolling_1s": round(rolling, 2),
                "entered": _safe_int(pt.get("entered")),
                "exited": _safe_int(pt.get("exited")),
                "mean_speed_px_sec": round(_safe_float(pt.get("mean_speed_px_sec")), 2),
                "mean_speed_px_frame": round(_safe_float(pt.get("mean_speed_px_frame")), 3),
                "density_person_per_mpx": round(
                    _safe_float(pt.get("density_person_per_mpx")), 2
                ),
            }
        )

    trend = _downsample_points(trend_all, FLOW_TREND_MAX_POINTS)
    out["trend"] = trend
    out["trend_points"] = len(trend)
    out["total_frames"] = len(trend_all)
    out["rolling_window_frames"] = window
    return out


def _load_error_analysis() -> dict[str, Any]:
    raw = _read_json(ERROR_ANALYSIS_FILE)
    if isinstance(raw, dict):
        out = dict(raw)
        out["available"] = True
        return out
    return {"available": False}


# ---------------------------------------------------------------------------
# 外部未见样本评估 / 稳定性评估（新数据，缺失时优雅降级）
# ---------------------------------------------------------------------------
def _load_external_eval() -> dict[str, Any]:
    raw = _read_json(EXTERNAL_EVAL_FILE)
    if isinstance(raw, dict):
        out = dict(raw)
        out["available"] = True
        return out
    return {
        "available": False,
        "error": "外部样本评估数据 external_eval.json 尚未生成或无法解析",
    }


def _load_stability() -> dict[str, Any]:
    raw = _read_json(STABILITY_FILE)
    if isinstance(raw, dict):
        out = dict(raw)
        out["available"] = True
        return out
    return {
        "available": False,
        "error": "稳定性评估数据 stability.json 尚未生成或无法解析",
    }


def _trim_points(points: list[Any], limit: int) -> list[Any]:
    """等间隔降采样（含首尾），保证返回点数 <= limit。"""
    n = len(points)
    if n <= limit or limit <= 1:
        return list(points)
    last = n - 1
    indices = sorted({int(round(i * last / (limit - 1))) for i in range(limit)})
    return [points[i] for i in indices if 0 <= i < n]


def _summarize_external(payload: Any) -> dict[str, Any]:
    """overview.external 摘要：external_eval.json 体积很小，原样返回并补 available。"""
    if not isinstance(payload, dict):
        return {"available": False}
    out = dict(payload)
    out["available"] = payload.get("available", True) is not False
    return out


def _summarize_stability(payload: Any, sweep_limit: int = 40) -> dict[str, Any]:
    """overview.stability 摘要：保留 bootstrap / seed_runs，threshold_sweep 每模型裁剪到 <=40 点。"""
    if not isinstance(payload, dict):
        return {"available": False}
    out: dict[str, Any] = {
        "available": payload.get("available", True) is not False,
        "generated_at": payload.get("generated_at"),
        "note": payload.get("note"),
    }
    bootstrap = payload.get("bootstrap")
    if isinstance(bootstrap, dict):
        out["bootstrap"] = bootstrap
    seed_runs = payload.get("seed_runs")
    if seed_runs is not None:
        out["seed_runs"] = seed_runs
    sweep = payload.get("threshold_sweep")
    if isinstance(sweep, dict):
        out["threshold_sweep"] = {
            str(k): (_trim_points(v, sweep_limit) if isinstance(v, list) else v)
            for k, v in sweep.items()
        }
    elif isinstance(sweep, list):
        out["threshold_sweep"] = _trim_points(sweep, sweep_limit)
    elif sweep is not None:
        out["threshold_sweep"] = sweep
    # 保留其它可能的标量/小对象元信息（如 protocol），避免摘要丢失
    protocol = payload.get("protocol")
    if isinstance(protocol, dict):
        out["protocol"] = protocol
    for k, v in payload.items():
        if k in out or k in ("available",):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
    return out


def _aggregate_types_from_overview(rows: list[dict[str, Any]]) -> dict[str, int]:
    """widerperson_full_split.types 缺失时的降级：从 pedestrian_types 汇总 WiderPerson。"""
    acc: dict[str, int] = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        if str(r.get("dataset", "")).lower() in ("widerperson", "wider_person", "wp"):
            cat = str(r.get("category") or "unknown")
            acc[cat] = acc.get(cat, 0) + _safe_int(r.get("count"))
    return acc


def build_overview() -> dict[str, Any]:
    """聚合 overview JSON；任何输入文件缺失/损坏均返回合法默认值。"""
    summary = _read_json(STATS_DIR / "summary.json")
    if not isinstance(summary, dict):
        summary = {}

    models, protocol, comp_generated = _load_comparison_data()

    # ---- datasets / overview ----
    raw_overview = summary.get("overview")
    datasets: list[dict[str, Any]] = []
    if isinstance(raw_overview, list):
        for r in raw_overview:
            if not isinstance(r, dict):
                continue
            datasets.append(
                {
                    "dataset": str(r.get("dataset") or "unknown"),
                    "images": _safe_int(r.get("images")),
                    "pedestrians": _safe_int(r.get("pedestrians")),
                    "avg_per_image": round(_safe_float(r.get("avg_per_image")), 2),
                    "max_per_image": _safe_int(r.get("max_per_image")),
                    "single_images": _safe_int(r.get("single_images")),
                    "few_images": _safe_int(r.get("few_images")),
                    "crowd_images": _safe_int(r.get("crowd_images")),
                    "occluded_boxes": _safe_int(r.get("occluded_boxes")),
                }
            )

    raw_totals = summary.get("totals")
    if not isinstance(raw_totals, dict):
        raw_totals = {}
    if datasets:
        default_images = sum(d["images"] for d in datasets)
        default_peds = sum(d["pedestrians"] for d in datasets)
        default_ds = len(datasets)
        default_avg = round(default_peds / max(default_images, 1), 2)
    else:
        default_images = default_peds = default_ds = 0
        default_avg = 0.0
    totals = {
        "datasets": _safe_int(raw_totals.get("datasets"), default_ds),
        "images": _safe_int(raw_totals.get("images"), default_images),
        "pedestrians": _safe_int(raw_totals.get("pedestrians"), default_peds),
        "avg_per_image": round(
            _safe_float(raw_totals.get("avg_per_image"), default_avg), 2
        ),
    }

    # ---- pedestrian_types ----
    pedestrian_types: list[dict[str, Any]] = []
    raw_types = summary.get("pedestrian_types")
    if isinstance(raw_types, list):
        for r in raw_types:
            if not isinstance(r, dict):
                continue
            pedestrian_types.append(
                {
                    "dataset": str(r.get("dataset") or "unknown"),
                    "category": str(r.get("category") or "unknown"),
                    "count": _safe_int(r.get("count")),
                }
            )

    # ---- widerperson_types ----
    wp_full = summary.get("widerperson_full_split")
    wp_types_raw = wp_full.get("types") if isinstance(wp_full, dict) else None
    widerperson_types: dict[str, int] = {}
    if isinstance(wp_types_raw, dict):
        for k, v in wp_types_raw.items():
            widerperson_types[str(k)] = _safe_int(v)
    if not widerperson_types:
        widerperson_types = _aggregate_types_from_overview(pedestrian_types)

    # ---- scale_distribution ----
    scale_distribution: list[dict[str, Any]] = []
    raw_scale = summary.get("scale_distribution")
    if isinstance(raw_scale, list):
        ds_totals: dict[str, int] = {}
        for r in raw_scale:
            if isinstance(r, dict):
                ds = str(r.get("dataset") or "unknown")
                ds_totals[ds] = ds_totals.get(ds, 0) + _safe_int(r.get("count"))
        for r in raw_scale:
            if not isinstance(r, dict):
                continue
            ds = str(r.get("dataset") or "unknown")
            cnt = _safe_int(r.get("count"))
            ratio = _safe_float(r.get("ratio"))
            if ratio <= 0 and ds_totals.get(ds, 0) > 0 and cnt > 0:
                ratio = cnt / ds_totals[ds]
            scale_distribution.append(
                {
                    "dataset": ds,
                    "scale": str(r.get("scale") or "unknown"),
                    "count": cnt,
                    "ratio": round(ratio, 4),
                }
            )

    # ---- density_distribution ----
    density_distribution: list[dict[str, Any]] = []
    raw_density = summary.get("density_distribution")
    if isinstance(raw_density, list):
        ds_totals = {}
        for r in raw_density:
            if isinstance(r, dict):
                ds = str(r.get("dataset") or "unknown")
                ds_totals[ds] = ds_totals.get(ds, 0) + _safe_int(r.get("images"))
        for r in raw_density:
            if not isinstance(r, dict):
                continue
            ds = str(r.get("dataset") or "unknown")
            imgs = _safe_int(r.get("images"))
            ratio = _safe_float(r.get("ratio"))
            if ratio <= 0 and ds_totals.get(ds, 0) > 0 and imgs > 0:
                ratio = imgs / ds_totals[ds]
            density_distribution.append(
                {
                    "dataset": ds,
                    "density": str(r.get("density") or "unknown"),
                    "images": imgs,
                    "ratio": round(ratio, 4),
                }
            )

    cleaning = summary.get("cleaning") if isinstance(summary.get("cleaning"), dict) else {}
    splits = summary.get("splits") if isinstance(summary.get("splits"), dict) else {}
    definitions = summary.get("definitions") if isinstance(summary.get("definitions"), dict) else {}

    # 评测协议测试集数量缺失时，用 summary.splits.test.total 兜底
    if not protocol.get("test_images"):
        test_split = splits.get("test") if isinstance(splits.get("test"), dict) else {}
        protocol["test_images"] = _safe_int(test_split.get("total"), 0)

    # ---- available models ----
    device = _detect_device()
    try:
        avail_meta = get_available_models(MODELS_DIR)
    except Exception as exc:  # 极端情况下也不崩
        logger.warning("[system] get_available_models 失败: %s", exc)
        avail_meta = []
    avail_meta = [dict(m) for m in avail_meta if isinstance(m, dict)]
    for meta_item in avail_meta:
        key = str(meta_item.get("key") or "")
        meta_item["device"] = _model_device(key, device) if key else device
    available_models = [m.get("key") for m in avail_meta if m.get("key")]
    if not available_models:
        available_models = [DEFAULT_MODEL]

    # ---- figures / samples ----
    samples = _list_samples()
    figures = _list_figures()

    # ---- flow (标量指标 + <=100 点降采样趋势) / error_analysis ----
    flow_summary = _build_flow_summary(_load_flow_raw())
    error_analysis = _load_error_analysis()

    # ---- external / stability (新数据，缺失时 available=false) ----
    external_payload = _load_external_eval()
    stability_payload = _load_stability()

    # ---- generated_at：取 summary / comparison / external / stability 中较新的时间 ----
    summary_gen = summary.get("generated_at") if isinstance(summary.get("generated_at"), str) else None
    gen_candidates: list[tuple[str, datetime]] = []
    for raw_gen in (
        summary_gen,
        comp_generated,
        external_payload.get("generated_at"),
        stability_payload.get("generated_at"),
    ):
        if not isinstance(raw_gen, str) or not raw_gen.strip():
            continue
        try:
            gen_candidates.append((raw_gen, datetime.strptime(raw_gen, "%Y-%m-%d %H:%M:%S")))
        except ValueError:
            continue
    if gen_candidates:
        generated_at = max(gen_candidates, key=lambda item: item[1])[0]
    else:
        fallback_gen = summary_gen or comp_generated
        generated_at = fallback_gen if fallback_gen else time.strftime("%Y-%m-%d %H:%M:%S")

    overview: dict[str, Any] = {
        "title": APP_TITLE,
        "version": VERSION,
        "generated_at": generated_at,
        "data_ready": bool(summary),
        "models_ready": bool(models),
        "device": device,
        "totals": totals,
        "datasets": datasets,
        "pedestrian_types": pedestrian_types,
        "widerperson_types": widerperson_types,
        "scale_distribution": scale_distribution,
        "density_distribution": density_distribution,
        "cleaning": cleaning,
        "splits": splits,
        "definitions": definitions,
        "models": models,
        "eval_protocol": protocol,
        "figures": figures,
        "samples": samples,
        "available_models": available_models,
        "available_models_meta": avail_meta,
        "flow": flow_summary,
        "error_analysis": error_analysis,
        "external": _summarize_external(external_payload),
        "stability": _summarize_stability(stability_payload),
    }
    return overview


# ---------------------------------------------------------------------------
# 检测器缓存
# ---------------------------------------------------------------------------
def get_detector(model_key: str, run: str = "baseline") -> Detector:
    """懒加载并缓存 Detector 实例（线程安全）。"""
    key = _validate_model_key(model_key)
    if run not in ("lab", "baseline"):
        raise ValueError("未知实验版本")
    if key == "hog_svm":
        run = "baseline"
    cache_key = key if run == "baseline" else "lab/" + key
    with _DETECTOR_LOCK:
        det = _DETECTORS.get(cache_key)
        if det is not None:
            return det
        try:
            det = Detector(key, MODELS_DIR, run=run)
        except Exception as exc:
            _DETECTOR_ERRORS[cache_key] = str(exc)
            raise
        _DETECTORS[cache_key] = det
        _DETECTOR_ERRORS.pop(cache_key, None)
        return det


# ---------------------------------------------------------------------------
# 绘制工具
# ---------------------------------------------------------------------------
COLOR_CYAN = (214, 230, 46)   # BGR(#2ee6d6)
COLOR_AMBER = (71, 181, 255)  # BGR(#ffb547)
COLOR_ROSE = (122, 92, 255)   # BGR(#ff5c7a)
COLOR_WHITE = (240, 246, 250)
COLOR_DARK_BG = (18, 14, 7)


def _box_color(score: float) -> tuple[int, int, int]:
    if score >= 0.6:
        return COLOR_CYAN
    if score >= 0.4:
        return COLOR_AMBER
    return COLOR_ROSE


def _header_text(
    fps: float,
    count: int,
    model_key: str,
    inference_ms: float,
    conf: float = DEFAULT_CONF,
) -> str:
    return (
        f"FPS: {fps:.1f} | Persons: {count} | {model_key} | "
        f"conf {float(conf):.2f} | Inference {inference_ms:.1f} ms"
    )


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    header: str | None = None,
) -> np.ndarray:
    """在图像副本上绘制检测框、标签与顶部状态条。"""
    img = image_bgr.copy()
    h, w = img.shape[:2]
    thickness = max(2, int(round(min(h, w) / 360.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.9, min(h, w) / 900.0))

    for det in detections:
        try:
            x1, y1, x2, y2 = [int(round(float(v))) for v in det.get("bbox", [0, 0, 0, 0])]
            score = float(det.get("score", 0.0))
            label = str(det.get("label", "person"))
        except Exception:
            continue
        x1 = min(max(x1, 0), w - 1)
        y1 = min(max(y1, 0), h - 1)
        x2 = min(max(x2, x1 + 1), w - 1)
        y2 = min(max(y2, y1 + 1), h - 1)
        color = _box_color(score)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

        text = f"{label} {score:.2f}"
        ts = max(0.35, font_scale * 0.85)
        (tw, th), baseline = cv2.getTextSize(text, font, ts, max(1, thickness - 1))
        tag_w = tw + 10
        tag_h = th + baseline + 8
        ty1 = y1 - tag_h
        if ty1 < 0:
            ty1 = min(y1 + 2, max(0, h - tag_h - 1))
        tx2 = min(x1 + tag_w, w - 1)
        tx1 = max(0, tx2 - tag_w)
        cv2.rectangle(img, (tx1, ty1), (tx2, ty1 + tag_h), color, -1, lineType=cv2.LINE_AA)
        text_color = (10, 22, 30) if color == COLOR_CYAN else (18, 14, 7)
        cv2.putText(
            img,
            text,
            (tx1 + 5, ty1 + th + 4),
            font,
            ts,
            text_color,
            max(1, thickness - 1),
            lineType=cv2.LINE_AA,
        )

    if header:
        hf = max(0.42, min(0.68, w / 1500.0))
        pad_x, pad_y = 12, 8
        # 根据图像宽度自适应缩放顶部状态条，避免长文本（含 conf）在小图上被裁切
        (tw, th), baseline = cv2.getTextSize(header, font, hf, 1)
        while tw + pad_x * 2 + 8 > w and hf > 0.3:
            hf = round(max(0.3, hf - 0.04), 3)
            (tw, th), baseline = cv2.getTextSize(header, font, hf, 1)
        box_w = min(tw + pad_x * 2 + 8, w)
        box_h = th + baseline + pad_y * 2
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (box_w, box_h), (8, 15, 24), -1)
        cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
        cv2.rectangle(img, (0, 0), (3, box_h), COLOR_CYAN, -1)
        cv2.putText(
            img,
            header,
            (pad_x, pad_y + th),
            font,
            hf,
            COLOR_WHITE,
            1,
            lineType=cv2.LINE_AA,
        )
    return img


def _encode_jpeg(image_bgr: np.ndarray, quality: int = 84) -> bytes:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return buf.tobytes()


# ---------------------------------------------------------------------------
# 实时流状态辅助
# ---------------------------------------------------------------------------
def _state_snapshot() -> dict[str, Any]:
    with _STATE_LOCK:
        return {
            "generation": _STREAM["gen"],
            "crossings": _LIVE_STATE.get("crossings"),
            "pass_number": _LIVE_STATE.get("pass_number", 1),
            "running": bool(_LIVE_STATE.get("running", False)),
            "model": _LIVE_STATE.get("model"),
            "source": _LIVE_STATE.get("source"),
            "conf": round(_safe_float(_LIVE_STATE.get("conf"), DEFAULT_CONF), 4),
            "fps": round(_safe_float(_LIVE_STATE.get("fps")), 1),
            "count": _safe_int(_LIVE_STATE.get("count")),
            "inference_ms": round(_safe_float(_LIVE_STATE.get("inference_ms")), 1),
            "frames": _safe_int(_LIVE_STATE.get("frames")),
            "ts": _safe_float(_LIVE_STATE.get("ts"), time.time()),
            "error": _LIVE_STATE.get("error"),
        }


def _update_live(gen: int, **fields: Any) -> None:
    with _STATE_LOCK:
        if _STREAM.get("gen") != gen:
            return
        _LIVE_STATE.update(fields)


def _mark_stream_error(gen: int, message: str) -> None:
    with _STATE_LOCK:
        if _STREAM.get("gen") != gen:
            return
        _LIVE_STATE["running"] = False
        _LIVE_STATE["fps"] = 0.0
        _LIVE_STATE["error"] = message
        _LIVE_STATE["ts"] = time.time()


def _stop_previous_stream(wait_sec: float = 2.0) -> None:
    """通知旧流停止并短暂等待其释放资源（摄像头/视频句柄）。"""
    with _STATE_LOCK:
        ev = _STREAM.get("stop_event")
        done = _STREAM.get("done_event")
    if ev is not None:
        ev.set()
    if done is not None:
        done.wait(timeout=wait_sec)


def _begin_stream(
    model_key: str, source: str, conf: float = DEFAULT_CONF
) -> tuple[int, threading.Event, threading.Event]:
    """开启新一代流，使旧流失效（同一时刻只允许一个流）。"""
    with _STATE_LOCK:
        old_stop = _STREAM.get("stop_event")
        if old_stop is not None:
            old_stop.set()
        gen = _safe_int(_STREAM.get("gen"), 0) + 1
        stop_event = threading.Event()
        done_event = threading.Event()
        _STREAM.update(
            {
                "gen": gen,
                "stop_event": stop_event,
                "done_event": done_event,
                "source": source,
                "model": model_key,
                "conf": conf,
            }
        )
        _LIVE_STATE.update(
            {
                "running": True,
                "crossings": None,
                "pass_number": 1,
                "model": model_key,
                "source": source,
                "conf": conf,
                "fps": 0.0,
                "count": 0,
                "inference_ms": 0.0,
                "frames": 0,
                "ts": time.time(),
                "error": None,
            }
        )
        return gen, stop_event, done_event


# ---------------------------------------------------------------------------
# MJPEG 生成器
# ---------------------------------------------------------------------------
def _mjpeg_part(jpeg: bytes) -> bytes:
    return (
        b"--" + MJPEG_BOUNDARY.encode("ascii") + b"\r\n"
        b"Content-Type: image/jpeg\r\n"
        b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
        + jpeg
        + b"\r\n"
    )


def _mjpeg_generator(
    gen: int,
    detector: Detector,
    model_key: str,
    source: str,
    cap: cv2.VideoCapture | None,
    pending_frame: np.ndarray | None,
    static_bgr: np.ndarray | None,
    stop_event: threading.Event,
    done_event: threading.Event,
    stream_state: dict[str, bool] | None = None,
    conf: float = DEFAULT_CONF,
    line: float | None = None,
) -> Iterator[bytes]:
    """逐帧检测并输出 multipart JPEG；退出时释放资源并复位状态。"""
    frames = 0
    fps_smooth = 0.0
    last_ts = time.perf_counter()
    static_jpeg: bytes | None = None
    counter = LineCounter(line) if line is not None else None
    pass_number = 1
    state_ref = stream_state if stream_state is not None else {}
    try:
        while not stop_event.is_set():
            # 每帧只读取一次，检测、画面叠字和状态使用同一阈值。
            with _STATE_LOCK:
                if gen != _STREAM["gen"]:
                    break
                if conf != _STREAM["conf"]:
                    conf = _STREAM["conf"]
                    static_jpeg = None
            r0 = time.perf_counter()
            if source == "upload":
                if static_bgr is None:
                    raise RuntimeError("上传源图片不可用")
                if static_jpeg is None:
                    dets, ms = detector.detect(static_bgr, conf=conf)
                    frames += 1
                    fps_val = 1000.0 / ms if ms > 0 else 0.0
                    header = _header_text(fps_val, len(dets), model_key, ms, conf)
                    annotated = draw_detections(static_bgr, dets, header=header)
                    static_jpeg = _encode_jpeg(annotated, quality=85)
                    _update_live(
                        gen,
                        running=True,
                        model=model_key,
                        source=source,
                        conf=conf,
                        fps=round(fps_val, 1),
                        count=len(dets),
                        inference_ms=ms,
                        frames=frames,
                        ts=time.time(),
                        error=None,
                    )
                yield _mjpeg_part(static_jpeg)
                stop_event.wait(0.25)
                continue

            # ---- video / camera ----
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
            else:
                ok, frame = cap.read() if cap is not None else (False, None)
                if not ok or frame is None:
                    if source == "video" and cap is not None:
                        try:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        except Exception:
                            pass
                        ok, frame = cap.read()
                        pass_number += 1
                        if counter:
                            counter = LineCounter(line)
                    elif source == "clip":
                        break
                    if not ok or frame is None:
                        raise RuntimeError("视频/摄像头画面读取失败")
            if stop_event.is_set():
                break

            dets, ms = detector.detect(frame, conf=conf)
            frames += 1
            now = time.perf_counter()
            dt = max(now - last_ts, 1e-6)
            last_ts = now
            inst_fps = 1.0 / dt
            if fps_smooth <= 0:
                fps_smooth = min(inst_fps, 1000.0 / max(ms, 1e-3))
            else:
                fps_smooth = 0.8 * fps_smooth + 0.2 * min(inst_fps, 1000.0 / max(ms, 1e-3))
            header = _header_text(fps_smooth, len(dets), model_key, ms, conf)
            if counter:
                dets = counter.update(dets, frame.shape[1])
            annotated = draw_detections(frame, dets, header=header)
            if counter:
                x = round(counter.ratio * frame.shape[1])
                cv2.line(annotated, (x, 0), (x, frame.shape[0]), (255, 230, 80), 2, cv2.LINE_AA)
            jpeg = _encode_jpeg(annotated, quality=82)
            _update_live(
                gen,
                running=True,
                model=model_key,
                source=source,
                conf=conf,
                fps=round(fps_smooth, 1),
                crossings={"left": counter.left, "right": counter.right} if counter else None,
                pass_number=pass_number,
                count=len(dets),
                inference_ms=ms,
                frames=frames,
                ts=time.time(),
                error=None,
            )
            yield _mjpeg_part(jpeg)

            # 限制最高帧率，避免无检测场景下空转
            target = 1.0 / STREAM_MAX_FPS
            spent = time.perf_counter() - r0
            if spent < target:
                stop_event.wait(target - spent)
    except GeneratorExit:
        raise
    except Exception as exc:  # 流中异常：记录状态后结束
        logger.exception("[live] 流处理异常: %s", exc)
        _mark_stream_error(gen, str(exc))
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        with _STATE_LOCK:
            if _STREAM.get("gen") == gen:
                _LIVE_STATE["running"] = False
                _LIVE_STATE["fps"] = 0.0
                _LIVE_STATE["ts"] = time.time()
        state_ref["closed"] = True
        done_event.set()


# ---------------------------------------------------------------------------
# 路由：页面与静态资源
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("lab.html", version=VERSION)


@app.get("/classic")
def classic():
    curves = {}
    for seed, tag in ((42, "lab_yolo640"), (123, "lab_yolo640_seed123"), (2026, "lab_yolo640_seed2026")):
        data = _read_json(METRICS_DIR / f"{tag}.json")
        if isinstance(data, dict) and isinstance(data.get("curves"), dict):
            curves[str(seed)] = data["curves"]
    return render_template("index.html", version=VERSION, title=APP_TITLE, curves=curves)


@app.get("/figures/<path:filename>")
def figures_file(filename: str):
    return send_from_directory(str(FIGURES_DIR), filename, max_age=600)


@app.get("/samples/<path:filename>")
def samples_file(filename: str):
    return send_from_directory(str(SAMPLES_DIR), filename, max_age=600)


# ---------------------------------------------------------------------------
# 路由：统计 API
# ---------------------------------------------------------------------------
@app.get("/api/health")
def api_health():
    device = _detect_device()
    try:
        metas = get_available_models(MODELS_DIR)
    except Exception as exc:
        logger.warning("[system] health 获取可用模型失败: %s", exc)
        metas = []
    model_devices: dict[str, str] = {}
    available: list[str] = []
    for meta_item in metas:
        if not isinstance(meta_item, dict):
            continue
        key = str(meta_item.get("key") or "")
        if not key:
            continue
        available.append(key)
        model_devices[key] = _model_device(key, device)
    return jsonify(
        {
            "ok": True,
            "version": VERSION,
            "time": time.time(),
            "device": device,
            "available_models": available,
            "model_devices": model_devices,
        }
    )


@app.get("/api/overview")
def api_overview():
    try:
        data = build_overview()
    except Exception as exc:  # 兜底：即使异常也返回可渲染结构
        logger.exception("[api] overview 构建失败: %s", exc)
        data = {
            "title": APP_TITLE,
            "version": VERSION,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "data_ready": False,
            "models_ready": False,
            "device": _detect_device(),
            "totals": {"datasets": 0, "images": 0, "pedestrians": 0, "avg_per_image": 0.0},
            "datasets": [],
            "pedestrian_types": [],
            "widerperson_types": {},
            "scale_distribution": [],
            "density_distribution": [],
            "cleaning": {},
            "splits": {},
            "definitions": {},
            "models": [],
            "eval_protocol": {
                "iou_threshold": 0.5,
                "conf_threshold": 0.25,
                "test_images": 0,
                "max_dets": 100,
            },
            "figures": [],
            "samples": {"images": [], "videos": []},
            "available_models": [DEFAULT_MODEL],
            "available_models_meta": [],
            "flow": {
                "available": False,
                "error": "概览构建失败，流量数据不可用",
                "trend": [],
            },
            "error_analysis": {"available": False},
            "external": {"available": False},
            "stability": {"available": False},
        }
    return jsonify(data)


@app.get("/api/external")
def api_external():
    """返回 external_eval.json；缺失/损坏时返回 200 + {"available": false}。"""
    return jsonify(_load_external_eval())


@app.get("/api/stability")
def api_stability():
    """返回 stability.json；缺失/损坏时返回 200 + {"available": false}。"""
    return jsonify(_load_stability())


@app.get("/api/flow")
def api_flow():
    """返回 flow_mot17_02.json 完整内容；缺失/损坏时返回 available=false，不抛 500。"""
    raw = _load_flow_raw()
    if raw is None:
        return jsonify(
            {
                "available": False,
                "error": "流量数据 flow_mot17_02.json 不存在或无法解析",
                "per_frame": [],
            }
        )
    payload = dict(raw)
    payload["available"] = True
    if not isinstance(payload.get("per_frame"), list):
        payload["per_frame"] = []
    return jsonify(payload)


@app.get("/api/dataset_comparison")
def api_dataset_comparison():
    ov = build_overview()
    keys = (
        "generated_at",
        "totals",
        "datasets",
        "pedestrian_types",
        "widerperson_types",
        "scale_distribution",
        "density_distribution",
        "cleaning",
        "splits",
        "definitions",
    )
    return jsonify({k: ov.get(k) for k in keys})


@app.get("/api/models")
def api_models():
    ov = build_overview()
    return jsonify(
        {
            "generated_at": ov.get("generated_at"),
            "eval_protocol": ov.get("eval_protocol"),
            "models": ov.get("models"),
            "available_models": ov.get("available_models"),
            "available_models_meta": ov.get("available_models_meta"),
            "device": ov.get("device"),
        }
    )


# ---------------------------------------------------------------------------
# 路由：单图检测
# ---------------------------------------------------------------------------
@app.post("/api/detect")
def api_detect():
    try:
        model_key = _validate_model_key(request.form.get("model") or request.args.get("model"))
    except ValueError as exc:
        return _error(str(exc), 400)

    raw_conf = request.form.get("conf")
    if raw_conf is None:
        raw_conf = request.args.get("conf")
    conf = _parse_conf(raw_conf)

    file = request.files.get("file")
    if file is None or not (file.filename or "").strip():
        return _error("缺少上传文件字段 file（multipart/form-data）", 400)

    try:
        # MAX_CONTENT_LENGTH 已在解析表单时限制 16MB；此处再兜底检查实际长度
        raw = file.read(MAX_UPLOAD_BYTES + 1)
    except Exception as exc:
        return _error(f"读取上传文件失败: {exc}", 400)
    if not raw:
        return _error("上传文件为空", 400)
    if len(raw) > MAX_UPLOAD_BYTES:
        return _error("上传图片超过 16MB 限制", 413)

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return _error("无法解析图片，请上传有效的 JPG/PNG/BMP/WEBP 图像", 400)

    try:
        detector = get_detector(model_key)
    except ValueError as exc:
        return _error(str(exc), 400)
    except FileNotFoundError as exc:
        return _error(str(exc), 503, model=model_key)
    except Exception as exc:
        return _error(f"模型 '{model_key}' 加载失败: {exc}", 503, model=model_key)

    try:
        dets, ms = detector.detect(img, conf=conf)
        h, w = img.shape[:2]
        fps_val = 1000.0 / ms if ms > 0 else 0.0
        header = _header_text(fps_val, len(dets), model_key, ms, conf)
        annotated = draw_detections(img, dets, header=header)
        jpeg = _encode_jpeg(annotated, quality=88)
    except Exception as exc:
        logger.exception("[api] detect 失败: %s", exc)
        return _error(f"检测失败: {exc}", 500, model=model_key)

    with _STATE_LOCK:
        # 同时保留原始上传字节（供 source=upload 流重新推理）与带框 JPEG（备用）
        _LAST_UPLOAD.update(
            {"raw": raw, "jpeg": jpeg, "filename": file.filename, "ts": time.time()}
        )

    image_b64 = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    return jsonify(
        {
            "ok": True,
            "model": model_key,
            "model_name": detector.label,
            "using_fallback": detector.using_fallback,
            "conf": conf,
            "inference_ms": ms,
            "count": len(dets),
            "width": int(w),
            "height": int(h),
            "detections": dets,
            "image_base64": image_b64,
        }
    )


# ---------------------------------------------------------------------------
# 路由：实时流
# ---------------------------------------------------------------------------
@app.get("/api/live/status")
def api_live_status():
    return jsonify(_state_snapshot())


@app.post("/api/live/conf")
def api_live_conf():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or type(payload.get("generation")) is not int:
        return _error("请指定当前流的 generation", 400)
    conf = _parse_conf(payload.get("conf"), default=-1.0)
    if conf < CONF_MIN:
        return _error("置信度须在 0.05 至 0.95 之间", 400)
    with _STATE_LOCK:
        if payload["generation"] != _STREAM["gen"] or not _LIVE_STATE["running"]:
            return _error("检测流已停止或已切换", 409)
        # status.conf 保留最近一帧的实际值，推理完成后再更新。
        _STREAM["conf"] = conf
    return jsonify(ok=True, conf=conf)


@app.post("/api/live/stop")
def api_live_stop():
    generation = request.args.get("generation")
    with _STATE_LOCK:
        if generation is not None and generation != str(_STREAM["gen"]):
            return _error("检测流已切换", 409)
        ev = _STREAM.get("stop_event")
        done = _STREAM.get("done_event")
        was_running = bool(_LIVE_STATE.get("running", False))
        # 使旧生成器失效，防止其 finally 覆盖后续状态
        _STREAM["gen"] = _safe_int(_STREAM.get("gen"), 0) + 1
        _LIVE_STATE.update(
            {
                "running": False,
                "fps": 0.0,
                "frames": 0,
                "count": 0,
                "inference_ms": 0.0,
                "error": None,
                "ts": time.time(),
            }
        )
    if ev is not None:
        ev.set()
    if done is not None:
        done.wait(timeout=1.5)
    return jsonify({"ok": True, "stopped": was_running, "running": False})


def _prepare_stream_source(source: str, video_arg: str | None):
    """打开视频/摄像头或准备上传静态图；失败抛 ValueError/FileNotFoundError/RuntimeError。"""
    if source == "video":
        name = Path(video_arg).name if video_arg else ""
        if not name:
            default_path = SAMPLES_DIR / "demo_pedestrians.mp4"
            if default_path.is_file():
                vpath = default_path
            else:
                videos = _list_samples()["videos"]
                if not videos:
                    raise FileNotFoundError("data/samples 下暂无示例视频，请先生成或上传图片检测")
                vpath = SAMPLES_DIR / videos[0]
        else:
            vpath = SAMPLES_DIR / name
        if vpath.suffix.lower() not in VIDEO_EXTS:
            raise ValueError(f"不支持的视频格式: {vpath.name}")
        if not vpath.is_file():
            raise FileNotFoundError(f"示例视频不存在: {vpath.name}")
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"无法打开视频文件: {vpath.name}")
        ok, first = cap.read()
        if not ok or first is None:
            cap.release()
            raise RuntimeError(f"视频无法解码: {vpath.name}")
        return cap, first, None

    if source == "camera":
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("摄像头不可用：未检测到可打开的摄像头设备 (index 0)")
        first = None
        for _ in range(3):
            ok, frame = cap.read()
            if ok and frame is not None:
                first = frame
                break
            time.sleep(0.15)
        if first is None:
            cap.release()
            raise RuntimeError("摄像头已打开但无法读取画面")
        return cap, first, None

    # source == "upload": 最近一次 /api/detect 上传的图片，或指定/首个样本图片
    name = Path(video_arg).name if video_arg else ""
    if name:
        spath = SAMPLES_DIR / name
        if spath.is_file() and spath.suffix.lower() in IMAGE_EXTS:
            img = cv2.imread(str(spath))
            if img is not None:
                return None, None, img
    with _STATE_LOCK:
        raw = _LAST_UPLOAD.get("raw")
        jpeg = _LAST_UPLOAD.get("jpeg")
    # 优先使用最近一次上传的原始图片字节，避免把已经画框的结果图二次输入
    for blob in (raw, jpeg):
        if not blob:
            continue
        try:
            arr = np.frombuffer(blob, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is not None:
            return None, None, img
    images = _list_samples()["images"]
    if images:
        img = cv2.imread(str(SAMPLES_DIR / images[0]))
        if img is not None:
            return None, None, img
    raise FileNotFoundError("暂无上传图片或示例图片，请先通过 /api/detect 上传图片")


@app.post("/api/live/clip")
def upload_clip():
    request.max_content_length = MAX_BYTES + 1024 * 1024
    file = request.files.get("file")
    if not file:
        return _error("缺少视频文件", 400)
    try:
        return jsonify(token=store_clip(file))
    except (ValueError, cv2.error) as exc:
        return _error(str(exc) if isinstance(exc, ValueError) else "视频无法解码", 400)


@app.get("/api/live/stream")
def api_live_stream():
    raw_model = request.args.get("model") or DEFAULT_MODEL
    try:
        model_key = _validate_model_key(raw_model)
    except ValueError as exc:
        return _error(str(exc), 400)
    source = (request.args.get("source") or "video").strip().lower()
    if source not in ("video", "upload", "camera", "clip"):
        return _error("source 仅支持 video / upload / camera / clip", 400)
    line = None
    if "line" in request.args:
        line = _safe_float(request.args["line"], -1)
        if not 0.1 <= line <= 0.9:
            return _error("计数线位置须在 0.10–0.90 之间", 400)
    video_arg = request.args.get("video")
    conf = _parse_conf(request.args.get("conf"))

    # 1) 加载（或复用缓存）检测器
    try:
        detector = get_detector(model_key, request.args.get("run", "baseline"))
    except ValueError as exc:
        return _error(str(exc), 400)
    except FileNotFoundError as exc:
        return _error(str(exc), 503, model=model_key)
    except Exception as exc:
        return _error(f"模型 '{model_key}' 加载失败: {exc}", 503, model=model_key)

    # 2) 停止旧流并释放资源（新流替换旧流）
    _stop_previous_stream(wait_sec=2.0)

    # 3) 开启新一代流
    gen, stop_event, done_event = _begin_stream(model_key, source, conf)

    # 4) 准备画面源
    cap = None
    pending_frame = None
    static_bgr = None
    try:
        if source == "clip":
            cap = Clip(request.args.get("token"))
        elif source in ("video", "camera"):
            cap, pending_frame, _ = _prepare_stream_source(source, video_arg)
        else:
            _, _, static_bgr = _prepare_stream_source("upload", video_arg)
    except ValueError as exc:
        _mark_stream_error(gen, str(exc))
        done_event.set()
        return _error(str(exc), 400, model=model_key, source=source)
    except FileNotFoundError as exc:
        _mark_stream_error(gen, str(exc))
        done_event.set()
        return _error(str(exc), 404, model=model_key, source=source)
    except Exception as exc:
        _mark_stream_error(gen, str(exc))
        done_event.set()
        return _error(str(exc), 503, model=model_key, source=source)

    stream_state: dict[str, bool] = {"closed": False}
    gen_iter = _mjpeg_generator(
        gen=gen,
        detector=detector,
        model_key=model_key,
        source=source,
        cap=cap,
        pending_frame=pending_frame,
        static_bgr=static_bgr,
        stop_event=stop_event,
        done_event=done_event,
        stream_state=stream_state,
        line=line,
        conf=conf,
    )

    def _finalize_stream() -> None:
        """即使客户端在生成器启动前就断开，也释放视频/摄像头并复位状态。"""
        nonlocal cap
        if stream_state.get("closed"):
            return
        stream_state["closed"] = True
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
            cap = None
        with _STATE_LOCK:
            if _STREAM.get("gen") == gen:
                _LIVE_STATE["running"] = False
                _LIVE_STATE["fps"] = 0.0
                _LIVE_STATE["ts"] = time.time()
        done_event.set()

    resp = Response(gen_iter, mimetype=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}")
    resp.call_on_close(_finalize_stream)
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


# ---------------------------------------------------------------------------
# 错误处理
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def handle_413(_err):
    limit = 128 if request.path == "/api/live/clip" else 16
    return _error(f"上传文件超过 {limit}MB 限制", 413)


@app.errorhandler(404)
def handle_404(err):
    if request.path.startswith("/api/"):
        return _error("接口或资源不存在", 404)
    return err.get_response() if hasattr(err, "get_response") else ("Not Found", 404)


@app.errorhandler(405)
def handle_405(err):
    if request.path.startswith("/api/"):
        return _error("请求方法不允许", 405)
    return err.get_response() if hasattr(err, "get_response") else ("Method Not Allowed", 405)


@app.errorhandler(500)
def handle_500(err):
    if request.path.startswith("/api/"):
        return _error("服务器内部错误", 500)
    return err.get_response() if hasattr(err, "get_response") else ("Internal Server Error", 500)


@app.after_request
def _no_cache_api(resp):
    if request.path.startswith("/api/"):
        resp.headers.setdefault("Cache-Control", "no-store")
    return resp


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    print(f"[system] {APP_TITLE} {VERSION}")
    print("[system] http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True, use_reloader=False)


if __package__:
    from .lab import create_lab
    from .tracking import LineCounter
    from .clips import Clip, store_clip, MAX_BYTES
else:
    import sys
    sys.path.insert(0, str(ROOT))
    from src.system.lab import create_lab
    from src.system.tracking import LineCounter
    from src.system.clips import Clip, store_clip, MAX_BYTES

app.register_blueprint(create_lab(get_detector))


if __name__ == "__main__":
    main()
