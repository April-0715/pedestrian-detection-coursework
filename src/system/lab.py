"""Read-only test set replay and in-memory upload inference for the teaching lab."""

from __future__ import annotations

import base64
import json
import logging
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from flask import Blueprint, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from src.evaluation.metrics import load_ground_truth, match_boxes

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
METRICS = ROOT / "results" / "metrics"
MODELS = ("yolov8n", "ssdlite", "hog_svm")


RUN_FILES = {"yolov8n": "lab_yolo640", "ssdlite": "lab_ssd15", "hog_svm": "hog_svm"}


def _optional_json(name):
    path = METRICS / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (ValueError, OSError):
        return None


def has_experiment():
    return all(
        p.is_file()
        for p in [
            ROOT / "models/lab_yolo640/weights/best.pt",
            ROOT / "models/lab_ssd15/best.pt",
            *(METRICS / f"preds_{name}.json" for name in RUN_FILES.values()),
        ]
    )


@lru_cache(maxsize=2)
def corpus(run="baseline"):
    ids = (DATA / "splits/test.txt").read_text(encoding="utf8").split()
    boxes, datasets = load_ground_truth(ids)
    names = RUN_FILES if run == "lab" else {m: m for m in MODELS}
    predictions = {
        m: json.loads((METRICS / f"preds_{names[m]}.json").read_text(encoding="utf8")) for m in MODELS
    }
    return {
        key: {
            "dataset": datasets[key],
            "truth": [item["bbox"] for item in boxes[key]],
            "models": {m: sorted(predictions[m][key], key=lambda p: -p["score"])[:100] for m in MODELS},
        }
        for key in ids
    }


def classify(truth, predictions, conf, iou):
    """Use the same descending-score greedy assignment as the evaluation pipeline."""
    found = set()
    results = []
    candidates = [p for p in predictions if p["score"] >= conf]
    for pred, index, best, peak in match_boxes(truth, candidates, iou):
        if index is not None:
            found.add(index)
            kind, reason = "tp", "匹配成功"
        else:
            kind = "fp"
            reason = "重复检测" if peak >= iou else ("定位偏差" if peak > 0 else "未与标注重叠")
        results.append(
            dict(pred, kind=kind, reason=reason, target=index, iou=best if index is not None else peak)
        )
    for j, box in enumerate(truth):
        if j not in found:
            results.append({"bbox": box, "kind": "fn", "reason": "未匹配的标注", "target": j})
    return results


@lru_cache(maxsize=12)
def sweep(run, iou):
    """Assign once per image. All stricter thresholds keep prefixes of that order."""
    result = {}
    thresholds = np.arange(1, 20) / 20
    for item in corpus(run).values():
        dataset = item["dataset"]
        if dataset not in result:
            result[dataset] = {m: np.zeros((19, 3), dtype=int) for m in MODELS}
        for name, predictions in item["models"].items():
            eligible = [p for p in predictions if p["score"] >= 0.05]
            pairs = list(match_boxes(item["truth"], eligible, iou, include_used=False))
            scores = np.array([p["score"] for p in eligible])
            hits = np.array([idx is not None for _, idx, _, _ in pairs], dtype=bool)
            keep = scores[:, None] >= thresholds
            tp = (keep & hits[:, None]).sum(axis=0)
            result[dataset][name] += np.column_stack(
                (tp, keep.sum(axis=0) - tp, len(item["truth"]) - tp)
            )
    result["all"] = {m: sum(group[m] for group in result.values()) for m in MODELS}
    return {ds: {m: arr.tolist() for m, arr in group.items()} for ds, group in result.items()}


def create_lab(get_detector):
    bp = Blueprint("lab", __name__, url_prefix="/api/lab")

    @bp.errorhandler(FileNotFoundError)
    def missing_fixture(_error):
        return jsonify(error="缺少数据集或逐图预测，请先按照 README 复现实验"), 503

    @bp.get("/runs")
    def runs():
        return jsonify(
            available=has_experiment(),
            report=_optional_json("lab_validation.json"),
            controls=_optional_json("lab_controls.json"),
        )

    @bp.get("/errors")
    def error_index():
        run = request.args.get("run", "baseline")
        model = request.args.get("model", "yolov8n")
        if (
            model not in MODELS
            or run not in ("baseline", "lab")
            or (run == "lab" and not has_experiment())
        ):
            return jsonify(error="未知模型或版本"), 400
        conf = request.args.get("conf", type=float)
        iou = request.args.get("iou", type=float)
        if conf is None or iou is None or not 0.05 <= conf <= 0.95 or not 0.05 <= iou <= 0.95:
            return jsonify(error="阈值范围 0.05 至 0.95"), 400
        rows = []
        for key, item in corpus(run).items():
            labels = [b["kind"] for b in classify(item["truth"], item["models"][model], conf, iou)]
            rows.append(
                {
                    "id": key,
                    "dataset": item["dataset"],
                    "fp": labels.count("fp"),
                    "fn": labels.count("fn"),
                }
            )
        return jsonify(rows)

    @bp.get("/sweep")
    def thresholds():
        run = request.args.get("run", "baseline")
        iou = request.args.get("iou", type=int) if "iou" in request.args else 50
        if run not in ("baseline", "lab") or (run == "lab" and not has_experiment()):
            return jsonify(error="未知模型版本"), 400
        if iou not in range(5, 100, 5):
            return jsonify(error="IoU 应为 5 到 95 之间的 5 的倍数"), 400
        return jsonify(sweep(run, iou / 100))

    @bp.get("/samples")
    def samples():
        return jsonify(
            [{"id": k, "dataset": v["dataset"], "count": len(v["truth"])} for k, v in corpus().items()]
        )

    @bp.get("/image/<key>")
    def image(key):
        if key not in corpus():
            return jsonify(error="样本不在测试集内"), 404
        return send_from_directory(DATA / "images", key + ".jpg", max_age=3600)

    @bp.get("/compare/<key>")
    def compare(key):
        run = request.args.get("run", "baseline")
        if run not in ("lab", "baseline") or (run == "lab" and not has_experiment()):
            return jsonify(error="实验版本尚不可用"), 400
        item = corpus(run).get(key)
        if not item:
            return jsonify(error="样本不在测试集内"), 404
        try:
            conf = float(request.args.get("conf", "0.25"))
            iou = float(request.args.get("iou", "0.5"))
            if not (0.05 <= conf <= 0.95 and 0.05 <= iou <= 0.95):
                raise ValueError
        except ValueError:
            return jsonify(error="阈值应在 0.05 至 0.95 之间"), 400
        models = {m: classify(item["truth"], p, conf, iou) for m, p in item["models"].items()}
        return jsonify(truth=item["truth"], models=models, conf=conf, iou=iou)

    @bp.post("/upload")
    def upload():
        run = request.args.get("run", "baseline")
        if run not in ("lab", "baseline") or (run == "lab" and not has_experiment()):
            return jsonify(error="实验版本尚不可用"), 400
        file = request.files.get("file")
        if not file:
            return jsonify(error="请选择一张图片"), 400
        try:
            with Image.open(file.stream) as header:
                if header.format not in {"JPEG", "PNG", "WEBP", "BMP"}:
                    raise ValueError
                if math.prod(header.size) > 16_000_000:
                    return jsonify(error="请将图片缩小到 1600 万像素以内"), 413
            file.stream.seek(0)
            img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError
        except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError, cv2.error):
            return jsonify(error="无法读取图片，请使用 JPG、PNG、BMP 或 WebP"), 400

        # Return the oriented image used by OpenCV so the browser and boxes always align.
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not ok:
            return jsonify(error="无法生成预览图片"), 400
        models, timings = {}, {}
        for m in MODELS:
            try:
                preds, timings[m] = get_detector(m, run).detect(img, conf=0.05)
            except Exception:
                logging.getLogger(__name__).exception("Inference failed for %s", m)
                return jsonify(error=f"{m} 推理失败，请检查权重与运行环境"), 503
            models[m] = [dict(p, kind="pred", reason="预测行人") for p in preds[:100]]
        return jsonify(
            image="data:image/jpeg;base64," + base64.b64encode(jpg).decode(),
            truth=None,
            models=models,
            timings=timings,
        )

    return bp
