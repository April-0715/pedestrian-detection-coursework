"""Compare the lab checkpoints with the frozen baseline without changing it.

Run python -m src.evaluation.validate_lab after both training and evaluation jobs.
Latency is measured using the same warmed Detector interface, at conf=0.25.
"""

import json
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from src.common import config as C
from src.evaluation import metrics as M
from src.evaluation.analyze_errors import analyze_model
from src.system.detector import Detector

EXTERNAL = C.DATA_DIR / "processed_external"
RUNS = {"yolov8n": "lab_yolo640", "ssdlite": "lab_ssd15"}


def per_image(predictions, gt):
    rows = []
    for key in sorted(gt):
        boxes = [x["bbox"] for x in gt[key]]
        pred = sorted(predictions[key], key=lambda p: -p["score"])[:100]
        kept = [x for x in pred if x["score"] >= 0.25]
        flags, _ = M._match_image(boxes, kept, 0.5)
        tp = sum(hit for _, hit in flags)
        rows.append((2 * tp, len(boxes) + len(kept)))
    return np.array(rows)


def paired_interval(a, b, repeats=2000):
    """Resample the same image indices for both models, recomputing micro F1."""
    rng = np.random.default_rng(42)
    samples = rng.integers(len(a), size=(repeats, len(a)))

    def f1(data):
        num, denom = data[samples].sum(axis=1).T
        return num / np.maximum(1, denom)

    diff = f1(b) - f1(a)
    return np.quantile(diff, [0.025, 0.975]).round(4).tolist()


def evaluate_external(detector, truth):
    preds = {}
    for key in sorted(truth):
        img = cv2.imread(str(EXTERNAL / "images" / f"{key}.jpg"))
        if img is None:
            raise FileNotFoundError(key)
        preds[key], _ = detector.detect(img, conf=0.001)
    result = M.evaluate(preds, truth, conf_thr=0.25, iou_thr=0.5, max_dets=100)
    return {k: result[k] for k in ("f1", "precision", "recall", "mAP50", "tp", "fp", "fn")}, per_image(
        preds, truth
    )


def main():
    ann = pd.read_csv(C.ANNOT_DIR / "pedestrian_annotations.csv")
    test_ids = (C.SPLITS_DIR / "test.txt").read_text(encoding="utf8").split()
    gt, _ = M.load_ground_truth(test_ids)
    ext = pd.read_csv(EXTERNAL / "annotations/external_annotations.csv")
    truth = {
        k: [{"bbox": [r.x1, r.y1, r.x2, r.y2]} for r in g.itertuples()]
        for k, g in ext.groupby("image_id")
    }
    assert len(gt) == 94 and len(truth) == 600
    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "models": {},
        "test": len(gt),
        "external": len(truth),
        "external_gt": len(ext),
        "conf": 0.25,
        "iou": 0.50,
        "bootstrap": 2000,
        "seed": 42,
    }
    for key, variant in RUNS.items():
        rows, counts, external_counts = {}, [], []
        for run, filename in [("baseline", key), ("lab", variant)]:
            det = Detector(key, run=run)
            if det.using_fallback:
                raise RuntimeError("Missing baseline weights")

            def read(name):
                return json.loads((C.METRICS_DIR / (name + ".json")).read_text(encoding="utf8"))

            pred = read("preds_" + filename)
            metrics = read(filename)
            errors = analyze_model(pred, ann, test_ids)
            assert metrics["counts"]["tp"] == errors["tp"]
            counts.append(per_image(pred, gt))
            times = []
            warm = cv2.imread(str(C.IMAGES_DIR / (test_ids[0] + ".jpg")))
            for _ in range(4):
                det.detect(warm, conf=0.25)
            for iid in test_ids:
                img = cv2.imread(str(C.IMAGES_DIR / (iid + ".jpg")))
                _, ms = det.detect(img, conf=0.25)
                times.append(ms)
            external, img_counts = evaluate_external(det, truth)
            external_counts.append(img_counts)
            rows[run] = {
                "test": {
                    k: metrics[k]
                    for k in ("precision", "recall", "f1", "mAP50", "mAP50_95", "epochs", "input_size")
                },
                "latency_median_ms": round(float(np.median(times)), 2),
                "latency_p95_ms": round(float(np.percentile(times, 95)), 2),
                "device": det.device,
                "external": external,
                "errors": errors,
            }
            print(key, run, "test F1", metrics["f1"], "external", external, flush=True)
        rows["test_delta_ci"] = paired_interval(*counts)
        rows["external_delta_ci"] = paired_interval(*external_counts)
        report["models"][key] = rows
        print(key, rows["test_delta_ci"], rows["external_delta_ci"], flush=True)
    dest = C.METRICS_DIR / "lab_validation.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(dest)


if __name__ == "__main__":
    main()
