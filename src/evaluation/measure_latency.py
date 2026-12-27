"""Re-measure single-image inference latency for all models under identical idle
conditions through the deployment Detector interface, then update metrics JSONs.

Usage: python -m src.evaluation.measure_latency [--n 40]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config as C
from src.system.detector import Detector

KEYS = ["yolov8n", "ssdlite", "hog_svm"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="number of test images to time")
    args = ap.parse_args()
    C.ensure_dirs()

    test = []
    ids = [l.strip() for l in (C.SPLITS_DIR / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    for iid in ids:
        img = cv2.imread(str(C.IMAGES_DIR / f"{iid}.jpg"))
        if img is not None:
            test.append((iid, img))
    # evenly spaced subset spanning all three datasets (ids are sorted by prefix -> stratified)
    step = max(1, len(test) // args.n)
    subset = test[::step][: args.n]
    print(f"[latency] timing {len(subset)} images per model (conf={C.EVAL_CONF})", flush=True)

    for key in KEYS:
        mp = C.METRICS_DIR / f"{key}.json"
        if not mp.exists():
            print(f"[latency] skip {key} (no metrics)")
            continue
        det = Detector(key, C.MODELS_DIR)
        for _, img in subset[:2]:
            det.detect(img, conf=C.EVAL_CONF)
        times = []
        for _, img in subset:
            _, ms = det.detect(img, conf=C.EVAL_CONF)
            times.append(ms)
        arr = np.array(times)
        srt = np.sort(arr)
        # Robust central tendency: drop the slowest 5% (OS scheduling / background spikes)
        trim = max(1, int(round(len(srt) * 0.05)))
        trimmed = srt[:-trim] if len(srt) > trim + 3 else srt
        lat = {
            "inference_ms": round(float(trimmed.mean()), 2),
            "inference_ms_median": round(float(np.median(arr)), 2),
            "inference_ms_p95": round(float(np.percentile(arr, 95)), 2),
            "inference_ms_mean_raw": round(float(arr.mean()), 2),
            "fps": round(1000.0 / float(trimmed.mean()), 2) if trimmed.mean() > 0 else 0.0,
            "n_images": int(len(arr)),
        }
        d = json.loads(mp.read_text(encoding="utf-8"))
        d.update(lat)
        dev = getattr(det, "device", "cpu")
        ep = d.setdefault("eval_protocol", {})
        ep["device"] = dev
        ep["timing_note"] = (
            f"Detector.detect() end-to-end on {dev}, single image, warmup=2, mean of {len(subset)} "
            f"evenly-spaced test images with top-5% outliers trimmed (conf={C.EVAL_CONF}); "
            "model device auto-selected (PEDESTRIAN_DEVICE=cpu forces CPU); HOG always CPU"
        )
        mp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[latency] {key}: {lat}", flush=True)

    # refresh comparison.json/csv/figures with updated latency
    from src.evaluation.compare_models import main as compare_main
    compare_main()


if __name__ == "__main__":
    main()
