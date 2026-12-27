"""Evaluate the HOG+SVM baseline on the held-out test split (sliding window + NMS)."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common import config as C
from src.evaluation import metrics as M
from src.algorithms.hog_svm.train_hog_svm import make_hog, sliding_window_predict


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="hog_svm", help="model dir under models/<tag>/hog_svm.pkl")
    ap.add_argument("--out-name", default="hog_svm", help="output metrics name")
    ap.add_argument("--train-info", default="hog_train_info.json")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    model_path = C.MODELS_DIR / args.tag / "hog_svm.pkl"
    assert model_path.exists(), f"missing {model_path}; run train_hog_svm first"
    with model_path.open("rb") as f:
        bundle = pickle.load(f)
    clf = bundle["clf"]
    hog = make_hog()

    test = M.load_test_images()
    ids = [i for i, _ in test]
    print(f"[eval-hog] test images={len(test)}", flush=True)

    preds: dict[str, list[dict]] = {}
    times = []
    t_all = time.perf_counter()
    for n, (iid, img) in enumerate(test, 1):
        t0 = time.perf_counter()
        dets = sliding_window_predict(img, clf, hog, conf_min=0.02)
        times.append((time.perf_counter() - t0) * 1000.0)
        preds[iid] = dets
        if n % 20 == 0:
            print(f"[eval-hog] {n}/{len(test)} elapsed={time.perf_counter()-t_all:.1f}s", flush=True)
    total_sec = time.perf_counter() - t_all

    arr = np.array(times)
    lat = {
        "inference_ms": round(float(arr.mean()), 2),
        "inference_ms_median": round(float(np.median(arr)), 2),
        "inference_ms_p95": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / float(arr.mean()), 2) if arr.mean() > 0 else 0.0,
        "n_images": int(len(arr)),
    }
    print(f"[eval-hog] latency={lat}", flush=True)

    gt, dataset_of = M.load_ground_truth(ids)
    res = M.evaluate(preds, gt, dataset_of, iou_thr=C.EVAL_IOU, conf_thr=C.EVAL_CONF, max_dets=100)
    map5095, aps = M.compute_map_range(preds, gt, max_dets=100)
    print(f"[eval-hog] P={res['precision']} R={res['recall']} F1={res['f1']} mAP50={res['mAP50']} mAP50-95={map5095}", flush=True)

    info = {}
    ip = C.METRICS_DIR / args.train_info
    if ip.exists():
        info = json.loads(ip.read_text(encoding="utf-8"))
    out = {
        "key": "hog_svm",
        "name": "HOG+SVM",
        "family": "Classical sliding-window ML baseline",
        "backbone": "HOG (64x128, 8x8 cells, 9 bins) + linear SVM (sigmoid calibrated)",
        "params_M": round(info.get("feature_dim", 3780) / 1e6, 4),
        "model_size_MB": round(model_path.stat().st_size / 1e6, 2),
        "input_size": "64x128 window, 3 scales",
        "epochs": "-",
        "train_images": info.get("train_images", 0),
        "train_time_sec": info.get("train_time_sec", 0.0),
        "inference_ms": lat["inference_ms"],
        "inference_ms_median": lat["inference_ms_median"],
        "inference_ms_p95": lat["inference_ms_p95"],
        "fps": lat["fps"],
        "precision": res["precision"],
        "recall": res["recall"],
        "f1": res["f1"],
        "mAP50": res["mAP50"],
        "mAP50_95": map5095,
        "mAP_by_iou": aps,
        "per_dataset": res.get("per_dataset", {}),
        "counts": {"tp": res["tp"], "fp": res["fp"], "fn": res["fn"], "n_gt": res["n_gt"]},
        "eval_protocol": {
            "test_images": len(test), "iou_threshold": C.EVAL_IOU,
            "conf_threshold": C.EVAL_CONF, "max_dets": 100,
            "input_size": "64x128 window, scales=[0.75,1.0,1.25], stride=24, max_side=640",
            "device": "cpu",
            "timing_note": "end-to-end sliding-window detection per image incl. HOG+SVM+NMS; nms IoU=0.45; candidates score>=0.02",
        },
        "weights": str(model_path),
        "pretrained_fallback": False,
        "curves": {},
        "extra": {"positives": info.get("positives"), "negatives": info.get("negatives"),
                  "hard_negatives": info.get("hard_negatives", 0),
                  "hard_negative_mining": info.get("hard_negative_mining", False),
                  "feature_dim": info.get("feature_dim"),
                  "predict_loop_sec": round(total_sec, 1)},
    }
    M.save_json(out, C.METRICS_DIR / f"{args.out_name}.json")
    M.save_json(preds, C.METRICS_DIR / f"preds_{args.out_name}.json")
    print(f"[eval-hog] saved results/metrics/{args.out_name}.json", flush=True)


if __name__ == "__main__":
    main()
