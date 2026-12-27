"""Evaluate YOLOv8n on the held-out test split with the unified protocol."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common import config as C
from src.evaluation import metrics as M


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="", help="path to weights (default: models/yolo_ped/weights/best.pt)")
    ap.add_argument("--out-name", default="yolov8n", help="output metrics name (<out-name>.json, preds_<out-name>.json)")
    ap.add_argument("--train-info", default="yolo_train_info.json", help="training metadata file under results/metrics/")
    ap.add_argument("--imgsz", type=int, default=C.YOLO_IMGSZ)
    ap.add_argument("--device", default="auto", help="'auto' | 'cpu' | 'cuda' | '0'")
    ap.add_argument("--augment", action="store_true", help="test-time augmentation (TTA) during predict; slower")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cuda" if args.device in ("cuda", "0", "gpu") else "cpu"
    device_arg = 0 if device == "cuda" else "cpu"
    from ultralytics import YOLO

    if args.weights:
        weights = Path(args.weights)
    else:
        weights = C.MODELS_DIR / "yolo_ped" / "weights" / "best.pt"
        if not weights.exists():
            weights = C.MODELS_DIR / "yolo_ped" / "weights" / "last.pt"
        if not weights.exists():
            weights = C.MODELS_DIR / "yolov8n.pt"
    print(f"[eval-yolo] weights={weights} imgsz={args.imgsz} device={device}", flush=True)
    model = YOLO(str(weights))
    names = model.names

    test = M.load_test_images()
    ids = [i for i, _ in test]
    print(f"[eval-yolo] test images={len(test)}", flush=True)

    # 1) collect scored predictions (low conf) for AP computation
    preds: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    for iid, img in test:
        res = model.predict(img, imgsz=args.imgsz, conf=0.001, iou=0.7,
                            max_det=100, verbose=False, device=device_arg,
                            augment=args.augment)[0]
        dets = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for b, s, c in zip(xyxy, confs, clss):
                # COCO person class is 0 (single-class model also maps person->0)
                if names.get(int(c), "person") != "person":
                    continue
                dets.append({"bbox": [float(v) for v in b], "score": float(s)})
        preds[iid] = dets
    collect_sec = time.perf_counter() - t0

    # 2) latency at operating conf (batch=1, warmup 2)
    def _run(img):
        model.predict(img, imgsz=args.imgsz, conf=C.EVAL_CONF, iou=0.7, max_det=100,
                      verbose=False, device=device_arg, augment=args.augment)

    lat = M.measure_inference(_run, [im for _, im in test], warmup=2)
    print(f"[eval-yolo] latency={lat}", flush=True)

    gt, dataset_of = M.load_ground_truth(ids)
    res = M.evaluate(preds, gt, dataset_of, iou_thr=C.EVAL_IOU, conf_thr=C.EVAL_CONF, max_dets=100)
    map5095, aps = M.compute_map_range(preds, gt, max_dets=100)
    print(f"[eval-yolo] P={res['precision']} R={res['recall']} F1={res['f1']} mAP50={res['mAP50']} mAP50-95={map5095}", flush=True)

    train_info = {}
    ti_path = C.METRICS_DIR / args.train_info
    if ti_path.exists():
        train_info = json.loads(ti_path.read_text(encoding="utf-8"))

    n_params = sum(p.numel() for p in model.model.parameters())
    size_mb = round(weights.stat().st_size / 1e6, 2) if weights.exists() else 0.0
    out = {
        "key": "yolov8n",
        "name": "YOLOv8n",
        "family": "One-stage anchor-free CNN (Ultralytics)",
        "backbone": "CSPDarknet-n + PAN-FPN, decoupled head",
        "params_M": round(n_params / 1e6, 2),
        "model_size_MB": size_mb,
        "input_size": str(args.imgsz),
        "epochs": train_info.get("epochs", C.YOLO_EPOCHS),
        "train_images": train_info.get("train_images", 0),
        "train_time_sec": train_info.get("train_time_sec", 0.0),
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
            "input_size": args.imgsz, "device": device, "tta": bool(args.augment),
            "timing_note": f"single-image end-to-end predict() on {device} incl. pre/post-processing; warmup=2; tta={args.augment}",
        },
        "weights": str(weights),
        "pretrained_fallback": str(weights) == "yolov8n.pt",
        "curves": train_info.get("curves", {}),
        "extra": {"predict_loop_sec": round(collect_sec, 1)},
    }
    M.save_json(out, C.METRICS_DIR / f"{args.out_name}.json")
    M.save_json(preds, C.METRICS_DIR / f"preds_{args.out_name}.json")
    print(f"[eval-yolo] saved results/metrics/{args.out_name}.json", flush=True)


if __name__ == "__main__":
    main()
