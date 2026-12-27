"""Evaluate fine-tuned SSDLite320 on the held-out test split with the unified protocol."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common import config as C
from src.evaluation import metrics as M
from src.algorithms.ssd.train_ssd import build_model


def _prep(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ssd_ped", help="weights dir under models/<tag>/best.pt")
    ap.add_argument("--out-name", default="ssdlite", help="output metrics name (<out-name>.json, preds_<out-name>.json)")
    ap.add_argument("--train-info", default="ssd_train_info.json", help="training metadata file under results/metrics/")
    ap.add_argument("--device", default="auto", help="'auto' | 'cpu' | 'cuda'")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cuda" if args.device in ("cuda", "0", "gpu") else "cpu")
    weights_path = C.MODELS_DIR / args.tag / "best.pt"
    assert weights_path.exists(), f"missing {weights_path}; run train_ssd first"
    model, backbone_note = build_model(num_classes=91, init="coco")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"[eval-ssd] loaded {weights_path} epoch={ckpt.get('epoch')} val_loss={ckpt.get('val_loss')} init={ckpt.get('init','imagenet')} device={device}", flush=True)

    test = M.load_test_images()
    ids = [i for i, _ in test]
    print(f"[eval-ssd] test images={len(test)}", flush=True)

    preds: dict[str, list[dict]] = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        for iid, img in test:
            out = model([_prep(img).to(device)])[0]
            boxes = out["boxes"].cpu().numpy()
            scores = out["scores"].cpu().numpy()
            labels = out["labels"].cpu().numpy().astype(int)
            keep = (labels == 1) & (scores >= 0.001)
            boxes, scores = boxes[keep][:100], scores[keep][:100]
            preds[iid] = [{"bbox": [float(v) for v in b], "score": float(s)} for b, s in zip(boxes, scores)]
    collect_sec = time.perf_counter() - t0

    def _run(img):
        with torch.no_grad():
            model([_prep(img).to(device)])
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    lat = M.measure_inference(_run, [im for _, im in test], warmup=2)
    print(f"[eval-ssd] latency={lat}", flush=True)

    gt, dataset_of = M.load_ground_truth(ids)
    res = M.evaluate(preds, gt, dataset_of, iou_thr=C.EVAL_IOU, conf_thr=C.EVAL_CONF, max_dets=100)
    map5095, aps = M.compute_map_range(preds, gt, max_dets=100)
    print(f"[eval-ssd] P={res['precision']} R={res['recall']} F1={res['f1']} mAP50={res['mAP50']} mAP50-95={map5095}", flush=True)

    info = {}
    ip = C.METRICS_DIR / args.train_info
    if ip.exists():
        info = json.loads(ip.read_text(encoding="utf-8"))
    n_params = sum(p.numel() for p in model.parameters())
    out = {
        "key": "ssdlite",
        "name": "SSDLite320-MobileNetV3",
        "family": "One-stage anchor-based CNN (torchvision)",
        "backbone": "MobileNetV3-Large + SSDLite (COCO_V1 pretrained, fine-tuned)",
        "params_M": round(n_params / 1e6, 2),
        "model_size_MB": round(weights_path.stat().st_size / 1e6, 2),
        "input_size": "320",
        "epochs": info.get("epochs", C.SSD_EPOCHS),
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
            "input_size": 320, "device": str(device),
            "timing_note": f"single-image end-to-end forward on {device}; warmup=2",
        },
        "weights": str(weights_path),
        "pretrained_fallback": False,
        "curves": {
            "epochs": info.get("history", {}).get("epochs", []),
            "train_loss": info.get("history", {}).get("train_loss", []),
            "val_loss": info.get("history", {}).get("val_loss", []),
        },
        "extra": {"backbone_note": info.get("backbone", backbone_note),
                  "init": info.get("init", "coco"),
                  "predict_loop_sec": round(collect_sec, 1)},
    }
    M.save_json(out, C.METRICS_DIR / f"{args.out_name}.json")
    M.save_json(preds, C.METRICS_DIR / f"preds_{args.out_name}.json")
    print(f"[eval-ssd] saved results/metrics/{args.out_name}.json", flush=True)


if __name__ == "__main__":
    main()
