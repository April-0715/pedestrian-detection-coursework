"""Evaluate all deployed models on the external (unseen) WiderPerson 600-image set
and compare with the in-distribution WiderPerson test split (60 images).

Uses the deployment Detector interface (auto GPU/CPU) so it also reflects the
serving path. Outputs results/metrics/external_eval.json and fig_external_eval.png.

Usage: python -m src.evaluation.eval_external
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config as C
from src.evaluation import metrics as M
from src.system.detector import Detector

EXT_DIR = C.DATA_DIR / "processed_external"
MODEL_ORDER = [("yolov8n", "YOLOv8n"), ("ssdlite", "SSDLite320"), ("hog_svm", "HOG+SVM")]


def main() -> None:
    ann_p = EXT_DIR / "annotations" / "external_annotations.csv"
    assert ann_p.exists(), "run prepare_external_eval first"
    df = pd.read_csv(ann_p)
    ids = sorted(df["image_id"].unique().tolist())
    gt, ds_map = {}, {}
    for iid, g in df.groupby("image_id"):
        gt[iid] = [{"bbox": [r.x1, r.y1, r.x2, r.y2], "category": r.category} for r in g.itertuples(index=False)]
        ds_map[iid] = "WiderPerson-external"
    images = []
    for iid in ids:
        img = cv2.imread(str(EXT_DIR / "images" / f"{iid}.jpg"))
        if img is not None:
            images.append((iid, img))
    n_gt = int(len(df))
    print(f"[external] images={len(images)} boxes={n_gt}", flush=True)

    comp = {}
    cp = C.METRICS_DIR / "comparison.json"
    if cp.exists():
        comp = json.loads(cp.read_text(encoding="utf-8"))

    results = {}
    for key, name in MODEL_ORDER:
        t0 = time.perf_counter()
        det = Detector(key, C.MODELS_DIR)
        preds = {}
        for iid, img in images:
            dets, _ = det.detect(img, conf=0.001)
            preds[iid] = [{"bbox": d["bbox"], "score": d["score"]} for d in dets]
        elapsed = time.perf_counter() - t0
        res = M.evaluate(preds, gt, ds_map, iou_thr=C.EVAL_IOU, conf_thr=C.EVAL_CONF, max_dets=100)
        map5095, _ = M.compute_map_range(preds, gt, max_dets=100)
        results[key] = {
            "name": name,
            "precision": res["precision"], "recall": res["recall"], "f1": res["f1"],
            "mAP50": res["mAP50"], "mAP50_95": map5095,
            "tp": res["tp"], "fp": res["fp"], "fn": res["fn"],
            "images": len(images), "n_gt": n_gt,
            "device": getattr(det, "device", "cpu"),
            "eval_elapsed_sec": round(elapsed, 1),
        }
        print(f"[external] {name:12s} P={res['precision']:.4f} R={res['recall']:.4f} F1={res['f1']:.4f} "
              f"mAP50={res['mAP50']:.4f} mAP50-95={map5095:.4f} ({elapsed:.0f}s, {getattr(det,'device','cpu')})", flush=True)

    # in-distribution WiderPerson test split from comparison.json per_dataset
    wp_test = {}
    for m in comp.get("models", []):
        pd_ = (m.get("per_dataset") or {}).get("WiderPerson")
        if pd_:
            wp_test[m["key"]] = {
                "precision": pd_.get("precision"), "recall": pd_.get("recall"),
                "f1": pd_.get("f1"), "mAP50": pd_.get("mAP50"),
                "images": pd_.get("images"), "n_gt": pd_.get("n_gt"),
            }

    out = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "external": {"dataset": "WiderPerson-external (600 unseen images)", "images": len(images), "gt_boxes": n_gt,
                     "split_note": "rows not sampled into the main 629-image corpus (seed=42); never seen in training/val/test"},
        "eval_protocol": {"iou_threshold": C.EVAL_IOU, "conf_threshold": C.EVAL_CONF, "max_dets": 100, "device": "auto (cuda if available)"},
        "models": results,
        "widerperson_test": wp_test,
        "note": "External metrics measure generalization to unseen WiderPerson images; compare with widerperson_test (60 images, in-distribution).",
    }
    (C.METRICS_DIR / "external_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- figure: test (60) vs external (600) ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    keys = [k for k, _ in MODEL_ORDER if k in results]
    labels = [results[k]["name"] for k in keys]
    colors_ext = ["#2ee6d6", "#ffb547", "#a78bfa"]
    x = np.arange(len(keys))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, metric, title in [(axes[0], "f1", "F1 score"), (axes[1], "mAP50", "mAP@0.5")]:
        test_vals = [(wp_test.get(k, {}).get(metric) or 0) * 100 for k in keys]
        ext_vals = [results[k][metric] * 100 for k in keys]
        b1 = ax.bar(x - w / 2, test_vals, w, label="WiderPerson test (60 imgs, in-dist.)", color="#8fa6b8")
        b2 = ax.bar(x + w / 2, ext_vals, w, label="External unseen (600 imgs)", color="#2ee6d6")
        ax.bar_label(b1, fmt="%.1f", fontsize=7, padding=1)
        ax.bar_label(b2, fmt="%.1f", fontsize=7, padding=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 112)
        ax.set_ylabel("%")
        ax.set_title(f"{title}: in-distribution vs external unseen")
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(alpha=0.25, axis="y")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Sample-stability check: WiderPerson test split vs unseen external 600 images", y=0.995)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_external_eval.png", dpi=150)
    plt.close(fig)
    print("[external] saved results/metrics/external_eval.json + fig_external_eval.png", flush=True)


if __name__ == "__main__":
    main()
