"""Error analysis on the held-out test split: recall by object scale / occlusion /
dataset, and false-positive breakdown (background / localization / duplicate).

Usage: python -m src.evaluation.analyze_errors
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config as C
from src.evaluation.metrics import box_iou

MODEL_ORDER = ["yolov8n", "ssdlite", "hog_svm"]
MODEL_LABELS = {"yolov8n": "YOLOv8n", "ssdlite": "SSDLite320", "hog_svm": "HOG+SVM"}
COLORS = {"yolov8n": "#2ee6d6", "ssdlite": "#ffb547", "hog_svm": "#a78bfa"}


def scale_type(rel_h: float) -> str:
    if rel_h < 0.10:
        return "small"
    if rel_h < 0.30:
        return "medium"
    return "large"


def analyze_model(preds: dict, ann: pd.DataFrame, test_ids: list[str], conf: float = C.EVAL_CONF, iou_thr: float = C.EVAL_IOU) -> dict:
    by_img = {iid: g for iid, g in ann.groupby("image_id")}
    tp_by_key = {"scale": Counter(), "total": Counter(), "occl": Counter(), "dataset": Counter()}
    gt_by_key = {"scale": Counter(), "total": Counter(), "occl": Counter(), "dataset": Counter()}
    fp_breakdown = Counter()
    tp = fp = fn = 0
    for iid in test_ids:
        g = by_img.get(iid)
        gts = [] if g is None else list(g.itertuples(index=False))
        dets = sorted(preds.get(iid, []), key=lambda d: -d["score"])[:100]
        used = [False] * len(gts)
        # match
        for d in dets:
            if d["score"] < conf:
                continue
            best_iou, best_j = 0.0, -1
            for j, gb in enumerate(gts):
                if used[j]:
                    continue
                iou = box_iou(d["bbox"], [gb.x1, gb.y1, gb.x2, gb.y2])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= iou_thr:
                used[best_j] = True
                tp += 1
                gb = gts[best_j]
                st = scale_type(gb.rel_height)
                tp_by_key["scale"][st] += 1
                tp_by_key["occl"]["occluded" if gb.occluded else "visible"] += 1
                tp_by_key["dataset"][gb.dataset] += 1
            else:
                fp += 1
                # classify FP: duplicate (IoU>=0.5 with any GT), localization (0.1-0.5), background (<0.1)
                max_all = 0.0
                for gb in gts:
                    max_all = max(max_all, box_iou(d["bbox"], [gb.x1, gb.y1, gb.x2, gb.y2]))
                if max_all >= iou_thr:
                    fp_breakdown["duplicate"] += 1
                elif max_all >= 0.1:
                    fp_breakdown["localization"] += 1
                else:
                    fp_breakdown["background"] += 1
        for j, gb in enumerate(gts):
            st = scale_type(gb.rel_height)
            gt_by_key["scale"][st] += 1
            gt_by_key["total"]["all"] += 1
            gt_by_key["occl"]["occluded" if gb.occluded else "visible"] += 1
            gt_by_key["dataset"][gb.dataset] += 1
            if not used[j]:
                fn += 1

    def recall(tp_d, gt_d):
        return {k: round(tp_d.get(k, 0) / max(v, 1), 4) for k, v in gt_d.items()}

    return {
        "conf_threshold": conf, "iou_threshold": iou_thr,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "recall_by_scale": recall(tp_by_key["scale"], gt_by_key["scale"]),
        "gt_by_scale": dict(gt_by_key["scale"]),
        "recall_by_occlusion": recall(tp_by_key["occl"], gt_by_key["occl"]),
        "gt_by_occlusion": dict(gt_by_key["occl"]),
        "recall_by_dataset": recall(tp_by_key["dataset"], gt_by_key["dataset"]),
        "gt_by_dataset": dict(gt_by_key["dataset"]),
        "fp_breakdown": {k: int(fp_breakdown.get(k, 0)) for k in ["background", "localization", "duplicate"]},
        "fp_breakdown_ratio": {k: round(fp_breakdown.get(k, 0) / max(fp, 1), 4)
                               for k in ["background", "localization", "duplicate"]},
        "fp_per_image": round(fp / max(len(test_ids), 1), 2),
    }


def main() -> None:
    C.ensure_dirs()
    ann = pd.read_csv(C.ANNOT_DIR / "pedestrian_annotations.csv")
    test_ids = [l.strip() for l in (C.SPLITS_DIR / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    ann_test = ann[ann["image_id"].isin(set(test_ids))]

    results = {}
    for key in MODEL_ORDER:
        pp = C.METRICS_DIR / f"preds_{key}.json"
        if not pp.exists():
            print(f"[errors] skip {key}: {pp.name} missing")
            continue
        preds = json.loads(pp.read_text(encoding="utf-8"))
        res = analyze_model(preds, ann_test, test_ids)
        results[key] = res
        print(f"[errors] {key}: P={res['precision']} R={res['recall']} by_scale={res['recall_by_scale']} "
              f"occl={res['recall_by_occlusion']} fp={res['fp_breakdown']}", flush=True)

    out = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test": {"images": len(test_ids), "gt_boxes": int(len(ann_test))},
        "scale_definition": "bbox height / image height: small<0.10, medium 0.10-0.30, large>0.30",
        "models": results,
    }
    (C.METRICS_DIR / "error_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    keys = [k for k in MODEL_ORDER if k in results]
    labels = [MODEL_LABELS[k] for k in keys]
    colors = [COLORS[k] for k in keys]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # panel 1: recall by scale
    scales = ["small", "medium", "large"]
    x = np.arange(len(scales)); w = 0.8 / max(len(keys), 1)
    for i, k in enumerate(keys):
        vals = [results[k]["recall_by_scale"].get(s, 0) * 100 for s in scales]
        b = axes[0].bar(x + i * w - (len(keys) - 1) * w / 2, vals, w, label=MODEL_LABELS[k], color=colors[i])
        axes[0].bar_label(b, fmt="%.0f", fontsize=6.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(["small", "medium", "large"])
    axes[0].set_ylim(0, 112); axes[0].set_ylabel("recall (%)")
    axes[0].set_title("Recall by pedestrian scale (IoU>=0.5)")
    axes[0].legend(fontsize=7.5); axes[0].spines[["top", "right"]].set_visible(False)

    # panel 2: recall by occlusion + dataset (grouped by condition)
    conds = ["visible", "occluded", "MOT17", "Penn-Fudan", "WiderPerson"]
    x = np.arange(len(conds)); w = 0.8 / max(len(keys), 1)
    for i, k in enumerate(keys):
        r = results[k]
        vals = [r["recall_by_occlusion"].get("visible", 0) * 100, r["recall_by_occlusion"].get("occluded", 0) * 100,
                r["recall_by_dataset"].get("MOT17", 0) * 100, r["recall_by_dataset"].get("Penn-Fudan", 0) * 100,
                r["recall_by_dataset"].get("WiderPerson", 0) * 100]
        b = axes[1].bar(x + i * w - (len(keys) - 1) * w / 2, vals, w, label=MODEL_LABELS[k], color=colors[i])
        axes[1].bar_label(b, fmt="%.0f", fontsize=5.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(["visible", "occluded", "MOT17", "Penn-Fudan", "WiderPerson"], fontsize=7.5)
    axes[1].set_ylim(0, 112); axes[1].set_ylabel("recall (%)")
    axes[1].set_title("Recall by visibility and dataset")
    axes[1].legend(fontsize=7); axes[1].spines[["top", "right"]].set_visible(False)

    # panel 3: FP composition (% of FP) stacked bars
    fp_parts = ["background", "localization", "duplicate"]
    fp_colors = ["#ff5c7a", "#ffb547", "#8e6bbf"]
    bottom = np.zeros(len(keys))
    for part, col in zip(fp_parts, fp_colors):
        vals = np.array([results[k]["fp_breakdown_ratio"].get(part, 0) * 100 for k in keys])
        axes[2].bar(labels, vals, bottom=bottom, color=col, label=part, width=0.55)
        bottom += vals
    for i, k in enumerate(keys):
        axes[2].text(i, 101, f"FP={results[k]['fp']}", ha="center", fontsize=8)
    axes[2].set_ylim(0, 112); axes[2].set_ylabel("share of false positives (%)")
    axes[2].set_title("False-positive composition")
    axes[2].legend(fontsize=7.5, loc="lower right"); axes[2].tick_params(axis="x", labelsize=8)
    axes[2].spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Error analysis on test split ({len(test_ids)} images, conf>={C.EVAL_CONF})", y=0.995)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_error_analysis.png", dpi=150)
    plt.close(fig)
    print("[errors] saved results/metrics/error_analysis.json + fig_error_analysis.png", flush=True)


if __name__ == "__main__":
    main()
