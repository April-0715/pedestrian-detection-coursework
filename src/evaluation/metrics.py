"""Unified detection evaluation metrics (P/R/F1/AP/mAP) shared by all models."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.common import config as C


def box_iou(a, b) -> float:
    """IoU between two boxes [x1, y1, x2, y2]."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_ground_truth(image_ids: list[str] | None = None):
    """Load GT boxes from the unified annotation CSV.

    Returns (gt, dataset_of): gt[image_id] = [{'bbox': [x1,y1,x2,y2], 'category': str}].
    """
    df = pd.read_csv(C.ANNOT_DIR / "pedestrian_annotations.csv")
    if image_ids is not None:
        df = df[df["image_id"].isin(set(image_ids))]
    gt: dict[str, list[dict]] = defaultdict(list)
    dataset_of = dict(zip(df["image_id"], df["dataset"]))
    for r in df.itertuples(index=False):
        gt[r.image_id].append({
            "bbox": [float(r.x1), float(r.y1), float(r.x2), float(r.y2)],
            "category": r.category,
        })
    return gt, dataset_of


def match_boxes(gts, preds, iou_thr, *, include_used=True):
    """Yield prediction, matched GT index (or None), best free IoU and best overall IoU."""
    used = set()
    for pred in sorted(preds, key=lambda p: -p["score"]):
        best, index, peak = 0.0, None, 0.0
        for j, gt in enumerate(gts):
            if not include_used and j in used:
                continue
            overlap = box_iou(pred["bbox"], gt)
            peak = max(peak, overlap)
            if j not in used and overlap > best:
                best, index = overlap, j
        if index is not None and best >= iou_thr:
            used.add(index)
        else:
            index = None
        yield pred, index, best, peak


def _match_image(gts: list[list[float]], preds: list[dict], iou_thr: float):
    """Greedy matching by descending score. Returns list of (score, is_tp) and fn count."""
    flags = [(pred["score"], index is not None)
             for pred, index, _, _ in match_boxes(gts, preds, iou_thr, include_used=False)]
    return flags, len(gts) - sum(hit for _, hit in flags)


def _ap_from_flags(all_flags: list[tuple[float, bool]], n_gt: int) -> float:
    """All-point interpolated AP@IoU (COCO-style precision envelope)."""
    if n_gt == 0:
        return 0.0
    if not all_flags:
        return 0.0
    all_flags = sorted(all_flags, key=lambda x: -x[0])
    scores = np.array([f[0] for f in all_flags])
    tps = np.array([1.0 if f[1] else 0.0 for f in all_flags])
    # collapse equal scores to avoid arbitrary ordering effects
    uniq = np.unique(scores)[::-1]
    tp_cum, fp_cum = 0.0, 0.0
    prec, rec = [], []
    idx = 0
    for s in uniq:
        while idx < len(scores) and scores[idx] == s:
            if tps[idx]:
                tp_cum += 1
            else:
                fp_cum += 1
            idx += 1
        prec.append(tp_cum / max(tp_cum + fp_cum, 1e-9))
        rec.append(tp_cum / n_gt)
    prec = np.array(prec)
    rec = np.array(rec)
    # precision envelope (monotone decreasing from the right)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    return float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))


def evaluate(
    preds: dict[str, list[dict]],
    gt: dict[str, list[dict]],
    dataset_of: dict[str, str] | None = None,
    iou_thr: float = 0.5,
    conf_thr: float = 0.25,
    max_dets: int = 100,
) -> dict:
    """Evaluate predictions.

    preds[image_id] = [{'bbox':[x1,y1,x2,y2], 'score': float, ...}]
    Returns overall metrics + AP + optional per-dataset metrics.
    """
    image_ids = sorted(gt.keys())
    flags_all: list[tuple[float, bool]] = []
    n_gt = 0
    tp = fp = fn = 0
    per_ds_flags: dict[str, list] = defaultdict(list)
    per_ds_gt: dict[str, int] = defaultdict(int)
    per_ds_tp = defaultdict(int)
    per_ds_fp = defaultdict(int)
    per_ds_fn = defaultdict(int)

    for iid in image_ids:
        gts = [g["bbox"] for g in gt.get(iid, [])]
        n_gt += len(gts)
        p = sorted(preds.get(iid, []), key=lambda x: -x["score"])[:max_dets]
        ds = dataset_of.get(iid, "unknown") if dataset_of else None
        if ds:
            per_ds_gt[ds] += len(gts)
        flags, miss = _match_image(gts, p, iou_thr)
        flags_all.extend(flags)
        if ds:
            per_ds_flags[ds].extend(flags)
            per_ds_fn[ds] += miss
        # metrics at operating confidence threshold
        if ds:
            per_ds_tp[ds] += sum(1 for s, t in flags if t and s >= conf_thr)
            per_ds_fp[ds] += sum(1 for s, t in flags if (not t) and s >= conf_thr)
        for s, t in flags:
            if s >= conf_thr:
                if t:
                    tp += 1
                else:
                    fp += 1
        fn += miss + sum(1 for s, t in flags if t and s < conf_thr)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ap50 = _ap_from_flags(flags_all, n_gt)
    # mAP@0.5:0.95 in caller (needs raw preds), provided via helper below

    out = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mAP50": round(ap50, 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "n_gt": int(n_gt),
        "conf_threshold": conf_thr, "iou_threshold": iou_thr,
        "images": len(image_ids),
    }
    if dataset_of:
        per = {}
        for ds in sorted(per_ds_gt):
            p_ds = per_ds_tp[ds] / max(per_ds_tp[ds] + per_ds_fp[ds], 1e-9)
            r_ds = per_ds_tp[ds] / max(per_ds_gt[ds], 1e-9)
            f_ds = 2 * p_ds * r_ds / (p_ds + r_ds) if p_ds + r_ds else 0.0
            per[ds] = {
                "precision": round(p_ds, 4),
                "recall": round(r_ds, 4),
                "f1": round(f_ds, 4),
                "mAP50": round(_ap_from_flags(per_ds_flags[ds], per_ds_gt[ds]), 4),
                "images": int(sum(1 for i in image_ids if dataset_of.get(i) == ds)),
                "n_gt": int(per_ds_gt[ds]),
            }
        out["per_dataset"] = per
    return out


def compute_map_range(
    preds: dict[str, list[dict]],
    gt: dict[str, list[dict]],
    thresholds=None,
    max_dets: int = 100,
) -> tuple[float, dict]:
    """COCO-style mAP@[.5:.95] (IoU thresholds 0.50..0.95 step 0.05)."""
    if thresholds is None:
        thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    aps = {}
    for t in thresholds:
        flags_all, n_gt = [], 0
        for iid in sorted(gt.keys()):
            gts = [g["bbox"] for g in gt.get(iid, [])]
            n_gt += len(gts)
            p = sorted(preds.get(iid, []), key=lambda x: -x["score"])[:max_dets]
            flags, _ = _match_image(gts, p, t)
            flags_all.extend(flags)
        aps[f"{t:.2f}"] = round(_ap_from_flags(flags_all, n_gt), 4)
    return round(float(np.mean(list(aps.values()))), 4), aps


def measure_inference(model_fn, images: list[np.ndarray], warmup: int = 2) -> dict:
    """Measure single-image latency (ms) for a callable(img_bgr)->(dets, ms)."""
    for im in images[:warmup]:
        model_fn(im)
    times = []
    for im in images:
        t0 = time.perf_counter()
        model_fn(im)
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "inference_ms": round(float(arr.mean()), 2),
        "inference_ms_median": round(float(np.median(arr)), 2),
        "inference_ms_p95": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / float(arr.mean()), 2) if arr.mean() > 0 else 0.0,
        "n_images": int(len(arr)),
    }


def load_test_images(limit: int | None = None) -> list[tuple[str, np.ndarray]]:
    ids = [l.strip() for l in (C.SPLITS_DIR / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit:
        ids = ids[:limit]
    out = []
    for iid in ids:
        img = cv2.imread(str(C.IMAGES_DIR / f"{iid}.jpg"))
        if img is not None:
            out.append((iid, img))
    return out


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
