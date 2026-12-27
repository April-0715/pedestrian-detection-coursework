"""Train a classical HOG + linear SVM pedestrian detector (baseline / v2 with hard-negative mining).

v1.0 baseline: 900 random-crop positives + 3200 random negatives, no mining.
v2 improvement (default): jittered positives (1600) + random negatives (3600) + hard-negative
mining over 80 training images (top false-positive windows) -> recalibrated LinearSVC.

Usage:
    python -m src.algorithms.hog_svm.train_hog_svm                 # v2 with mining (default)
    python -m src.algorithms.hog_svm.train_hog_svm --mine 0        # v1.0-like baseline
    python -m src.algorithms.hog_svm.train_hog_svm --tag hog_svm_v2 --info-name hog_train_info_v2.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common import config as C

WIN = (64, 128)
HOG_PARAMS = dict(winSize=WIN, blockSize=(16, 16), blockStride=(8, 8), cellSize=(8, 8), nbins=9)
STRIDE = 24
SCALES = [0.75, 1.0, 1.25]
MAX_SIDE = 640


def make_hog() -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(WIN, (16, 16), (8, 8), (8, 8), 9)


def hog_feat(gray_crop: np.ndarray, hog: cv2.HOGDescriptor) -> np.ndarray:
    return hog.compute(gray_crop).ravel()


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45, top_k: int = 100):
    if len(boxes) == 0:
        return boxes, scores
    xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
    idx = cv2.dnn.NMSBoxes(xywh, scores.astype(float).tolist(), score_threshold=0.0, nms_threshold=iou_thr)
    idx = np.array(idx).reshape(-1)[:top_k] if len(idx) else np.array([], dtype=int)
    return boxes[idx], scores[idx]


def sliding_window_predict(bgr: np.ndarray, clf, hog: cv2.HOGDescriptor, conf_min: float = 0.02):
    """Multi-scale sliding-window HOG detection with NMS; returns [(bbox, score)]."""
    h0, w0 = bgr.shape[:2]
    scale0 = min(1.0, MAX_SIDE / max(h0, w0))
    base = cv2.resize(bgr, (int(w0 * scale0), int(h0 * scale0))) if scale0 < 1.0 else bgr
    gray0 = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    boxes, scores = [], []
    for s in SCALES:
        if abs(s - 1.0) < 1e-6:
            gray, sc = gray0, scale0
        else:
            nw, nh = max(int(gray0.shape[1] * s), 64), max(int(gray0.shape[0] * s), 128)
            gray = cv2.resize(gray0, (nw, nh))
            sc = scale0 * (nw / gray0.shape[1])
        H, W = gray.shape[:2]
        if H < WIN[1] or W < WIN[0]:
            continue
        feats, wboxes = [], []
        for y in range(0, H - WIN[1] + 1, STRIDE):
            for x in range(0, W - WIN[0] + 1, STRIDE):
                crop = gray[y:y + WIN[1], x:x + WIN[0]]
                feats.append(hog_feat(crop, hog))
                wboxes.append([x / sc, y / sc, (x + WIN[0]) / sc, (y + WIN[1]) / sc])
        if not feats:
            continue
        X = np.asarray(feats, dtype=np.float32)
        probs = clf.predict_proba(X)[:, 1]
        keep = probs >= conf_min
        if keep.any():
            boxes.extend(np.asarray(wboxes, dtype=np.float32)[keep])
            scores.extend(probs[keep])
    if not boxes:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if len(scores) > 1500:
        top = np.argsort(-scores)[:1500]
        boxes, scores = boxes[top], scores[top]
    boxes, scores = nms_boxes(boxes, scores, iou_thr=0.45, top_k=100)
    return [{"bbox": [float(v) for v in b], "score": float(s)} for b, s in zip(boxes, scores)]


def _iou_xyxy(a, bs) -> np.ndarray:
    if len(bs) == 0:
        return np.zeros((0,), dtype=np.float32)
    bs = np.asarray(bs, dtype=np.float32)
    ix1 = np.maximum(a[0], bs[:, 0]); iy1 = np.maximum(a[1], bs[:, 1])
    ix2 = np.minimum(a[2], bs[:, 2]); iy2 = np.minimum(a[3], bs[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def collect_features(gray: np.ndarray, boxes: np.ndarray, hog, stride: int = STRIDE, scales=SCALES, max_side: int = MAX_SIDE):
    """Extract sliding-window features (same geometry as sliding_window_predict)."""
    h0, w0 = gray.shape[:2]
    scale0 = min(1.0, max_side / max(h0, w0))
    base = cv2.resize(gray, (int(w0 * scale0), int(h0 * scale0))) if scale0 < 1.0 else gray
    feats, wboxes = [], []
    for s in scales:
        if abs(s - 1.0) < 1e-6:
            g, sc = base, scale0
        else:
            nw, nh = max(int(base.shape[1] * s), 64), max(int(base.shape[0] * s), 128)
            g = cv2.resize(base, (nw, nh))
            sc = scale0 * (nw / base.shape[1])
        H, W = g.shape[:2]
        if H < WIN[1] or W < WIN[0]:
            continue
        for y in range(0, H - WIN[1] + 1, stride):
            for x in range(0, W - WIN[0] + 1, stride):
                feats.append(hog_feat(g[y:y + WIN[1], x:x + WIN[0]], hog))
                wboxes.append([x / sc, y / sc, (x + WIN[0]) / sc, (y + WIN[1]) / sc])
    if not feats:
        return np.zeros((0, hog.getDescriptorSize()), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)
    return np.asarray(feats, dtype=np.float32), np.asarray(wboxes, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="hog_svm", help="output model dir under models/<tag>")
    ap.add_argument("--info-name", default="hog_train_info.json")
    ap.add_argument("--mine", type=int, default=80, help="number of training images for hard-negative mining (0 disables)")
    ap.add_argument("--mine-negatives", type=int, default=1500)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    C.ensure_dirs()
    random.seed(C.SEED)
    np.random.seed(C.SEED)
    rng = np.random.default_rng(C.SEED)
    t0 = time.perf_counter()

    ann = pd.read_csv(C.ANNOT_DIR / "pedestrian_annotations.csv")
    train_ids = [l.strip() for l in (C.SPLITS_DIR / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    ann = ann[ann["image_id"].isin(set(train_ids))]
    by_img = {iid: g for iid, g in ann.groupby("image_id")}
    hog = make_hog()
    dim = hog.getDescriptorSize()
    print(f"[hog] descriptor dim={dim}; train images={len(train_ids)}; mine_images={args.mine}", flush=True)

    # ---- positives: GT crops resized to 64x128, with light context jitter + horizontal flip ----
    pos_feats = []
    caps = 1600
    ids = list(train_ids)
    random.shuffle(ids)
    for iid in ids:
        if len(pos_feats) >= caps:
            break
        img = cv2.imread(str(C.IMAGES_DIR / f"{iid}.jpg"))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = by_img.get(iid)
        if g is None:
            continue
        H, W = gray.shape[:2]
        for row in g.itertuples(index=False):
            if row.box_w < 6 or row.box_h < 12:
                continue
            bw, bh = row.box_w, row.box_h
            for _ in range(2):  # original + jittered crop
                jx, jy = rng.uniform(0.04, 0.14), rng.uniform(0.04, 0.14)
                x1 = int(max(0, row.x1 - bw * jx)); y1 = int(max(0, row.y1 - bh * jy))
                x2 = int(min(W, row.x2 + bw * jx)); y2 = int(min(H, row.y2 + bh * jy))
                crop = gray[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                crop = cv2.resize(crop, WIN)
                pos_feats.append(hog_feat(crop, hog))
                pos_feats.append(hog_feat(cv2.flip(crop, 1), hog))
                if len(pos_feats) >= caps:
                    break
            if len(pos_feats) >= caps:
                break
    pos_feats = np.asarray(pos_feats, dtype=np.float32)

    # ---- random negatives ----
    neg_feats = []
    neg_caps = 3600
    for iid in ids:
        if len(neg_feats) >= neg_caps:
            break
        img = cv2.imread(str(C.IMAGES_DIR / f"{iid}.jpg"))
        if img is None:
            continue
        H, W = img.shape[:2]
        if H < 64 or W < 32:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = by_img.get(iid)
        gt_boxes = g[["x1", "y1", "x2", "y2"]].to_numpy() if g is not None else np.zeros((0, 4))
        tries = got = 0
        while got < 10 and tries < 60 and len(neg_feats) < neg_caps:
            tries += 1
            h = int(rng.integers(48, min(160, H)))
            w = int(h * rng.uniform(0.45, 0.65))
            if w >= W - 2:
                continue
            x = int(rng.integers(0, W - w)); y = int(rng.integers(0, H - h))
            box = np.array([x, y, x + w, y + h], dtype=np.float32)
            if len(gt_boxes) and float(_iou_xyxy(box, gt_boxes).max()) > 0.2:
                continue
            crop = gray[y:y + h, x:x + w]
            neg_feats.append(hog_feat(cv2.resize(crop, WIN), hog))
            got += 1
    neg_feats = np.asarray(neg_feats, dtype=np.float32)
    print(f"[hog] base positives={len(pos_feats)} random negatives={len(neg_feats)}", flush=True)

    X = np.vstack([pos_feats, neg_feats])
    y = np.concatenate([np.ones(len(pos_feats), dtype=int), np.zeros(len(neg_feats), dtype=int)])
    base_clf = LinearSVC(C=0.005, class_weight="balanced", max_iter=3000, dual="auto", random_state=C.SEED)
    base_clf.fit(X, y)

    # ---- hard-negative mining: top-scoring false windows on training images ----
    hard_feats, hard_boxes = [], []
    if args.mine > 0:
        tm = time.perf_counter()
        mine_ids = list(train_ids)
        random.shuffle(mine_ids)
        mine_ids = mine_ids[: args.mine]
        cand = []  # (score, iid, box)
        for iid in mine_ids:
            img = cv2.imread(str(C.IMAGES_DIR / f"{iid}.jpg"))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            g = by_img.get(iid)
            gt_boxes = g[["x1", "y1", "x2", "y2"]].to_numpy() if g is not None else np.zeros((0, 4))
            feats, wboxes = collect_features(gray, gt_boxes, hog, stride=STRIDE, scales=[0.75, 1.0, 1.25])
            if len(feats) == 0:
                continue
            scores = base_clf.decision_function(feats)
            order = np.argsort(-scores)[:300]
            added = 0
            for j in order:
                box = wboxes[j]
                if len(gt_boxes) and float(_iou_xyxy(box, gt_boxes).max()) >= 0.25:
                    continue
                cand.append((float(scores[j]), iid, box))
                if added >= 30:
                    break
                added += 1
        cand.sort(key=lambda t: -t[0])
        cand = cand[: args.mine_negatives]
        # extract features for selected hard negatives
        by_iid = {}
        for sc, iid, box in cand:
            by_iid.setdefault(iid, []).append(box)
        for iid, boxes in by_iid.items():
            img = cv2.imread(str(C.IMAGES_DIR / f"{iid}.jpg"))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            for box in boxes:
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(gray.shape[1], max(x1 + 8, x2)), min(gray.shape[0], max(y1 + 8, y2))
                crop = gray[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                hard_feats.append(hog_feat(cv2.resize(crop, WIN), hog))
        hard_feats = np.asarray(hard_feats, dtype=np.float32) if hard_feats else np.zeros((0, dim), dtype=np.float32)
        print(f"[hog] hard-negative mining: {len(hard_feats)} hard negatives from {len(mine_ids)} images "
              f"in {time.perf_counter()-tm:.1f}s", flush=True)

    if len(hard_feats):
        X2 = np.vstack([X, hard_feats])
        y2 = np.concatenate([y, np.zeros(len(hard_feats), dtype=int)])
    else:
        X2, y2 = X, y
    svm = LinearSVC(C=0.005, class_weight="balanced", max_iter=4000, dual="auto", random_state=C.SEED)
    clf = CalibratedClassifierCV(svm, method="sigmoid", cv=3)
    clf.fit(X2, y2)
    train_sec = time.perf_counter() - t0

    out_dir = C.MODELS_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "hog_svm.pkl"
    with model_path.open("wb") as f:
        pickle.dump({"clf": clf, "win": WIN, "hog_params": HOG_PARAMS,
                     "stride": STRIDE, "scales": SCALES, "max_side": MAX_SIDE}, f)
    info = {
        "model": "HOG + Linear SVM" + (" (hard-negative mining)" if len(hard_feats) else ""),
        "framework": "OpenCV HOGDescriptor + scikit-learn",
        "tag": args.tag,
        "train_images": len(train_ids),
        "positives": int(len(pos_feats)),
        "negatives": int(len(neg_feats)),
        "hard_negatives": int(len(hard_feats)) if len(hard_feats) else 0,
        "hard_negative_mining": bool(len(hard_feats)),
        "mine_images": int(args.mine),
        "feature_dim": int(dim),
        "train_time_sec": round(train_sec, 1),
        "weights": str(model_path),
    }
    (C.METRICS_DIR / args.info_name).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[hog] trained in {train_sec:.1f}s -> {model_path} "
          f"(pos={len(pos_feats)}, neg={len(neg_feats)}, hard={len(hard_feats)})", flush=True)


if __name__ == "__main__":
    main()
