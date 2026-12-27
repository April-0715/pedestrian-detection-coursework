"""Build an external (unseen) WiderPerson evaluation set from the 600 validation
images that were NOT sampled for training/validation/testing in the main corpus.

prepare_datasets.py sampled 400/1000 WiderPerson rows with numpy default_rng(SEED=42);
this script reproduces that sampling exactly and exports the remaining 600 rows as
`ext_*` images/labels/annotations under data/processed_external/.

Usage: python -m src.preprocessing.prepare_external_eval
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config as C
from src.preprocessing.prepare_datasets import clean_boxes, density_type, scale_type

EXT_DIR = C.DATA_DIR / "processed_external"


def main() -> None:
    C.ensure_dirs()
    img_dir = EXT_DIR / "images"
    lbl_dir = EXT_DIR / "labels"
    ann_dir = EXT_DIR / "annotations"
    for d in (img_dir, lbl_dir, ann_dir):
        d.mkdir(parents=True, exist_ok=True)

    tbl = pq.read_table(C.WIDER_PERSON_PARQUET)
    rows = tbl.to_pylist()
    n = len(rows)
    rng = np.random.default_rng(C.SEED)
    sampled = set(rng.choice(n, size=min(C.WP_SAMPLE_IMAGES, n), replace=False).tolist())
    remaining = [i for i in range(n) if i not in sampled]

    ann_rows = []
    type_counter = Counter()
    kept_boxes = 0
    for idx in remaining:
        r = rows[idx]
        arr = np.frombuffer(r["image"]["bytes"], dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        objs = r["objects"] or {}
        bboxes = objs.get("bbox") or []
        cats = objs.get("category") or []
        raw_boxes = []
        for (bx, by, bw, bh), cat in zip(bboxes, cats):
            cname = C.WP_CATEGORY_MAP.get(int(cat), f"cat-{cat}")
            raw_boxes.append({
                "x1": float(bx), "y1": float(by), "x2": float(bx + bw), "y2": float(by + bh),
                "category": cname,
                "occluded": cname == "partially-visible-person",
                "visibility": 0.5 if cname == "partially-visible-person" else 1.0,
            })
        boxes, _ = clean_boxes(raw_boxes, w, h)
        stem = Path(r["image"]["path"]).stem if r["image"]["path"] else f"{idx:05d}"
        img_id = f"ext_{stem}"
        cv2.imwrite(str(img_dir / f"{img_id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        label_lines = []
        for i, b in enumerate(boxes):
            bw, bh = b["x2"] - b["x1"], b["y2"] - b["y1"]
            label_lines.append(
                f"0 {(b['x1'] + b['x2']) / 2 / w:.6f} {(b['y1'] + b['y2']) / 2 / h:.6f} {bw / w:.6f} {bh / h:.6f}")
            st = scale_type(bh, h)
            type_counter[b["category"]] += 1
            ann_rows.append({
                "image_id": img_id, "dataset": "WiderPerson-external", "source_file": r["image"]["path"] or stem,
                "width": w, "height": h, "bbox_id": i,
                "x1": round(b["x1"], 1), "y1": round(b["y1"], 1), "x2": round(b["x2"], 1), "y2": round(b["y2"], 1),
                "box_w": round(bw, 1), "box_h": round(bh, 1), "category": b["category"],
                "occluded": bool(b["occluded"]), "visibility": round(float(b.get("visibility", 1.0)), 2),
                "scale_type": st, "rel_height": round(bh / h, 4), "image_density": density_type(len(boxes)),
            })
        (lbl_dir / f"{img_id}.txt").write_text("\n".join(label_lines), encoding="utf-8")
        kept_boxes += len(boxes)

    ann = pd.DataFrame(ann_rows)
    ann.to_csv(ann_dir / "external_annotations.csv", index=False, encoding="utf-8-sig")
    summary = {
        "dataset": "WiderPerson-external (unseen 600 images)",
        "source": "finedet/widerperson validation parquet, rows not sampled by prepare_datasets (rng seed=42)",
        "images": int(ann["image_id"].nunique()) if len(ann) else 0,
        "boxes": int(kept_boxes),
        "types": dict(type_counter),
        "note": "Never used for training/validation/test in the main corpus; serves as an external generalization sample.",
    }
    (EXT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[external] images={summary['images']} boxes={summary['boxes']} types={summary['types']}", flush=True)


if __name__ == "__main__":
    main()
