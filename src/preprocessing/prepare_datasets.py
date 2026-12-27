"""v0.2 data engineering: unify 3 open-source pedestrian datasets into one
YOLO-format corpus, clean annotations, build stratified splits, compute
statistics, and generate figures.

Datasets:
  * Penn-Fudan Pedestrian Database (170 images, PASCAL-style bbox annotations)
  * MOT17 (MOT17-02/04 FRCNN public detection sequences, pedestrian GT boxes)
  * WiderPerson validation split (1000 images, 4 person categories)

Usage:  python -m src.preprocessing.prepare_datasets
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config as C


def log(msg: str) -> None:
    print(f"[prepare] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Dataset readers
# ---------------------------------------------------------------------------
def read_penn_fudan() -> list[dict]:
    base = C.PENN_FUDAN_RAW
    img_dir, ann_dir = base / "PNGImages", base / "Annotation"
    pat = re.compile(
        r"Bounding box for object \d+ .*?\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)"
    )
    records = []
    for p in sorted(img_dir.glob("*.png")):
        ann = ann_dir / f"{p.stem}.txt"
        text = ann.read_text(encoding="latin-1") if ann.exists() else ""
        boxes = []
        for m in pat.finditer(text):
            x1, y1, x2, y2 = map(int, m.groups())
            boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                          "category": "pedestrian", "occluded": False, "visibility": 1.0})
        records.append({
            "image_id": f"pf_{p.stem}",
            "dataset": "Penn-Fudan",
            "source_file": p.name,
            "image_path": p,
            "boxes": boxes,
        })
    return records


def read_mot17() -> tuple[list[dict], list[str]]:
    records, used_seqs = [], []
    if not C.MOT17_RAW.exists():
        return records, used_seqs
    for seq_dir in sorted(C.MOT17_RAW.glob("MOT17-*")):
        gt_path = seq_dir / "gt" / "gt.txt"
        img_dir = seq_dir / "img1"
        imgs = sorted(img_dir.glob("*.jpg")) if img_dir.exists() else []
        # Skip incomplete sequences (background download may still be running)
        if not gt_path.exists() or len(imgs) < 150:
            log(f"skip incomplete MOT17 sequence {seq_dir.name} ({len(imgs)} imgs)")
            continue
        used_seqs.append(seq_dir.name)
        by_frame: dict[int, list[dict]] = defaultdict(list)
        with gt_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 9:
                    continue
                frame = int(float(parts[0]))
                x, y, w, h = map(float, parts[2:6])
                conf, cls, vis = float(parts[6]), int(float(parts[7])), float(parts[8])
                # MOT17: class 1 = pedestrian, conf 1 = active GT
                if cls == 1 and conf == 1.0:
                    by_frame[frame].append({
                        "x1": x, "y1": y, "x2": x + w, "y2": y + h,
                        "category": "pedestrian", "occluded": vis < 0.6, "visibility": vis,
                    })
        seq_short = seq_dir.name.split("-")[1]  # "02", "04"
        for frame in sorted(by_frame):
            if frame % C.MOT17_FRAME_STEP != 0:
                continue
            img_path = img_dir / f"{frame:06d}.jpg"
            if not img_path.exists():
                continue
            records.append({
                "image_id": f"mot17_{seq_short}_{frame:06d}",
                "dataset": "MOT17",
                "source_file": f"{seq_dir.name}/img1/{img_path.name}",
                "image_path": img_path,
                "boxes": by_frame[frame],
            })
    return records, used_seqs


def read_wider_person() -> tuple[list[dict], dict, list[dict]]:
    """Return sampled image records, full-split stats, and type counter."""
    tbl = pq.read_table(C.WIDER_PERSON_PARQUET)
    rows = tbl.to_pylist()
    n = len(rows)
    rng = np.random.default_rng(C.SEED)
    chosen = set(rng.choice(n, size=min(C.WP_SAMPLE_IMAGES, n), replace=False).tolist())

    # Full-split statistics (use annotations of all 1000 images)
    full_types = Counter()
    full_boxes = 0
    for r in rows:
        objs = r["objects"] or {}
        bboxes = objs.get("bbox") or []
        cats = objs.get("category") or []
        for cat in cats:
            full_types[C.WP_CATEGORY_MAP.get(int(cat), f"cat-{cat}")] += 1
        full_boxes += len(bboxes)
    full_stats = {
        "images": n,
        "boxes": full_boxes,
        "types": dict(full_types),
    }

    records = []
    for idx in sorted(chosen):
        r = rows[idx]
        arr = np.frombuffer(r["image"]["bytes"], dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        objs = r["objects"] or {}
        bboxes = objs.get("bbox") or []
        cats = objs.get("category") or []
        boxes = []
        for (bx, by, bw, bh), cat in zip(bboxes, cats):
            cname = C.WP_CATEGORY_MAP.get(int(cat), f"cat-{cat}")
            boxes.append({
                "x1": float(bx), "y1": float(by),
                "x2": float(bx + bw), "y2": float(by + bh),
                "category": cname,
                "occluded": cname == "partially-visible-person",
                "visibility": 0.5 if cname == "partially-visible-person" else 1.0,
            })
        stem = Path(r["image"]["path"]).stem if r["image"]["path"] else f"{idx:05d}"
        records.append({
            "image_id": f"wp_{stem}",
            "dataset": "WiderPerson",
            "source_file": r["image"]["path"] or stem,
            "image_path": None,
            "image_array": img,
            "boxes": boxes,
        })
    return records, full_stats, rows


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------
def clean_boxes(boxes: list[dict], w: int, h: int) -> tuple[list[dict], dict]:
    kept, stats = [], {"raw": len(boxes), "clipped": 0, "dropped_small": 0, "dropped_invalid": 0}
    for b in boxes:
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        nx1, ny1 = max(0.0, min(x1, x2)), max(0.0, min(y1, y2))
        nx2, ny2 = min(float(w), max(x1, x2)), min(float(h), max(y1, y2))
        if (nx1, ny1, nx2, ny2) != (x1, y1, x2, y2):
            stats["clipped"] += 1
        bw, bh = nx2 - nx1, ny2 - ny1
        if bw <= 1 or bh <= 1 or bw * bh < 16:
            stats["dropped_invalid"] += 1
            continue
        if bw < 4 or bh < 8:
            stats["dropped_small"] += 1
            continue
        nb = dict(b)
        nb.update({"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2})
        kept.append(nb)
    return kept, stats


def scale_type(box_h: float, img_h: int) -> str:
    ratio = box_h / max(img_h, 1)
    if ratio < 0.10:
        return "small"
    if ratio < 0.30:
        return "medium"
    return "large"


def density_type(n: int) -> str:
    if n <= 1:
        return "single"
    if n <= 4:
        return "few"
    return "crowd"


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    C.ensure_dirs()
    log("reading raw datasets ...")
    pf = read_penn_fudan()
    mot, mot_seqs = read_mot17()
    wp, wp_full, _ = read_wider_person()
    log(f"penn={len(pf)} mot17={len(mot)} (seqs={mot_seqs}) widerperson_sampled={len(wp)}")

    all_records = pf + mot + wp
    rng = np.random.default_rng(C.SEED)

    annotation_rows = []
    split_map: dict[str, list[str]] = defaultdict(list)
    cleaning = defaultdict(lambda: {"images_in": 0, "images_dropped": 0, "raw_boxes": 0,
                                    "kept_boxes": 0, "clipped": 0, "dropped_small": 0,
                                    "dropped_invalid": 0, "duplicates": 0})
    hashes = set()
    dataset_overview = defaultdict(lambda: {"images": 0, "pedestrians": 0, "max_per_image": 0,
                                            "boxes_by_type": Counter(), "scale": Counter(),
                                            "density": Counter(), "occluded": 0})
    per_image_counts = defaultdict(list)
    saved_ids = []

    # ---- clean + save images/labels ----
    for rec in all_records:
        ds = rec["dataset"]
        cl = cleaning[ds]
        cl["images_in"] += 1
        if "image_array" in rec:
            img = rec["image_array"]
        else:
            img = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
        if img is None:
            cl["images_dropped"] += 1
            continue
        h, w = img.shape[:2]
        boxes, bstat = clean_boxes(rec["boxes"], w, h)
        cl["raw_boxes"] += bstat["raw"]
        cl["kept_boxes"] += len(boxes)
        cl["clipped"] += bstat["clipped"]
        cl["dropped_small"] += bstat["dropped_small"]
        cl["dropped_invalid"] += bstat["dropped_invalid"]

        # exact duplicate guard on downscaled grayscale thumbnail
        thumb = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (32, 32))
        digest = hashlib.md5(thumb.tobytes()).hexdigest()
        if digest in hashes:
            cl["duplicates"] += 1
            cl["images_dropped"] += 1
            continue
        hashes.add(digest)

        img_id = rec["image_id"]
        out_img = C.IMAGES_DIR / f"{img_id}.jpg"
        cv2.imwrite(str(out_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # YOLO labels
        label_lines = []
        for i, b in enumerate(boxes):
            bw, bh = b["x2"] - b["x1"], b["y2"] - b["y1"]
            cx, cy = (b["x1"] + b["x2"]) / 2.0 / w, (b["y1"] + b["y2"]) / 2.0 / h
            label_lines.append(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
            st = scale_type(bh, h)
            annotation_rows.append({
                "image_id": img_id, "dataset": ds, "source_file": rec["source_file"],
                "width": w, "height": h, "bbox_id": i,
                "x1": round(b["x1"], 1), "y1": round(b["y1"], 1),
                "x2": round(b["x2"], 1), "y2": round(b["y2"], 1),
                "box_w": round(bw, 1), "box_h": round(bh, 1),
                "category": b["category"], "occluded": bool(b["occluded"]),
                "visibility": round(float(b.get("visibility", 1.0)), 2),
                "scale_type": st, "rel_height": round(bh / h, 4),
                "image_density": density_type(len(boxes)),
            })
            ov = dataset_overview[ds]
            ov["boxes_by_type"][b["category"]] += 1
            ov["scale"][st] += 1
            ov["occluded"] += int(bool(b["occluded"]))
        (C.LABELS_DIR / f"{img_id}.txt").write_text("\n".join(label_lines), encoding="utf-8")

        ov = dataset_overview[ds]
        ov["images"] += 1
        ov["pedestrians"] += len(boxes)
        ov["max_per_image"] = max(ov["max_per_image"], len(boxes))
        ov["density"][density_type(len(boxes))] += 1
        per_image_counts[ds].append(len(boxes))
        saved_ids.append((ds, img_id))

    # ---- stratified splits per dataset ----
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for ds in sorted({d for d, _ in saved_ids}):
        ids = sorted(i for d, i in saved_ids if d == ds)
        rng.shuffle(ids)
        n = len(ids)
        n_train = int(round(n * C.SPLIT_RATIOS[0]))
        n_val = int(round(n * C.SPLIT_RATIOS[1]))
        n_train = min(n_train, max(1, n - 2))
        n_val = max(1, min(n_val, n - n_train - 1))
        parts = {"train": ids[:n_train], "val": ids[n_train:n_train + n_val],
                 "test": ids[n_train + n_val:]}
        for k, v in parts.items():
            splits[k].extend(v)
        log(f"split {ds}: total={n} train={len(parts['train'])} val={len(parts['val'])} test={len(parts['test'])}")

    for name, ids in splits.items():
        (C.SPLITS_DIR / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        # absolute path list for ultralytics
        (C.SPLITS_DIR / f"{name}_abs.txt").write_text(
            "\n".join(str(C.IMAGES_DIR / f"{i}.jpg") for i in ids) + "\n", encoding="utf-8")

    # YOLO dataset yaml
    yaml_text = (
        f"path: {C.PROCESSED_DIR.as_posix()}\n"
        f"train: splits/train_abs.txt\n"
        f"val: splits/val_abs.txt\n"
        f"test: splits/test_abs.txt\n"
        f"nc: 1\n"
        f"names: ['person']\n"
    )
    (C.PROCESSED_DIR / "pedestrian.yaml").write_text(yaml_text, encoding="utf-8")

    # ---- unified annotation csv ----
    ann = pd.DataFrame(annotation_rows)
    ann.to_csv(C.ANNOT_DIR / "pedestrian_annotations.csv", index=False, encoding="utf-8-sig")
    log(f"annotation rows={len(ann)} saved to {C.ANNOT_DIR}")

    # ---- statistics ----
    overview_rows, type_rows, scale_rows, density_rows = [], [], [], []
    for ds in sorted(dataset_overview):
        ov = dataset_overview[ds]
        counts = per_image_counts[ds]
        overview_rows.append({
            "dataset": ds, "images": ov["images"], "pedestrians": ov["pedestrians"],
            "avg_per_image": round(float(np.mean(counts)), 2) if counts else 0.0,
            "max_per_image": ov["max_per_image"],
            "single_images": ov["density"].get("single", 0),
            "few_images": ov["density"].get("few", 0),
            "crowd_images": ov["density"].get("crowd", 0),
            "occluded_boxes": ov["occluded"],
        })
        for cat, cnt in sorted(ov["boxes_by_type"].items()):
            type_rows.append({"dataset": ds, "category": cat, "count": cnt})
        tot_s = sum(ov["scale"].values()) or 1
        for st in ["small", "medium", "large"]:
            scale_rows.append({"dataset": ds, "scale": st, "count": ov["scale"].get(st, 0),
                               "ratio": round(ov["scale"].get(st, 0) / tot_s, 4)})
        tot_d = sum(ov["density"].values()) or 1
        for dt in ["single", "few", "crowd"]:
            density_rows.append({"dataset": ds, "density": dt,
                                 "images": ov["density"].get(dt, 0),
                                 "ratio": round(ov["density"].get(dt, 0) / tot_d, 4)})
    pd.DataFrame(overview_rows).to_csv(C.STATS_DIR / "dataset_overview.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(type_rows).to_csv(C.STATS_DIR / "pedestrian_types.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(scale_rows).to_csv(C.STATS_DIR / "scale_distribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(density_rows).to_csv(C.STATS_DIR / "density_distribution.csv", index=False, encoding="utf-8-sig")

    total_imgs = sum(r["images"] for r in overview_rows)
    total_peds = sum(r["pedestrians"] for r in overview_rows)
    splits_summary = {}
    for name, ids in splits.items():
        per_ds = Counter(next(d for d, i in saved_ids if i == x) for x in ids)
        splits_summary[name] = {"total": len(ids), **dict(per_ds)}

    summary = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "totals": {"datasets": len(overview_rows), "images": total_imgs, "pedestrians": total_peds,
                   "avg_per_image": round(total_peds / max(total_imgs, 1), 2)},
        "overview": overview_rows,
        "pedestrian_types": type_rows,
        "scale_distribution": scale_rows,
        "density_distribution": density_rows,
        "widerperson_full_split": wp_full,
        "cleaning": {k: dict(v) for k, v in cleaning.items()},
        "splits": splits_summary,
        "mot17_sequences": mot_seqs,
        "definitions": {
            "scale": "bbox height / image height: small<0.10, medium 0.10-0.30, large>0.30",
            "density": "pedestrians per image: single=1, few=2-4, crowd>=5",
            "occluded": "MOT17 visibility<0.6 or WiderPerson partially-visible-person",
        },
    }
    (C.STATS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"total images={total_imgs}, pedestrians={total_peds}, splits={splits_summary}")

    # ---- demo video + sample images for dashboard ----
    make_demo_assets()
    # ---- figures ----
    make_figures(summary, ann)
    # ---- offline augmentation demo ----
    make_augmented_demo(splits["train"])

    log("done.")


def make_demo_assets() -> None:
    """Build a short demo video from MOT17-02 frames and copy sample images."""
    seq = C.MOT17_RAW / "MOT17-02-FRCNN" / "img1"
    if not seq.exists():
        alt = sorted(C.MOT17_RAW.glob("MOT17-*/img1"))
        seq = alt[0] if alt else None
    if seq and seq.exists():
        imgs = sorted(seq.glob("*.jpg"))[:150]
        if imgs:
            first = cv2.imread(str(imgs[0]))
            h, w = first.shape[:2]
            s = 960.0 / w
            size = (960, int(h * s / 2) * 2)
            out = C.SAMPLES_DIR / "demo_pedestrians.mp4"
            vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, size)
            for p in imgs:
                fr = cv2.imread(str(p))
                vw.write(cv2.resize(fr, size))
            vw.release()
            log(f"demo video: {out} ({len(imgs)} frames)")
    # sample images (one per dataset, from processed)
    picks = ["pf_FudanPed00001", "wp_0001", "mot17_02_000010"]
    for pid in picks:
        src = C.IMAGES_DIR / f"{pid}.jpg"
        if src.exists():
            cv2.imwrite(str(C.SAMPLES_DIR / f"sample_{pid}.jpg"), cv2.imread(str(src)))
    # also grab a widerperson sample if naming differs
    wp_imgs = sorted(C.IMAGES_DIR.glob("wp_*.jpg"))[:1]
    if wp_imgs:
        cv2.imwrite(str(C.SAMPLES_DIR / "sample_widerperson.jpg"), cv2.imread(str(wp_imgs[0])))
    pf_imgs = sorted(C.IMAGES_DIR.glob("pf_*.jpg"))[:1]
    if pf_imgs:
        cv2.imwrite(str(C.SAMPLES_DIR / "sample_penn_fudan.jpg"), cv2.imread(str(pf_imgs[0])))
    mot_imgs = sorted(C.IMAGES_DIR.glob("mot17_*.jpg"))[:1]
    if mot_imgs:
        cv2.imwrite(str(C.SAMPLES_DIR / "sample_mot17.jpg"), cv2.imread(str(mot_imgs[0])))


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def make_figures(summary: dict, ann: pd.DataFrame) -> None:
    plt = _setup_matplotlib()
    colors = {"Penn-Fudan": "#4e79a7", "MOT17": "#f28e2b", "WiderPerson": "#59a14f"}
    ov = pd.DataFrame(summary["overview"])

    # Fig 1: dataset overview (images + pedestrians)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    bars = axes[0].bar(ov["dataset"], ov["images"], color=[colors.get(d, "#888") for d in ov["dataset"]])
    axes[0].set_title("Images per dataset")
    axes[0].set_ylabel("images")
    axes[0].bar_label(bars, fontsize=9)
    bars = axes[1].bar(ov["dataset"], ov["pedestrians"], color=[colors.get(d, "#888") for d in ov["dataset"]])
    axes[1].set_title("Pedestrian boxes per dataset")
    axes[1].set_ylabel("boxes")
    axes[1].bar_label(bars, fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_dataset_overview.png", dpi=150)
    plt.close(fig)

    # Fig 2: pedestrian types (WiderPerson full validation set)
    wp_types = summary["widerperson_full_split"]["types"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    names = list(wp_types.keys())
    vals = [wp_types[k] for k in names]
    order = np.argsort(vals)[::-1]
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]
    b = ax.barh(names[::-1], vals[::-1], color=["#59a14f", "#76b7b2", "#edc948", "#e15759", "#b07aa1", "#9c755f"][:len(names)])
    ax.set_title("WiderPerson validation: pedestrian types (full 1000 images)")
    ax.set_xlabel("annotated instances")
    ax.bar_label(b, fontsize=9, padding=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_pedestrian_types.png", dpi=150)
    plt.close(fig)

    # Fig 3: scale distribution grouped bar (percent)
    sc = pd.DataFrame(summary["scale_distribution"])
    pivot = sc.pivot(index="dataset", columns="scale", values="ratio").reindex(columns=["small", "medium", "large"]).fillna(0) * 100
    ax = pivot.plot(kind="bar", figsize=(8, 4.2), color=["#a0cbe8", "#ffbe7d", "#8cd17d"], width=0.72)
    ax.set_title("Pedestrian scale distribution by dataset (% of boxes)")
    ax.set_ylabel("percentage (%)")
    ax.legend(title="scale (rel. bbox height)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=0)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.1f", fontsize=7, padding=1)
    plt.tight_layout()
    plt.savefig(C.FIGURES_DIR / "fig_scale_distribution.png", dpi=150)
    plt.close()

    # Fig 4: density distribution (percent of images)
    de = pd.DataFrame(summary["density_distribution"])
    pivot = de.pivot(index="dataset", columns="density", values="ratio").reindex(columns=["single", "few", "crowd"]).fillna(0) * 100
    ax = pivot.plot(kind="bar", figsize=(8, 4.2), color=["#b8d8be", "#fdc086", "#beaed4"], width=0.72)
    ax.set_title("Scene density distribution by dataset (% of images)")
    ax.set_ylabel("percentage (%)")
    ax.legend(title="persons per image")
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=0)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.1f", fontsize=7, padding=1)
    plt.tight_layout()
    plt.savefig(C.FIGURES_DIR / "fig_density_distribution.png", dpi=150)
    plt.close()

    # Fig 5: per-image pedestrian count histogram
    fig, ax = plt.subplots(figsize=(8, 4))
    for ds in ov["dataset"]:
        vals = ann[ann["dataset"] == ds].groupby("image_id").size().reindex(
            ann[ann["dataset"] == ds]["image_id"].unique(), fill_value=0)
        ax.hist(vals, bins=range(0, min(int(vals.max()) + 2, 40)), alpha=0.55,
                label=ds, color=colors.get(ds, "#888"))
    ax.set_title("Pedestrians per image (clipped at 39)")
    ax.set_xlabel("pedestrians per image")
    ax.set_ylabel("images")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_pedestrians_per_image.png", dpi=150)
    plt.close(fig)

    # Fig 6: annotated sample grid across datasets
    sample_ids = []
    for ds in ov["dataset"]:
        ids = ann[ann["dataset"] == ds]["image_id"].unique().tolist()
        sample_ids.extend(ids[:2])
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for ax, iid in zip(axes.ravel(), sample_ids[:6]):
        img = cv2.imread(str(C.IMAGES_DIR / f"{iid}.jpg"))
        if img is None:
            ax.axis("off")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        sub = ann[ann["image_id"] == iid]
        for _, r in sub.iterrows():
            if r["category"] == "pedestrian":
                col = "#00e676"
            elif r["category"] == "rider":
                col = "#ffd54f"
            elif r["category"] == "partially-visible-person":
                col = "#ff7043"
            else:
                col = "#40c4ff"
            ax.add_patch(plt.Rectangle((r["x1"], r["y1"]), r["box_w"], r["box_h"],
                                       fill=False, edgecolor=col, linewidth=1.3))
        ax.set_title(f"{iid} | {r['dataset']} | n={len(sub)}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Cleaned annotations across datasets (color = person category)")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_sample_annotations.png", dpi=150)
    plt.close(fig)
    log("figures saved")


def make_augmented_demo(train_ids: list[str]) -> None:
    """Offline augmentation samples demonstrating geometric + photometric ops."""
    plt = _setup_matplotlib()
    aug_img_dir = C.AUG_DIR / "images"
    aug_lbl_dir = C.AUG_DIR / "labels"
    aug_img_dir.mkdir(parents=True, exist_ok=True)
    aug_lbl_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    picks = sorted(train_ids)
    rng.shuffle(picks)
    picks = picks[:C.AUG_SAMPLE_IMAGES]

    rows, preview = [], []
    for img_id in picks:
        img = cv2.imread(str(C.IMAGES_DIR / f"{img_id}.jpg"))
        lbl_path = C.LABELS_DIR / f"{img_id}.txt"
        if img is None or not lbl_path.exists():
            continue
        h, w = img.shape[:2]
        lines = [l for l in lbl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        boxes = []
        for l in lines:
            _, cx, cy, bw, bh = map(float, l.split())
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h])

        # 1) horizontal flip
        img_f = cv2.flip(img, 1)
        boxes_f = [[w - (x + bw), y, bw, bh] for x, y, bw, bh in boxes]
        # 2) photometric: brightness/contrast + gaussian blur
        img_p = cv2.convertScaleAbs(img, alpha=1.25, beta=25)
        img_p = cv2.GaussianBlur(img_p, (3, 3), 0)
        boxes_p = boxes
        # 3) random scale + translate (letterbox-free with border padding)
        s = float(rng.uniform(0.8, 1.0))
        nh, nw = int(h * s), int(w * s)
        img_s = cv2.resize(img, (nw, nh))
        canvas = cv2.copyMakeBorder(img_s, 0, h - nh, 0, w - nw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        boxes_s = [[x * s, y * s, bw * s, bh * s] for x, y, bw, bh in boxes]

        for tag, im, bs in [("flip", img_f, boxes_f), ("photometric", img_p, boxes_p), ("scale", img_s_aug := img_s, boxes_s)]:
            # save into augmented/ with proper canvas for scale variant
            if tag == "scale":
                out_im = img_s_aug if img_s_aug.shape[:2] == (h, w) else canvas
            else:
                out_im = im
            nid = f"{img_id}_{tag}"
            cv2.imwrite(str(aug_img_dir / f"{nid}.jpg"), out_im)
            norm = []
            for x, y, bw, bh in bs:
                cx = (x + bw / 2) / w
                cy = (y + bh / 2) / h
                norm.append(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")
            (aug_lbl_dir / f"{nid}.txt").write_text("\n".join(norm), encoding="utf-8")
            rows.append({"image_id": nid, "source": img_id, "operation": tag,
                         "boxes": len(bs), "width": w, "height": h})
        if len(preview) < 4:
            preview.append((img_id, img, img_f, img_p, canvas))

    pd.DataFrame(rows).to_csv(C.AUG_DIR / "augmentation_log.csv", index=False, encoding="utf-8-sig")
    # preview grid: original vs flip vs photometric vs scale
    fig, axes = plt.subplots(len(preview), 4, figsize=(13, 3.1 * len(preview)))
    if len(preview) == 1:
        axes = axes.reshape(1, 4)
    for r, (iid, o, f, p, s) in enumerate(preview):
        for c, (im, t) in enumerate([(o, "original"), (f, "hflip"), (p, "photometric"), (s, "scale+pad")]):
            axes[r, c].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            axes[r, c].set_title(f"{iid} - {t}", fontsize=8)
            axes[r, c].axis("off")
    fig.suptitle(f"Offline data augmentation samples ({len(rows)} augmented images total)")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_augmentation_samples.png", dpi=140)
    plt.close(fig)
    log(f"augmentation done: {len(rows)} images -> {C.AUG_DIR}")


if __name__ == "__main__":
    main()
