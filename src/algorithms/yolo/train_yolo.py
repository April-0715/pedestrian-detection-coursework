"""Train YOLOv8 on the unified pedestrian dataset.

Default (v1.0 baseline): YOLOv8n, imgsz=320, 8 epochs, CPU.
Iteration example (v1.2 improvement):
    python -m src.algorithms.yolo.train_yolo --tag yolo_ped_v2 --epochs 16 \
        --imgsz 416 --model yolov8n.pt --device cpu
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common import config as C


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="yolo_ped", help="run/tag name (results/training/<tag> and models/<tag>)")
    ap.add_argument("--model", default="yolov8n.pt", help="pretrained YOLO weights")
    ap.add_argument("--epochs", type=int, default=C.YOLO_EPOCHS)
    ap.add_argument("--imgsz", type=int, default=C.YOLO_IMGSZ)
    ap.add_argument("--batch", type=int, default=C.YOLO_BATCH)
    ap.add_argument("--device", default="cpu", help="'cpu' or GPU index e.g. '0'")
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--close-mosaic", type=int, default=10, help="disable mosaic for the last N epochs (0 keeps mosaic on)")
    ap.add_argument("--info-name", default="yolo_train_info.json",
                    help="file under results/metrics/ to write training metadata")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    C.ensure_dirs()
    from ultralytics import YOLO

    yaml_path = C.PROCESSED_DIR / "pedestrian.yaml"
    assert yaml_path.exists(), f"missing {yaml_path}; run prepare_datasets first"

    t0 = time.perf_counter()
    print(f"[yolo] loading {args.model} -> tag={args.tag} epochs={args.epochs} imgsz={args.imgsz} device={args.device}", flush=True)
    model = YOLO(args.model)
    train_args = dict(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(C.RESULTS_DIR / "training"),
        name=args.tag,
        exist_ok=True,
        seed=args.seed,
        deterministic=True,
        optimizer="AdamW",
        lr0=args.lr0,
        weight_decay=0.0005,
        warmup_epochs=0.5,
        cos_lr=True,
        close_mosaic=args.close_mosaic,
        patience=30,
        plots=False,
        cache=False,
        amp=False,
        verbose=True,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        fliplr=0.5, translate=0.1, scale=0.5, mosaic=1.0,
    )
    model.train(**train_args)
    train_sec = time.perf_counter() - t0

    run_dir = Path(model.trainer.save_dir)
    best_src = run_dir / "weights" / "best.pt"
    last_src = run_dir / "weights" / "last.pt"
    dst_dir = C.MODELS_DIR / args.tag / "weights"
    dst_dir.mkdir(parents=True, exist_ok=True)
    if best_src.exists():
        shutil.copy2(best_src, dst_dir / "best.pt")
    if last_src.exists():
        shutil.copy2(last_src, dst_dir / "last.pt")

    curves = {"epochs": [], "map50": [], "map50_95": [], "train_box_loss": []}
    csv_path = run_dir / "results.csv"
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row = {k.strip(): v for k, v in row.items()}
                try:
                    curves["epochs"].append(int(float(row.get("epoch", len(curves["epochs"]) + 1))))
                    curves["map50"].append(round(float(row.get("metrics/mAP50(B)", 0)), 4))
                    curves["map50_95"].append(round(float(row.get("metrics/mAP50-95(B)", 0)), 4))
                    curves["train_box_loss"].append(round(float(row.get("train/box_loss", 0)), 4))
                except Exception:
                    pass

    info = {
        "model": Path(args.model).stem,
        "framework": "Ultralytics",
        "pretrained": args.model,
        "tag": args.tag,
        "train_images": len((C.SPLITS_DIR / "train.txt").read_text(encoding="utf-8").split()),
        "val_images": len((C.SPLITS_DIR / "val.txt").read_text(encoding="utf-8").split()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "seed": args.seed,
        "close_mosaic": args.close_mosaic,
        "train_time_sec": round(train_sec, 1),
        "best_weights": str(dst_dir / "best.pt"),
        "run_dir": str(run_dir),
        "curves": curves,
        "args": {k: v for k, v in train_args.items() if k not in ("project", "name", "data")},
    }
    (C.METRICS_DIR / args.info_name).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[yolo] done in {train_sec:.1f}s; weights -> {dst_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
