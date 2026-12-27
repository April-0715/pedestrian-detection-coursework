"""Fine-tune SSDLite320-MobileNetV3 on the unified pedestrian dataset (CPU)."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.common import config as C


class YoloPersonDataset(Dataset):
    """Reads processed images + YOLO labels; returns raw RGB float tensor + target."""

    def __init__(self, ids: list[str]):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        iid = self.ids[idx]
        bgr = cv2.imread(str(C.IMAGES_DIR / f"{iid}.jpg"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        boxes = []
        lbl_path = C.LABELS_DIR / f"{iid}.txt"
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) != 5:
                    continue
                cx, cy, bw, bh = map(float, p[1:])
                x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
                x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                if x2 - x1 > 1 and y2 - y1 > 1:
                    boxes.append([x1, y1, x2, y2])
        if boxes:
            b = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.ones((len(boxes),), dtype=torch.int64)
            area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            target = {"boxes": b, "labels": labels, "area": area,
                      "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64)}
        else:
            target = {"boxes": torch.zeros((0, 4), dtype=torch.float32),
                      "labels": torch.zeros((0,), dtype=torch.int64),
                      "area": torch.zeros((0,), dtype=torch.float32),
                      "iscrowd": torch.zeros((0,), dtype=torch.int64)}
        return img, target


def collate_fn(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def build_model(num_classes: int = 91, init: str = "coco"):
    """Build SSDLite320-MobileNetV3.

    init='coco': torchvision COCO_V1 pretrained detector (91-class head; person label = 1),
    fine-tuned on our single-class (person) data.  This gives much stronger initialization
    than an ImageNet classifier backbone on a small dataset.
    init='imagenet': ImageNet backbone + randomly initialised 2-class head (first-round baseline).
    """
    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )
    if init == "coco":
        try:
            model = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1)
            return model, "SSDLite320 COCO_V1 pretrained (91-class head, fine-tuned on person=1)"
        except Exception as e:  # offline fallback
            print(f"[ssd] COCO weights unavailable ({e}); falling back to ImageNet backbone", flush=True)
            init = "imagenet"
    try:
        from torchvision.models import MobileNet_V3_Large_Weights
        wb = MobileNet_V3_Large_Weights.IMAGENET1K_V1
    except Exception:
        wb = None
    try:
        model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=wb, num_classes=num_classes)
        return model, "MobileNetV3-Large ImageNet pretrained backbone"
    except Exception as e:  # offline fallback
        print(f"[ssd] backbone pretrained unavailable ({e}); training from scratch", flush=True)
        model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=num_classes)
        return model, "from scratch"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="ssd_ped", help="output model dir under models/<tag>")
    ap.add_argument("--epochs", type=int, default=C.SSD_EPOCHS)
    ap.add_argument("--train-max", type=int, default=C.SSD_TRAIN_MAX)
    ap.add_argument("--lr", type=float, default=0.0015)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--info-name", default="ssd_train_info.json",
                    help="file under results/metrics/ for training metadata")
    ap.add_argument("--device", default="auto", help="'auto' | 'cpu' | 'cuda' | '0'")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    C.ensure_dirs()
    torch.manual_seed(C.SEED)
    random.seed(C.SEED)
    np.random.seed(C.SEED)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 8)))
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device in ("cuda", "0", "gpu"):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(C.SEED)
        torch.backends.cudnn.benchmark = True
    print(f"[ssd] device={device}", flush=True)

    train_ids = [l.strip() for l in (C.SPLITS_DIR / "train.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_ids = [l.strip() for l in (C.SPLITS_DIR / "val.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    rng = random.Random(C.SEED)
    rng.shuffle(train_ids)
    train_ids = train_ids[: args.train_max]
    print(f"[ssd] train={len(train_ids)} val={len(val_ids)} epochs={args.epochs} batch={args.batch} init=coco tag={args.tag}", flush=True)

    model, backbone_note = build_model(num_classes=91, init="coco")
    model.to(device)
    model.train()
    train_ds = YoloPersonDataset(train_ids)
    val_ds = YoloPersonDataset(val_ids)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_dl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=0, collate_fn=collate_fn)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.0001)

    out_dir = C.MODELS_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    history = {"epochs": [], "train_loss": [], "val_loss": [], "lr": []}
    best_val = float("inf")
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        te = time.perf_counter()
        model.train()
        losses = []
        for imgs, targets in train_dl:
            imgs = [im.to(device, non_blocking=True) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        train_loss = float(np.mean(losses))

        # SSD checks the root training flag for losses. Freeze child modules so
        # validation images cannot update BatchNorm statistics or enable dropout.
        model.eval()
        model.training = True
        vlosses = []
        with torch.no_grad():
            for imgs, targets in val_dl:
                imgs = [im.to(device, non_blocking=True) for im in imgs]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                ld = model(imgs, targets)
                vlosses.append(float(sum(ld.values())))
        val_loss = float(np.mean(vlosses)) if vlosses else 0.0
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]
        history["epochs"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["lr"].append(round(lr_now, 6))
        dur = time.perf_counter() - te
        print(f"[ssd] epoch {epoch}/{args.epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} lr={lr_now:.5f} ({dur:.1f}s)", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch, "val_loss": round(val_loss, 4), "num_classes": 91, "init": "coco_v1",
            }, out_dir / "best.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch, "val_loss": round(val_loss, 4), "num_classes": 91, "init": "coco_v1",
        }, out_dir / "last.pt")

    train_sec = time.perf_counter() - t_start
    info = {
        "model": "SSDLite320-MobileNetV3-Large",
        "framework": "torchvision 0.22.1",
        "backbone": backbone_note,
        "tag": args.tag,
        "train_images": len(train_ids),
        "val_images": len(val_ids),
        "epochs": args.epochs,
        "batch": args.batch,
        "device": str(device),
        "imgsz": 320,
        "init": "COCO_V1 pretrained SSDLite320, fine-tuned on person=1",
        "num_classes": 91,
        "optimizer": f"SGD(lr={args.lr}, momentum=0.9, wd=5e-4), cosine schedule",
        "train_time_sec": round(train_sec, 1),
        "validation": "loss with frozen batchnorm and dropout disabled",
        "best_val_loss": round(best_val, 4),
        "history": history,
        "weights": str(out_dir / "best.pt"),
    }
    (C.METRICS_DIR / args.info_name).write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ssd] done in {train_sec:.1f}s; best val_loss={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
