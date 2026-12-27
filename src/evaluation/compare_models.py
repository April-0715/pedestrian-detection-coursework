"""Aggregate model metrics, produce comparison tables and figures."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config as C

MODEL_ORDER = ["yolov8n", "ssdlite", "hog_svm"]
MODEL_LABELS = {"yolov8n": "YOLOv8n", "ssdlite": "SSDLite320-MNv3", "hog_svm": "HOG+SVM"}


def _setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def load_models() -> list[dict]:
    models = []
    for key in MODEL_ORDER:
        p = C.METRICS_DIR / f"{key}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            d.setdefault("key", key)
            models.append(d)
    return models


def main() -> None:
    C.ensure_dirs()
    models = load_models()
    if not models:
        print("[compare] no individual metrics found; run model eval first")
        return
    protocol = models[0].get("eval_protocol", {})
    curves = {}
    for m in models:
        if m.get("curves"):
            curves[m["key"]] = m["curves"]

    comparison = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "eval_protocol": protocol,
        "models": models,
        "training_curves": curves,
        "history": [
            {"model": m["name"], "event": "evaluated", "precision": m["precision"],
             "recall": m["recall"], "f1": m["f1"], "mAP50": m["mAP50"]}
            for m in models
        ],
    }
    M_path = C.METRICS_DIR / "comparison.json"
    M_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    # CSV
    rows = []
    for m in models:
        rows.append({
            "model": m["name"],
            "family": m["family"],
            "backbone": m.get("backbone", ""),
            "params_M": m.get("params_M", ""),
            "model_size_MB": m.get("model_size_MB", ""),
            "input_size": m.get("input_size", ""),
            "epochs": m.get("epochs", ""),
            "train_images": m.get("train_images", ""),
            "train_time_sec": m.get("train_time_sec", ""),
            "inference_ms": m.get("inference_ms", ""),
            "fps": m.get("fps", ""),
            "precision": m.get("precision", ""),
            "recall": m.get("recall", ""),
            "f1": m.get("f1", ""),
            "mAP50": m.get("mAP50", ""),
            "mAP50_95": m.get("mAP50_95", ""),
        })
    df = pd.DataFrame(rows)
    df.to_csv(C.METRICS_DIR / "comparison.csv", index=False, encoding="utf-8-sig")

    # Markdown table
    md_lines = [
        "| 模型 | 类型 | 参数量(M) | 输入 | Epoch | 训练图像 | 训练耗时(s) | 推理(ms) | FPS | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        md_lines.append(
            f"| {m['name']} | {m['family']} | {m.get('params_M','-')} | {m.get('input_size','-')} | "
            f"{m.get('epochs','-')} | {m.get('train_images','-')} | {m.get('train_time_sec','-')} | "
            f"{m.get('inference_ms','-')} | {m.get('fps','-')} | {m.get('precision','-')} | "
            f"{m.get('recall','-')} | {m.get('f1','-')} | {m.get('mAP50','-')} | {m.get('mAP50_95','-')} |"
        )
    (C.METRICS_DIR / "comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))

    # ---------------- figures ----------------
    plt = _setup_plt()
    colors = ["#2ee6d6", "#ffb547", "#a78bfa", "#ff5c7a"]
    keys = [m["key"] for m in models]
    names = [m["name"] for m in models]

    # Fig: metrics grouped bar + latency
    metrics = ["precision", "recall", "f1", "mAP50", "mAP50_95"]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(models), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    for i, m in enumerate(models):
        vals = [m.get(k, 0) * 100 for k in metrics]
        bars = axes[0].bar(x + i * width - (len(models) - 1) * width / 2, vals, width,
                           label=m["name"], color=colors[i % len(colors)])
        axes[0].bar_label(bars, fmt="%.1f", fontsize=6.5, padding=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Precision", "Recall", "F1", "mAP@0.5", "mAP@0.5:0.95"])
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("score (%)")
    axes[0].set_title("Detection accuracy comparison (test split)")
    axes[0].legend(fontsize=8)
    axes[0].spines[["top", "right"]].set_visible(False)

    lat = [m.get("inference_ms", 0) for m in models]
    bars = axes[1].bar(names, lat, color=colors[: len(names)])
    axes[1].bar_label(bars, fmt="%.1f ms", fontsize=8)
    axes[1].set_title("Single-image latency on CPU")
    axes[1].set_ylabel("ms / image")
    axes[1].tick_params(axis="x", rotation=15, labelsize=8)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_model_comparison.png", dpi=150)
    plt.close(fig)

    # Fig: radar chart
    axes_labels = ["Precision", "Recall", "F1", "mAP@0.5", "Speed", "Compactness"]
    max_fps = max([m.get("fps", 1e-6) for m in models] + [1e-6])
    min_size = min([m.get("model_size_MB", 1e-6) or 1e-6 for m in models] + [1e-6])
    angles = np.linspace(0, 2 * np.pi, len(axes_labels), endpoint=False).tolist()
    angles += angles[:1]
    fig = plt.figure(figsize=(6.4, 5.8))
    ax = fig.add_subplot(111, polar=True)
    for i, m in enumerate(models):
        speed = m.get("fps", 0) / max_fps
        compact = min_size / max(m.get("model_size_MB", 1e-6) or 1e-6, 1e-6)
        vals = [m.get("precision", 0), m.get("recall", 0), m.get("f1", 0), m.get("mAP50", 0),
                speed, compact]
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=1.8, label=m["name"], color=colors[i % len(colors)])
        ax.fill(angles, vals, alpha=0.10, color=colors[i % len(colors)])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axes_labels, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title("Multi-dimensional model comparison (normalized 0-1)", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.12), fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_model_radar.png", dpi=150)
    plt.close(fig)

    # Fig: training curves
    has_curve = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    yc = curves.get("yolov8n")
    if yc and yc.get("epochs"):
        has_curve = True
        axes[0].plot(yc["epochs"], [v * 100 for v in yc.get("map50", [])], marker="o",
                     label="mAP@0.5 (val)", color="#2ee6d6")
        if yc.get("map50_95"):
            axes[0].plot(yc["epochs"], [v * 100 for v in yc["map50_95"]], marker="s",
                         label="mAP@0.5:0.95 (val)", color="#ffb547")
        axes[0].set_title("YOLOv8n validation mAP per epoch")
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("mAP (%)")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)
    sc = curves.get("ssdlite")
    if sc and sc.get("epochs"):
        has_curve = True
        axes[1].plot(sc["epochs"], sc.get("train_loss", []), marker="o", label="train loss", color="#2ee6d6")
        axes[1].plot(sc["epochs"], sc.get("val_loss", []), marker="s", label="val loss", color="#ff5c7a")
        axes[1].set_title("SSDLite320 training / validation loss per epoch")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("loss")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)
    if has_curve:
        fig.tight_layout()
        fig.savefig(C.FIGURES_DIR / "fig_training_curves.png", dpi=150)
    plt.close(fig)

    # Fig: per-dataset metrics grouped bars
    ds_names = sorted({ds for m in models for ds in (m.get("per_dataset") or {})})
    if ds_names:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        x = np.arange(len(ds_names))
        w = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            pd_ = m.get("per_dataset") or {}
            f1s = [pd_.get(d, {}).get("f1", 0) * 100 for d in ds_names]
            mps = [pd_.get(d, {}).get("mAP50", 0) * 100 for d in ds_names]
            b1 = axes[0].bar(x + i * w - (len(models) - 1) * w / 2, f1s, w, label=m["name"], color=colors[i % len(colors)])
            axes[0].bar_label(b1, fmt="%.0f", fontsize=6.5)
            b2 = axes[1].bar(x + i * w - (len(models) - 1) * w / 2, mps, w, label=m["name"], color=colors[i % len(colors)])
            axes[1].bar_label(b2, fmt="%.0f", fontsize=6.5)
        for ax, title in zip(axes, ["F1 by dataset (%)", "mAP@0.5 by dataset (%)"]):
            ax.set_xticks(x)
            ax.set_xticklabels(ds_names, fontsize=8)
            ax.set_ylim(0, 112)
            ax.set_title(title)
            ax.legend(fontsize=7)
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(C.FIGURES_DIR / "fig_per_dataset_metrics.png", dpi=150)
        plt.close(fig)

    # Fig: predictions grid (rows=models, cols=3 datasets)
    ann = pd.read_csv(C.ANNOT_DIR / "pedestrian_annotations.csv")
    test_ids = [l.strip() for l in (C.SPLITS_DIR / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    sample_ids = []
    for ds in ["Penn-Fudan", "MOT17", "WiderPerson"]:
        sub = ann[(ann["dataset"] == ds) & (ann["image_id"].isin(test_ids))]["image_id"].unique().tolist()
        if sub:
            sample_ids.append(sub[0])
    preds_all = {}
    for m in models:
        pp = C.METRICS_DIR / f"preds_{m['key']}.json"
        if pp.exists():
            preds_all[m["key"]] = json.loads(pp.read_text(encoding="utf-8"))
    if sample_ids and preds_all:
        fig, axes = plt.subplots(len(models), len(sample_ids), figsize=(5.2 * len(sample_ids), 3.4 * len(models)))
        if len(models) == 1:
            axes = axes.reshape(1, -1)
        for r, m in enumerate(models):
            for c, iid in enumerate(sample_ids):
                ax = axes[r, c]
                img = cv2.imread(str(C.IMAGES_DIR / f"{iid}.jpg"))
                if img is None:
                    ax.axis("off")
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img)
                sub = ann[ann["image_id"] == iid]
                for row in sub.itertuples(index=False):
                    ax.add_patch(plt.Rectangle((row.x1, row.y1), row.box_w, row.box_h,
                                               fill=False, edgecolor="#00e676", linewidth=1.0, linestyle="--"))
                dets = preds_all.get(m["key"], {}).get(iid, [])
                dets = [d for d in dets if d["score"] >= C.EVAL_CONF][:30]
                for d in dets:
                    x1, y1, x2, y2 = d["bbox"]
                    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                               fill=False, edgecolor="#ff3b5c", linewidth=1.5))
                ax.set_title(f"{m['name']} | {iid} | pred={len(dets)}", fontsize=8)
                ax.axis("off")
        fig.suptitle("Test predictions (dashed green = ground truth, red = model prediction, conf>=0.25)")
        fig.tight_layout()
        fig.savefig(C.FIGURES_DIR / "fig_predictions.png", dpi=140)
        plt.close(fig)

    print(f"[compare] wrote {M_path} and figures")


if __name__ == "__main__":
    main()
