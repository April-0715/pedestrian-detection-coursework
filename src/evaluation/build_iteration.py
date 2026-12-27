"""Build model-iteration comparison (v1.0 baseline vs improved) table + figure.

Reads archived v1.0 metrics under results/metrics/archive/*_v1.0.json and the
current metrics files, emits results/metrics/iteration_comparison.json and
results/figures/fig_model_iteration.png.

Usage: python -m src.evaluation.build_iteration
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config as C

MODEL_ORDER = [("yolov8n", "YOLOv8n"), ("ssdlite", "SSDLite320"), ("hog_svm", "HOG+SVM")]
ARCHIVE = C.METRICS_DIR / "archive"


def _load(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _config(key: str, info: dict, m: dict) -> str:
    if key == "yolov8n":
        return (f"{info.get('epochs', m.get('epochs'))} epoch / imgsz {info.get('imgsz', m.get('input_size'))} / "
                f"AdamW lr0={info.get('args', {}).get('lr0', 0.001)}")
    if key == "ssdlite":
        init = "COCO_V1 pretrained" if "COCO" in str(info.get("init", "")) or "COCO" in str(m.get("backbone", "")) else "ImageNet init"
        return (f"{info.get('epochs', m.get('epochs'))} epoch / {info.get('train_images', m.get('train_images'))} imgs / "
                f"{init} / SGD lr=0.0015")
    if key == "hog_svm":
        return (f"{info.get('positives', m.get('extra', {}).get('positives', '-'))} pos / "
                f"{info.get('negatives', m.get('extra', {}).get('negatives', '-'))} neg / "
                f"{'hard-negative mining' if info.get('hard_negative_mining') else 'random negatives'}")
    return ""


def _gen(key: str, name: str, version: str, m: dict, info: dict) -> dict:
    return {
        "version": version,
        "model_key": key,
        "model_name": name,
        "config": _config(key, info, m),
        "train_time_sec": m.get("train_time_sec", 0.0),
        "inference_ms": m.get("inference_ms", 0.0),
        "fps": m.get("fps", 0.0),
        "precision": m.get("precision", 0.0),
        "recall": m.get("recall", 0.0),
        "f1": m.get("f1", 0.0),
        "mAP50": m.get("mAP50", 0.0),
        "mAP50_95": m.get("mAP50_95", 0.0),
    }


def main() -> None:
    C.ensure_dirs()
    generations = []
    improvements = {}
    for key, name in MODEL_ORDER:
        old_m = _load(ARCHIVE / f"{key}_v1.0.json")
        old_i = _load(ARCHIVE / f"{'yolo' if key == 'yolov8n' else 'ssd' if key == 'ssdlite' else 'hog'}_train_info_v1.0.json") or {}
        cur_m = _load(C.METRICS_DIR / f"{key}.json")
        cur_i = _load(C.METRICS_DIR / f"{'yolo' if key == 'yolov8n' else 'ssd' if key == 'ssdlite' else 'hog'}_train_info.json") or {}
        if old_m:
            generations.append(_gen(key, name, "v1.0", old_m, old_i))
        if cur_m:
            # A model counts as an improved generation only if accuracy/training config changed
            # (latency-only differences from unified re-measurement do not create a new generation).
            def _num(v):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None

            changed = old_m is None
            if not changed:
                for k in ("mAP50", "f1", "train_time_sec"):
                    a, b = _num(cur_m.get(k)), _num(old_m.get(k))
                    if a is not None and b is not None and abs(a - b) > 1e-6:
                        changed = True
                        break
                if str(cur_m.get("epochs")) != str(old_m.get("epochs")) or cur_m.get("input_size") != old_m.get("input_size"):
                    changed = True
            if changed:
                gen = _gen(key, name, "v1.2", cur_m, cur_i)
                generations.append(gen)
                if old_m:
                    old_map = float(old_m.get("mAP50", 0.0))
                    new_map = float(cur_m.get("mAP50", 0.0))
                    improvements[key] = {
                        "model_name": name,
                        "mAP50_abs": round(new_map - old_map, 4),
                        "mAP50_rel_pct": round((new_map - old_map) / max(old_map, 1e-9) * 100, 1),
                        "f1_abs": round(float(cur_m.get("f1", 0)) - float(old_m.get("f1", 0)), 4),
                        "precision_abs": round(float(cur_m.get("precision", 0)) - float(old_m.get("precision", 0)), 4),
                        "recall_abs": round(float(cur_m.get("recall", 0)) - float(old_m.get("recall", 0)), 4),
                        "mAP50_95_abs": round(float(cur_m.get("mAP50_95", 0)) - float(old_m.get("mAP50_95", 0)), 4),
                        "train_time_ratio": round(float(cur_m.get("train_time_sec", 0)) / max(float(old_m.get("train_time_sec", 1)), 1e-9), 2),
                        "inference_ms_delta": round(float(cur_m.get("inference_ms", 0)) - float(old_m.get("inference_ms", 0)), 2),
                    }
            elif cur_m:
                # unchanged model: keep single v1.0 entry (already appended)
                pass
    negative_experiments = []
    hog_hn = _load(ARCHIVE / "hog_svm_hard_negative_mining_candidate.json")
    hog_base = _load(ARCHIVE / "hog_svm_v1.0.json")
    if hog_hn and hog_base:
        negative_experiments.append({
            "model_key": "hog_svm",
            "experiment": "hard-negative mining (1600 jittered positives / 3600 random negatives + 1500 mined hard negatives from 80 training images)",
            "baseline_f1": hog_base.get("f1"), "experiment_f1": hog_hn.get("f1"),
            "baseline_mAP50": hog_base.get("mAP50"), "experiment_mAP50": hog_hn.get("mAP50"),
            "adopted": False,
            "conclusion": "Slightly worse under the fixed conf=0.25 threshold; mining alone does not fix the HOG sliding-window bottleneck (scale/feature resolution). Archived for transparency.",
        })
    out = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "note": "v1.0 = initial 1-hour baseline; v1.2 = model-optimization iteration (longer training / higher resolution; HOG hard-negative-mining experiment archived as a negative result); metrics measured on the same 94-image test split with conf=0.25, IoU=0.5",
        "generations": generations,
        "improvements": improvements,
        "negative_experiments": negative_experiments,
    }
    (C.METRICS_DIR / "iteration_comparison.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[iteration] generations:")
    for g in generations:
        print(f"  {g['version']:4s} {g['model_name']:10s} {g['config']:55s} mAP50={g['mAP50']:.4f} F1={g['f1']:.4f} "
              f"train={g['train_time_sec']}s infer={g['inference_ms']}ms")
    for k, v in improvements.items():
        print(f"  improvement {k}: mAP50 {v['mAP50_abs']:+.4f} ({v['mAP50_rel_pct']:+.1f}%) "
              f"F1 {v['f1_abs']:+.4f} train_x{v['train_time_ratio']} infer {v['inference_ms_delta']:+.2f}ms")

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    keys = [k for k in improvements]
    if not keys:
        print("[iteration] no improved models detected yet; skipped figure")
        return
    labels = [improvements[k]["model_name"] for k in keys]
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

    def get(key, version, metric):
        for g in generations:
            if g["model_key"] == key and g["version"] == version:
                return g[metric]
        return 0.0

    for ax, metric, title, scale in [
        (axes[0], "mAP50", "mAP@0.5 (test)", 100),
        (axes[1], "f1", "F1 score (test)", 100),
        (axes[2], "inference_ms", "Single-image latency (ms, CPU)", 1),
    ]:
        old = [get(k, "v1.0", metric) * scale for k in keys]
        new = [get(k, "v1.2", metric) * scale for k in keys]
        w = 0.36
        b1 = ax.bar(x - w / 2, old, w, label="v1.0 baseline", color="#8fa6b8")
        b2 = ax.bar(x + w / 2, new, w, label="v1.2 improved", color="#2ee6d6")
        fmt = "%.1f" if metric != "inference_ms" else "%.1f"
        ax.bar_label(b1, fmt=fmt, fontsize=7, padding=1)
        ax.bar_label(b2, fmt=fmt, fontsize=7, padding=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title)
        ax.legend(fontsize=7.5, loc="upper right")
        ax.grid(alpha=0.25, axis="y")
        ax.spines[["top", "right"]].set_visible(False)
        top = max(old + new) if (old or new) else 1
        ax.set_ylim(0, top * 1.22 if top > 0 else 1)
    fig.suptitle("Model iteration v1.0 -> v1.2 on the unified test split (94 images)", y=0.995)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_model_iteration.png", dpi=150)
    plt.close(fig)
    print("[iteration] saved results/metrics/iteration_comparison.json + fig_model_iteration.png")


if __name__ == "__main__":
    main()
