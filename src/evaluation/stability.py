"""Sample-stability analysis on the frozen test split + threshold sensitivity + seed runs.

Reads results/metrics/preds_<key>.json and data/processed annotations; computes
  * image-level bootstrap 95% confidence intervals (500 resamples, seed=42) for
    Precision / Recall / F1 / mAP@0.5 per model;
  * confidence-threshold sweep (0.05..0.95 step 0.05) for P/R/F1;
  * optional multi-seed variance from results/metrics/seed_variance.json.
Outputs results/metrics/stability.json and fig_stability.png.

Usage: python -m src.evaluation.stability
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config as C
from src.evaluation.metrics import _ap_from_flags, box_iou

MODEL_ORDER = [("yolov8n", "YOLOv8n"), ("ssdlite", "SSDLite320"), ("hog_svm", "HOG+SVM")]
COLORS = {"yolov8n": "#2ee6d6", "ssdlite": "#ffb547", "hog_svm": "#a78bfa"}
N_BOOT = 500
BOOT_SEED = 42


def per_image_stats(ann: pd.DataFrame, preds: dict, iou_thr: float = 0.5):
    out = []
    by_img = {iid: list(g.itertuples(index=False)) for iid, g in ann.groupby("image_id")}
    for iid in sorted(by_img):
        gts = [g for g in by_img[iid]]
        gboxes = [[g.x1, g.y1, g.x2, g.y2] for g in gts]
        dets = sorted(preds.get(iid, []), key=lambda d: -d["score"])[:100]
        used = [False] * len(gboxes)
        scores, tps = [], []
        for d in dets:
            best_iou, best_j = 0.0, -1
            for j, gb in enumerate(gboxes):
                if used[j]:
                    continue
                iou = box_iou(d["bbox"], gb)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= iou_thr:
                used[best_j] = True
                scores.append(d["score"])
                tps.append(True)
            else:
                scores.append(d["score"])
                tps.append(False)
        fn = sum(1 for u in used if not u)
        out.append({
            "n_gt": len(gboxes), "scores": np.asarray(scores, dtype=np.float64),
            "tps": np.asarray(tps, dtype=bool), "fn": fn,
        })
    return out


def metrics_at(rows: list[dict], conf: float):
    tp = sum(int(((r["scores"] >= conf) & r["tps"]).sum()) for r in rows)
    fp = sum(int(((r["scores"] >= conf) & ~r["tps"]).sum()) for r in rows)
    fn = sum(r["fn"] + int(((r["scores"] < conf) & r["tps"]).sum()) for r in rows)
    p = tp / max(tp + fp, 1e-9)
    r = tp / max(tp + fn, 1e-9)
    f = 2 * p * r / max(p + r, 1e-9)
    return round(p, 4), round(r, 4), round(f, 4)


def bootstrap_ci(rows: list[dict], conf: float = C.EVAL_CONF, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    rng = np.random.default_rng(seed)
    n = len(rows)
    p_vals, r_vals, f_vals, ap_vals = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub = [rows[i] for i in idx]
        tp = sum(int(((r["scores"] >= conf) & r["tps"]).sum()) for r in sub)
        fp = sum(int(((r["scores"] >= conf) & ~r["tps"]).sum()) for r in sub)
        fn = sum(r["fn"] + int(((r["scores"] < conf) & r["tps"]).sum()) for r in sub)
        p = tp / max(tp + fp, 1e-9)
        rec = tp / max(tp + fn, 1e-9)
        f = 2 * p * rec / max(p + rec, 1e-9)
        n_gt = sum(r["n_gt"] for r in sub)
        flags = []
        for r in sub:
            flags.extend(zip(r["scores"].tolist(), r["tps"].tolist()))
        ap = _ap_from_flags(flags, n_gt)
        p_vals.append(p); r_vals.append(rec); f_vals.append(f); ap_vals.append(ap)

    def summ(v, point):
        v = np.asarray(v)
        return {"point": round(float(point), 4), "mean": round(float(v.mean()), 4),
                "ci_low": round(float(np.percentile(v, 2.5)), 4),
                "ci_high": round(float(np.percentile(v, 97.5)), 4),
                "std": round(float(v.std()), 4)}

    p0, r0, f0 = metrics_at(rows, conf)
    n_gt0 = sum(r["n_gt"] for r in rows)
    flags0 = []
    for r in rows:
        flags0.extend(zip(r["scores"].tolist(), r["tps"].tolist()))
    ap0 = _ap_from_flags(flags0, n_gt0)
    return {"precision": summ(p_vals, p0), "recall": summ(r_vals, r0),
            "f1": summ(f_vals, f0), "mAP50": summ(ap_vals, ap0)}


def main() -> None:
    ann = pd.read_csv(C.ANNOT_DIR / "pedestrian_annotations.csv")
    test_ids = [l.strip() for l in (C.SPLITS_DIR / "test.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    ann_test = ann[ann["image_id"].isin(set(test_ids))]
    confs = [round(0.05 * i, 2) for i in range(1, 20)]

    out = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "protocol": {"bootstrap_resamples": N_BOOT, "bootstrap_seed": BOOT_SEED,
                        "conf_threshold": C.EVAL_CONF, "iou_threshold": C.EVAL_IOU,
                        "test_images": len(test_ids), "gt_boxes": int(len(ann_test))},
           "bootstrap": {"models": {}}, "threshold_sweep": {}, "seed_runs": {},
           "note": "Bootstrap resamples test images with replacement (image-level CI); threshold sweep reuses the same scored predictions."}
    for key, name in MODEL_ORDER:
        pp = C.METRICS_DIR / f"preds_{key}.json"
        if not pp.exists():
            print(f"[stability] skip {key}: missing preds")
            continue
        preds = json.loads(pp.read_text(encoding="utf-8"))
        rows = per_image_stats(ann_test, preds)
        out["bootstrap"]["models"][key] = bootstrap_ci(rows)
        sweep = []
        for c in confs:
            p, r, f = metrics_at(rows, c)
            sweep.append({"conf": c, "precision": p, "recall": r, "f1": f})
        out["threshold_sweep"][key] = sweep
        best = max(sweep, key=lambda x: x["f1"])
        b = out["bootstrap"]["models"][key]
        print(f"[stability] {name:10s} F1={b['f1']['point']:.4f} 95%CI[{b['f1']['ci_low']:.4f},{b['f1']['ci_high']:.4f}] "
              f"mAP50={b['mAP50']['point']:.4f} 95%CI[{b['mAP50']['ci_low']:.4f},{b['mAP50']['ci_high']:.4f}] "
              f"best-F1 conf={best['conf']} F1={best['f1']:.4f}", flush=True)

    sv = C.METRICS_DIR / "seed_variance.json"
    if sv.exists():
        raw = json.loads(sv.read_text(encoding="utf-8"))
        for key, runs in raw.items():
            if not isinstance(runs, list) or not runs:
                continue
            agg = {}
            for field in ["val_mAP50", "test_mAP50", "test_mAP50_95", "test_f1", "test_precision", "test_recall"]:
                vals = [r[field] for r in runs if field in r and r[field] is not None]
                if vals:
                    agg[field] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4),
                                  "values": [round(float(v), 4) for v in vals]}
            out["seed_runs"][key] = {"runs": runs, "agg": agg}
            print(f"[stability] seed runs {key}: {len(runs)} seeds, agg={ {k: (v['mean'], v['std']) for k, v in agg.items()} }", flush=True)

    (C.METRICS_DIR / "stability.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    keys = [k for k, _ in MODEL_ORDER if k in out["bootstrap"]["models"]]
    labels = [dict(MODEL_ORDER)[k] for k in keys]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # panel 1: bootstrap CI for F1 and mAP50
    x = np.arange(len(keys)); w = 0.36
    for i, (metric, col, off) in enumerate([("f1", "#2ee6d6", -w / 2), ("mAP50", "#ffb547", w / 2)]):
        means = [out["bootstrap"]["models"][k][metric]["mean"] * 100 for k in keys]
        lows = [out["bootstrap"]["models"][k][metric]["ci_low"] * 100 for k in keys]
        highs = [out["bootstrap"]["models"][k][metric]["ci_high"] * 100 for k in keys]
        err_lo = [m - l for m, l in zip(means, lows)]
        err_hi = [h - m for m, h in zip(means, highs)]
        bars = axes[0].bar(x + off, means, w, yerr=[err_lo, err_hi], capsize=3,
                           color=col, label=f"{metric} (mean, 95% CI)")
        axes[0].bar_label(bars, fmt="%.1f", fontsize=6.5, padding=4)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 112); axes[0].set_ylabel("%")
    axes[0].set_title(f"Bootstrap 95% CI on test split ({N_BOOT} resamples)")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.25, axis="y")
    axes[0].spines[["top", "right"]].set_visible(False)

    # panel 2: threshold sweep F1
    for k in keys:
        sw = out["threshold_sweep"][k]
        axes[1].plot([s["conf"] for s in sw], [s["f1"] * 100 for s in sw], marker="o", markersize=2.5,
                     linewidth=1.6, color=COLORS[k], label=dict(MODEL_ORDER)[k])
    axes[1].axvline(C.EVAL_CONF, color="#888", linestyle="--", linewidth=1)
    axes[1].text(C.EVAL_CONF + 0.01, 5, f"conf={C.EVAL_CONF}", fontsize=7, color="#555")
    axes[1].set_xlabel("confidence threshold")
    axes[1].set_ylabel("F1 (%)")
    axes[1].set_title("F1 vs confidence threshold (test split)")
    axes[1].legend(fontsize=7.5); axes[1].grid(alpha=0.25)
    axes[1].spines[["top", "right"]].set_visible(False)

    # panel 3: seed variance or external comparison placeholder
    if out["seed_runs"]:
        for k, runs in out["seed_runs"].items():
            rr = runs["runs"]
            axes[2].plot([r.get("seed") for r in rr], [r.get("test_mAP50", 0) * 100 for r in rr],
                         marker="o", linewidth=1.6, color=COLORS.get(k, "#2ee6d6"), label=f"{dict(MODEL_ORDER).get(k,k)} test mAP@0.5")
            axes[2].plot([r.get("seed") for r in rr], [r.get("test_f1", 0) * 100 for r in rr],
                         marker="s", linestyle="--", linewidth=1.3, color=COLORS.get(k, "#2ee6d6"), label=f"{dict(MODEL_ORDER).get(k,k)} test F1")
            agg = runs["agg"]
            if "test_mAP50" in agg:
                axes[2].set_title(f"Multi-seed stability (mAP50 {agg['test_mAP50']['mean']*100:.1f} ± {agg['test_mAP50']['std']*100:.2f}%)")
        axes[2].set_xlabel("random seed"); axes[2].set_ylabel("%")
        axes[2].legend(fontsize=6.5); axes[2].grid(alpha=0.25)
        axes[2].spines[["top", "right"]].set_visible(False)
    else:
        axes[2].text(0.5, 0.5, "multi-seed runs\nnot available", ha="center", va="center", fontsize=10)
        axes[2].set_axis_off()

    fig.suptitle("Sample stability & threshold sensitivity analysis", y=0.995)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_stability.png", dpi=150)
    plt.close(fig)
    print("[stability] saved results/metrics/stability.json + fig_stability.png", flush=True)


if __name__ == "__main__":
    main()
