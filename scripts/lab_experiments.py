"""Reproduce the GPU lab runs with separate output names and no automatic promotion."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results/metrics"


def command(module, *args):
    argv = [sys.executable, "-u", "-m", module, *map(str, args)]
    print(">", subprocess.list2cmdline(argv), flush=True)
    subprocess.run(argv, cwd=ROOT, check=True, env={**os.environ, "YOLO_OFFLINE": "true"})


def yolo(seed):
    tag = "lab_yolo640" + (f"_seed{seed}" if seed != 42 else "")
    weights = f"models/{tag}/weights/best.pt"
    if not (ROOT / weights).is_file() or not (METRICS / f"{tag}_train.json").is_file():
        command(
            "src.algorithms.yolo.train_yolo",
            "--model",
            "models/yolov8n.pt",
            "--tag",
            tag,
            "--epochs",
            20,
            "--batch",
            6,
            "--imgsz",
            640,
            "--seed",
            seed,
            "--device",
            0,
            "--workers",
            0,
            "--info-name",
            f"{tag}_train.json",
        )
    evaluate(weights, tag, tag, 640)
    return tag


def evaluate(weights, tag, target, size):
    if (METRICS / f"{target}.json").is_file() and (METRICS / f"preds_{target}.json").is_file():
        return
    info = f"{tag}_train.json" if tag.startswith("lab_") else "yolo_train_info_v2.json"
    command(
        "src.algorithms.yolo.eval_yolo",
        "--weights",
        weights,
        "--imgsz",
        size,
        "--device",
        "cuda",
        "--train-info",
        info,
        "--out-name",
        target,
    )


def ssd():
    if (
        not (ROOT / "models/lab_ssd15/best.pt").is_file()
        or not (METRICS / "lab_ssd15_train.json").is_file()
    ):
        command(
            "src.algorithms.ssd.train_ssd",
            "--tag",
            "lab_ssd15",
            "--epochs",
            15,
            "--train-max",
            440,
            "--batch",
            8,
            "--device",
            "cuda",
            "--info-name",
            "lab_ssd15_train.json",
        )
    if not all((METRICS / name).is_file() for name in ("lab_ssd15.json", "preds_lab_ssd15.json")):
        command(
            "src.algorithms.ssd.eval_ssd",
            "--tag",
            "lab_ssd15",
            "--device",
            "cuda",
            "--train-info",
            "lab_ssd15_train.json",
            "--out-name",
            "lab_ssd15",
        )


def read_metrics(tag):
    data = json.loads((METRICS / f"{tag}.json").read_text(encoding="utf8"))
    return {k: data[k] for k in ("precision", "recall", "f1", "mAP50", "mAP50_95")}


def controls():
    # Measure all four cells with the same CUDA inference code, including baseline.
    matrix = []
    for key, path in [
        ("baseline", "models/yolo_ped/weights/best.pt"),
        ("lab_yolo640", "models/lab_yolo640/weights/best.pt"),
    ]:
        for size in [416, 640]:
            target = (
                "lab_yolo640" if key == "lab_yolo640" and size == 640 else f"lab_control_{key}_{size}"
            )
            evaluate(path, key, target, size)
            matrix.append(dict(weights=key, size=size, **read_metrics(target)))
    runs = [dict(seed=seed, **read_metrics(yolo(seed))) for seed in (42, 123, 2026)]
    summary = {}
    for field in ("f1", "mAP50", "mAP50_95"):
        values = [row[field] for row in runs]
        summary[field] = {"mean": round(mean(values), 4), "sample_std": round(stdev(values), 4)}
    out = {"matrix": matrix, "seeds": runs, "summary": summary}
    print(out, flush=True)
    temp = METRICS / "lab_controls.tmp"
    temp.write_text(json.dumps(out, indent=2), encoding="utf8")
    temp.replace(METRICS / "lab_controls.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controls", action="store_true", help="Cross input sizes and train two extra seeds"
    )
    args = parser.parse_args()
    yolo(42)
    if args.controls:
        controls()
    else:
        ssd()
        command("src.evaluation.validate_lab")
