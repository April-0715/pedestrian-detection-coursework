"""Validate optimized CUDA SSDLite against torchvision on the entire test set."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.system.detector import Detector
from src.system.ssd_inference import infer_cuda


def measure(fn, model, tensor):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn(model, tensor)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000
    mask = out["labels"] == 1
    return ms, torch.cat((out["boxes"][mask], out["scores"][mask, None]), 1)


@torch.inference_mode()
def benchmark(run):
    detector = Detector("ssdlite", run=run)
    assert detector.device == "cuda" and not detector.using_fallback
    data = ROOT / "data/processed"
    ids = (data / "splits/test.txt").read_text(encoding="utf8").split()
    methods = [lambda model, x: model([x])[0], infer_cuda]
    times = [[], []]
    total = 0
    for i, key in enumerate(ids):
        array = cv2.imread(str(data / "images" / f"{key}.jpg"))
        tensor = (
            torch.from_numpy(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))
            .permute(2, 0, 1)
            .contiguous()
            .float()
            .div_(255)
            .cuda()
        )
        if not i:
            for _ in range(3):
                for method in methods:
                    measure(method, detector.model, tensor)
        outputs = {}
        for j in (i % 2, 1 - i % 2):
            ms, outputs[j] = measure(methods[j], detector.model, tensor)
            times[j].append(ms)
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        total += len(outputs[0])
    return {
        "images": len(ids),
        "matched_person_boxes": total,
        "torchvision_median_ms": round(float(np.median(times[0])), 2),
        "optimized_median_ms": round(float(np.median(times[1])), 2),
    }


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark needs a CUDA device")
    results = {run: benchmark(run) for run in ("baseline", "lab")}
    print(results)
    (ROOT / "results/metrics/lab_ssd_benchmark.json").write_text(
        json.dumps(results, indent=2), encoding="utf8"
    )
