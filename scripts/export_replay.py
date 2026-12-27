"""Create a self-contained, double-clickable classroom replay HTML file."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import match_boxes
from src.system.app import app
from src.system.lab import DATA, MODELS, corpus

STATIC = ROOT / "src/system/static"


def data_url(data, mime):
    return "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")


def predictions(run):
    packed = {}
    for m in MODELS:
        if m == "hog_svm" and run == "lab":
            continue
        packed[m] = {}
        for key, item in corpus(run).items():
            kept = [b for b in item["models"][m] if b["score"] >= 0.05]
            rows = [[p["bbox"], p["score"], []] for p in kept]
            for i in range(1, 20):
                threshold = i / 20
                matches = match_boxes(item["truth"], kept, threshold)
                for row, (_, target, best, peak) in zip(rows, matches):
                    if target is None:
                        target = -1 if peak >= threshold else (-2 if peak > 0 else -3)
                        best = peak
                    row[2].append([target, round(best, 7)])
            packed[m][key] = rows
    return packed


def export(dest):
    client = app.test_client()
    html = client.get("/").get_data(as_text=True)
    runs = client.get("/api/lab/runs").json
    overview = client.get("/api/overview").json
    payload = {
        "samples": client.get("/api/lab/samples").json,
        "images": {
            k: data_url((DATA / "images" / (k + ".jpg")).read_bytes(), "image/jpeg") for k in corpus()
        },
        "truth": {k: item["truth"] for k, item in corpus().items()},
        "predictions": {
            name: predictions(name)
            for name in (["baseline", "lab"] if runs["available"] else ["baseline"])
        },
        "runs": runs,
        "overview": {
            k: overview[k]
            for k in ["eval_protocol", "models", "datasets", "external", "flow", "pedestrian_types"]
        },
    }

    def read(name):
        return (STATIC / name).read_text(encoding="utf8")

    def module(name):
        text = read(f"js/{name}.js").replace("from './", "from 'lab/")
        return data_url(text.encode("utf8"), "text/javascript")

    imports = {f"lab/{key}.js": module(key) for key in ["ui", "workspace", "boxes", "lab"]}
    css = read("css/lab.css").replace("url(/samples/sample_mot17.jpg)", "none")
    css += 'nav a[href="#live"],#upload,a[href="/classic"],#figures{display:none!important}'
    html = html.replace('<link rel="stylesheet" href="/static/css/lab.css">', f"<style>{css}</style>")
    vendor = data_url((STATIC / "vendor/echarts.min.js").read_bytes(), "text/javascript")
    html = html.replace("/static/vendor/echarts.min.js", vendor)
    html = html.replace(
        '<script type="module" src="/static/js/lab.js"></script>',
        '<script type="importmap">' + json.dumps({"imports": imports}) + "</script>",
    )
    html = html.replace('class="brand" href="/"', 'class="brand" href="#compare"')
    html = html.replace("数据集与误差分析", "数据集与标注类别")
    html = html.replace("<title>行人检测实验室", "<title>离线回放 · 行人检测实验室")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    html = html.replace(
        "</body>",
        '<script id="replay-data" type="application/json">'
        + encoded
        + "</script><script>"
        + read("js/replay.js")
        + "</script>"
        + '<script type="module">import "lab/lab.js";</script></body>',
    )
    dest.write_text(html, encoding="utf8")
    print(f"Replay ready: {dest.stat().st_size / 1024**2:.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    export(parser.parse_args().dest)
