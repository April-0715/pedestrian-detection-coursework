"""Automated smoke tests for the smart-dashboard backend (Flask test client).

Usage: python scripts/smoke_test.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.system.app import app  # noqa: E402


def main() -> int:
    failures = []
    client = app.test_client()

    def check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""), flush=True)
        if not cond:
            failures.append(name)

    r = client.get("/api/health")
    j = r.get_json() or {}
    check("GET /api/health", r.status_code == 200 and j.get("ok") is True, str(j))
    check("health version v4.0 + device info",
          j.get("version") == "v4.0" and j.get("device") in ("cpu", "cuda")
          and isinstance(j.get("available_models"), list),
          f"version={j.get('version')} device={j.get('device')} models={j.get('available_models')}")

    r = client.get("/api/overview")
    ov = r.get_json() or {}
    check("GET /api/overview", r.status_code == 200 and ov.get("totals", {}).get("images", 0) > 0,
          f"images={ov.get('totals', {}).get('images')} models={len(ov.get('models', []))}")
    check("overview version v4.0 + device + available_models_meta.device",
          ov.get("version") == "v4.0" and ov.get("device") in ("cpu", "cuda")
          and all(isinstance(m.get("device"), str) for m in ov.get("available_models_meta", [])),
          f"version={ov.get('version')} device={ov.get('device')} "
          f"meta_devices={[m.get('device') for m in ov.get('available_models_meta', [])]}")
    check("overview has 3 models", len(ov.get("models", [])) >= 3,
          str([m.get("key") for m in ov.get("models", [])]))
    check("overview has datasets/types/scale/density",
          len(ov.get("datasets", [])) == 3 and len(ov.get("pedestrian_types", [])) >= 4
          and len(ov.get("scale_distribution", [])) == 9 and len(ov.get("density_distribution", [])) == 9)
    check("overview figures & samples", len(ov.get("figures", [])) > 0 and len(ov.get("samples", {}).get("images", [])) > 0)
    check("overview external/stability summaries are graceful",
          isinstance(ov.get("external"), dict) and isinstance(ov.get("stability"), dict)
          and isinstance(ov["external"].get("available"), bool)
          and isinstance(ov["stability"].get("available"), bool),
          f"external={ov.get('external', {}).get('available')} "
          f"stability={ov.get('stability', {}).get('available')}")

    flow_ov = ov.get("flow") or {}
    flow_trend = flow_ov.get("trend") or []
    check("overview has flow summary (<=100 trend, no per_frame)",
          flow_ov.get("available") is True and 0 < len(flow_trend) <= 100 and "per_frame" not in flow_ov,
          f"trend={len(flow_trend)} total={flow_ov.get('total_frames')}")
    check("overview has error_analysis field", isinstance(ov.get("error_analysis"), dict),
          f"available={ov.get('error_analysis', {}).get('available')}")

    r = client.get("/api/flow")
    jf = r.get_json() or {}
    pf = jf.get("per_frame")
    check("GET /api/flow",
          r.status_code == 200 and jf.get("available") is True
          and isinstance(pf, list) and len(pf) > 0
          and "unique_pedestrians" in jf and "avg_pedestrians_per_frame" in jf,
          f"status={r.status_code} frames={len(pf) if isinstance(pf, list) else 'n/a'} "
          f"unique={jf.get('unique_pedestrians')}")

    for route in ["/api/models", "/api/dataset_comparison", "/api/external", "/api/stability"]:
        r = client.get(route)
        body = r.get_json()
        check(f"GET {route}", r.status_code == 200 and isinstance(body, dict),
              f"status={r.status_code}")

    # 新数据文件可能尚未生成：缺失时也必须 200 + available=false；存在时校验基本结构
    r = client.get("/api/external")
    je = r.get_json() or {}
    check("GET /api/external available flag",
          r.status_code == 200 and isinstance(je.get("available"), bool),
          f"status={r.status_code} available={je.get('available')} err={je.get('error')}")
    if je.get("available") is True:
        check("external_eval structure",
              isinstance(je.get("models"), (dict, list)) and len(je.get("models") or []) > 0
              and isinstance(je.get("external"), dict),
              f"models={list(je.get('models', {}).keys()) if isinstance(je.get('models'), dict) else len(je.get('models', []))}")
    else:
        check("external_eval missing graceful payload", je.get("available") is False)

    r = client.get("/api/stability")
    js = r.get_json() or {}
    check("GET /api/stability available flag",
          r.status_code == 200 and isinstance(js.get("available"), bool),
          f"status={r.status_code} available={js.get('available')} err={js.get('error')}")
    if js.get("available") is True:
        check("stability structure",
              isinstance(js.get("bootstrap"), dict)
              and isinstance(js.get("bootstrap", {}).get("models"), (dict, list)),
              f"bootstrap_keys={list((js.get('bootstrap') or {}).keys())}")
    else:
        check("stability missing graceful payload", js.get("available") is False)

    r = client.get("/")
    html = r.get_data(as_text=True)
    check("GET / (HTML)", r.status_code == 200 and "行人检测" in html and "echarts" in html.lower(),
          f"{len(html)} bytes")

    classic = client.get("/classic")
    check("classic dashboard", classic.status_code == 200 and "智慧大屏" in classic.get_data(as_text=True))
    lab = client.get("/api/lab/samples").get_json()
    check("lab test set", len(lab) == 94 and sum(row["count"] for row in lab) == 1863)
    sample_id = lab[0]["id"]
    check("lab annotations", bool(client.get(f"/api/lab/compare/{sample_id}").json["truth"]))
    runs = client.get("/api/lab/runs").json
    for run in (["baseline", "lab"] if runs["available"] else ["baseline"]):
        frame = ROOT / "data" / "samples" / "sample_penn_fudan.jpg"
        resp = client.post(f"/api/lab/upload?run={run}",
                           data={"file": (io.BytesIO(frame.read_bytes()), frame.name)})
        body = resp.json
        check(f"three-model upload ({run})",
              resp.status_code == 200 and body["truth"] is None and len(body["models"]) == 3,
              str(body.get("timings", body.get("error"))))
        with client.get(f"/api/live/stream?model=yolov8n&source=video&line=0.5&run={run}", buffered=False) as stream:
            check(f"live tracking ({run})", stream.status_code == 200
                  and b"image/jpeg" in next(iter(stream.response))
                  and client.get("/api/live/status").json["crossings"] is not None)
    client.post("/api/live/stop")

    r = client.get("/figures/fig_model_comparison.png")
    check("GET /figures/fig_model_comparison.png", r.status_code == 200 and len(r.data) > 5000, f"{len(r.data)} bytes")

    # /api/detect with each model
    sample = ROOT / "data" / "samples" / "sample_penn_fudan.jpg"
    if not sample.exists():
        cands = sorted((ROOT / "data" / "samples").glob("*.jpg"))
        sample = cands[0] if cands else None
    if sample is not None:
        last_det = {}
        for key in ["yolov8n", "ssdlite", "hog_svm"]:
            data = {"model": key, "file": (io.BytesIO(sample.read_bytes()), sample.name)}
            r = client.post("/api/detect", data=data, content_type="multipart/form-data")
            j = r.get_json() or {}
            last_det = j
            check(f"POST /api/detect ({key})", r.status_code == 200 and j.get("ok") is True,
                  f"count={j.get('count')} ms={j.get('inference_ms')} err={j.get('error')}")
            check(f"detect result has image ({key})", isinstance(j.get("image_base64"), str)
                  and j.get("image_base64", "").startswith("data:image/jpeg;base64,"))
        check("detect default conf is 0.25", last_det.get("conf") == 0.25,
              f"conf={last_det.get('conf')}")

        # conf=0.5 应生效且所有框分数 >= 0.5
        data = {"model": "yolov8n", "conf": "0.5",
                "file": (io.BytesIO(sample.read_bytes()), sample.name)}
        r = client.post("/api/detect", data=data, content_type="multipart/form-data")
        j = r.get_json() or {}
        scores = [float(d.get("score", 0)) for d in j.get("detections", [])]
        check("POST /api/detect conf=0.5",
              r.status_code == 200 and j.get("ok") is True and j.get("conf") == 0.5
              and all(s >= 0.5 for s in scores),
              f"conf={j.get('conf')} count={j.get('count')} min_score={min(scores) if scores else None}")

        # 非法 conf：非数字 / 越界均回退 0.25，不报 500
        for raw_conf in ["abc", "1.5"]:
            data = {"model": "yolov8n", "conf": raw_conf,
                    "file": (io.BytesIO(sample.read_bytes()), sample.name)}
            r = client.post("/api/detect", data=data, content_type="multipart/form-data")
            j = r.get_json() or {}
            check(f"POST /api/detect illegal conf={raw_conf}",
                  r.status_code == 200 and j.get("ok") is True and j.get("conf") == 0.25,
                  f"status={r.status_code} conf={j.get('conf')} err={j.get('error')}")
    else:
        failures.append("no sample image for /api/detect")

    r = client.get("/api/live/status")
    j = r.get_json() or {}
    check("GET /api/live/status", r.status_code == 200 and "running" in j, str(j))
    check("/api/live/status has conf", "conf" in j and isinstance(j.get("conf"), (int, float)),
          f"conf={j.get('conf')}")

    print(f"\nSMOKE TEST: {'ALL PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
