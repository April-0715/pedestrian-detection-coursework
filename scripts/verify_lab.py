"""Check the deployed lab with actual images, model forwards and a video frame."""
import io
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_OFFLINE", "true")


def require(ok, message):
    if not ok:
        raise SystemExit(f"验收失败，{message}")


def main():
    import cv2
    from src.system.app import app, get_detector
    from src.system.lab import MODELS, corpus
    from ultralytics import YOLO

    client = app.test_client()
    for path in ["/", "/classic", "/static/vendor/echarts.min.js", "/api/overview", "/api/flow"]:
        with client.get(path) as res:
            require(res.status_code == 200, path)
    require(client.get("/api/lab/runs").json["available"], "实验模型不完整")
    require(len(client.get("/api/lab/samples").json) == 94, "测试样本缺失")
    sample = ROOT / "data/samples/sample_penn_fudan.jpg"
    for run in ("baseline", "lab"):
        items = corpus(run)
        require(len(items) == 94 and sum(len(i["truth"]) for i in items.values()) == 1863, run)
        for key in items:
            require((ROOT / "data/processed/images" / (key + ".jpg")).is_file(), key)
        require(client.get(f"/api/lab/sweep?run={run}&iou=50").status_code == 200, run)
        response = client.post(f"/api/lab/upload?run={run}", data={
            "file": (io.BytesIO(sample.read_bytes()), "sample.jpg")})
        require(response.status_code == 200, f"{run} 上传推理 {response.status_code}")
        for name in MODELS:
            require(not get_detector(name, run).using_fallback, f"{name} 使用了替代模型")
            require(name in response.json["models"], f"{name} 无返回")
        print(run, "94 图、1863 个标注、三模型推理通过", flush=True)
    for seed in (123, 2026):
        path = ROOT / f"models/lab_yolo640_seed{seed}/weights/best.pt"
        result = YOLO(str(path)).predict(str(sample), imgsz=640, device="cpu", verbose=False)
        require(len(result) == 1 and len(result[0].boxes) > 0, f"种子 {seed}")
    video = cv2.VideoCapture(str(ROOT / "data/samples/demo_pedestrians.mp4"))
    try:
        ok, frame = video.read()
        require(ok, "视频解码")
        get_detector("yolov8n", "lab").detect(frame)
    finally:
        video.release()
    print("七份权重、示例视频和实验室接口验收通过。")


if __name__ == "__main__":
    main()
