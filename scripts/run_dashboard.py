"""Local-only classroom launcher. Run with --open to open the browser."""

from __future__ import annotations

import argparse
import logging
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="行人检测实验室")
    parser.add_argument("--port", type=int, default=5000, help="localhost 端口，0 自动分配")
    parser.add_argument("--open", action="store_true", help="就绪后打开默认浏览器")
    parser.add_argument("--check", action="store_true", help="仅检查环境、权重、样本与接口")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("端口范围为 0–65535")
    try:
        from werkzeug.serving import make_server

        from src.system.app import app
    except ImportError as exc:
        raise SystemExit(f"依赖未就绪，详见 README.md。缺少模块或组件 {exc}") from exc

    logging.basicConfig(level=logging.INFO)
    if args.check:
        client = app.test_client()
        health = client.get("/api/health").get_json()
        samples = client.get("/api/lab/samples")
        available = health.get("available_models", [])
        print(f"运行设备 {health['device']}，模型 {available}")
        if (
            samples.status_code != 200
            or len(samples.json) != 94
            or not {"yolov8n", "ssdlite", "hog_svm"}.issubset(available)
        ):
            raise SystemExit("请检查权重、测试集和评测文件是否齐全")
        print("94 张测试样本已就绪，实验模型可用", client.get("/api/lab/runs").json["available"])
        return

    try:
        server = make_server("127.0.0.1", args.port, app, threaded=True)
    except SystemExit:
        if not args.open or not args.port:
            raise
        server = make_server("127.0.0.1", 0, app, threaded=True)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"行人检测实验室  {url}  按 Ctrl+C 停止服务", flush=True)
    with server:
        if args.open:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
