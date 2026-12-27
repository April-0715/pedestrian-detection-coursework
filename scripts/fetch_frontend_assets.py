"""Retrieve Apache ECharts 5.6.0 for offline dashboard use."""
from pathlib import Path
from urllib.request import urlopen
import hashlib

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "src/system/static/vendor/echarts.min.js"
URL = "https://cdn.jsdelivr.net/npm/echarts@5.6.0/dist/echarts.min.js"
SHA256 = "e84270bd0cd5bdf60fefc26d00c2a391cb2e81f4d26a7a9ee16185a54773a3cf"

def main():
    if TARGET.is_file() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == SHA256:
        print("ECharts already installed.")
        return
    with urlopen(URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("ECharts checksum mismatch; not installed.")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(data)
    print("ECharts installed.")

if __name__ == "__main__":
    main()
