"""Build an isolated classroom environment without modifying system Python."""

import argparse
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cu126"], default="cpu")
    parser.add_argument("--dest", type=Path, default=ROOT / ".venv")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 13):
        raise SystemExit("本演示包的依赖按 Python 3.13 固定，请使用 py -3.13 运行")
    dest = args.dest.resolve()
    if dest.exists() and not (dest / "pyvenv.cfg").is_file():
        raise SystemExit("目标目录已存在且不是虚拟环境，请另选空目录")
    if not dest.exists():
        venv.create(dest, with_pip=True)
    exe = dest / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    pip = [str(exe), "-m", "pip", "--disable-pip-version-check"]
    subprocess.run(
        pip
        + [
            "install",
            f"torch==2.7.1+{args.device}",
            f"torchvision==0.22.1+{args.device}",
            "--index-url",
            f"https://download.pytorch.org/whl/{args.device}",
        ],
        check=True,
        cwd=ROOT,
    )
    subprocess.run(pip + ["install", "-r", "requirements.lab.txt"], check=True, cwd=ROOT)
    subprocess.run(pip + ["check"], check=True, cwd=ROOT)
    print("Dependencies installed. Reproduce data and models before dashboard checks.")


if __name__ == "__main__":
    main()
