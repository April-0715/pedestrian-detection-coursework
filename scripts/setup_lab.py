"""Build an isolated classroom environment without modifying system Python."""

import argparse
import shutil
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
    if sys.version_info[:2] not in [(3, 12), (3, 13)]:
        raise SystemExit("请使用 Python 3.12 或 3.13")
    dest = args.dest.resolve()
    if dest.exists() and not (dest / "pyvenv.cfg").is_file():
        raise SystemExit("目标目录已存在且不是虚拟环境，请另选空目录")
    if dest.exists():
        config = (dest / "pyvenv.cfg").read_text(encoding="utf8").lower()
        if "include-system-site-packages = true" in config:
            raise SystemExit("请使用独立环境，不要复用继承全局包的 .venv")
    if not dest.exists():
        venv.create(dest, with_pip=True)
    exe = dest / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    pip = [str(exe), "-m", "pip", "--disable-pip-version-check"]
    subprocess.run([str(exe), "-c",
                    "import sys; sys.exit(sys.version_info[:2] not in [(3,12),(3,13)] or sys.prefix==sys.base_prefix)"],
                   check=True)
    uv = shutil.which("uv")
    installer = [uv, "pip", "install", "--python", str(exe)] if uv else pip + ["install"]
    subprocess.run(
        installer
        + [
            f"torch==2.7.1+{args.device}",
            f"torchvision==0.22.1+{args.device}",
            "--index-url",
            f"https://download.pytorch.org/whl/{args.device}",
        ],
        check=True,
        cwd=ROOT,
    )
    subprocess.run(installer + ["-r", "requirements.lab.txt"], check=True, cwd=ROOT)
    subprocess.run(([uv, "pip", "check", "--python", str(exe)] if uv else pip + ["check"]), check=True, cwd=ROOT)
    print("Dependencies installed. Run scripts/verify_lab.py after installing assets.")


if __name__ == "__main__":
    main()
