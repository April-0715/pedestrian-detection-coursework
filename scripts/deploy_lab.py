"""Install the pinned classroom release without training or modifying global Python."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPO = "April-0715/pedestrian-detection-coursework"
MANIFEST = json.loads(Path(__file__).with_name("lab-assets.json").read_text("utf8"))
TAG = MANIFEST["tag"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(name, spec, source, tmp):
    archive = source / name
    if not archive.is_file():
        if not shutil.which("gh"):
            raise SystemExit(f"请先用 GitHub CLI 登录，或将 {name} 放入 {source}")
        archive = tmp / name
        subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-p", name,
                        "--dir", str(tmp)], check=True)
    if digest(archive) != spec["sha256"]:
        raise SystemExit(f"压缩包校验失败，请重新下载 {name}")
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(spec["files"]):
            raise SystemExit(f"文件清单不匹配 {name}")
        for key, expected in spec["files"].items():
            dest = tmp / key
            if not dest.resolve().is_relative_to(tmp.resolve()):
                raise SystemExit(f"非法路径 {key}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(key) as inp, dest.open("xb") as out:
                shutil.copyfileobj(inp, out)
            if digest(dest) != expected:
                raise SystemExit(f"文件校验失败 {key}")


def install(source):
    pending = {}
    for name, spec in MANIFEST["assets"].items():
        for key, expected in spec["files"].items():
            path = ROOT / key
            if path.resolve() != path:
                raise SystemExit(f"拒绝写入重定向路径 {path}")
            if not path.exists():
                pending.setdefault(name, []).append(key)
            elif not path.is_file() or digest(path) != expected:
                raise SystemExit(f"本地文件与发布版不同，已保留原文件。请用全新副本部署。{key}")
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        tmp = Path(folder)
        for name in pending:
            print("检查资源包", name, flush=True)
            stage(name, MANIFEST["assets"][name], source, tmp)
        for keys in pending.values():
            for key in keys:
                target = ROOT / key
                target.parent.mkdir(parents=True, exist_ok=True)
                with (tmp / key).open("rb") as inp, target.open("xb") as out:
                    shutil.copyfileobj(inp, out)
    print("权重与演示资源已通过 SHA-256 校验。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / "release-assets")
    parser.add_argument("--device", choices=["cpu", "cu126"], default="cpu")
    parser.add_argument("--no-open", action="store_true", help="仅安装和验收")
    parser.add_argument("--current-env", action="store_true", help="使用已备好的 Python 环境")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        raise SystemExit("请使用 Python 3.12 或 3.13")
    if not args.current_env and sys.version_info[:2] not in [(3, 12), (3, 13)]:
        raise SystemExit("自动安装需要 Python 3.12 或 3.13")
    install(args.assets.resolve())
    exe = sys.executable
    if not args.current_env:
        subprocess.run([exe, "scripts/setup_lab.py", "--device", args.device], cwd=ROOT, check=True)
        exe = str(ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))
    subprocess.run([exe, "scripts/verify_lab.py"], cwd=ROOT, check=True)
    if not args.no_open:
        subprocess.run([exe, "scripts/run_dashboard.py", "--open"], cwd=ROOT, check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"部署未完成。请检查网络、仓库权限和 README 的故障排查。{exc}") from exc
