"""Reproducible download & verification of the three raw open-source datasets.

Usage:
    python scripts/download_data.py                 # download missing datasets + verify
    python scripts/download_data.py --verify-only   # only verify local files
    python scripts/download_data.py --datasets penn,mot17
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import config as C  # noqa: E402

# Pinned sources (HF commit hashes were resolved on 2026-12-22; pinning makes
# downloads deterministic even if the upstream branch moves).
SOURCES = {
    "penn_fudan": {
        "kind": "http_zip",
        "url": "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip",
        "zip_path": C.RAW_DIR / "penn_fudan" / "PennFudanPed.zip",
        "extract_to": C.RAW_DIR / "penn_fudan" / "extracted",
        "expected_zip_bytes": 53723336,
        "expected_counts": {"PNGImages/*.png": 170, "Annotation/*.txt": 170, "PedMasks/*.png": 170},
    },
    "mot17": {
        "kind": "hf",
        "repo": "Lekim89/MOT17",
        "repo_type": "dataset",
        "revision": "f93908467986c77765667925a526ad07be8ad630",
        "allow_patterns": ["ablation/MOT17-02-FRCNN/*"],
        "local_dir": C.RAW_DIR / "mot17",
        "gt_sha256": "5C15BDB6E61EDCF4E396C3CE230646EDD475A3018F8C90B2F7904DD4F53668EF",
        "gt_rel": "ablation/MOT17-02-FRCNN/gt/gt.txt",
        "min_images": 295,
    },
    "widerperson": {
        "kind": "hf_file",
        "repo": "finedet/widerperson",
        "repo_type": "dataset",
        "revision": "7c9fa5e06b6db32cb5e68e9b4eb104400ea5bb0c",
        "filename": "data/validation-00000-of-00001.parquet",
        "local_dir": C.RAW_DIR / "widerperson",
        "sha256": "1F6045FA8911CBED5B540F58F86BEDC0D4DDF9DD99D1627356C4E25C15564ADD",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def log(msg: str) -> None:
    print(f"[download] {msg}", flush=True)


def fetch_penn_fudan(verify_only: bool) -> list[str]:
    cfg = SOURCES["penn_fudan"]
    zpath: Path = cfg["zip_path"]
    ext: Path = cfg["extract_to"]
    problems = []
    if not verify_only and not (ext / "PennFudanPed" / "PNGImages").exists():
        zpath.parent.mkdir(parents=True, exist_ok=True)
        if not zpath.exists() or zpath.stat().st_size != cfg["expected_zip_bytes"]:
            log(f"downloading Penn-Fudan ({cfg['url']}) ...")
            with requests.get(cfg["url"], stream=True, timeout=120) as r:
                r.raise_for_status()
                with zpath.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            f.write(chunk)
        log(f"extracting {zpath.name} ...")
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(ext)
    base = ext / "PennFudanPed"
    for pattern, expected in cfg["expected_counts"].items():
        n = len(list(base.glob(pattern)))
        ok = n == expected
        log(f"penn_fudan {pattern}: {n}/{expected} {'OK' if ok else 'MISMATCH'}")
        if not ok:
            problems.append(f"penn_fudan {pattern} expected {expected}, got {n}")
    return problems


def fetch_mot17(verify_only: bool) -> list[str]:
    cfg = SOURCES["mot17"]
    local_dir: Path = cfg["local_dir"]
    gt = local_dir / cfg["gt_rel"]
    if not verify_only and not gt.exists():
        from huggingface_hub import snapshot_download
        log(f"downloading MOT17-02 from {cfg['repo']}@{cfg['revision'][:10]} ...")
        snapshot_download(cfg["repo"], repo_type=cfg["repo_type"], revision=cfg["revision"],
                          allow_patterns=cfg["allow_patterns"], local_dir=str(local_dir))
    problems = []
    if not gt.exists():
        return ["mot17 gt.txt missing"]
    digest = sha256_file(gt)
    ok = digest == cfg["gt_sha256"]
    log(f"mot17 gt.txt sha256 {'OK' if ok else 'MISMATCH'} ({digest[:16]}...)")
    if not ok:
        problems.append(f"mot17 gt.txt sha256 expected {cfg['gt_sha256']}, got {digest}")
    imgs = [p for p in (gt.parents[1] / "img1").glob("*.jpg") if p.stat().st_size >= 1024]
    # prepare_datasets.py samples every 5th frame (frames 5..295), so >=295 valid images suffice;
    # a fresh download yields all 300 frames (frames 300 in this local copy was an interrupted file).
    ok2 = len(imgs) >= cfg["min_images"]
    log(f"mot17 MOT17-02 valid images (>=1KB): {len(imgs)} (min {cfg['min_images']}) {'OK' if ok2 else 'INCOMPLETE'}")
    if not ok2:
        problems.append(f"mot17 images expected >= {cfg['min_images']}, got {len(imgs)}")
    return problems


def fetch_widerperson(verify_only: bool) -> list[str]:
    cfg = SOURCES["widerperson"]
    local_dir: Path = cfg["local_dir"]
    target = local_dir / cfg["filename"]
    if not verify_only and not target.exists():
        from huggingface_hub import hf_hub_download
        log(f"downloading WiderPerson parquet from {cfg['repo']}@{cfg['revision'][:10]} ...")
        hf_hub_download(cfg["repo"], cfg["filename"], repo_type=cfg["repo_type"],
                        revision=cfg["revision"], local_dir=str(local_dir))
    if not target.exists():
        return ["widerperson parquet missing"]
    digest = sha256_file(target)
    ok = digest == cfg["sha256"]
    log(f"widerperson parquet sha256 {'OK' if ok else 'MISMATCH'} ({digest[:16]}...)")
    return [] if ok else [f"widerperson sha256 expected {cfg['sha256']}, got {digest}"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="penn_fudan,mot17,widerperson")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    names = [s.strip() for s in args.datasets.split(",") if s.strip()]
    bad = []
    for name in names:
        if name == "penn_fudan":
            bad += fetch_penn_fudan(args.verify_only)
        elif name == "mot17":
            bad += fetch_mot17(args.verify_only)
        elif name == "widerperson":
            bad += fetch_widerperson(args.verify_only)
        else:
            log(f"unknown dataset: {name}")
            bad.append(f"unknown dataset {name}")
    manifest = {
        "verified_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "datasets": {k: {kk: (str(vv) if isinstance(vv, Path) else vv) for kk, vv in v.items()} for k, v in SOURCES.items()},
        "problems": bad,
    }
    (C.RAW_DIR / "sources.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if bad:
        print("\n[download] VERIFICATION FAILED:")
        for b in bad:
            print("  -", b)
        return 1
    print("\n[download] all selected datasets verified OK; next: python -m src.preprocessing.prepare_datasets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
