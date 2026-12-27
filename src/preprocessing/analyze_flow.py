"""Pedestrian-flow analytics from MOT17-02 ground-truth tracks.

Reads the raw MOTChallenge GT (`gt.txt`, all 299 frames with track IDs), computes
per-frame pedestrian counts, track entries/exits, unique pedestrians, moving speed
and density, and writes CSV/JSON + a figure for the dashboard and report.

Usage: python -m src.preprocessing.analyze_flow
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import config as C

SEQ_DIR = C.MOT17_RAW / "MOT17-02-FRCNN"
FPS = 30.0


def read_seqinfo() -> dict:
    info = {"frameRate": 30.0, "seqLength": 299, "imWidth": 1920, "imHeight": 1080}
    p = SEQ_DIR / "seqinfo.ini"
    if p.exists():
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                info[k.strip()] = v.strip()
    out = {}
    for k, v in info.items():
        try:
            out[k] = float(v)
        except Exception:
            out[k] = v
    return out


def main() -> None:
    C.ensure_dirs()
    si = read_seqinfo()
    fps = float(si.get("frameRate", 30.0))
    seq_len = int(float(si.get("seqLength", 299)))

    df = pd.read_csv(
        SEQ_DIR / "gt" / "gt.txt", header=None,
        names=["frame", "track_id", "x", "y", "w", "h", "conf", "cls", "vis"],
    )
    ped = df[(df["cls"] == 1) & (df["conf"] == 1)].copy()
    ped["cx"] = ped["x"] + ped["w"] / 2.0
    ped["cy"] = ped["y"] + ped["h"] / 2.0
    ped["area"] = ped["w"] * ped["h"]

    # per-track entry/exit and speed (pixel displacement between consecutive frames)
    first_frame = ped.groupby("track_id")["frame"].min().to_dict()
    last_frame = ped.groupby("track_id")["frame"].max().to_dict()
    entered = defaultdict(int)
    exited = defaultdict(int)
    for tid, f in first_frame.items():
        if f > 1:
            entered[int(f)] += 1
    for tid, f in last_frame.items():
        if f < seq_len:
            exited[int(f)] += 1

    speed_by_frame = defaultdict(list)
    for tid, g in ped.sort_values("frame").groupby("track_id"):
        g = g.sort_values("frame")
        dx = g["cx"].diff().to_numpy()
        dy = g["cy"].diff().to_numpy()
        frames = g["frame"].to_numpy()
        for i in range(1, len(g)):
            if frames[i] - frames[i - 1] == 1:
                speed_by_frame[int(frames[i])].append(float(np.hypot(dx[i], dy[i])))

    per_frame = []
    for fr in range(1, seq_len + 1):
        sub = ped[ped["frame"] == fr]
        cnt = int(len(sub))
        sp = speed_by_frame.get(fr, [])
        per_frame.append({
            "frame": fr,
            "time_sec": round((fr - 1) / fps, 3),
            "count": cnt,
            "entered": int(entered.get(fr, 0)),
            "exited": int(exited.get(fr, 0)),
            "mean_speed_px_frame": round(float(np.mean(sp)), 3) if sp else 0.0,
            "mean_speed_px_sec": round(float(np.mean(sp)) * fps, 2) if sp else 0.0,
            "density_person_per_mpx": round(cnt / (float(si["imWidth"]) * float(si["imHeight"]) / 1e6), 2),
        })
    fdf = pd.DataFrame(per_frame)
    # smoothed count (1s window) for dashboard trend readability
    win = int(round(fps))
    fdf["count_rolling_1s"] = fdf["count"].rolling(win, min_periods=1, center=True).mean().round(2)
    fdf.to_csv(C.STATS_DIR / "flow_mot17_02.csv", index=False, encoding="utf-8-sig")

    speeds = [s for v in speed_by_frame.values() for s in v]
    max_row = fdf.loc[fdf["count"].idxmax()]
    summary = {
        "sequence": "MOT17-02-FRCNN",
        "source": "MOT17 ground-truth annotations (class=1 pedestrian, conf=1)",
        "fps": fps,
        "frames": seq_len,
        "duration_sec": round(seq_len / fps, 1),
        "unique_pedestrians": int(ped["track_id"].nunique()),
        "total_annotations": int(len(ped)),
        "avg_pedestrians_per_frame": round(float(fdf["count"].mean()), 2),
        "max_pedestrians_in_frame": int(max_row["count"]),
        "peak_frame": int(max_row["frame"]),
        "peak_time_sec": float(max_row["time_sec"]),
        "min_pedestrians_in_frame": int(fdf["count"].min()),
        "entries": int(sum(entered.values())),
        "exits": int(sum(exited.values())),
        "avg_speed_px_per_frame": round(float(np.mean(speeds)), 3) if speeds else 0.0,
        "median_speed_px_per_frame": round(float(np.median(speeds)), 3) if speeds else 0.0,
        "avg_speed_px_per_sec": round(float(np.mean(speeds)) * fps, 1) if speeds else 0.0,
        "density_peak_person_per_mpx": round(float(max_row["density_person_per_mpx"]), 2),
        "per_frame": per_frame,
    }
    (C.STATS_DIR / "flow_mot17_02.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[flow] unique={summary['unique_pedestrians']} avg={summary['avg_pedestrians_per_frame']} "
          f"peak={summary['max_pedestrians_in_frame']}@{summary['peak_time_sec']}s "
          f"entries={summary['entries']} exits={summary['exits']} speed={summary['avg_speed_px_per_sec']} px/s", flush=True)

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.6))
    t = fdf["time_sec"].to_numpy()

    ax = axes[0, 0]
    ax.fill_between(t, fdf["count"], color="#2ee6d6", alpha=0.25)
    ax.plot(t, fdf["count"], color="#0e8f87", linewidth=1.2, label="pedestrians / frame")
    ax.plot(t, fdf["count_rolling_1s"], color="#ffb547", linewidth=1.8, label="1-s rolling mean")
    ax.axhline(summary["avg_pedestrians_per_frame"], color="#ff5c7a", linestyle="--", linewidth=1.0,
               label=f"mean = {summary['avg_pedestrians_per_frame']}")
    ax.set_title("MOT17-02 pedestrian flow: count per frame")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("pedestrians")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ent = fdf[fdf["entered"] > 0].groupby("time_sec")["entered"].sum()
    ext = fdf[fdf["exited"] > 0].groupby("time_sec")["exited"].sum()
    ax.bar(ent.index - 0.06, ent.values, width=0.12, color="#59a14f", label=f"entries (total {summary['entries']})")
    ax.bar(ext.index + 0.06, ext.values, width=0.12, color="#e15759", label=f"exits (total {summary['exits']})")
    ax.set_title("Track entries and exits (track start / end events)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("events")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    hist_df = pd.DataFrame({"speed_px_sec": np.array(speeds) * fps})
    ax.hist(hist_df["speed_px_sec"], bins=40, color="#4e79a7", alpha=0.85)
    ax.axvline(summary["avg_speed_px_per_sec"], color="#ffb547", linewidth=1.6,
               label=f"mean = {summary['avg_speed_px_per_sec']} px/s")
    ax.set_title("Per-track frame-to-frame displacement speed")
    ax.set_xlabel("speed (pixels / s, image-space)")
    ax.set_ylabel("samples")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    cum_unique = (fdf["entered"].cumsum() + 1).where(fdf["entered"].cumsum() > 0, 1)
    # unique pedestrians observed up to time t = max track id? better: cumulative new tracks = count of entries + tracks present at frame 1
    first_counts = (ped[ped["frame"] == 1]["track_id"].nunique()) if (ped["frame"] == 1).any() else 0
    cum = pd.Series(np.cumsum(fdf["entered"].to_numpy()) + first_counts, index=fdf["time_sec"])
    ax.plot(cum.index, cum.values, color="#8e6bbf", linewidth=2.0, label=f"cumulative unique (final {summary['unique_pedestrians']})")
    ax.set_title("Cumulative unique pedestrians over time")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("unique pedestrians")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle("Pedestrian flow monitoring analytics — MOT17-02 (30 fps, 299 frames)", y=0.995)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_pedestrian_flow.png", dpi=150)
    plt.close(fig)
    print("[flow] figure -> results/figures/fig_pedestrian_flow.png")


if __name__ == "__main__":
    main()
