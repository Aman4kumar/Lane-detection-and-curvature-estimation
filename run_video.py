#!/usr/bin/env python3
"""Annotate a dash-cam video and measure tracking stability.

  python run_video.py --video data/project_video.mp4
Writes results/project_video_output.mp4, results/video_frames.csv (per-frame measurements),
results/video_summary.json, results/video_stability.png and a short README GIF. The video is also run with
smoothing off (n_smooth = 1) to quantify what the 5-frame moving average buys.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import lane_pipeline as L
from run_images import load_calibration

HERE = Path(__file__).resolve().parent


def run(video, mtx, dist, n_smooth, out_mp4=None, gif_path=None, gif_range=(0, 0)):
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (L.W, L.H)) if out_mp4 else None
    tr = L.LaneTracker(mtx, dist, n_smooth=n_smooth)
    rows, gif = [], []
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        res = tr.process(cv2.cvtColor(cv2.resize(bgr, (L.W, L.H)), cv2.COLOR_BGR2RGB))
        rows.append(dict(frame=i, t_s=round(i / fps, 3), ok=res["ok"], accepted=bool(res.get("accepted", False)),
                         curvature_m=round(res.get("curvature_m", np.nan), 1), offset_m=round(res.get("offset_m", np.nan), 4),
                         lane_width_m=round(res.get("lane_width_m", np.nan), 3)))
        if writer:
            writer.write(cv2.cvtColor(res["frame"], cv2.COLOR_RGB2BGR))
        if gif_path and gif_range[0] <= i < gif_range[1] and i % 3 == 0:
            gif.append(Image.fromarray(cv2.resize(res["frame"], (480, 270), interpolation=cv2.INTER_AREA)))
        i += 1
    cap.release()
    if writer:
        writer.release()
    if gif:
        gif = [g.quantize(colors=96, method=Image.Quantize.MEDIANCUT) for g in gif]
        gif[0].save(gif_path, save_all=True, append_images=gif[1:], duration=int(3000 / fps), loop=0, optimize=True)
    return rows, tr.stats, fps


def stability(rows):
    off = np.array([r["offset_m"] for r in rows], float)
    curv = np.array([r["curvature_m"] for r in rows], float)
    width = np.array([r["lane_width_m"] for r in rows], float)
    d_off = np.abs(np.diff(off))
    return dict(frames=len(rows), frames_with_lane=int(np.isfinite(off).sum()),
                frames_passing_sanity=int(sum(r["accepted"] for r in rows)),
                offset_jitter_mean_cm=float(np.nanmean(d_off) * 100), offset_jitter_p95_cm=float(np.nanpercentile(d_off, 95) * 100),
                curvature_jitter_median_pct=float(np.nanmedian(np.abs(np.diff(curv)) / curv[:-1]) * 100),
                lane_width_mean_m=float(np.nanmean(width)), lane_width_std_m=float(np.nanstd(width)),
                curvature_median_m=float(np.nanmedian(curv)),
                offset_range_m=[float(np.nanmin(off)), float(np.nanmax(off))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=HERE / "data" / "project_video.mp4")
    ap.add_argument("--calib", type=Path, default=HERE / "data" / "camera_cal")
    args = ap.parse_args()
    res_dir = HERE / "results"; res_dir.mkdir(exist_ok=True)
    mtx, dist, _, _ = load_calibration(args.calib)

    rows5, stats5, fps = run(args.video, mtx, dist, 5, res_dir / "project_video_output.mp4",
                             res_dir / "demo.gif", gif_range=(int(19 * 25), int(27 * 25)))
    rows1, stats1, _ = run(args.video, mtx, dist, 1)
    with open(res_dir / "video_frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows5[0].keys())); w.writeheader(); w.writerows(rows5)
    summary = {"smoothing_5_frames": dict(**stability(rows5), tracker=stats5),
               "no_smoothing": dict(**stability(rows1), tracker=stats1), "fps": fps}
    (res_dir / "video_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    t = np.array([r["t_s"] for r in rows5])
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(t, [r["offset_m"] * 100 for r in rows1], color="0.7", lw=1, label="no smoothing")
    ax[0].plot(t, [r["offset_m"] * 100 for r in rows5], lw=1.6, label="5-frame moving average")
    ax[0].set_ylabel("vehicle offset [cm]"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].semilogy(t, [r["curvature_m"] for r in rows1], color="0.7", lw=1, label="no smoothing")
    ax[1].semilogy(t, [r["curvature_m"] for r in rows5], lw=1.6, label="5-frame moving average")
    ax[1].set_ylabel("radius of curvature [m]"); ax[1].set_xlabel("time [s]"); ax[1].grid(alpha=.3, which="both")
    fig.suptitle("project_video.mp4: per-frame measurements"); plt.tight_layout()
    plt.savefig(res_dir / "video_stability.png", dpi=130); plt.close()


if __name__ == "__main__":
    main()
