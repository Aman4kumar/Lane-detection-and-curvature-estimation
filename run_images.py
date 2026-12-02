#!/usr/bin/env python3
"""Run the pipeline on the test images: annotated outputs, a stage-by-stage figure and a results table.

  python run_images.py --images data/test_images --calib data/camera_cal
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

import lane_pipeline as L

HERE = Path(__file__).resolve().parent


def load_calibration(calib_dir: Path):
    cache = HERE / "camera_calibration.npz"
    if cache.exists():
        c = np.load(cache)
        return c["mtx"], c["dist"], float(c["rms"]), int(c["n"])
    mtx, dist, rms, n = L.calibrate_camera(str(calib_dir / "*.jpg"))
    np.savez(cache, mtx=mtx, dist=dist, rms=rms, n=n)
    return mtx, dist, rms, n


def stage_figure(rgb, res, path, calib_img):
    und, binary, bw = res["undistorted"], res["binary"], res["warped"]
    (lx, ly), (rx, ry) = res["pixels"]
    fit_vis = np.dstack([bw * 255] * 3).astype(np.uint8)
    for x0, y0, x1, y1 in res["boxes"]:
        cv2.rectangle(fit_vis, (x0, y0), (x1, y1), (0, 255, 0), 3)
    fit_vis[ly, lx] = (255, 0, 0); fit_vis[ry, rx] = (0, 0, 255)
    ploty = np.linspace(0, L.H - 1, L.H)
    src_vis = und.copy(); cv2.polylines(src_vis, [L.SRC.astype(np.int32)], True, (255, 0, 0), 3)
    panels = [(calib_img, "1. Calibration (chessboard: raw | corrected)"), (und, "2. Distortion correction"),
              (binary * 255, "3. Sobel-x + HLS threshold"), (src_vis, "4a. Perspective source region"),
              (bw * 255, "4b. Bird's-eye view"), (fit_vis, "5. Sliding windows + polynomial fit"),
              (res["frame"], "6-7. Curvature, offset, overlay")]
    fig, axes = plt.subplots(2, 4, figsize=(20, 6.4))
    for ax, (img, title) in zip(axes.flat, panels):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None); ax.set_title(title, fontsize=11); ax.axis("off")
        if title.startswith("5."):
            ax.plot(np.polyval(res["raw_fits"][0], ploty), ploty, "y", lw=2)
            ax.plot(np.polyval(res["raw_fits"][1], ploty), ploty, "y", lw=2)
    axes.flat[-1].axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, default=HERE / "data" / "test_images")
    ap.add_argument("--calib", type=Path, default=HERE / "data" / "camera_cal")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "test_images")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mtx, dist, rms, n = load_calibration(args.calib)
    print(f"camera calibration: {n} chessboards, RMS reprojection error {rms:.3f} px")

    rows = []
    for f in sorted(args.images.glob("*.jpg")):
        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        res = L.LaneTracker(mtx, dist, n_smooth=1).process(rgb, debug=True)   # still image: no history
        row = dict(image=f.name, detected=res["ok"], passed_sanity_check=res.get("accepted", False))
        if res["ok"]:
            row.update({k: round(res[k], 3 if k in ("offset_m", "lane_width_m") else 0)
                        for k in ("curvature_m", "curvature_left_m", "curvature_right_m", "offset_m", "lane_width_m")})
            cv2.imwrite(str(args.out / f.name), cv2.cvtColor(res["frame"], cv2.COLOR_RGB2BGR))
            if f.name == "test3.jpg":
                raw = cv2.imread(str(args.calib / "calibration1.jpg"))
                cal = cv2.cvtColor(np.hstack([raw, np.full((raw.shape[0], 40, 3), 255, np.uint8), cv2.undistort(raw, mtx, dist)]), cv2.COLOR_BGR2RGB)
                stage_figure(rgb, res, args.out.parent / "pipeline_stages.png", cal)
        rows.append(row); print(row)

    with open(args.out.parent / "test_images_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    thumbs = [cv2.resize(cv2.imread(str(args.out / r["image"])), (640, 360)) for r in rows if r["detected"]]
    if len(thumbs) == 8:
        cv2.imwrite(str(args.out.parent / "test_images_grid.jpg"), np.vstack([np.hstack(thumbs[i:i + 2]) for i in range(0, 8, 2)]))
    (args.out.parent / "calibration.json").write_text(json.dumps(dict(chessboards_used=n, rms_reprojection_px=rms), indent=2))


if __name__ == "__main__":
    main()
