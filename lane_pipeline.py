"""Classical lane detection and curvature estimation from monocular dash-cam footage.

7-stage pipeline
  1. camera calibration      - chessboard images -> camera matrix + distortion coefficients
  2. distortion correction   - undistort every frame
  3. thresholding            - Sobel-x gradient on lightness + HLS colour masks (yellow / white)
  4. bird's-eye view         - perspective transform of the road region (inverse perspective mapping)
  5. lane fitting            - histogram + sliding windows (or search around the previous fit), 2nd-order polynomials
  6. measurement             - radius of curvature and vehicle offset in metres
  7. overlay                 - lane area warped back onto the undistorted frame, with the measurements
For video, accepted fits pass sanity checks and the polynomial coefficients are averaged over the last
N (default 5) frames; a frame that fails the checks reuses the smoothed fit.
"""
from __future__ import annotations

import glob
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720

# ---------------------------------------------------------------- stage 1-2: calibration -------------
def calibrate_camera(pattern: str, nx: int = 9, ny: int = 6):
    """Returns (camera_matrix, dist_coeffs, rms_reprojection_error_px, n_images_used)."""
    objp = np.zeros((nx * ny, 3), np.float32)
    objp[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2)
    obj_pts, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for f in sorted(glob.glob(pattern)):
        gray = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (nx, ny), None)
        if ok:
            obj_pts.append(objp)
            img_pts.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit))
    rms, mtx, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return mtx, dist, float(rms), len(obj_pts)


# ---------------------------------------------------------------- stage 3: thresholding --------------
def threshold(rgb: np.ndarray) -> np.ndarray:
    """Binary lane-pixel mask (uint8 0/1)."""
    hls = cv2.cvtColor(rgb, cv2.COLOR_RGB2HLS)
    hue, light, sat = hls[:, :, 0], hls[:, :, 1], hls[:, :, 2]
    sobelx = np.absolute(cv2.Sobel(light, cv2.CV_64F, 1, 0, ksize=3))
    sobelx = np.uint8(255 * sobelx / max(sobelx.max(), 1e-6))
    grad = (sobelx >= 20) & (sobelx <= 100) & (light >= 60)          # vertical-ish edges, not in deep shadow
    saturation = (sat >= 170) & (light >= 60)                         # strongly coloured paint
    yellow = (hue >= 15) & (hue <= 35) & (sat >= 90) & (light >= 80)
    white = light >= 205
    return (grad | saturation | yellow | white).astype(np.uint8)


# ---------------------------------------------------------------- stage 4: bird's-eye view -----------
SRC = np.float32([[585, 455], [698, 455], [1110, 720], [205, 720]])   # tuned on straight_lines1/2.jpg
DST = np.float32([[320, 0], [960, 0], [960, 720], [320, 720]])
M = cv2.getPerspectiveTransform(SRC, DST)
MINV = cv2.getPerspectiveTransform(DST, SRC)


def warp(img):
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR)


# metres per pixel in the bird's-eye view: a US highway lane is 3.7 m wide and measures 625 px in the warped
# straight_lines1/2 images (621-633 px top to bottom); the warped road region spans ~30 m ahead
XM_PER_PIX = 3.7 / 625
YM_PER_PIX = 30.0 / H


# ---------------------------------------------------------------- stage 5: lane fitting --------------
def sliding_window_pixels(bw, nwindows=9, margin=100, minpix=50):
    hist = np.sum(bw[H // 2:, :], axis=0)
    mid = W // 2
    lx, rx = int(np.argmax(hist[150:mid]) + 150), int(np.argmax(hist[mid:W - 150]) + mid)
    ys, xs = bw.nonzero()
    win_h = H // nwindows
    left, right, boxes = [], [], []
    for w in range(nwindows):
        y0, y1 = H - (w + 1) * win_h, H - w * win_h
        for cx, store in ((lx, left), (rx, right)):
            boxes.append((cx - margin, y0, cx + margin, y1))
            store.append(((ys >= y0) & (ys < y1) & (xs >= cx - margin) & (xs < cx + margin)).nonzero()[0])
        if len(left[-1]) > minpix:
            lx = int(xs[left[-1]].mean())
        if len(right[-1]) > minpix:
            rx = int(xs[right[-1]].mean())
    li, ri = np.concatenate(left), np.concatenate(right)
    return (xs[li], ys[li]), (xs[ri], ys[ri]), boxes


def around_poly_pixels(bw, left_fit, right_fit, margin=70):
    ys, xs = bw.nonzero()
    out = []
    for fit in (left_fit, right_fit):
        c = np.polyval(fit, ys)
        m = (xs > c - margin) & (xs < c + margin)
        out.append((xs[m], ys[m]))
    return out[0], out[1], []


def fit(pix, min_pixels=200):
    x, y = pix
    if len(x) < min_pixels:
        return None
    return np.polyfit(y, x, 2)


# ---------------------------------------------------------------- stage 6: measurement ---------------
def curvature_m(fit_px, y_eval=H - 1):
    """Radius of curvature [m] of x = A y^2 + B y + C (pixels), converted to world units."""
    a = fit_px[0] * XM_PER_PIX / YM_PER_PIX ** 2
    b = fit_px[1] * XM_PER_PIX / YM_PER_PIX
    y = y_eval * YM_PER_PIX
    return (1 + (2 * a * y + b) ** 2) ** 1.5 / max(abs(2 * a), 1e-9)


def offset_m(left_fit, right_fit, y_eval=H - 1):
    """Vehicle offset from lane centre [m]; positive = vehicle right of centre (camera at image centre)."""
    lane_center = (np.polyval(left_fit, y_eval) + np.polyval(right_fit, y_eval)) / 2
    return (W / 2 - lane_center) * XM_PER_PIX


def lane_width_m(left_fit, right_fit, y):
    return (np.polyval(right_fit, y) - np.polyval(left_fit, y)) * XM_PER_PIX


def sane(left_fit, right_fit):
    """Plausible lane: 3.0-4.5 m wide at bottom, middle and top, and the two lines roughly parallel."""
    widths = [lane_width_m(left_fit, right_fit, y) for y in (H - 1, H // 2, 0)]
    return all(3.0 <= w <= 4.5 for w in widths) and (max(widths) - min(widths)) < 0.7


# ---------------------------------------------------------------- tracker (video) -------------------
@dataclass
class LaneTracker:
    mtx: np.ndarray
    dist: np.ndarray
    n_smooth: int = 5                     # moving average over the last N accepted fits
    history_l: deque = field(default=None)
    history_r: deque = field(default=None)
    misses: int = 0
    stats: dict = field(default_factory=lambda: dict(frames=0, accepted=0, rejected=0, window_searches=0))

    def __post_init__(self):
        self.history_l, self.history_r = deque(maxlen=self.n_smooth), deque(maxlen=self.n_smooth)

    @property
    def smoothed(self):
        if not self.history_l:
            return None, None
        return np.mean(self.history_l, axis=0), np.mean(self.history_r, axis=0)

    def process(self, rgb, debug=False):
        self.stats["frames"] += 1
        und = cv2.undistort(rgb, self.mtx, self.dist)
        binary = threshold(und)
        bw = warp(binary)
        sl, sr = self.smoothed
        if sl is not None and self.misses < 5:
            pl, pr, boxes = around_poly_pixels(bw, sl, sr)
        else:
            pl, pr, boxes = sliding_window_pixels(bw)
            self.stats["window_searches"] += 1
        lf, rf = fit(pl), fit(pr)
        accepted = lf is not None and rf is not None and sane(lf, rf)
        if accepted:
            self.history_l.append(lf); self.history_r.append(rf); self.misses = 0; self.stats["accepted"] += 1
        else:
            self.misses += 1; self.stats["rejected"] += 1
            if self.misses >= 5:                        # lost the lane for 5 frames: start again from scratch
                self.history_l.clear(); self.history_r.clear()
        l_use, r_use = self.smoothed if self.history_l else (lf, rf)
        if l_use is None or r_use is None:
            return dict(frame=und, ok=False)
        res = dict(ok=True, accepted=accepted, left_fit=l_use, right_fit=r_use,
                   curvature_m=float((curvature_m(l_use) + curvature_m(r_use)) / 2),
                   curvature_left_m=float(curvature_m(l_use)), curvature_right_m=float(curvature_m(r_use)),
                   offset_m=float(offset_m(l_use, r_use)), lane_width_m=float(lane_width_m(l_use, r_use, H - 1)))
        res["frame"] = draw(und, l_use, r_use, res["curvature_m"], res["offset_m"])
        if debug:
            res.update(undistorted=und, binary=binary, warped=bw, pixels=(pl, pr), boxes=boxes, raw_fits=(lf, rf))
        return res


# ---------------------------------------------------------------- stage 7: overlay ------------------
def draw(und, left_fit, right_fit, curv, off):
    ploty = np.linspace(0, H - 1, H)
    lx, rx = np.polyval(left_fit, ploty), np.polyval(right_fit, ploty)
    layer = np.zeros_like(und)
    pts = np.hstack([np.array([np.transpose(np.vstack([lx, ploty]))]),
                     np.array([np.flipud(np.transpose(np.vstack([rx, ploty])))])])
    cv2.fillPoly(layer, np.int32(pts), (0, 255, 0))
    cv2.polylines(layer, np.int32([np.transpose(np.vstack([lx, ploty]))]), False, (255, 0, 0), 25)
    cv2.polylines(layer, np.int32([np.transpose(np.vstack([rx, ploty]))]), False, (0, 0, 255), 25)
    out = cv2.addWeighted(und, 1.0, cv2.warpPerspective(layer, MINV, (W, H)), 0.35, 0)
    curv_txt = "straight (> 3 km)" if curv > 3000 else f"{curv:,.0f} m"
    side = "right" if off > 0 else "left"
    for i, t in enumerate([f"Radius of curvature: {curv_txt}", f"Vehicle {abs(off) * 100:.0f} cm {side} of lane centre"]):
        cv2.putText(out, t, (40, 60 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(out, t, (40, 60 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
    return out
