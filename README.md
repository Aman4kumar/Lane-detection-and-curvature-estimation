# Lane Detection and Curvature Estimation for Autonomous Driving

A classical computer-vision pipeline (OpenCV + NumPy, no deep learning) that finds the ego lane in monocular
dash-cam footage and measures the **road's radius of curvature** and the **vehicle's offset from the lane
centre** in metres. On video, tracking with sanity checks and a 5-frame moving average keeps the overlay stable.

<p align="center"><img src="results/demo.gif" width="640" alt="Lane overlay on dash-cam video"></p>

## Pipeline (7 stages)

| # | Stage | What it does |
|---|---|---|
| 1 | Camera calibration | 9×6 chessboard corners (17 of 20 boards found) → camera matrix + distortion coefficients, RMS reprojection error **1.00 px** |
| 2 | Distortion correction | `cv2.undistort` on every frame |
| 3 | Thresholding | Sobel-x gradient on HLS lightness + HLS colour masks (saturation, yellow hue, bright white), with dark-shadow rejection |
| 4 | Bird's-eye view | Perspective transform of the road trapezoid, tuned on the straight-road images (straight lane lines stay vertical within 2–11 px) |
| 5 | Lane fitting | Histogram + 9 sliding windows (or search around the previous fit on video) → 2nd-order polynomial per line |
| 6 | Measurement | Curvature from the fit in **world units** (x: 3.7 m lane = 625 px, y: 30 m / 720 px); offset = image centre − lane centre |
| 7 | Overlay | Lane area warped back with the inverse transform and drawn on the undistorted frame with the measurements |

**Video tracking:** every new fit must pass sanity checks: lane width 3.0–4.5 m at the bottom, middle and top, and the two lines roughly parallel. Accepted
fits enter a 5-frame moving average of the polynomial coefficients. A rejected frame reuses the smoothed fit,
and after 5 consecutive misses the tracker restarts the sliding-window search.

<p align="center"><img src="results/pipeline_stages.png" width="100%" alt="All pipeline stages on test3.jpg"></p>

## Results

### 8 standard test images

| Image | Radius of curvature | Vehicle offset | Measured lane width |
|---|---|---|---|
| straight_lines1 | straight (23 km) | 1 cm right | 3.73 m |
| straight_lines2 | straight (7.5 km) | 2 cm left | 3.71 m |
| test1 | 882 m | 14 cm left | 3.78 m |
| test2 | 431 m | 26 cm left | 3.61 m |
| test3 | 667 m | 14 cm left | 3.80 m |
| test4 | 718 m | 33 cm left | 3.91 m |
| test5 | 650 m | 0 cm | 4.12 m |
| test6 | 900 m | 25 cm left | 3.87 m |

The lane is detected in all 8 images. On the six curved-road images the radius is 431–900 m, the same order as the
≈1 km design radius of this highway curve. Straight roads give radii of several kilometres, as expected. The measured
lane width (3.61–4.12 m) against the 3.7 m standard is an independent check of the metric scaling.

<p align="center"><img src="results/test_images_grid.jpg" width="760" alt="Annotated test images"></p>

### Video (`project_video.mp4`, 1,260 frames, 50 s)

| | No smoothing | **5-frame moving average** |
|---|---|---|
| Frames with a lane drawn | 1260 / 1260 | **1260 / 1260** |
| Frames whose own fit passed the sanity checks | 1211 (96.1 %) | **1215 (96.4 %)** |
| Frame-to-frame offset jitter (mean / 95th pct) | 1.10 / 3.29 cm | **0.59 / 1.57 cm** |
| Frame-to-frame curvature change (median) | 7.8 % | **4.1 %** |
| Lane width (mean ± std) | 3.82 ± 0.09 m | 3.82 ± 0.09 m |
| Median radius of curvature | 790 m | 793 m |

The moving average **halves the jitter** without biasing the measurements.

<p align="center"><img src="results/video_stability.png" width="820" alt="Offset and curvature over the video"></p>

## Run it

```bash
pip install -r requirements.txt
./download_data.sh                 # Udacity test images, chessboards and project video (MIT licence)
python run_images.py               # 8 test images -> results/test_images/, results/pipeline_stages.png
python run_video.py                # video -> results/project_video_output.mp4, stability metrics + plot
```

## Files

```
lane_pipeline.py     # the 7 stages + LaneTracker (sanity checks, 5-frame smoothing)
run_images.py        # still images, stage figure, results table
run_video.py         # video, smoothing on/off comparison, GIF
camera_calibration.npz
results/             # all outputs shown above
```

## Limitations

- The perspective transform and the metre-per-pixel scale assume a flat road and this camera mount.
- The tracker assumes the car stays in its lane. Lane changes and very sharp curves would need a wider search.
- Tuned for daytime highway footage. The harder Udacity challenge videos (sharp bends, heavy shadows) are not solved by this version.

Test images, calibration images and video are from Udacity's
[CarND-Advanced-Lane-Lines](https://github.com/udacity/CarND-Advanced-Lane-Lines) (MIT licence).

**Author:** Aman Kumar Anand, M.Tech. Robotics, IIT Jodhpur
