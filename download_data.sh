#!/usr/bin/env bash
# Downloads the Udacity lane-finding data (MIT licence) into data/.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
git clone -q --depth 1 https://github.com/udacity/CarND-Advanced-Lane-Lines.git "$tmp/udacity"
mkdir -p data
cp -r "$tmp/udacity/test_images" "$tmp/udacity/camera_cal" "$tmp/udacity/project_video.mp4" data/
rm -rf "$tmp"
echo "data/ ready: $(ls data/test_images | wc -l) test images, $(ls data/camera_cal | wc -l) chessboards, project_video.mp4"
