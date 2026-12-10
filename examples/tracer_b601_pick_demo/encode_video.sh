#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stitch recorded 3rd-person overview + Mast D415 frames from work_demo/ into a side-by-side MP4.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

OUT_MP4="${1:-work_demo/tracer_b601_demo.mp4}"
FPS="${DEMO_VIDEO_FPS:-10}"

ffmpeg -y -loglevel warning \
  -framerate "$FPS" -i work_demo/overview_seq/overview_%05d.png \
  -framerate "$FPS" -i work_demo/snapshots/front_seq/front_%05d.png \
  -filter_complex "\
    [0:v]drawtext=text='Isaac Sim 6.2 RTX - Tracer Mini + ReBot B601-RS (3rd-Person Overview)':x=16:y=14:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6[left]; \
    [1:v]scale=480:360,pad=480:540:0:90:color=0x181a1f,drawtext=text='Mast Intel D415 RGB (640x480 UCX)':x=14:y=14:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6,drawtext=text='dora-nav + dora-moveit + dora-pose-tree':x=14:y=490:fontsize=16:fontcolor=0x8be9fd:box=1:boxcolor=black@0.65:boxborderw=6[right]; \
    [left][right]hstack=inputs=2:shortest=1,format=yuv420p[v]" \
  -map "[v]" -c:v libx264 -preset medium -crf 20 -movflags +faststart \
  "$OUT_MP4"

echo "Wrote $OUT_MP4"
