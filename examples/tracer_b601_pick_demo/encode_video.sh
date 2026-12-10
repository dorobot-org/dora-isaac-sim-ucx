#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stitch recorded 3rd-person overview + Mast D415 + Wrist D405 frames from work_demo/
# into a crisp 3-view composite MP4 (1320x540: 960x540 overview + 360x270 D415 + 360x270 D405).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

OUT_MP4="${1:-work_demo/tracer_b601_demo.mp4}"
FPS="${DEMO_VIDEO_FPS:-7}"

ffmpeg -y -loglevel warning \
  -thread_queue_size 64 -framerate "$FPS" -i work_demo/overview_seq/overview_%05d.png \
  -thread_queue_size 64 -framerate "$FPS" -i work_demo/snapshots/front_seq/front_%05d.png \
  -thread_queue_size 64 -framerate "$FPS" -i work_demo/snapshots/wrist_seq/wrist_%05d.png \
  -filter_complex "\
    [0:v]drawtext=text='Isaac Sim 6.2 RTX - Tracer Mini + ReBot B601-RS Pick & Place':x=16:y=14:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6[left]; \
    [1:v]scale=360:270,drawtext=text='Mast Intel D415 RGB (UCX)':x=10:y=10:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=5[top_r]; \
    [2:v]scale=360:270,drawtext=text='Wrist Intel D405 RGB (UCX)':x=10:y=10:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=5[bot_r]; \
    [top_r][bot_r]vstack=inputs=2:shortest=1[right]; \
    [left][right]hstack=inputs=2:shortest=1,format=yuv420p[v]" \
  -map "[v]" -c:v libx264 -preset medium -crf 19 -movflags +faststart \
  "$OUT_MP4"

echo "Wrote $OUT_MP4"
