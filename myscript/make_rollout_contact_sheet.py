#!/usr/bin/env python
"""把 episodic rollout 录制的 PNG 帧按时间抽样拼网格图，供失败模式诊断。"""
import sys

import cv2
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else (
    "/home/x32/.cache/huggingface/lerobot/zihao/rollout_task1_debug_20261124_163011/images"
)
PICKS = [0, 150, 300, 450, 600, 750, 900, 1050, 1200, 1350, 1500, 1650, 1788]
COLS = 4

for view in ("front", "third_person"):
    tiles = []
    for i in PICKS:
        img = cv2.imread(f"{D}/observation.images.{view}/episode-000000/frame-{i:06d}.png")
        if img is None:
            continue
        img = cv2.resize(img, (320, 240))
        cv2.putText(img, f"{i/30:.1f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        tiles.append(img)
    if not tiles:
        print(f"{view}: no frames")
        continue
    n = len(tiles)
    n_rows = (n + COLS - 1) // COLS
    rows = []
    for r in range(n_rows):
        chunk = tiles[r * COLS:(r + 1) * COLS]
        row = np.hstack(chunk)
        pad = COLS - len(chunk)
        if pad:
            row = np.hstack([row, np.zeros((240, 320 * pad, 3), dtype=np.uint8)])
        rows.append(row)
    grid = np.vstack(rows)
    out = f"/tmp/rollout_debug_{view}.jpg"
    cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(view, "saved", grid.shape, "->", out)
