#!/usr/bin/env python
"""抽取多个训练 episode 的首帧拼网格，观察积木起始位/臂起始姿态的分布。"""
import av
import cv2
import numpy as np
import pandas as pd

EP_PARQUET = "/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1/meta/episodes/chunk-000/file-000.parquet"
VID_DIR = "/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1/videos/observation.images.front/chunk-000"
SAMPLE = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
COLS = 4

df = pd.read_parquet(EP_PARQUET).set_index("episode_index")
tiles = []
for ep in SAMPLE:
    row = df.loc[ep]
    fidx = int(row["videos/observation.images.front/file_index"])
    ts = float(row["videos/observation.images.front/from_timestamp"])
    c = av.open(f"{VID_DIR}/file-{fidx:03d}.mp4")
    s = c.streams.video[0]
    # seek 到 episode 起点（容器时间戳是 stream timebase 的）
    target = int(ts * s.time_base.denominator / s.time_base.numerator)
    c.seek(target, stream=s, backward=True)
    got = None
    for packet in c.demux(s):
        for fr in packet.decode():
            got = fr.to_ndarray(format="bgr24")
            break
        if got is not None:
            break
    c.close()
    if got is None:
        continue
    img = cv2.resize(got, (320, 240))
    cv2.putText(img, f"ep{ep}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    tiles.append(img)

n_rows = (len(tiles) + COLS - 1) // COLS
rows = []
for r in range(n_rows):
    chunk = tiles[r * COLS:(r + 1) * COLS]
    row = np.hstack(chunk)
    pad = COLS - len(chunk)
    if pad:
        row = np.hstack([row, np.zeros((240, 320 * pad, 3), dtype=np.uint8)])
    rows.append(row)
grid = np.vstack(rows)
out = "/tmp/train_block_positions.jpg"
cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("saved", grid.shape, "->", out)
