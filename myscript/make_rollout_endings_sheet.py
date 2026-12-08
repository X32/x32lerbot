#!/usr/bin/env python
"""35 条 rollout episode：每集抽 3 帧（起始/中期/末期）拼总览图，看每集结局。"""
import av
import cv2
import numpy as np
import pandas as pd

D = "/home/x32/.cache/huggingface/lerobot/zihao/rollout_task1_debug_20261124_163011"
df = pd.read_parquet(f"{D}/meta/episodes/chunk-000/file-000.parquet")

tiles = []
for _, row in df.iterrows():
    ep = int(row["episode_index"])
    fidx = int(row["videos/observation.images.front/file_index"])
    t0 = float(row["videos/observation.images.front/from_timestamp"])
    t1 = float(row["videos/observation.images.front/to_timestamp"])
    c = av.open(f"{D}/videos/observation.images.front/chunk-000/file-{fidx:03d}.mp4")
    s = c.streams.video[0]
    want = {round(t0 + 2): "start", round((t0 + t1) / 2): "mid", round(t1 - 1): "end"}
    tb = s.time_base.denominator / s.time_base.numerator
    c.seek(int(min(want) * tb), stream=s, backward=True)
    got = {}
    for packet in c.demux(s):
        for fr in packet.decode():
            t = float(fr.pts * s.time_base)
            for w, tag in list(want.items()):
                if abs(t - w) < 0.1 and tag not in got:
                    got[tag] = fr.to_ndarray(format="bgr24")
            if len(got) == 3:
                break
        if len(got) == 3:
            break
    c.close()
    tile = np.hstack([
        cv2.resize(got.get(k, np.zeros((480, 640, 3), np.uint8)), (213, 160))
        for k in ("start", "mid", "end")
    ])
    cv2.putText(tile, f"ep{ep}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(tile)

rows = [np.hstack(tiles[r * 5:(r + 1) * 5]) for r in range((len(tiles) + 4) // 5)]
grid = np.vstack(rows)
out = "/tmp/rollout_35_endings.jpg"
cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 82])
print("saved", grid.shape, "->", out)
