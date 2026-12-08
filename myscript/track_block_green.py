#!/usr/bin/env python
"""绿色积木追踪：每集首末帧 HSV 绿色分割，输出积木质心位移与是否入盒推断。

判据：
- start 绿色质心 = 积木起始位置（桌面，盒子左前方）
- end 绿色质心若移到盒子区域（画面右侧、靠近红色盒边）= 疑似入盒
- end 绿色质心与 start 几乎重合 = 积木没被动过
"""
import sys
from glob import glob

import av
import cv2
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "/home/x32/.cache/huggingface/lerobot/zihao/rollout_task1_debug_20261124_163011"
# 盒子区域（v2 冻结场景，front 全景画面坐标，由 47 条成功演示的终点聚类得出）
BOX = (305, 245, 395, 330)  # x1, y1, x2, y2
df = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{D}/meta/episodes/chunk-*/file-*.parquet")))


def grab_frame(fidx, ts):
    c = av.open(f"{D}/videos/observation.images.front/chunk-000/file-{fidx:03d}.mp4")
    s = c.streams.video[0]
    tb = s.time_base.denominator / s.time_base.numerator
    c.seek(int(max(0, ts - 0.2) * tb), stream=s, backward=True)
    out = None
    for packet in c.demux(s):
        for fr in packet.decode():
            t = float(fr.pts * s.time_base)
            if t >= ts:
                out = fr.to_ndarray(format="bgr24")
                break
        if out is not None:
            break
    c.close()
    return out


def green_centroid(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # 绿色积木: H 35-85, 饱和度亮度足够
    m = cv2.inRange(hsv, (35, 60, 40), (85, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n = int(m.sum() / 255)
    if n < 150:  # 太少 = 没检测到
        return None, n
    ys, xs = np.nonzero(m)
    return (float(xs.mean()), float(ys.mean())), n


print(f"{'ep':>4s} {'start_xy':>15s} {'end_xy':>15s} {'位移px':>7s} {'start_px':>8s} {'end_px':>7s}  判定")
for _, row in df.iterrows():
    ep = int(row["episode_index"])
    fidx = int(row["videos/observation.images.front/file_index"])
    t0 = float(row["videos/observation.images.front/from_timestamp"])
    t1 = float(row["videos/observation.images.front/to_timestamp"])
    fs, fe = grab_frame(fidx, t0 + 1.0), grab_frame(fidx, t1 - 1.0)
    cs, ns = green_centroid(fs)
    ce, ne = green_centroid(fe)
    if cs is None or ce is None:
        print(f"{ep:4d} {str(cs):>15s} {str(ce):>15s} {'?':>7s} {ns:8d} {ne:7d}  检测不足")
        continue
    dx, dy = ce[0] - cs[0], ce[1] - cs[1]
    moved = (dx ** 2 + dy ** 2) ** 0.5
    inbox = BOX[0] <= ce[0] <= BOX[2] and BOX[1] <= ce[1] <= BOX[3]
    verdict = "✅ 入盒" if inbox else ("移动了(未入盒)" if moved > 40 else "没动")
    print(f"{ep:4d} ({cs[0]:5.0f},{cs[1]:5.0f})  ({ce[0]:5.0f},{ce[1]:5.0f}) {moved:7.0f} {ns:8d} {ne:7d}  {verdict} dx={dx:+.0f} dy={dy:+.0f}")
