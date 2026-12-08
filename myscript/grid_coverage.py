#!/usr/bin/env python
"""网格采集辅助：① 算每条 episode 的积木起点落进 5×3 网格哪一格 ② 打印覆盖账本
③ 在相机画面上画出网格参考图（采的时候对照它放积木，不用在桌上画任何东西）。

网格边界 = 全部历史起点的外接矩形（外扩 20px），5 列（x 近盒→远盒）× 3 行（y 近身→远身）。
用法: PYTHONPATH= uv run --no-sync python myscript/grid_coverage.py [数据集root]
      （缺省 = v2 数据集；采完新一批后重跑即可看覆盖进度）
"""
import sys
from glob import glob

import av
import cv2
import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else \
    "/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v2"
OUT_PNG = "outputs/采集网格参考图.png"
NCOL, NROW, PAD = 5, 3, 20


def frame(path, ts):
    c = av.open(path)
    s = c.streams.video[0]
    tb = s.time_base.denominator / s.time_base.numerator
    c.seek(int(max(0, ts - 0.2) * tb), stream=s, backward=True)
    o = None
    for pkt in c.demux(s):
        for fr in pkt.decode():
            if float(fr.pts * s.time_base) >= ts:
                o = fr.to_ndarray(format="bgr24")
                break
        if o is not None:
            break
    c.close()
    return o


def green_xy(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(
        cv2.inRange(hsv, (35, 60, 40), (85, 255, 255)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
    )
    if int(m.sum() / 255) < 150:
        return None
    ys, xs = np.nonzero(m)
    return (float(xs.mean()), float(ys.mean()))


meta = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{D}/meta/episodes/chunk-*/file-*.parquet")))
starts = {}
for _, r in meta.iterrows():
    ep = int(r["episode_index"])
    fi = int(r["videos/observation.images.front/file_index"])
    t0 = float(r["videos/observation.images.front/from_timestamp"])
    c = None
    for dt in (1.0, 2.0, 3.0):  # 开局手没挪开/帧尾未写全 → 多试几个时刻
        f = frame(f"{D}/videos/observation.images.front/chunk-000/file-{fi:03d}.mp4", t0 + dt)
        if f is not None:
            c = green_xy(f)
            if c:
                break
    if c:
        starts[ep] = c
    else:
        print(f"⚠️ ep{ep}: 前3秒全景里始终找不到绿块（手遮挡或超视野），跳过记账")

xs = np.array([v[0] for v in starts.values()])
ys = np.array([v[1] for v in starts.values()])
x0, x1 = xs.min() - PAD, xs.max() + PAD
y0, y1 = ys.min() - PAD, ys.max() + PAD
cw, ch = (x1 - x0) / NCOL, (y1 - y0) / NROW

# 覆盖账本
counts = {}
for ep, (x, y) in starts.items():
    col = min(int((x - x0) / cw), NCOL - 1)
    row = min(int((y - y0) / ch), NROW - 1)
    counts.setdefault((row, col), []).append(ep)

print(f"历史起点 {len(starts)} 条  |  网格外接框 x[{x0:.0f},{x1:.0f}] y[{y0:.0f},{y1:.0f}]  |  每格 {cw:.0f}×{ch:.0f}px")
print(f"\n{'':>8s}" + "".join(f"   列{c+1}(x~{x0+(c+0.5)*cw:.0f})" for c in range(NCOL)))
for row in range(NROW):
    cells = []
    for col in range(NCOL):
        n = len(counts.get((row, col), []))
        cells.append(f"{'█'*min(n,6):<6s}({n:2d})" if n else "  空   ")
    print(f"行{row+1}(y~{y0+(row+0.5)*ch:.0f})  " + " ".join(cells))

empty = [(r, c) for r in range(NROW) for c in range(NCOL) if len(counts.get((r, c), [])) < 2]
print(f"\n不足2条的格子: {len(empty)} 个 → {' '.join(f'R{r+1}C{c+1}' for r, c in empty)}")

# 参考图：拿 file-000 首帧画网格
img = frame(f"{D}/videos/observation.images.front/chunk-000/file-000.mp4", 1.0).copy()
for col in range(1, NCOL):
    cv2.line(img, (int(x0 + col * cw), int(y0)), (int(x0 + col * cw), int(y1)), (255, 255, 255), 2)
for row in range(1, NROW):
    cv2.line(img, (int(x0), int(y0 + row * ch)), (int(x1), int(y0 + row * ch)), (255, 255, 255), 2)
cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 255), 3)
for row in range(NROW):
    for col in range(NCOL):
        n = len(counts.get((row, col), []))
        cx, cy = int(x0 + (col + 0.5) * cw), int(y0 + (row + 0.5) * ch)
        color = (0, 200, 0) if n >= 2 else ((0, 160, 255) if n == 1 else (0, 0, 255))
        cv2.rectangle(img, (int(x0 + col * cw), int(y0 + row * ch)),
                      (int(x0 + (col + 1) * cw), int(y0 + (row + 1) * ch)), color, 1)
        cv2.putText(img, f"R{row+1}C{col+1}:{n}", (cx - 40, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
cv2.imwrite(OUT_PNG, img)
print(f"参考图已存: {OUT_PNG}  （绿=已够2条 橙=1条 红=0条；采的时候对照此图放积木）")
