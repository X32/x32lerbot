#!/usr/bin/env python
"""v2 数据批验收（纯数值，无需人眼）：
1. 槽位内容身份：腕部相机装在臂上 → 集内首末帧差异巨大；全景固定 → 差异小
2. 实时枚举比对：当前 video0/2 与数据集各槽位的相关性（判录制后枚举是否漂移）
3. 演示质量：绿色积木 集首→集末 质心位移（桌面→盒子 = 成功演示）
"""
import av
import cv2
import numpy as np
import pandas as pd
from glob import glob

D = "/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v2"
SLOTS = ["front", "third_person"]
SMALL = (160, 120)


def grab_frame(slot, fidx, ts):
    c = av.open(f"{D}/videos/observation.images.{slot}/chunk-000/file-{fidx:03d}.mp4")
    s = c.streams.video[0]
    tb = s.time_base.denominator / s.time_base.numerator
    c.seek(int(max(0, ts - 0.2) * tb), stream=s, backward=True)
    out = None
    for packet in c.demux(s):
        for fr in packet.decode():
            if float(fr.pts * s.time_base) >= ts:
                out = fr.to_ndarray(format="bgr24")
                break
        if out is not None:
            break
    c.close()
    return out


def small(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, SMALL).astype(np.float32)


def corr(a, b):
    a, b = small(a).ravel(), small(b).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def green_centroid(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (35, 60, 40), (85, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n = int(m.sum() / 255)
    if n < 150:
        return None, n
    ys, xs = np.nonzero(m)
    return (float(xs.mean()), float(ys.mean())), n


eps = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{D}/meta/episodes/chunk-*/file-*.parquet")))

print("═" * 70)
print("① 槽位内容身份：集内首末帧平均绝对差（大=随臂动=腕部，小=固定=全景）")
print("═" * 70)
slot_diff = {s: [] for s in SLOTS}
for _, row in eps.iterrows():
    ep = int(row["episode_index"])
    t0, t1 = 1.0, None
    for s in SLOTS:
        col = f"videos/observation.images.{s}"
        fidx = int(row[f"{col}/file_index"])
        t1 = float(row[f"{col}/to_timestamp"])
        fs = grab_frame(s, fidx, float(row[f"{col}/from_timestamp"]) + t0)
        fe = grab_frame(s, fidx, t1 - 1.0)
        if fs is None or fe is None:
            print(f"ep{ep:2d} {s:12s} 取帧失败")
            continue
        d = float(np.abs(small(fs) - small(fe)).mean())
        slot_diff[s].append(d)
for s in SLOTS:
    arr = np.array(slot_diff[s])
    print(f"{s:12s}: 首末帧差异 mean={arr.mean():6.1f}  min={arr.min():6.1f}  max={arr.max():6.1f}")

f_m, t_m = float(np.mean(slot_diff["front"])), float(np.mean(slot_diff["third_person"]))
print(f"\n槽位判定: front均差={f_m:.1f} vs third均差={t_m:.1f} → "
      + ("✅ front=全景 / third_person=腕部" if f_m < t_m
         else "❌❌ 槽位疑似反了（front 内容随臂动）！本批数据先别训练，立即处理"))

print()
print("═" * 70)
print("② 实时枚举：当前 video0/video2 vs 数据集槽位（ep1 起点）相关性")
print("═" * 70)
ref = {}
for s in SLOTS:
    col = f"videos/observation.images.{s}"
    r1 = eps[eps.episode_index == 1].iloc[0]
    ref[s] = grab_frame(s, int(r1[f"{col}/file_index"]), float(r1[f"{col}/from_timestamp"]) + 1.0)
for idx in (0, 2):
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    for _ in range(15):
        cap.read()
    ok, live = cap.read()
    cap.release()
    if not ok:
        print(f"video{idx}: 打不开")
        continue
    row = "  ".join(f"{s}={corr(live, ref[s]):+.3f}" for s in SLOTS)
    print(f"video{idx}: {row}")

print()
print("═" * 70)
print("③ 演示质量：绿色积木 集首→集末（front 槽）质心位移")
print("═" * 70)
print(f"{'ep':>3s} {'start_xy':>14s} {'end_xy':>14s} {'位移px':>6s} {'start像素':>8s} {'end像素':>7s}  判定")
ok_cnt = 0
for _, row in eps.iterrows():
    ep = int(row["episode_index"])
    col = "videos/observation.images.front"
    fidx = int(row[f"{col}/file_index"])
    fs = grab_frame("front", fidx, float(row[f"{col}/from_timestamp"]) + 1.0)
    fe = grab_frame("front", fidx, float(row[f"{col}/to_timestamp"]) - 1.0)
    if fs is None or fe is None:  # 空壳/超短 episode（如收工残迹 ep81）
        print(f"{ep:3d} {'(空壳)':>14s} {'':>14s} {'':>6s} {'':>8s} {'':>7s}  跳过(无有效帧)")
        continue
    cs, ns = green_centroid(fs)
    ce, ne = green_centroid(fe)
    if cs is None or ce is None:
        print(f"{ep:3d} {str(cs):>14s} {str(ce):>14s} {'?':>6s} {ns:8d} {ne:7d}  检测不足")
        continue
    moved = float(np.hypot(ce[0] - cs[0], ce[1] - cs[1]))
    verdict = "搬运完成" if moved > 40 else "没动"
    ok_cnt += verdict == "搬运完成"
    print(f"{ep:3d} ({cs[0]:5.0f},{cs[1]:4.0f})  ({ce[0]:5.0f},{ce[1]:4.0f}) {moved:6.0f} {ns:8d} {ne:7d}  {verdict}")
print(f"\n搬运完成 {ok_cnt}/{len(eps)} 条演示")
