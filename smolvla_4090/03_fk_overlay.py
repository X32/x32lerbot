#!/usr/bin/env python
"""FK 夹爪轨迹叠加（policy 无关，读 02 产出的 pred_chunks.npz）。

原理：官方 TheRobotStudio SO-101 URDF 正运动学(含 δ 零位自标定) 算指尖 3D，
用 3500+ 个"夹着积木走"演示对应点拟合 3D→全景相机像素投影，把预测/实际
轨迹画到真实帧上。判读：预测 3.3s 内是否朝积木逼近（对照实际同窗口）。
可靠性：投影 CV 中位 ~20px，噪声底 ~25-50px；最左列格子不可信（连实际
轨迹都测不准），判读以中间/右侧格子为准。

用法: python 03_fk_overlay.py --pred pred_chunks.npz [--root ...] [--out ...]
输出: outputs/fk_overlay_smolvla/epXX.png + contact_sheet.png + 判读表
"""
import argparse
import os
import xml.etree.ElementTree as ET
from glob import glob

import av
import cv2
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--pred", default="pred_chunks.npz")
ap.add_argument("--root", default="/root/autodl-tmp/data/so101_task1_v3")
ap.add_argument("--out", default="outputs/fk_overlay_smolvla")
ap.add_argument("--cache", default=None, help="质心缓存 npz（复用可跳过视频解码）")
args = ap.parse_args()

ROOT = args.root
OUT = args.out
URDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "so101_new_calib.urdf")
FPS = 30
BOX = (305, 245, 395, 330)
GRIP_CLOSED, MOVE_PX, PER_EP_CAP = 18, 15, 100
CACHE = args.cache or os.path.join(OUT, "centroids_cache.npz")
os.makedirs(OUT, exist_ok=True)

z = np.load(args.pred)
eps = [int(e) for e in z["eps"]]
act = z["chunks"]
print(f"预测块: {act.shape}  eps={eps}")

# ═══ 数据 ═══
tdf = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{ROOT}/data/chunk-000/file-*.parquet")))
tdf = tdf.sort_values(["episode_index", "frame_index"])
states = {e: np.stack(v["observation.state"].values) for e, v in tdf.groupby("episode_index")}
tmeta = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{ROOT}/meta/episodes/chunk-*/file-*.parquet")))
tmeta = tmeta.set_index("episode_index")
NEPS = len(states)
print(f"数据: {NEPS} 条")

def ep_video(e):
    r = tmeta.loc[e]
    fi = int(r["videos/observation.images.front/file_index"])
    t0 = float(r["videos/observation.images.front/from_timestamp"])
    return f"{ROOT}/videos/observation.images.front/chunk-000/file-{fi:03d}.mp4", t0

def gcxy(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, (35, 60, 40), (85, 255, 255)),
                         cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if int(m.sum() / 255) < 150:
        return None
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean())

# ═══ URDF FK ═══
CHAIN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

def load_chain(path):
    joints = {}
    for j in ET.parse(path).getroot().findall("joint"):
        o = j.find("origin")
        joints[j.get("name")] = {
            "xyz": np.array([float(v) for v in o.get("xyz", "0 0 0").split()]),
            "rpy": np.array([float(v) for v in o.get("rpy", "0 0 0").split()]),
        }
    return joints

JD = load_chain(URDF)

def rpy_mat(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def homog(xyz, rpy, q=0.0):
    T = np.eye(4)
    T[:3, :3] = rpy_mat(rpy) @ np.array([[np.cos(q), -np.sin(q), 0],
                                         [np.sin(q), np.cos(q), 0], [0, 0, 1]])
    T[:3, 3] = xyz
    return T

def fk_tip(q_deg, offsets):
    T = np.eye(4)
    for name, q, off in zip(CHAIN, q_deg, offsets):
        d = JD[name]
        T = T @ homog(d["xyz"], d["rpy"], np.deg2rad(q + off))
    d = JD["gripper_frame_joint"]
    T = T @ homog(d["xyz"], d["rpy"])
    return T[:3, 3]

# ═══ 挖对应点（视频解码, 缓存）═══
def pick_carrying(e):
    s = states[e]
    idx = np.nonzero(s[:, 5] < GRIP_CLOSED)[0]
    if len(idx) == 0:
        return []
    if len(idx) > PER_EP_CAP:
        idx = idx[np.linspace(0, len(idx) - 1, PER_EP_CAP).astype(int)]
    return [(e, int(i)) for i in idx]

def rest_frames(e):
    return [(e, int(round(t * FPS))) for t in (1.0, 1.5, 2.0, 2.5, 3.0)]

needed = {}
for e in range(NEPS):
    _, t0 = ep_video(e)
    for ep, fi in pick_carrying(e) + rest_frames(e):
        needed[(ep, fi)] = t0 + fi / FPS
    if e in eps:
        needed[(e, 0)] = t0

cents_map, bases = {}, {}
if os.path.exists(CACHE):
    zc = np.load(CACHE)
    cents_map = {(int(k.split("_")[0]), int(k.split("_")[1])): (float(c[0]), float(c[1]))
                 for k, c in zip(zc["keys"], zc["cents"])}
    print(f"缓存命中: 质心 {len(cents_map)} 帧")
    for e in eps:  # 底图单独找
        pass

bases_todo = [e for e in eps if not os.path.exists(f"{OUT}/base_ep{e}.png")]
todo = {k: v for k, v in needed.items() if k not in cents_map and k[1] != 0}
if todo or bases_todo:
    by_file = {}
    for (e, fi), ts in todo.items():
        f, _ = ep_video(e)
        by_file.setdefault(f, []).append((ts, e, fi))
    for e in bases_todo:
        f, t0 = ep_video(e)
        by_file.setdefault(f, []).append((t0, e, 0))
    for f in by_file:
        by_file[f].sort()
    done = 0
    for fpath, items in sorted(by_file.items()):
        c = av.open(fpath)
        s = c.streams.video[0]
        tb = float(s.time_base)
        ptr = 0
        for pkt in c.demux(s):
            for fr in pkt.decode():
                ts = float(fr.pts * tb)
                while ptr < len(items) and items[ptr][0] < ts - 0.5 / FPS:
                    ptr += 1
                if ptr >= len(items):
                    break
                if abs(ts - items[ptr][0]) <= 0.6 / FPS:
                    e, fi = items[ptr][1], items[ptr][2]
                    img = fr.to_ndarray(format="bgr24")
                    if fi == 0:
                        cv2.imwrite(f"{OUT}/base_ep{e}.png", img)
                    else:
                        cent = gcxy(img)
                        if cent is not None:
                            cents_map[(e, fi)] = cent
                    ptr += 1
                    done += 1
        c.close()
        print(f"  {os.path.basename(fpath)} 完成 (累计 {done}/{len(todo) + len(bases_todo)})")
    if args.cache is None:
        np.savez_compressed(CACHE,
                            keys=np.array([f"{k[0]}_{k[1]}" for k in cents_map]),
                            cents=np.array([cents_map[k] for k in cents_map]))

rest = {}
for e in range(NEPS):
    for fi in [int(round(t * FPS)) for t in (1.0, 1.5, 2.0, 2.5, 3.0)]:
        if (e, fi) in cents_map:
            rest[e] = np.array(cents_map[(e, fi)])
            break

Xj, ypx, ep_ids = [], [], []
for e in range(NEPS):
    if e not in rest:
        continue
    s = states[e]
    n = 0
    for fi in range(len(s)):
        if s[fi, 5] >= GRIP_CLOSED or (e, fi) not in cents_map:
            continue
        c = np.array(cents_map[(e, fi)])
        if np.linalg.norm(c - rest[e]) < MOVE_PX:
            continue
        Xj.append(s[fi, :5]); ypx.append(c); ep_ids.append(e); n += 1
        if n >= PER_EP_CAP:
            break
Xj, ypx = np.array(Xj), np.array(ypx)
ep_arr = np.array(ep_ids)
print(f"对应点: {len(Xj)} 个")

# ═══ 投影拟合 + δ 自标定 ═══
def feats3(P):
    P = np.asarray(P, float)
    cols = [np.ones((len(P), 1)), P]
    for i in range(3):
        for j in range(i, 3):
            cols.append((P[:, i] * P[:, j])[:, None])
    return np.hstack(cols)

def fit_project(P3, px, lam=1e-3):
    F = feats3(P3)
    return np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ px)

def proj_rmse(offsets, idx_tr, idx_te):
    P3 = np.array([fk_tip(q, offsets) for q in Xj[idx_tr]])
    W = fit_project(P3, ypx[idx_tr])
    p = feats3(np.array([fk_tip(q, offsets) for q in Xj[idx_te]])) @ W
    return float(np.sqrt(((p - ypx[idx_te]) ** 2).sum(1).mean()))

rng = np.random.default_rng(0)
ueps = np.unique(ep_arr)
perm = rng.permutation(ueps)
tr_eps = set(perm[:int(len(perm) * 0.8)])
m_tr = np.array([e in tr_eps for e in ep_ids])
itr, ite = np.nonzero(m_tr)[0], np.nonzero(~m_tr)[0]

offsets = np.zeros(5)
best = proj_rmse(offsets, itr, ite)
print(f"δ=0: holdout RMSE {best:.1f}px → 自标定中...")
for pas in range(4):
    improved = False
    for j in range(5):
        for d in np.arange(-40, 40.1, 2.5):
            if d == 0:
                continue
            trial = offsets.copy()
            trial[j] = d
            r = proj_rmse(trial, itr, ite)
            if r < best - 0.05:
                best, offsets, improved = r, trial, True
    if not improved:
        break
print(f"δ 自标定: {offsets.round(1)}°  holdout RMSE {best:.1f}px")

P3_all = np.array([fk_tip(q, offsets) for q in Xj])
W2 = fit_project(P3_all, ypx)
errs = []
folds = np.array([rng.integers(0, 5) for _ in ueps])
for k in range(5):
    te = ueps[folds == k]
    if len(te) == 0:
        continue
    m_te = np.isin(ep_arr, te)
    Wk = fit_project(P3_all[~m_te], ypx[~m_te])
    errs.append(np.linalg.norm(feats3(P3_all[m_te]) @ Wk - ypx[m_te], axis=1))
errs = np.concatenate(errs)
print(f"投影 CV: RMSE {np.sqrt((errs**2).mean()):.1f}px  中位 {np.median(errs):.1f}px  P90 {np.percentile(errs,90):.1f}px")

def tip_to_px(q5):
    return feats3(np.array([fk_tip(q, offsets) for q in np.atleast_2d(q5)])) @ W2

def clip_px(pts):
    m = (pts[:, 0] > -60) & (pts[:, 0] < 700) & (pts[:, 1] > -60) & (pts[:, 1] < 540)
    return pts[m]

# ═══ 判读表 + 渲染 ═══
print("")
print("═ FK 验收（预测 vs 实际 vs 积木；公平窗口=预测块覆盖的时长内）═")
print(f"{'ep':>4} {'积木(px)':>12} {'预测→积木最近':>12} {'实际同窗→积木':>12} {'实际全程→积木':>12}")
for i, e in enumerate(eps):
    bp = f"{OUT}/base_ep{e}.png"
    if not os.path.exists(bp):
        print(f"  ep{e}: 底图缺失, 跳过")
        continue
    img = cv2.imread(bp)
    blk = rest.get(e)
    T = act[i].shape[0]
    ap_all = tip_to_px(states[e][::1, :5])
    ap = clip_px(ap_all)
    pp = clip_px(tip_to_px(act[i][:, :5]))
    for pts, col in [(ap, (255, 120, 0)), (pp, (60, 60, 255))]:
        if len(pts):
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), col, 2)
            cv2.circle(img, tuple(pts[-1].astype(int)), 7, col, 2, cv2.LINE_AA)
    if blk is not None:
        cv2.drawMarker(img, tuple(blk.astype(int)), (80, 220, 80), cv2.MARKER_CROSS, 22, 3)
    cv2.rectangle(img, BOX[:2], BOX[2:], (60, 230, 250), 2)
    cv2.imwrite(f"{OUT}/ep{e}.png", img)
    if blk is None or len(pp) == 0:
        print(f"  ep{e}: 数据不全")
        continue
    d_pred = np.linalg.norm(pp - blk, axis=1)
    d_chunk = np.linalg.norm(ap_all[:T] - blk, axis=1)
    d_full = np.linalg.norm(ap_all - blk, axis=1)
    print(f"  ep{e:<2d} ({blk[0]:4.0f},{blk[1]:3.0f})  {d_pred.min():9.0f}px  "
          f"{d_chunk.min():9.0f}px  {d_full.min():9.0f}px")

# ═══ 拼图（字体缺失自动降级英文）═══
from PIL import Image, ImageDraw, ImageFont
font = None
for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
          "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
    if os.path.exists(f):
        font = ImageFont.truetype(f, 18)
        break
zh_ok = font is not None and "CJK" in font.getname()[0]
legend = "ep{e}  蓝=实际 红=预测 绿十字=积木 黄框=盒子" if zh_ok else \
    "ep{e}  blue=actual red=predicted green=block yellow=box"
tiles = []
for e in eps:
    p = f"{OUT}/ep{e}.png"
    if not os.path.exists(p):
        continue
    im = Image.fromarray(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 450, 640, 480), (20, 20, 20))
    d.text((8, 452), legend.format(e=e), font=font, fill=(240, 240, 240))
    tiles.append(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
if tiles:
    ncol = 5
    nrow = int(np.ceil(len(tiles) / ncol))
    sheet = np.full((nrow * 480, ncol * 640, 3), 30, np.uint8)
    for i, t in enumerate(tiles):
        sheet[(i // ncol) * 480:(i // ncol) * 480 + 480, (i % ncol) * 640:(i % ncol) * 640 + 640] = t
    cv2.imwrite(f"{OUT}/contact_sheet.png", sheet)
    print(f"\n输出: {OUT}/contact_sheet.png + epXX.png x{len(tiles)}")
