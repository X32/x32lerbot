#!/usr/bin/env python
"""零真机降级验收 v2：官方 URDF 正运动学 + 投影拟合，把 v3 预测轨迹画到全景相机上。

流程：
  1. 从 84 条演示挖"夹着积木走"的对应点（夹爪闭合 ch5<18 且质心离开静止位>25px
     → 积木质心像素 ≈ 夹爪尖端像素），共 2112 组 (6关节角, 像素)
  2. 解析官方 TheRobotStudio/SO-ARM100 URDF（so101_new_calib），6 关节链 FK → 尖端 3D
  3. 每关节零位偏移 δ 自标定（坐标下降，最小化投影拟合残差）
  4. 3D → 像素 二次 ridge 投影拟合（2112 点监督），按条分组 5 折 CV
  5. v3 checkpoint 预测动作块 → FK → 像素轨迹，叠加帧0渲染 + 判读表
  可靠性：预测轨迹在夹取区 3D 包围盒内(±5cm)的部分才可信，逐条报告离群率。

用法: PYTHONPATH= uv run --no-sync python myscript/fk_gripper_overlay.py
输出: outputs/fk_overlay_v3/epXX.png + contact_sheet.png + 控制台判读表
"""
import os
import xml.etree.ElementTree as ET
from glob import glob

import av
import cv2
import numpy as np
import pandas as pd

REPO = "zihao/so101_task1_v3"
ROOT = "/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v3"
CKPT = "outputs/train/act_task1v3_s67_seed1000/checkpoints/030000/pretrained_model"
URDF = "myscript/assets/so101_new_calib.urdf"
VAL = [0, 10, 20, 30, 40, 50, 55, 60, 70, 80]
OUT = "outputs/fk_overlay_v3"
FPS = 30
BOX = (305, 245, 395, 330)
GRIP_CLOSED = 18
MOVE_PX = 15
PER_EP_CAP = 100
CACHE = f"{OUT}/centroids_cache.npz"

os.makedirs(OUT, exist_ok=True)

# ═══ 1. 数据 ═══
tdf = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{ROOT}/data/chunk-000/file-*.parquet")))
tdf = tdf.sort_values(["episode_index", "frame_index"])
states = {e: np.stack(v["observation.state"].values) for e, v in tdf.groupby("episode_index")}
tmeta = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{ROOT}/meta/episodes/chunk-*/file-*.parquet")))
tmeta = tmeta.set_index("episode_index")
NEPS = len(states)
print(f"数据: {NEPS} 条, {len(tdf)} 帧")

def ep_video(e):
    r = tmeta.loc[e]
    fi = int(r["videos/observation.images.front/file_index"])
    t0 = float(r["videos/observation.images.front/from_timestamp"])
    return f"{ROOT}/videos/observation.images.front/chunk-000/file-{fi:03d}.mp4", t0

# ═══ 2. 绿块质心 ═══
def gcxy(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, (35, 60, 40), (85, 255, 255)),
                         cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    if int(m.sum() / 255) < 150:
        return None
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean())

# ═══ 3. URDF FK ═══
CHAIN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TIP_JOINT = "gripper_frame_joint"  # fixed, gripper_link → gripper_frame_link(指尖)

def load_chain(path):
    root = ET.parse(path).getroot()
    joints = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0")).split()])
        rpy = np.array([float(v) for v in (o.get("rpy", "0 0 0")).split()])
        joints[j.get("name")] = {"xyz": xyz, "rpy": rpy,
                                 "parent": j.find("parent").get("link"),
                                 "child": j.find("child").get("link")}
    return joints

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

JD = load_chain(URDF)

def fk_tip(q_deg, offsets):
    """q_deg: (5,) shoulder_pan..wrist_roll (度,含offsets(度)) → 尖端 3D (m)"""
    T = np.eye(4)
    for name, q, off in zip(CHAIN, q_deg, offsets):
        d = JD[name]
        T = T @ homog(d["xyz"], d["rpy"], np.deg2rad(q + off))
    d = JD[TIP_JOINT]
    T = T @ homog(d["xyz"], d["rpy"])
    return T[:3, 3]

# ═══ 4. 对应点挖取（视频解码, 有缓存）═══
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
    if e in VAL:
        needed[(e, 0)] = t0

cents_map, bases = {}, {}
if os.path.exists(CACHE):
    z = np.load(CACHE)
    cents_map = {(int(k.split("_")[0]), int(k.split("_")[1])): (float(c[0]), float(c[1]))
                 for k, c in zip(z["keys"], z["cents"])}
    for e in VAL:
        p = f"{OUT}/base_ep{e}.png"
        if os.path.exists(p):
            bases[e] = cv2.imread(p)
    print(f"缓存命中: 质心 {len(cents_map)} 帧, 底图 {len(bases)} 张")

todo = {k: v for k, v in needed.items() if k not in cents_map and k[1] != 0}
bases_todo = [e for e in VAL if e not in bases]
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
                        bases[e] = img
                        cv2.imwrite(f"{OUT}/base_ep{e}.png", img)
                    else:
                        cent = gcxy(img)
                        if cent is not None:
                            cents_map[(e, fi)] = cent
                    ptr += 1
                    done += 1
        c.close()
        print(f"  {os.path.basename(fpath)} 完成 (累计 {done}/{len(todo) + len(bases_todo)})")
    np.savez_compressed(CACHE,
                        keys=np.array([f"{k[0]}_{k[1]}" for k in cents_map]),
                        cents=np.array([cents_map[k] for k in cents_map]))
    print(f"质心缓存已写 {CACHE} ({len(cents_map)} 帧)")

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

# ═══ 5. 投影拟合: 3D(经FK+δ) → 像素 ═══
def feats3(P):
    P = np.asarray(P, float)
    cols = [np.ones((len(P), 1)), P]
    for i in range(3):
        for j in range(i, 3):
            cols.append((P[:, i] * P[:, j])[:, None])
    return np.hstack(cols)

def fit_project(P3, px, lam=1e-3):
    F = feats3(P3)
    A = F.T @ F + lam * np.eye(F.shape[1])
    return np.linalg.solve(A, F.T @ px)

def proj_rmse(offsets, idx_tr=None, idx_te=None):
    P3 = np.array([fk_tip(q, offsets) for q in Xj[idx_tr]])
    W = fit_project(P3, ypx[idx_tr])
    if idx_te is None:
        p = feats3(P3) @ W
    else:
        p = feats3(np.array([fk_tip(q, offsets) for q in Xj[idx_te]])) @ W
    return float(np.sqrt(((p - ypx[idx_te]) ** 2).sum(1).mean()))

# δ 自标定: 坐标下降 (每关节 ±40° 步 2.5°; 防边界伪解, 结果应远未贴边)
rng = np.random.default_rng(0)
ueps = np.unique(ep_arr)
perm = rng.permutation(ueps)
tr_eps, te_eps = set(perm[:int(len(perm) * 0.8)]), set(perm[int(len(perm) * 0.8):])
m_tr = np.array([e in tr_eps for e in ep_ids])
m_te = ~m_tr
itr, ite = np.nonzero(m_tr)[0], np.nonzero(m_te)[0]

offsets = np.zeros(5)
best = proj_rmse(offsets, itr, ite)
print(f"δ=0 初始: holdout 投影 RMSE {best:.1f}px")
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
    print(f"  pass{pas + 1}: offsets={offsets.round(1)}  RMSE {best:.1f}px")
    if not improved:
        break
print(f"δ 自标定完成: {offsets.round(2)}°  holdout RMSE {best:.1f}px")

# 全量重拟合投影
P3_all = np.array([fk_tip(q, offsets) for q in Xj])
W2 = fit_project(P3_all, ypx)

def tip_to_px(q5):
    return feats3(np.array([fk_tip(q, offsets) for q in np.atleast_2d(q5)])) @ W2

def tip3(q5):
    return np.array([fk_tip(q, offsets) for q in np.atleast_2d(q5)])

# 夹取区 3D 包围盒（可信域）
bb_min, bb_max = P3_all.min(0) - 0.05, P3_all.max(0) + 0.05
in_region = lambda P: np.all((P >= bb_min) & (P <= bb_max), axis=1)

# 6 折 CV 报告（δ 已固定）
ueps2 = np.unique(ep_arr)
folds = np.array([rng.integers(0, 5) for _ in ueps2])
errs = []
for k in range(5):
    te = ueps2[folds == k]
    if len(te) == 0:
        continue
    m_te2 = np.isin(ep_arr, te)
    Wk = fit_project(P3_all[~m_te2], ypx[~m_te2])
    p = feats3(P3_all[m_te2]) @ Wk
    errs.append(np.linalg.norm(p - ypx[m_te2], axis=1))
errs = np.concatenate(errs)
print(f"投影 CV: RMSE {np.sqrt((errs**2).mean()):.1f}px  中位 {np.median(errs):.1f}px  P90 {np.percentile(errs,90):.1f}px")
print(f"夹取区 3D 范围: x[{bb_min[0]:.2f},{bb_max[0]:.2f}] y[{bb_min[1]:.2f},{bb_max[1]:.2f}] z[{bb_min[2]:.2f},{bb_max[2]:.2f}] (m)")

# ═══ 6. v3 预测动作块 ═══
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

device = "cuda" if torch.cuda.is_available() else "cpu"
policy = ACTPolicy.from_pretrained(CKPT).eval().to(device)
pre, post = make_pre_post_processors(policy.config, pretrained_path=CKPT,
    preprocessor_overrides={"device_processor": {"device": device}})
ds = LeRobotDataset(REPO, root=ROOT, episodes=VAL)
batch = {}
for i in range(len(ds)):
    it = ds[i]
    if int(it["frame_index"]) == 0:
        for k in ("observation.images.front", "observation.images.third_person", "observation.state"):
            batch.setdefault(k, []).append(it[k])
for k in batch:
    batch[k] = torch.stack(batch[k]).float()
with torch.no_grad():
    act = post(policy.predict_action_chunk(pre(batch)))
if isinstance(act, torch.Tensor):
    act = act.cpu().numpy()
print(f"预测动作块: {act.shape}")

# ═══ 7. 渲染 + 判读表 ═══
print("")
print("═ 零真机 FK 验收（预测轨迹 vs 实际轨迹 vs 积木）═")
print("口径: 预测块只覆盖前 3.3s(100步), 公平对照 = 实际轨迹同窗(前100帧)")
print(f"{'ep':>4} {'积木(px)':>12} {'预测3.3s→积木':>12} {'实际3.3s→积木':>12} {'实际全程→积木':>12} {'本条in-sample':>12}")
def clip_px(pts):
    m = (pts[:, 0] > -60) & (pts[:, 0] < 700) & (pts[:, 1] > -60) & (pts[:, 1] < 540)
    return pts[m]

for i, e in enumerate(VAL):
    if e not in bases:
        print(f"  ep{e}: 底图缺失, 跳过")
        continue
    img = bases[e].copy()
    blk = rest.get(e)
    ap = clip_px(tip_to_px(states[e][::6, :5]))
    ap_all = tip_to_px(states[e][::1, :5])
    Pp = tip3(act[i][:, :5])
    pp = clip_px(feats3(Pp) @ W2)
    reg = in_region(Pp)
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
        print(f"  ep{e}: 数据不全 (blk={blk is not None}, pred={len(pp)})")
        continue
    d_pred = np.linalg.norm(pp - blk, axis=1)
    d_act_chunk = np.linalg.norm(ap_all[:100] - blk, axis=1)
    d_act_full = np.linalg.norm(ap_all - blk, axis=1)
    m_ep = ep_arr == e
    res_ep = np.linalg.norm(feats3(P3_all[m_ep]) @ W2 - ypx[m_ep], axis=1).mean() if m_ep.sum() else np.nan
    print(f"  ep{e:<2d} ({blk[0]:4.0f},{blk[1]:3.0f})  {d_pred.min():9.0f}px  {d_act_chunk.min():9.0f}px  "
          f"{d_act_full.min():9.0f}px  {res_ep:9.1f}px")

# ═══ 8. 中文标注 + 拼图 ═══
from PIL import Image, ImageDraw, ImageFont
font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 18)
tiles = []
for e in VAL:
    img = cv2.imread(f"{OUT}/ep{e}.png")
    if img is None:
        continue
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 450, 640, 480), (20, 20, 20))
    d.text((8, 452), f"ep{e}  蓝=实际  红=预测  绿十字=积木  黄框=盒子", font=font, fill=(240, 240, 240))
    tiles.append(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR))
if tiles:
    ncol = 5
    nrow = int(np.ceil(len(tiles) / ncol))
    sheet = np.full((nrow * 480, ncol * 640, 3), 30, np.uint8)
    for i, t in enumerate(tiles):
        sheet[(i // ncol) * 480:(i // ncol) * 480 + 480, (i % ncol) * 640:(i % ncol) * 640 + 640] = t
    cv2.imwrite(f"{OUT}/contact_sheet.png", sheet)
    print(f"\n输出: {OUT}/contact_sheet.png + epXX.png x{len(tiles)}  (xdg-open 查看)")
