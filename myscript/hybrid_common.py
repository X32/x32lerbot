#!/usr/bin/env python
"""混合抓放共享库（无硬件依赖）：绿块检测 / FK 投影 / 预抓取表挖掘与查询。

被 myscript/hybrid_pick.py（真机）与 --mine-only / --dry-run（离线）共用。

核心资产（全部从已验证的 myscript/fk_gripper_overlay.py 提取）：
  - 官方 TheRobotStudio SO-101 URDF 5 关节 FK，δ 零位 [10,40,-22.5,5,40]°（已标定冻结）
  - 3D→全景像素 二次多项式投影 W（3508 个"夹着积木走"演示对应点拟合，CV 中位 21px）

预抓取表挖掘原理：积木被抓走之前不动 → 每条 episode 的积木位置 = 静止位（缓存里有）；
闭爪交叉点（state[5] 从 ≥20 跨到 <20）回扫最近的开爪（≥25）悬停帧，若指尖投影离
静止位 ≤60px 则记 (block_xy, 6关节) —— 这就是"人类在这格怎么摆预抓取位"。
"""
import os
import xml.etree.ElementTree as ET
from glob import glob

import cv2
import numpy as np
import pandas as pd

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CHAIN = MOTORS[:5]
URDF = "myscript/assets/so101_new_calib.urdf"
V3_ROOT = "/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v3"
CENTROIDS_CACHE = "outputs/fk_overlay_v3/centroids_cache.npz"
PREGRASP_PATH = "outputs/hybrid_pregrasp/pregrasp.npz"
FK_OFFSETS = np.array([10.0, 40.0, -22.5, 5.0, 40.0])  # 冻结自 fk_gripper_overlay 标定

GRIP_CLOSED = 18.0   # <18 = 闭合（对应点挖掘用，与 fk_gripper_overlay 一致）
GRIP_CROSS = 20.0    # 闭爪交叉阈值（挖掘预抓取用）
GRIP_OPEN = 25.0     # ≥25 = 张开（悬停帧判据）
MOVE_PX = 15
PER_EP_CAP = 100
TIP_NEAR_PX = 60.0   # 悬停帧指尖离积木的判定半径

# ═══ 绿块检测（RGB 输入变体，来自 track_block_green.py 的 HSV 参数）═══

def green_centroid_rgb(img_rgb):
    """RGB 图 → ((x,y), n_px) 或 (None, n_px)。"""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, (35, 60, 40), (85, 255, 255)),
                         cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n = int(m.sum() / 255)
    if n < 150:
        return None, n
    ys, xs = np.nonzero(m)
    return (float(xs.mean()), float(ys.mean())), n

# ═══ FK（提取自 fk_gripper_overlay.py，勿改动参数）═══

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

def _rpy_mat(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def _homog(xyz, rpy, q=0.0):
    T = np.eye(4)
    T[:3, :3] = _rpy_mat(rpy) @ np.array([[np.cos(q), -np.sin(q), 0],
                                          [np.sin(q), np.cos(q), 0], [0, 0, 1]])
    T[:3, 3] = xyz
    return T

def fk_tip(q5, offsets=FK_OFFSETS):
    """5 关节角(度) → 指尖 3D (m)。"""
    T = np.eye(4)
    for name, q, off in zip(CHAIN, q5, offsets):
        d = JD[name]
        T = T @ _homog(d["xyz"], d["rpy"], np.deg2rad(q + off))
    d = JD["gripper_frame_joint"]
    T = T @ _homog(d["xyz"], d["rpy"])
    return T[:3, 3]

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

# ═══ 安全轨迹（防碰倒：积木 4cm 立方，任何移动不得水平横穿它）═══

def raised_hover_variant(q5, lo, hi, dz=0.04):
    """FK 网格搜索：把悬停位抬高 dz 的过渡关节。

    只动 shoulder_lift/elbow_flex（抬升自由度），要求水平漂移 <1.5cm
    （过渡点必须保持在积木正上方），结果 clamp 在关节限位内。
    用于"先抬升平移、再垂直下落"的两段式移动。
    """
    base = fk_tip(q5)
    best, best_score = np.asarray(q5, float).copy(), None
    for d1 in np.arange(-45, 45.1, 3.0):        # shoulder_lift
        for d2 in np.arange(-25, 25.1, 2.5):    # elbow_flex
            q = np.asarray(q5, float).copy()
            q[1] += d1
            q[2] += d2
            q = np.clip(q, np.asarray(lo[:5], float), np.asarray(hi[:5], float))
            p = fk_tip(q)
            score = (abs(p[2] - base[2] - dz)
                     + 4.0 * max(float(np.hypot(*(p[:2] - base[:2]))) - 0.015, 0.0)
                     + 0.02 * (abs(d1) + abs(d2)) / 70.0)  # 轻微偏向小改动
            if best_score is None or score < best_score:
                best, best_score = q, score
    return best

# ═══ 演示数据加载 ═══

def load_v3_states():
    tdf = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{V3_ROOT}/data/chunk-000/file-*.parquet")))
    tdf = tdf.sort_values(["episode_index", "frame_index"])
    return {e: np.stack(v["observation.state"].values) for e, v in tdf.groupby("episode_index")}

def load_cents():
    z = np.load(CENTROIDS_CACHE)
    return {(int(k.split("_")[0]), int(k.split("_")[1])): (float(c[0]), float(c[1]))
            for k, c in zip(z["keys"], z["cents"])}

def build_correspondence(states, cents):
    """搬运对应点（与 fk_gripper_overlay 最终版同法）：拟合 W 用。"""
    rest = {}
    for e in states:
        for fi in (30, 45, 60, 75, 90):
            if (e, fi) in cents:
                rest[e] = np.array(cents[(e, fi)])
                break
    Xj, ypx, ep_ids = [], [], []
    for e, s in states.items():
        if e not in rest:
            continue
        n = 0
        for fi in range(len(s)):
            if s[fi, 5] >= GRIP_CLOSED or (e, fi) not in cents:
                continue
            c = np.array(cents[(e, fi)])
            if np.linalg.norm(c - rest[e]) < MOVE_PX:
                continue
            Xj.append(s[fi, :5]); ypx.append(c); ep_ids.append(e); n += 1
            if n >= PER_EP_CAP:
                break
    return np.array(Xj), np.array(ypx), np.array(ep_ids), rest

# ═══ 预抓取表 ═══

def feats5(J):
    """5 关节角的二次特征（伺服用悬停回归：关节→积木像素）。"""
    J = np.asarray(J, float)
    cols = [np.ones((len(J), 1)), J]
    for i in range(5):
        for j in range(i, 5):
            cols.append((J[:, i] * J[:, j])[:, None])
    return np.hstack(cols)

def mine_pregrasp_table(out_path=PREGRASP_PATH, verbose=True):
    """离线挖掘 (block_xy, 预抓取6关节) 表 + 悬停位关节→像素回归 + 关节限位。

    悬停回归直接拟合 (hover_joints → block_xy)：演示闭爪瞬间指尖物理上在积木
    正上方，此回归同时吸收 FK 与投影误差（FK 投影在高位外推偏 ~58px，弃用）。
    """
    states = load_v3_states()
    cents = load_cents()
    Xj, ypx, ep_ids, rest = build_correspondence(states, cents)
    if verbose:
        print(f"对应点: {len(Xj)} 个（{len(set(ep_ids))} 条）")

    def hover_of(e, s):
        """闭爪交叉点 → (悬停6关节, 抓取6关节)，或 None。

        悬停位 = 交叉点回扫最后一段开爪(≥25)帧的前 15 帧均值（约0.5s，悬停段）。
        抓取位 = 交叉点 ±2 帧均值——人类在这个格子**抓成功的真实深度**，
        供脚本下压用（ACT 下压不足是已知弱项，脚本替它压到位）。
        """
        cross = np.nonzero((s[:-1, 5] >= GRIP_CROSS) & (s[1:, 5] < GRIP_CROSS))[0] + 1
        for i in cross:
            for j in range(min(i - 1, len(s) - 1), max(i - 1 - 60, -1), -1):
                if s[j, 5] < GRIP_OPEN:
                    continue
                return (s[max(j - 15, 0):j + 1].mean(0),
                        s[max(i - 2, 0):i + 3].mean(0))
        return None

    rows, eps = [], []
    for e, s in sorted(states.items()):
        if e not in rest:
            continue
        h = hover_of(e, s)
        if h is not None:
            rows.append((rest[e], h[0], h[1]))
            eps.append(e)
    if not rows:
        raise RuntimeError("预抓取挖掘结果为空——检查数据与缓存")

    block_xy = np.array([r[0] for r in rows], np.float32)
    joints = np.array([r[1] for r in rows], np.float32)
    grasp_joints = np.array([r[2] for r in rows], np.float32)

    # 悬停回归: hover 5关节 → block 像素（21 特征 + ridge），按条 5 折 CV
    J5, Y = joints[:, :5].astype(float), block_xy.astype(float)
    F = feats5(J5)
    eps_arr = np.array(eps)
    rng = np.random.default_rng(0)
    ueps = np.unique(eps_arr)
    folds = np.array([rng.integers(0, 5) for _ in ueps])
    errs = []
    for k in range(5):
        te = ueps[folds == k]
        if len(te) == 0:
            continue
        m = np.isin(eps_arr, te)
        Wk = np.linalg.solve(F[~m].T @ F[~m] + 1e-6 * np.eye(F.shape[1]), F[~m].T @ Y[~m])
        errs.append(np.linalg.norm(F[m] @ Wk - Y[m], axis=1))
    errs = np.concatenate(errs)
    Wh = np.linalg.solve(F.T @ F + 1e-6 * np.eye(F.shape[1]), F.T @ Y)

    # 抓取位回归: grasp 5关节 → block 像素（抓取深度处的伺服反馈，同法同折）
    # 悬停回归在深度处是外推（系统性偏差的来源），深度修正必须用深度处拟合的回归
    Fg = feats5(grasp_joints[:, :5].astype(float))
    errg = []
    for k in range(5):
        te = ueps[folds == k]
        if len(te) == 0:
            continue
        m = np.isin(eps_arr, te)
        Wg_k = np.linalg.solve(Fg[~m].T @ Fg[~m] + 1e-6 * np.eye(Fg.shape[1]),
                               Fg[~m].T @ Y[~m])
        errg.append(np.linalg.norm(Fg[m] @ Wg_k - Y[m], axis=1))
    errg = np.concatenate(errg)
    Wg = np.linalg.solve(Fg.T @ Fg + 1e-6 * np.eye(Fg.shape[1]), Fg.T @ Y)

    allS = np.concatenate(list(states.values()))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, block_xy=block_xy, joints=joints,
                        grasp_joints=grasp_joints,
                        ep=np.array(eps), W_hover=Wh, W_grasp=Wg,
                        joint_lo=allS.min(0) - 5, joint_hi=allS.max(0) + 5,
                        offsets=FK_OFFSETS)
    if verbose:
        print(f"挖掘完成: {len(rows)} 行（{len(eps)}/{len(states)} 条）")
        print(f"  block_xy 覆盖: x[{block_xy[:,0].min():.0f},{block_xy[:,0].max():.0f}] "
              f"y[{block_xy[:,1].min():.0f},{block_xy[:,1].max():.0f}]")
        print(f"  悬停回归 CV（关节→积木像素）: 中位 {np.median(errs):.0f}px  P90 {np.percentile(errs,90):.0f}px")
        print(f"  抓取回归 CV（深度处伺服用）: 中位 {np.median(errg):.0f}px  P90 {np.percentile(errg,90):.0f}px")
        print(f"  关节限位 lo={ (allS.min(0)-5).round(0) }  hi={ (allS.max(0)+5).round(0) }")
        print(f"  已存 {out_path}")
    return out_path

def load_pregrasp_table(path=PREGRASP_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} 不存在——先跑: PYTHONPATH= uv run --no-sync "
                                f"python myscript/hybrid_pick.py --mine-only")
    z = np.load(path)
    return {k: z[k] for k in z.files}

def make_hover_proj(table):
    """悬停回归投影：5 关节 → 预计积木位置像素（悬停高度伺服反馈用）。"""
    W = table["W_hover"]
    def hover_proj(q5):
        return (feats5(np.atleast_2d(np.asarray(q5, float))) @ W).ravel()
    return hover_proj

def make_grasp_proj(table):
    """抓取位回归投影：抓取深度处的横向伺服反馈（悬停回归在深度处是外推，勿用）。"""
    W = table["W_grasp"]
    def grasp_proj(q5):
        return (feats5(np.atleast_2d(np.asarray(q5, float))) @ W).ravel()
    return grasp_proj

def nearest_pregrasp(block_xy, table, k=1, grip_open=35.0):
    """最近邻演示 → (悬停6关节, 抓取6关节)。

    k=1：FK 非线性，混合关节会漂。抓取位=该演示闭爪交叉位（真实抓取深度），
    夹爪通道覆写为开爪 grip_open（下压时保持开爪，闭合交给 ACT）。
    """
    d = np.linalg.norm(table["block_xy"] - np.asarray(block_xy, float), axis=1)
    k = min(k, len(d))
    idx = np.argsort(d)[:k]
    if k == 1:
        q = table["joints"][idx[0]].astype(float)
        qg = table["grasp_joints"][idx[0]].astype(float)
    else:
        w = 1.0 / (d[idx] + 1e-6)
        w /= w.sum()
        q = (w @ table["joints"][idx]).astype(float)
        qg = (w @ table["grasp_joints"][idx]).astype(float)
    q[5] = grip_open
    qg[5] = grip_open
    lo, hi = table["joint_lo"], table["joint_hi"]
    return np.clip(q, lo, hi), np.clip(qg, lo, hi)
