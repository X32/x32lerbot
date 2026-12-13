#!/usr/bin/env python
"""SO-101 从臂可达空间计算：关节限位内蒙特卡洛采样 → FK → 点云统计与三视图。

两套限位对比:
  物理   —— 标定文件 range_min/max（舵机真实行程，编码值换算角度）
  演示   —— 84 条演示的实测 min/max（策略真正用过的包络）
关键输出:
  ① 体积（1cm 体素占用）与最大可达半径
  ② 桌面高度带的 (x,y) 足印 = 对抓取任务有意义的"桌面可达区"
  ③ 三视图散点（俯/前/侧）+ 演示点云叠加对照

用法: PYTHONPATH= uv run --no-sync python myscript/workspace_calc.py
输出: outputs/workspace_可达空间.png + 控制台统计
坐标系: URDF base_link（臂底座原点, 米）——z 向上, x/y 水平
"""
import json
import os
import sys
import xml.etree.ElementTree as ET
from glob import glob

import numpy as np

sys.path.insert(0, "myscript")
import hybrid_common as hc  # noqa: E402  (URDF FK: load_chain/fk_tip)

CALIB = os.path.expanduser("~/.cache/huggingface/lerobot/calibration/robots/so_follower/zihao_follower_arm.json")
V3_ROOT = hc.V3_ROOT
N_SAMPLES = 200_000
VOXEL = 0.01  # 1cm

# ── 限位来源 ──
def calib_limits(dem_lo, dem_hi):
    """标定文件 raw 编码 → 度。deg = (raw - homing_offset) * 360/4096。
    与演示范围中心差 >60° 的关节（换算约定不一致，如 wrist_flex homing 符号）
    回退为演示范围 ±25°，并打警告。"""
    d = json.load(open(CALIB))
    lo, hi = [], []
    for i, m in enumerate(hc.CHAIN):
        v = d[m]
        scale = 360 / 4096
        a = (v["range_min"] - v["homing_offset"]) * scale
        b = (v["range_max"] - v["homing_offset"]) * scale
        a, b = min(a, b), max(a, b)
        if abs((a + b) / 2 - (dem_lo[i] + dem_hi[i]) / 2) > 60:
            print(f"  ⚠️ {m}: 标定换算 [{a:.0f},{b:.0f}] 与演示 [{dem_lo[i]:.0f},{dem_hi[i]:.0f}] 中心差>60°"
                  f"（homing 符号约定疑），回退演示±25°")
            a, b = dem_lo[i] - 25, dem_hi[i] + 25
        lo.append(a)
        hi.append(b)
    return np.array(lo), np.array(hi)

def demo_limits():
    import pandas as pd
    tdf = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{V3_ROOT}/data/chunk-000/file-*.parquet")))
    s = np.stack(tdf["observation.state"].values)
    return s[:, :5].min(0), s[:, :5].max(0)

# ── 批量 FK（向量化: 逐关节 4x4 矩阵乘）──
def fk_batch(Q, offsets=hc.FK_OFFSETS):
    """Q: (N,5) 度 → (N,3) 指尖。向量化实现，20万样本秒级。"""
    N = len(Q)
    T = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
    for k, name in enumerate(hc.CHAIN):
        d = hc.JD[name]
        R0 = hc._rpy_mat(d["rpy"])
        q = np.deg2rad(Q[:, k] + offsets[k])
        c, s = np.cos(q), np.sin(q)
        Rz = np.zeros((N, 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1] = c, -s
        Rz[:, 1, 0], Rz[:, 1, 1] = s, c
        Rz[:, 2, 2] = 1
        A = np.zeros((N, 4, 4))
        A[:, :3, :3] = np.einsum("ij,njk->nik", R0, Rz)
        A[:, :3, 3] = d["xyz"]
        A[:, 3, 3] = 1.0
        T = T @ A
    d = hc.JD["gripper_frame_joint"]
    A = np.zeros((N, 4, 4))
    A[:, :3, :3] = hc._rpy_mat(d["rpy"])
    A[:, :3, 3] = d["xyz"]
    A[:, 3, 3] = 1.0
    T = T @ A
    return T[:, :3, 3]

def voxel_volume(P, voxel=VOXEL):
    occ = np.unique(np.floor(P / voxel).astype(int), axis=0)
    return len(occ) * voxel ** 3, occ

def stats(name, P):
    vol, _ = voxel_volume(P)
    r = np.linalg.norm(P, axis=1)
    print(f"\n═ {name} ═")
    print(f"  样本 {len(P)}  bbox x[{P[:,0].min():+.2f},{P[:,0].max():+.2f}] "
          f"y[{P[:,1].min():+.2f},{P[:,1].max():+.2f}] z[{P[:,2].min():+.2f},{P[:,2].max():+.2f}] (m)")
    print(f"  体积(1cm体素): {vol*1000:.1f} L   最大半径: {r.max():.2f} m   P95半径: {np.percentile(r,95):.2f} m")
    return vol, r

# ═══ 主流程 ═══
rng = np.random.default_rng(0)
dem_lo, dem_hi = demo_limits()
cal_lo, cal_hi = calib_limits(dem_lo, dem_hi)
print("关节限位(度):")
for i, m in enumerate(hc.CHAIN):
    print(f"  {m:14s} 物理 [{cal_lo[i]:7.1f},{cal_hi[i]:7.1f}]   演示 [{dem_lo[i]:6.1f},{dem_hi[i]:6.1f}]")

P_cal = fk_batch(rng.uniform(cal_lo, cal_hi, size=(N_SAMPLES, 5)))
P_dem = fk_batch(rng.uniform(dem_lo, dem_hi, size=(N_SAMPLES // 4, 5)))
# 演示真实轨迹点（非均匀采样，叠加对照）
import pandas as pd  # noqa: E402
tdf = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{V3_ROOT}/data/chunk-000/file-*.parquet")))
S = np.stack(tdf["observation.state"].values)[::10, :5]
P_traj = fk_batch(S)

stats("物理可达空间（标定限位）", P_cal)
stats("演示包络空间（实测限位）", P_dem)

# 桌面高度带足印: 演示搬运点的 z 范围代表桌面到盒顶
zb = (np.percentile(P_traj[:, 2], 1), np.percentile(P_traj[:, 2], 25))
mask = (P_cal[:, 2] > zb[0]) & (P_cal[:, 2] < zb[1])
xy = P_cal[mask, :2]
print(f"\n═ 桌面高度带 z∈[{zb[0]:+.2f},{zb[1]:+.2f}]m 的水平足印（物理限位）═")
print(f"  面积(1cm格): {len(np.unique(np.floor(xy/VOXEL).astype(int), axis=0)) * VOXEL**2 * 1e4:.0f} cm²")
print(f"  x[{xy[:,0].min():+.2f},{xy[:,0].max():+.2f}] y[{xy[:,1].min():+.2f},{xy[:,1].max():+.2f}]")

# ── 三视图 ──
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
views = [(0, 1, "俯视 XY (x→右, y→前)"), (0, 2, "前视 XZ (x→右, z→上)"), (1, 2, "侧视 YZ (y→前, z→上)")]
for ax, (i, j, title) in zip(axes, views):
    ax.scatter(P_cal[::8, i], P_cal[::8, j], s=0.5, c="lightsteelblue", alpha=0.25, label="物理可达")
    ax.scatter(P_dem[::2, i], P_dem[::2, j], s=0.5, c="orange", alpha=0.3, label="演示包络")
    ax.scatter(P_traj[::4, i], P_traj[::4, j], s=1, c="red", alpha=0.5, label="演示轨迹")
    ax.set_xlabel("xyz"[i] + " (m)")
    ax.set_ylabel("xyz"[j] + " (m)")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
axes[0].legend(markerscale=12, loc="upper right")
fig.suptitle("SO-101 从臂可达空间（base_link 坐标系）: 物理=标定限位 / 橙=演示包络 / 红=演示轨迹", y=1.02)
fig.tight_layout()
out = "outputs/workspace_可达空间.png"
fig.savefig(out, dpi=140, bbox_inches="tight")
print(f"\n图已存 {out} (xdg-open 查看)")
