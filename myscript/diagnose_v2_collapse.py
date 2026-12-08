#!/usr/bin/env python
"""离线诊断：ACT v2 策略是否"均值塌缩"（视觉条件化丢失）。

方法：把 10 条验证集（积木位置各异）的第 0 帧观测喂给 checkpoint，
取 predict_action_chunk 的完整动作块，比两两分化度 + 对实际演示轨迹的追踪度。
对照基准：训练演示轨迹两两相关 0.876，起点差↔轨迹相关 r=-0.701。
塌缩判据：预测两两相关 ≈1.0 且与起点差无关（r≈0）。

用法: PYTHONPATH= uv run --no-sync python myscript/diagnose_v2_collapse.py [checkpoint路径]
     （缺省 = v2 现役模型；重训模型传新 checkpoint 路径做验收闸）
"""
import sys

import numpy as np
import pandas as pd
import torch

REPO = "zihao/so101_task1_v3"
ROOT = "/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v3"
CKPT = sys.argv[1] if len(sys.argv) > 1 else \
    "outputs/train/act_task1v3_s67_seed1000/checkpoints/030000/pretrained_model"
VAL = [0, 10, 20, 30, 40, 50, 55, 60, 70, 80]  # v3 验证集抽样（含网格补采的纵深/右翼条目）
N = 300  # 轨迹重采样长度（与此前分析一致）

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"设备: {device}")

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

policy = ACTPolicy.from_pretrained(CKPT)
policy.eval().to(device)
pre, post = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=CKPT,
    preprocessor_overrides={"device_processor": {"device": device}},
)
print(f"policy 加载完成: chunk_size={policy.config.chunk_size}  kl_weight={policy.config.kl_weight}")

ds = LeRobotDataset(REPO, root=ROOT, episodes=VAL)
firsts = {}
for i in range(len(ds)):
    it = ds[i]
    fi = int(it["frame_index"])
    if fi == 0:
        firsts[int(it["episode_index"])] = {k: it[k] for k in it if k != "task"}
print(f"验证集首帧: {sorted(firsts)}")

# ── 批量过 preprocessor → 预测动作块 ──
eps = sorted(firsts)
batch = {}
keys = ("observation.images.front", "observation.images.third_person", "observation.state")
for k in keys:
    batch[k] = torch.stack([firsts[e][k] for e in eps]).float()
with torch.no_grad():
    x = pre(batch)
    out = policy.predict_action_chunk(x)
    act = post(out)
if isinstance(act, torch.Tensor):
    act = act.cpu().numpy()
print(f"预测动作块: {act.shape}")  # (B, chunk, 6)

# ── 实际演示轨迹（全 episode 状态重采样到 N×6）──
from glob import glob

tdf = pd.concat(
    pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state"])
    for f in sorted(glob(f"{ROOT}/data/chunk-000/file-*.parquet"))
)
real = {}
for e in eps:
    s = tdf[tdf.episode_index == e].sort_values("frame_index")
    arr = np.stack(s["observation.state"].values)[:, :6]
    idx = np.linspace(0, len(arr) - 1, N).astype(int)
    real[e] = arr[idx].ravel()

pred = {e: act[i].ravel() for i, e in enumerate(eps)}
# 预测块只有 chunk_size 步，重采样到同样 N 以便对齐比较
predN = {}
for e in eps:
    a = act[i] if False else pred[e].reshape(-1, 6)
    idx = np.linspace(0, len(a) - 1, N).astype(int)
    predN[e] = a[idx].ravel()

def pairwise(D):
    M = np.stack([D[e] for e in eps])
    Mn = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)
    C = Mn @ Mn.T / M.shape[1]
    return C

Cp, Cr = pairwise(predN), pairwise(real)
iu = np.triu_indices(len(eps), 1)
print("")
print("═ 预测动作块两两分化 ═")
print(f"  预测:  均值 {Cp[iu].mean():+.3f}  最小 {Cp[iu].min():+.3f}  最大 {Cp[iu].max():+.3f}")
print(f"  实际:  均值 {Cr[iu].mean():+.3f}  最小 {Cr[iu].min():+.3f}  最大 {Cr[iu].max():+.3f}")
print(f"  (rollout 真机实测: 均值 0.880 | 训练演示: 均值 0.876, 最小 0.374)")

# ── 起点差 ↔ 相关：视觉条件化系数 ──
starts = {}
try:
    import av
    import cv2

    tmeta = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{ROOT}/meta/episodes/chunk-*/file-*.parquet")))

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

    def gx(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = cv2.morphologyEx(
            cv2.inRange(hsv, (35, 60, 40), (85, 255, 255)), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
        )
        if int(m.sum() / 255) < 150:
            return None
        ys, xs = np.nonzero(m)
        return float(xs.mean())

    for e in eps:
        r = tmeta[tmeta.episode_index == e].iloc[0]
        fi = int(r["videos/observation.images.front/file_index"])
        t0 = float(r["videos/observation.images.front/from_timestamp"])
        c = gx(frame(f"{ROOT}/videos/observation.images.front/chunk-000/file-{fi:03d}.mp4", t0 + 1.0))
        if c is not None:
            starts[e] = c
except Exception as ex:  # noqa: BLE001
    print(f"起点提取跳过: {ex}")

if len(starts) >= 3:
    e2 = [e for e in eps if e in starts]
    dxy = np.abs(np.array([[starts[a] - starts[b] for b in e2] for a in e2]))
    iiu = np.triu_indices(len(e2), 1)
    cp = np.array([[Cp[eps.index(a), eps.index(b)] for b in e2] for a in e2])
    cr = np.array([[Cr[eps.index(a), eps.index(b)] for b in e2] for a in e2])
    print("")
    print("═ 视觉条件化系数（起点差↔轨迹相关；越负=越在看积木位置）═")
    print(f"  预测: r={np.corrcoef(dxy[iiu], cp[iiu])[0, 1]:+.3f}   实际演示: r={np.corrcoef(dxy[iiu], cr[iiu])[0, 1]:+.3f}   真机rollout: r=-0.254")

# ── 每条: 预测 vs 实际 轨迹追踪度 ──
print("")
print("═ 每条预测 vs 实际演示 ═")
for i, e in enumerate(eps):
    a, b = predN[e], real[e]
    an, bn = (a - a.mean()) / (a.std() + 1e-9), (b - b.mean()) / (b.std() + 1e-9)
    r = float((an * bn).mean())
    sx = starts.get(e, float("nan"))
    print(f"  ep{e:2d} start_x={sx:5.0f}  corr(预测,实际)={r:+.3f}")
print("")
print("判读: 预测两两相关→1.0 且条件化系数→0 = 均值塌缩确认；接近实际列 = 模型没病，问题在部署")

# ── 验收闸（重训模型专用）──
pred_min = float(Cp[iu].min())
print("")
print("═ 验收闸 ═")
print(f"  预测动作块最小两两相关 = {pred_min:.3f}   （闸门 < 0.80；旧模型 0.859，实际演示 0.399）")
gate = pred_min < 0.80
if len(starts) >= 3:
    e2 = [e for e in eps if e in starts]
    if len(e2) >= 3:
        dxy = np.abs(np.array([[starts[a] - starts[b] for b in e2] for a in e2]))
        iiu = np.triu_indices(len(e2), 1)
        cp2 = np.array([[Cp[eps.index(a), eps.index(b)] for b in e2] for a in e2])
        rcond = float(np.corrcoef(dxy[iiu], cp2[iiu])[0, 1])
        print(f"  条件化系数(起点差↔预测相关) = {rcond:+.3f}   （应明显为负；演示 -0.701，旧模型 ≈0）")
        gate = gate and rcond < -0.30
print(f"  → {'✅ 过闸：值得上真机 A/B（rollout_v2.sh 换 checkpoint 路径即可）' if gate else '❌ 不过闸：别上真机，先想数据/配方'}")
