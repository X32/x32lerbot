#!/usr/bin/env python
"""离线验收闸（policy 无关版：smolvla / act 通用）。

把 10 条验证集（积木位置各异）的第 0 帧喂给 checkpoint，取完整预测动作块：
  ① 两两分化度 —— 预测相关性 min < 0.80 才算没塌缩
  ② 视觉条件化 —— 积木起点差 ↔ 预测相关 的 Pearson 系数 < -0.30 才算"在看积木"
  ③ 顺带产出 pred_chunks.npz 给 03_fk_overlay.py 做轨迹叠加

基准（ACT v3，2026-12-08 过闸）：min 两两相关 0.645 / 条件化 -0.391 / 演示参考 0.399 / -0.701
用法:
  python 02_verify_gate.py [ckpt路径] --policy-type smolvla   # 默认
  python 02_verify_gate.py outputs/.../pretrained_model --policy-type act
"""
import argparse
import os
from glob import glob

import numpy as np
import pandas as pd
import torch

ap = argparse.ArgumentParser()
ap.add_argument("ckpt", nargs="?",
                default="outputs/train/smolvla_task1v3_seed1000/checkpoints/030000/pretrained_model")
ap.add_argument("--policy-type", default="smolvla", choices=["smolvla", "act"])
ap.add_argument("--root", default="/root/autodl-tmp/data/so101_task1_v3")
ap.add_argument("--out", default="pred_chunks.npz")
args = ap.parse_args()

REPO = "zihao/so101_task1_v3"
ROOT = args.root
VAL = [0, 10, 20, 30, 40, 50, 55, 60, 70, 80]
TASK = "拿起桌上的积木放进盒子"
GATE_CORR, GATE_COND = 0.80, -0.30  # 过闸线（min 两两相关 / 条件化系数）

torch.manual_seed(1000)  # smolvla flow 采样带随机性，固定种子可复现
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"设备: {device}   policy: {args.policy_type}")

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

if args.policy_type == "smolvla":
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as PolicyCls
else:
    from lerobot.policies.act.modeling_act import ACTPolicy as PolicyCls

policy = PolicyCls.from_pretrained(args.ckpt)
policy.eval().to(device)
try:
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=args.ckpt,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
except Exception:
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=args.ckpt)
print(f"policy 加载完成: chunk_size={getattr(policy.config, 'chunk_size', '?')}")

ds = LeRobotDataset(REPO, root=ROOT, episodes=VAL)
batch, tasks = {}, []
for i in range(len(ds)):
    it = ds[i]
    if int(it["frame_index"]) == 0:
        for k in ("observation.images.front", "observation.images.third_person", "observation.state"):
            batch.setdefault(k, []).append(it[k])
        tasks.append(it["task"])
for k in batch:
    batch[k] = torch.stack(batch[k]).float()
if args.policy_type == "smolvla":
    batch["task"] = tasks  # SmolVLA 吃语言指令；ACT 不需要
print(f"batch: {batch['observation.state'].shape}  task={tasks[0]!r}")

with torch.no_grad():
    act = post(policy.predict_action_chunk(pre(batch)))
if isinstance(act, torch.Tensor):
    act = act.cpu().numpy()
act = np.asarray(act)
B, T, D = act.shape[0], act.shape[1], act.shape[-1]
assert B == len(VAL) and D == 6, f"预测块形状异常: {act.shape}"
print(f"预测动作块: {act.shape}")

# ═══ ① 两两分化度 ═══
N = min(300, max(T * 3, T))
eps = sorted(VAL)
pred = {e: act[i].reshape(-1, 6) for i, e in enumerate(eps)}
predN = {e: p[np.linspace(0, len(p) - 1, N).astype(int)].ravel() for e, p in pred.items()}
M = np.stack([predN[e] for e in eps])
Mn = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)
Cp = Mn @ Mn.T / M.shape[1]
iu = np.triu_indices(len(eps), 1)
print("")
print("═ 预测动作块两两分化 ═")
print(f"  均值 {Cp[iu].mean():+.3f}  最小 {Cp[iu].min():+.3f}  最大 {Cp[iu].max():+.3f}"
      f"   (ACT v3: min 0.645 | 旧塌缩模型 0.859 | 演示 0.399)")

# ═══ ② 视觉条件化系数（起点差 ↔ 相关）═══
tmeta = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{ROOT}/meta/episodes/chunk-*/file-*.parquet")))
starts = {}
try:
    import av
    import cv2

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
        m = cv2.morphologyEx(cv2.inRange(hsv, (35, 60, 40), (85, 255, 255)),
                             cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        if int(m.sum() / 255) < 150:
            return None
        return float(np.nonzero(m)[1].mean())

    for e in eps:
        r = tmeta[tmeta.episode_index == e].iloc[0]
        fi = int(r["videos/observation.images.front/file_index"])
        t0 = float(r["videos/observation.images.front/from_timestamp"])
        p = f"{ROOT}/videos/observation.images.front/chunk-000/file-{fi:03d}.mp4"
        for dt in (1.0, 1.5, 2.0, 2.5, 3.0):  # 前3秒重试
            c = gx(frame(p, t0 + dt))
            if c is not None:
                starts[e] = c
                break
except Exception as ex:  # noqa: BLE001
    print(f"起点提取跳过: {ex}")

rcond = None
if len(starts) >= 3:
    e2 = [e for e in eps if e in starts]
    if len(e2) >= 3:
        dxy = np.abs(np.array([[starts[a] - starts[b] for b in e2] for a in e2]))
        iiu = np.triu_indices(len(e2), 1)
        cp = np.array([[Cp[eps.index(a), eps.index(b)] for b in e2] for a in e2])
        rcond = float(np.corrcoef(dxy[iiu], cp[iiu])[0, 1])
        print("")
        print("═ 视觉条件化系数（起点差↔预测相关；越负=越在看积木位置）═")
        print(f"  r={rcond:+.3f}   (ACT v3: -0.391 | 旧塌缩 ≈0 | 演示 -0.701)")

# ═══ 验收闸 ═══
pred_min = float(Cp[iu].min())
gate = pred_min < GATE_CORR and (rcond is not None and rcond < GATE_COND)
print("")
print("═ 验收闸 ═")
print(f"  min 两两相关 = {pred_min:.3f}  （闸门 < {GATE_CORR}）  {'✓' if pred_min < GATE_CORR else '✗'}")
if rcond is not None:
    print(f"  条件化系数  = {rcond:+.3f}  （闸门 < {GATE_COND}）  {'✓' if rcond < GATE_COND else '✗'}")
print(f"  → {'✅ 过闸：继续跑 03 FK 叠加' if gate else '❌ 不过闸：别拉回真机，先调配方/补数据'}")

np.savez_compressed(args.out, eps=np.array(eps), chunks=act,
                    pred_min=pred_min, rcond=np.nan if rcond is None else rcond)
print(f"预测块已存 {args.out} （03_fk_overlay.py 用）")
