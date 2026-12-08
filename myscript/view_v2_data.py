#!/usr/bin/env python
"""v2 数据集浏览器：摘要表 + 双窗口回放（系统 ffplay，venv 的 cv2 无 GUI）。

用法:
  PYTHONPATH= uv run --no-sync python myscript/view_v2_data.py        # 全部 episode 摘要表
  PYTHONPATH= uv run --no-sync python myscript/view_v2_data.py 5      # 回放 ep5
  回放: 两个 ffplay 窗口各放一路（全景/腕部）；窗口内 空格=暂停 q=关窗口
        两个窗口都关后回终端：回车=下一集  b=上一集  q=退出
"""
import shutil
import subprocess
import sys
from glob import glob

import numpy as np
import pandas as pd

D = "/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v2"
SLOTS = ("front", "third_person")
SLOT_CN = {"front": "全景", "third_person": "腕部"}


def load_eps():
    return pd.concat(
        pd.read_parquet(f) for f in sorted(glob(f"{D}/meta/episodes/chunk-*/file-*.parquet"))
    )


def load_start_poses():
    df = pd.concat(
        pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state"])
        for f in sorted(glob(f"{D}/data/chunk-*/file-*.parquet"))
    )
    return df[df.frame_index == 0].set_index("episode_index")["observation.state"]


def summary(eps, poses):
    n_frames_total = 0
    print(f"{'ep':>3s} {'时长s':>6s} {'lift':>7s} {'pan':>6s} {'grip':>5s}   (起始关节角)")
    for _, r in eps.iterrows():
        ep = int(r.episode_index)
        col = f"videos/observation.images.{SLOTS[0]}"
        dur = float(r[f"{col}/to_timestamp"]) - float(r[f"{col}/from_timestamp"])
        p = np.array(poses.get(ep, [np.nan] * 6))
        print(f"{ep:3d} {dur:6.1f} {p[1]:7.1f} {p[0]:6.1f} {p[5]:5.1f}")
    n_frames_total = int(eps.episode_index.size)
    print(f"\n共 {n_frames_total} 集")


def play(ep, eps):
    r = eps[eps.episode_index == ep].iloc[0]
    procs = []
    for s in SLOTS:
        col = f"videos/observation.images.{s}"
        path = f"{D}/videos/observation.images.{s}/chunk-000/file-{int(r[f'{col}/file_index']):03d}.mp4"
        t0 = float(r[f"{col}/from_timestamp"])
        dur = float(r[f"{col}/to_timestamp"]) - t0
        cmd = [
            "ffplay", "-autoexit", "-loglevel", "quiet",
            "-window_title", f"ep{ep} {s}({SLOT_CN[s]})",
            "-ss", f"{t0:.2f}", "-t", f"{dur:.2f}",
            path,
        ]
        procs.append(subprocess.Popen(cmd))
    for p in procs:
        p.wait()
    print("（两个窗口都已关闭）")


def main():
    eps = load_eps()
    n = int(eps.episode_index.max()) + 1
    if len(sys.argv) > 1:
        ep = int(sys.argv[1]) % n
        while True:
            play(ep, eps)
            a = input(f"[ep{ep}] 回车=下一集(ep{(ep + 1) % n})  b=上一集  q=退出 > ").strip().lower()
            if a == "q":
                break
            if a == "b":
                ep = (ep - 1) % n
            else:
                ep = (ep + 1) % n
    else:
        summary(eps, load_start_poses())
        print("回放某集: PYTHONPATH= uv run --no-sync python myscript/view_v2_data.py <ep号>")


if __name__ == "__main__":
    main()
