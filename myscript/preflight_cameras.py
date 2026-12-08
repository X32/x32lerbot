#!/usr/bin/env python
"""相机身份自检：自动区分全景 vs 腕部（两台同款白牌相机、序列号克隆，硬件 ID 无法区分）。

原理：腕部相机装在从臂末端——轻推机械臂时它的画面剧变；全景相机架在远处，画面几乎不动。
流程：两路各采 1.5s 基准 → 提示"轻推夹爪" 5s → 比较两路扰动幅度 → 判定身份。
自动重试最多 3 次；结论不确定时退出码非 0，绝不输出错误映射。

stdout 只输出一行 --robot.cameras 映射（供 record 脚本 $() 捕获），诊断信息全走 stderr。
单独手跑：PYTHONPATH= uv run --no-sync python myscript/preflight_cameras.py
只查打开/分辨率不推夹爪：加 --check-only
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

W, H, FPS = 640, 480, 30
SMALL = (160, 120)  # 缩小算差分，抗噪提速


def log(msg):
    print(f"[自检] {msg}", file=sys.stderr)


def even_video_nodes():
    out = []
    for p in sorted(Path("/dev").glob("video*")):
        n = p.name.removeprefix("video")
        if n.isdigit() and int(n) % 2 == 0:
            out.append(int(n))
    return sorted(out)


def open_cam(idx):
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    if not cap.isOpened():
        cap.release()
        return None
    return cap


def actual_res(cap):
    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def grab_smalls(cap, seconds):
    """采 seconds 秒帧，返回缩小灰度图列表（float32）。"""
    smalls, t0 = [], time.time()
    while time.time() - t0 < seconds:
        ok, img = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        smalls.append(cv2.resize(g, SMALL).astype(np.float32))
    return smalls


def motion(ref, smalls):
    """相对基准中位帧的平均绝对差（0-255 灰度尺度）。"""
    return float(np.mean([np.abs(s - ref).mean() for s in smalls]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true", help="只验证打开与分辨率，不做推夹爪判定")
    args = ap.parse_args()

    nodes = even_video_nodes()
    log(f"发现视频节点: {['video%d' % n for n in nodes]}")
    caps = {}
    for n in nodes:
        cap = open_cam(n)
        if cap is None:
            log(f"video{n}: ✗ 打不开（被占用或不存在）")
            continue
        w, h = actual_res(cap)
        got = "✓" if (w, h) == (W, H) else f"✗ 实际 {w}x{h}（要求 {W}x{H}）"
        log(f"video{n}: 打开成功 {w}x{h} {got}")
        if (w, h) == (W, H):
            caps[n] = cap
        else:
            cap.release()

    if len(caps) != 2:
        for cap in caps.values():
            cap.release()
        log(f"❌ 需要 2 路可用相机，现在只有 {len(caps)} 路（{list(caps)}）。"
            f"检查插线/被占用进程后重跑。")
        return 1

    (i_a, cap_a), (i_b, cap_b) = caps.items()

    if args.check_only:
        for cap in caps.values():
            cap.release()
        log("--check-only 通过（未做身份判定）")
        return 0

    # ── 推夹爪判定，最多 3 轮 ──
    verdict = None
    for attempt in range(1, 4):
        log("基准采集 1.5s，请勿触碰任何东西 …")
        s_a = grab_smalls(cap_a, 1.5)
        s_b = grab_smalls(cap_b, 1.5)
        if len(s_a) < 5 or len(s_b) < 5:
            log("取帧太少，重试 …")
            continue
        ref_a = np.median(np.stack(s_a), axis=0)
        ref_b = np.median(np.stack(s_b), axis=0)
        base_a, base_b = motion(ref_a, s_a), motion(ref_b, s_b)
        log(f"基准稳定性: video{i_a}={base_a:.2f}  video{i_b}={base_b:.2f}")

        log(f"★ 第 {attempt}/3 轮：请在 5 秒内【轻推/抬一下从臂夹爪】几厘米（别碰桌子别碰相机）！")
        n_a = grab_smalls(cap_a, 5.0)
        n_b = grab_smalls(cap_b, 5.0)
        d_a, d_b = motion(ref_a, n_a), motion(ref_b, n_b)
        log(f"扰动幅度: video{i_a}={d_a:.1f}  video{i_b}={d_b:.1f}")

        wrist_idx, d_w = (i_a, d_a) if d_a > d_b else (i_b, d_b)
        pano_idx, d_p = (i_b, d_b) if d_a > d_b else (i_a, d_a)
        base_pano = base_b if pano_idx == i_b else base_a
        if d_w < 5.0 or d_w < 2.5 * max(base_a, base_b):
            log("没检测到明显动作 —— 请只推【从臂】（带相机、接12V电源那支）的夹爪再试。")
            continue
        # 静止候选必须真的静止（以其自身基线噪声为界）——防"推错臂/碰桌导致全景大动"被误判（11-27 事故）
        if d_p > max(2.0 * base_pano, 0.25 * d_w):
            log("全景候选画面也在动 —— 可能推的是主臂或碰到了桌子/相机；"
                "只推【从臂】夹爪再试。")
            continue
        verdict = (pano_idx, wrist_idx)
        log(f"结论: video{wrist_idx}=腕部（动了）  video{pano_idx}=全景（没动） ✓")
        break

    for cap in caps.values():
        cap.release()

    if verdict is None:
        log("❌ 3 轮都无法判定相机身份，取消输出映射。")
        return 1

    pano_idx, wrist_idx = verdict
    # stdout 唯一一映射行（花括号必须成对：外层 1 + 内层 2）
    mapping = (
        '{ front: {type: opencv, index_or_path: %d, width: 640, height: 480, fps: 30, fourcc: MJPG}, '
        'third_person: {type: opencv, index_or_path: %d, width: 640, height: 480, fps: 30, fourcc: MJPG}}'
    ) % (pano_idx, wrist_idx)
    print(mapping)
    return 0


if __name__ == "__main__":
    sys.exit(main())
