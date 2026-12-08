#!/usr/bin/env python
"""机位-训练分布匹配检查 + rollout 相机映射生成 — 部署前必跑。

做什么:
  1. 自动扫描 /dev/video*（偶数号=采集节点）里能出图的设备
     —— 重新插拔 USB 后编号会漂移，不写死;
  2. 每台抓实时帧，与训练视频 front/third_person 帧算灰度相关系数;
  3. 分辨率核对: 实际帧尺寸 vs 采集时 meta/info.json 记录;
  4. 镜像检测: 水平翻转后更接近训练 → 相机在桌子对面/方向反 180°;
  5. 打印可直接粘贴的 --robot.cameras 映射（front/third_person ← 正确 videoN）。

注意: 腕部相机画面随臂姿态变化，待机位对比分数低属正常伪差；脚本把
"分派正确但低分"标为 ⚠️（建议摆到工作姿态复测），只有"全景行低分"、
"两路被同一台相机占住"或"分辨率不一致"才判 ❌。

用法:
    PYTHONPATH= uv run --no-sync python myscript/check_camera_match.py
"""

import glob
import json
import re

import cv2
import numpy as np
import av

DATASET = "/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v2/videos"
INFO_JSON = "/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1/meta/info.json"
TRAIN_VIEWS = {
    "front(全景)": f"{DATASET}/observation.images.front/chunk-000/file-000.mp4",
    "third_person(腕部)": f"{DATASET}/observation.images.third_person/chunk-000/file-000.mp4",
}
THRESHOLD = 0.5
MIRROR_GAP = 0.1
W, H, FPS = 640, 480, 30


def norm_frame(img, size=(64, 48)):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, size).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def grab_video(path, n_frames=8):
    c = av.open(path)
    s = c.streams.video[0]
    total = s.frames or 300
    picks = {int(total * (0.2 + 0.6 * k / n_frames)) for k in range(n_frames)}
    frames, i = [], 0
    for packet in c.demux(s):
        for fr in packet.decode():
            if i in picks:
                frames.append(norm_frame(fr.to_ndarray(format="bgr24")))
            i += 1
            if i > max(picks):
                break
        if i > max(picks):
            break
    c.close()
    return frames


def discover_cameras():
    """扫描偶数号 video 节点（奇数=metadata），返回能出图的编号列表。"""
    found = []
    for p in sorted(glob.glob("/dev/video*")):
        m = re.fullmatch(r"/dev/video(\d+)", p)
        if not m or int(m.group(1)) % 2:
            continue
        cap = cv2.VideoCapture(int(m.group(1)))
        ok, _ = cap.read()
        cap.release()
        if ok:
            found.append(int(m.group(1)))
    return found


def grab_live(idx, n=6):
    """返回 (归一化帧列表, 实际分辨率 (w,h))。"""
    cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    frames, size = [], None
    for _ in range(30):  # 预热自动曝光
        ok, f = cap.read()
        if ok and size is None:
            size = (f.shape[1], f.shape[0])
    for _ in range(n):
        ok, f = cap.read()
        if ok:
            frames.append(norm_frame(f))
    cap.release()
    return frames, size


def mean_corr(live_frames, train_frames, flip=False):
    pairs = ((cv2.flip(a, 1) if flip else a, b) for a in live_frames for b in train_frames)
    return float(np.mean([np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in pairs]))


def collected_sizes():
    """从 info.json 读采集时两视角的 (宽,高)。"""
    with open(INFO_JSON) as f:
        info = json.load(f)
    out = {}
    for key in ("observation.images.front", "observation.images.third_person"):
        h, w = info["features"][key]["shape"][:2]
        out[key.split(".")[-1]] = (w, h)
    return out


def main():
    train = {k: grab_video(v) for k, v in TRAIN_VIEWS.items()}
    sizes = collected_sizes()

    cam_ids = discover_cameras()
    if not cam_ids:
        print("没有发现可用的采集相机，退出")
        return
    live, res_ok = {}, {}
    for i in cam_ids:
        frames, size = grab_live(i)
        if not frames:
            print(f"/dev/video{i} 打开了但读不到帧，跳过")
            continue
        live[f"video{i}"] = frames
        res_ok[f"video{i}"] = size
        print(f"/dev/video{i}: 实际输出 {size[0]}x{size[1]}")
    names = list(train)

    print(f"\n{'':22s}" + "".join(f"{k:>22s}" for k in names))
    corr = {lk: [mean_corr(lf, train[k]) for k in names] for lk, lf in live.items()}
    for lk, row in corr.items():
        print(f"{lk:22s}" + "".join(f"{v:>22.3f}" for v in row))

    print("\n镜像检测（+值 = 水平翻转后更接近训练 → 方向反 180°）:")
    mirror = {
        lk: [mean_corr(lf, train[k], flip=True) - corr[lk][j] for j, k in enumerate(names)]
        for lk, lf in live.items()
    }
    for lk, row in mirror.items():
        print(f"{lk:22s}" + "".join(f"{v:>+22.3f}" for v in row))

    # ---- 判定 + 生成映射 ----
    best = {k: max(live, key=lambda c: corr[c][j]) for j, k in enumerate(names)}
    print("\n判定:")
    all_ok = True

    j = names.index("front(全景)")
    cam_f = best["front(全景)"]
    score = corr[cam_f][j]
    flag = "✅" if score > THRESHOLD else "❌ 全景行低分，机位/视角不对"
    if score <= THRESHOLD:
        all_ok = False
    line = f"  front(全景) ← {cam_f}  corr={score:.3f}  {flag}"
    if mirror[cam_f][j] > MIRROR_GAP:
        all_ok = False
        line += f"  ⚠️ 画面左右镜像(+{mirror[cam_f][j]:.2f})，相机在桌子对面，挪回采集侧"
    print(line)

    j = names.index("third_person(腕部)")
    cam_t = best["third_person(腕部)"]
    score = corr[cam_t][j]
    if cam_t == cam_f:
        all_ok = False
        print(f"  third_person(腕部) ← {cam_t}  ❌ 全景和腕部被同一台相机占住，另一台没接上/没出图")
    elif score > THRESHOLD:
        print(f"  third_person(腕部) ← {cam_t}  corr={score:.3f}  ✅")
    else:
        print(f"  third_person(腕部) ← {cam_t}  corr={score:.3f}  ⚠️ 分派正确但分数低——多为臂在待机位的姿态伪差，摆到积木上方工作姿态复测更准")

    # ---- 分辨率核对 ----
    print("\n分辨率核对（vs 采集 info.json）:")
    mapping = {"front": cam_f, "third_person": cam_t}
    for feat in ("front", "third_person"):
        cam = mapping[feat]
        want, got = sizes[feat], res_ok[cam]
        ok = want == got
        if not ok:
            all_ok = False
        print(f"  {feat} ← {cam}: 采集 {want[0]}x{want[1]} / 现在 {got[0]}x{got[1]}  {'✅' if ok else '❌ 不一致'}")

    if all_ok:
        idx_f = mapping["front"].replace("video", "")
        idx_t = mapping["third_person"].replace("video", "")
        cam_str = (
            "{ front: {type: opencv, index_or_path: " + idx_f
            + f", width: {W}, height: {H}, fps: {FPS}" + "}, "
            "third_person: {type: opencv, index_or_path: " + idx_t
            + f", width: {W}, height: {H}, fps: {FPS}" + "}}"
        )
        print('\n✅ 检查通过。rollout 相机映射（直接粘贴）:\n--robot.cameras="' + cam_str + '"')
    else:
        print("\n❌ 检查未通过：按上面 ⚠️/❌ 提示调整后再跑一次（对照 /tmp/camera_mapping_compare.jpg）")


if __name__ == "__main__":
    main()
