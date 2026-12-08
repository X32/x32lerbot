#!/usr/bin/env python
"""双摄像头实时查看器 — 验证机位对应关系。

用途：分辨 /dev/video0 和 /dev/video2 哪台是全景(front)、哪台是近景(third_person)。
方法：开两个窗口实时显示，在任一相机前挥手/挡住，看画面对应关系。

用法:
    PYTHONPATH= uv run --no-sync python myscript/view_cameras.py
    # 换设备号: PYTHONPATH= uv run --no-sync python myscript/view_cameras.py 0 4

按键: q 或 Esc 退出；s 保存当前帧快照到 /tmp/cam_snapshot_*.jpg
"""

import subprocess
import sys
import time

import cv2

IDX_A = int(sys.argv[1]) if len(sys.argv) > 1 else 0
IDX_B = int(sys.argv[2]) if len(sys.argv) > 2 else 2
W, H, FPS = 640, 480, 30


def device_info(idx: int) -> str:
    """读 v4l2 设备卡片名，帮助辨认物理相机。"""
    try:
        out = subprocess.run(
            ["v4l2-ctl", "-d", f"/dev/video{idx}", "--info"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        for line in out.splitlines():
            if "Card type" in line:
                return line.split(":", 1)[1].strip()
    except Exception as e:
        return f"(v4l2-ctl 失败: {e})"
    return "(未知)"


def open_cam(idx: int):
    cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    ok, frame = cap.read()
    if not ok:
        print(f"⚠️ /dev/video{idx} 打开失败或读不到帧")
        return None
    return cap


def main():
    print(f"video{IDX_A}: {device_info(IDX_A)}")
    print(f"video{IDX_B}: {device_info(IDX_B)}")
    print("─" * 50)
    print("在任一相机前挥挥手，看画面出现在哪个窗口 → 即知机位对应")
    print("按键: q/Esc 退出 | s 保存两路快照到 /tmp/\n")

    caps = {i: open_cam(i) for i in (IDX_A, IDX_B)}
    if any(c is None for c in caps.values()):
        print("有相机打不开，退出"); return

    t0, n = time.time(), 0
    while True:
        frames = {}
        for i, cap in caps.items():
            ok, f = cap.read()
            if not ok:
                print(f"⚠️ video{i} 读帧失败，退出"); return
            frames[i] = f
            # 叠加标签
            tag = f"video{i}  {device_info(i)}  {time.strftime('%H:%M:%S')}"
            cv2.putText(f, tag, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(f"video{i}", f)

        n += 1
        if n % 90 == 0:  # 每 ~3s 报一次实测帧率
            fps = n / (time.time() - t0)
            print(f"实测 {fps:.1f} fps")

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            ts = time.strftime("%H%M%S")
            for i, f in frames.items():
                p = f"/tmp/cam_snapshot_video{i}_{ts}.jpg"
                cv2.imwrite(p, f); print(f"已保存 {p}")

    for cap in caps.values():
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
