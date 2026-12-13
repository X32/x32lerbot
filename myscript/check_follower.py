#!/usr/bin/env python
"""从臂（SO-101 follower）健康体检：设备→连接→静态噪声→逐关节→执行器微动。

用法:
  PYTHONPATH= uv run --no-sync python myscript/check_follower.py          # 全套（含手动环节）
  PYTHONPATH= uv run --no-sync python myscript/check_follower.py --quick  # 只跑自动部分(设备/连接/静态)
退出码: 0 全过 / 1 有 FAIL（可被采集脚本当 preflight 用）

判读标准:
  静态   每关节 2s 噪声 std < 1.5°（跳变大=编码器/线材问题）
  逐关节 引导活动 3s，目标通道 std > 3° 且 > 其他通道 2 倍 = 响应正常
  微动   下发夹爪开合指令，观测 0.5s 内跟上(残差<10) = 舵机有力
"""
import argparse
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="跳过手动逐关节和执行器微动")
ap.add_argument("--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CBC431912-if00")
args = ap.parse_args()

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CN = {"shoulder_pan": "底座旋转(pan)", "shoulder_lift": "大臂升降(lift)",
      "elbow_flex": "肘部弯曲(elbow)", "wrist_flex": "腕部俯仰(wrist)",
      "wrist_roll": "腕部旋转(roll)", "gripper": "夹爪(gripper)"}

results = {}   # step → (bool, 详情)


def step(name, ok, detail):
    results[name] = (ok, detail)
    print(f"  {'✅' if ok else '❌'} {name}: {detail}")


# ═══ 步骤0: 设备层 ═══
print("═ [0/4] 设备层检查 ═")
byid = args.port
if os.path.exists(byid):
    target = os.path.realpath(byid)
    step("设备节点", True, f"{byid} → {target}")
else:
    step("设备节点", False, f"{byid} 不存在！ls /dev/serial/by-id/ 看实际序号；重插拔 USB")
    print("\n结论: ❌ 不通过（设备都没认出来，后面免谈）")
    sys.exit(1)

# ═══ 步骤1: 连接 ═══
print("\n═ [1/4] 连接与标定 ═")
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SO101Follower

t0 = time.time()
try:
    robot = SO101Follower(SO101FollowerConfig(port=byid, id="zihao_follower_arm"))
    robot.connect()
except Exception as e:  # noqa: BLE001
    step("连接", False, f"{type(e).__name__}: {e}")
    print("\n结论: ❌ 不通过（反复超时查 12V 电源和 USB 线；偶发超时重跑本脚本）")
    sys.exit(1)
cal = robot.is_calibrated
step("连接", True, f"握手成功 ({time.time() - t0:.1f}s)  标定: {'✓ 已标定' if cal else '✗ 未标定!'}")
if not cal:
    print("  ⚠️ 未标定——先跑一次采集脚本让它自动标定，或手动 robot.calibrate()")

def sample(seconds, hz=50):
    """采样所有关节，返回 {motor: np.array}"""
    buf = {m: [] for m in MOTORS}
    n = int(seconds * hz)
    errs = 0
    for _ in range(n):
        try:
            obs = robot.get_observation()
            for m in MOTORS:
                buf[m].append(obs[f"{m}.pos"])
        except Exception:  # noqa: BLE001
            errs += 1
        time.sleep(1 / hz)
    return {m: np.array(v) for m, v in buf.items()}, errs

# ═══ 步骤2: 静态噪声 ═══
print("\n═ [2/4] 静态噪声（2秒，手放开从臂别碰）═")
data, errs = sample(2.0)
step("采样通信", errs <= 2, f"{100 - errs * 2}% 帧正常（{errs} 次读数错误）")
line = []
for m in MOTORS:
    std = float(data[m].std())
    line.append(f"{m}={data[m].mean():7.1f}±{std:.2f}")
bad_noise = [m for m in MOTORS if float(data[m].std()) > 1.5]
step("静态噪声", not bad_noise, "  ".join(line) + (f"  ⚠️ 跳变大: {bad_noise}" if bad_noise else ""))
print(f"  当前姿态: pan={data['shoulder_pan'].mean():.1f} lift={data['shoulder_lift'].mean():.1f}"
      f" elbow={data['elbow_flex'].mean():.1f} grip={data['gripper'].mean():.1f}")

if args.quick:
    robot.disconnect()
    ok = all(v[0] for v in results.values())
    print(f"\n结论: {'✅ 快速体检通过（--quick 未测逐关节/执行器）' if ok else '❌ 有 FAIL 项'}")
    sys.exit(0 if ok else 1)

# ═══ 步骤3: 逐关节引导 ═══
print("\n═ [3/4] 逐关节引导（每个关节轮到你动手 3 秒）═")
GUIDE = {
    "shoulder_pan": "左右旋转整个小臂",
    "shoulder_lift": "上下抬大臂",
    "elbow_flex": "弯曲/伸直肘部",
    "wrist_flex": "上下俯仰腕部",
    "wrist_roll": "旋转腕部(夹爪自转)",
    "gripper": "反复开合夹爪两三次",
}
for m in MOTORS:
    input(f"  [{m} {CN[m]}] 请 {GUIDE[m]}，保持其他不动，回车后开始 3 秒采样...")
    d, e = sample(3.0)
    tgt_std = float(d[m].std())
    other_max = max(float(d[x].std()) for x in MOTORS if x != m)
    ok = tgt_std > 3.0 and tgt_std > 2 * other_max
    note = f"{CN[m]} 响应 {tgt_std:.1f}° (其他通道最大 {other_max:.1f}°)"
    if e > 3:
        ok, note = False, note + f"  ⚠️ {e} 次读数错误"
    step(m, ok, note)

# ═══ 步骤4: 执行器微动（夹爪开合）═══
print("\n═ [4/4] 执行器微动（下发指令看舵机是否真动）═")
go = input("  夹爪将自动开合一次（约2秒）。确认夹爪区域无遮挡无手指，回车继续 / 输入 n 跳过: ")
if go.strip().lower() == "n":
    step("执行器微动", True, "(跳过)")
else:
    obs = robot.get_observation()
    hold = {f"{m}.pos": float(obs[f"{m}.pos"]) for m in MOTORS}
    grip0 = hold["gripper.pos"]
    grip1 = float(np.clip(grip0 + 20, 3, 55))
    track_ok, resid = True, None
    for tgt in (grip1, grip0):  # 开→合回原位
        for _ in range(8):
            act = dict(hold)
            act["gripper.pos"] = tgt
            robot.send_action(act)
            time.sleep(0.06)
        time.sleep(0.5)
        obs2 = robot.get_observation()
        resid = abs(float(obs2["gripper.pos"]) - tgt)
        if resid > 10:
            track_ok = False
    step("执行器微动", track_ok, f"夹爪指令跟踪残差 {resid:.1f} (<10 为有力；大残差=舵机堵转/没力)")

robot.disconnect()

# ═══ 总结 ═══
print("\n═══ 体检总结 ═══")
fails = []
for name, (ok, detail) in results.items():
    print(f"  {'✅' if ok else '❌'} {name}: {detail}")
    if not ok:
        fails.append(name)
print(f"\n结论: {'✅ 从臂健康，可以采集/rollout' if not fails else f'❌ FAIL 项: {fails}'}")
sys.exit(0 if not fails else 1)
