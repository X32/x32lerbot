#!/usr/bin/env python
"""实时显示从臂关节读数——摆起始位形（P1/P2/P3/右偏）时照数字摆。

用法: PYTHONPATH= uv run --no-sync python myscript/show_pose.py
用手把从臂掰到目标位形，读数稳定后 Ctrl-C 退出，然后开录。

目标参考（collect 目标位形）:
  P1 标准  lift≈-98   pan≈0      （平时那个前倾位）
  P2 抬高  lift≈-85   pan≈-15
  P3 压低  lift≈-110  pan≈0      ← 目前还一条没有
  右偏     lift≈-98   pan≈+12    ← 目前还一条没有
"""
import time

from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.robots.so_follower.so_follower import SO101Follower

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CBC431912-if00"

cfg = SO101FollowerConfig(port=PORT, id="zihao_follower_arm")
robot = SO101Follower(cfg)
robot.connect()

print("实时读数（Ctrl-C 退出）｜目标: P3→lift≈-110  右偏→pan≈+12  抬高→lift≈-85")
try:
    while True:
        obs = robot.get_observation()
        pan = obs["shoulder_pan.pos"]
        lift = obs["shoulder_lift.pos"]
        grip = obs["gripper.pos"]
        print(
            f"\rpan={pan:7.1f}  lift={lift:7.1f}  grip={grip:5.1f}   ",
            end="", flush=True,
        )
        time.sleep(0.15)
except KeyboardInterrupt:
    print("\n退出")
finally:
    robot.disconnect()
