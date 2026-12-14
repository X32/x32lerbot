#!/usr/bin/env python
"""混合抓放：脚本视觉伺服到积木上方 → ACT 接管抓取搬运入盒 → 全程录制 v4 数据。

架构（每集）:
  ① 绿块检测（前摄 HSV）
  ② 开爪 → 原地抬升 → 高位平移 → 垂降悬停位（30Hz 插值，录制）
  ③ 精伺服：像素级横向闭环（悬停回归 + 阻尼最小二乘，≤3°/轮 @10Hz，下探护栏+扰动熔断，录制）
  ③b 脚本下压：至演示抓取位 --desc-frac 深度（途中逐帧盯积木，录制）
  ③c 深度微调：抓取位回归横向闭环（≤1.5°/轮，遮挡在位即接受，录制）
  ④ ACT 接管：闭合+搬运+入盒（policy.reset() 后 30Hz select_action ≤40s，逐拍限位，录制）
  ⑤ 自动判卷：入盒才存盘（v4 只收成功演示），三段式回起点 → 下一集
键盘: → 提前结束存集 | ← 作废本集 | Esc 收工（与 lerobot-record 一致）

用法:
  挖掘预抓取表（离线一次性）:
    PYTHONPATH= uv run --no-sync python myscript/hybrid_pick.py --mine-only
  干跑（只连相机不连臂）:
    PYTHONPATH= uv run --no-sync python myscript/hybrid_pick.py --dry-run
  单集有人盯场:
    PYTHONPATH= uv run --no-sync python myscript/hybrid_pick.py --episodes 1
  批量 10 集 + 收工判卷:
    PYTHONPATH= uv run --no-sync python myscript/hybrid_pick.py --episodes 10
"""
import argparse
import contextlib
import sys
import time

import numpy as np

sys.path.insert(0, "myscript")
import hybrid_common as hc  # noqa: E402

TASK = "拿起桌上的积木放进盒子"
CKPT = "outputs/train/act_task1v3_s67_seed1000/checkpoints/030000/pretrained_model"
DATASET_REPO = "zihao/hybrid_task1_v4"
DATASET_ROOT = "/mnt/nvme_data/huggingface_cache/lerobot/zihao/hybrid_task1_v4"
PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CBC431912-if00"
BOX = (305, 245, 395, 330)          # 入盒判定区（前摄像素，track_block_green 同款）
SERVO_TOL_PX = 25.0              # 悬停回归噪声底 ~20px（CV中位），15px 永远够不着
SERVO_PLATEAU_PX = 40.0          # 残差低于此且连续3轮无改善(≥2px) = 到噪声底，接受
SERVO_LOST_LIMIT = 5
SERVO_MAX_STEP_DEG = 3.0
# ── 防碰倒三保险（积木 4cm 立方，倒了检测/抓取全废）──
RAISE_M = 0.04               # 粗移/回起点的过渡点比悬停位抬升量
SERVO_MAX_DROP_M = 0.001     # 伺服单轮允许的最大下探（悬停高度应基本不变，超了缩步）
SERVO_DROP_ABORT_M = 0.015   # 伺服累计下探超此值→弃集（悬停塌陷，继续会推积木）
SERVO_DISTURB_PX = 15.0      # 伺服中积木位移超此值→已被夹爪碰到，立即弃集
POLICY_TIME_S = 40.0
FPS = 30
GRIP_DONE_OPEN = 30.0               # 夹爪 >30 视为张开（入盒完成判据之一）

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=10)
ap.add_argument("--dry-run", action="store_true", help="只连相机验证检测与计划，不连臂")
ap.add_argument("--mine-only", action="store_true", help="离线挖掘预抓取表后退出")
ap.add_argument("--k", type=int, default=1, help="预抓取 k 近邻数（默认1，混合关节会因FK非线性漂移）")
ap.add_argument("--servo-iters", type=int, default=30)
ap.add_argument("--desc-frac", type=float, default=0.95,
                help="脚本下压深度 = 演示抓取位的比例（ACT 只剩闭合+搬运+入盒）")
ap.add_argument("--repo", default=DATASET_REPO)
ap.add_argument("--root", default=DATASET_ROOT)
args = ap.parse_args()


def make_features():
    names = [f"{m}.pos" for m in hc.MOTORS]
    return {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
        "action": {"dtype": "float32", "shape": (6,), "names": names},
        "observation.images.front": {"dtype": "video", "shape": (480, 640, 3),
                                     "names": ["height", "width", "channels"]},
        "observation.images.third_person": {"dtype": "video", "shape": (480, 640, 3),
                                            "names": ["height", "width", "channels"]},
    }


def obs_state6(obs):
    return np.array([obs[f"{m}.pos"] for m in hc.MOTORS])


def clamp6(q, lo, hi):
    return np.clip(np.asarray(q, float), lo, hi)


def as_action(q6):
    return {f"{m}.pos": float(v) for m, v in zip(hc.MOTORS, q6)}


def record_frame(dataset, obs, sent6):
    dataset.add_frame({
        "observation.state": obs_state6(obs).astype(np.float32),
        "action": np.asarray(sent6, float).astype(np.float32),
        "observation.images.front": obs["front"],
        "observation.images.third_person": obs["third_person"],
        "task": TASK,
    })


def smooth_move_recorded(robot, dataset, cur6, tgt6, lo, hi, duration_s=1.5):
    """粗移动：30Hz 线性插值，每拍 send+obs+record。"""
    n = int(duration_s * FPS)
    for i in range(1, n + 1):
        t0 = time.perf_counter()
        q = clamp6(cur6 + (tgt6 - cur6) * i / n, lo, hi)
        sent = robot.send_action(as_action(q))
        obs = robot.get_observation()
        record_frame(dataset, obs, np.array(list(sent.values())))
        time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))


def smooth_move(robot, cur6, tgt6, lo, hi, duration_s=1.5):
    """不录制的回起点移动。"""
    n = int(duration_s * FPS)
    for i in range(1, n + 1):
        q = clamp6(cur6 + (tgt6 - cur6) * i / n, lo, hi)
        robot.send_action(as_action(q))
        time.sleep(1 / FPS)


def safe_return(robot, cur_q6, start_q6, lo, hi):
    """回起点三段走：原地抬升 → 高位平移 → 落回起点，全程不低空横扫桌面。"""
    lift_cur = np.concatenate([hc.raised_hover_variant(cur_q6[:5], lo, hi, RAISE_M),
                               [cur_q6[5]]])
    lift_start = np.concatenate([hc.raised_hover_variant(start_q6[:5], lo, hi, RAISE_M),
                                 [35.0]])
    smooth_move(robot, cur_q6, lift_cur, lo, hi, duration_s=0.6)
    smooth_move(robot, lift_cur, lift_start, lo, hi, duration_s=1.2)
    smooth_move(robot, lift_start, start_q6, lo, hi, duration_s=0.8)


def press_down_recorded(robot, dataset, start_q6, tgt_q6, lo, hi, block_start,
                        duration_s=1.8):
    """脚本下压（录制）：每帧盯积木，可见且位移>15px = 指尖碰到它 → 立即停（返回 None）。"""
    n = int(duration_s * FPS)
    start_q6 = np.asarray(start_q6, float)
    tgt_q6 = np.asarray(tgt_q6, float)
    last_q = start_q6
    for i in range(1, n + 1):
        t0 = time.perf_counter()
        q = clamp6(start_q6 + (tgt_q6 - start_q6) * i / n, lo, hi)
        sent = robot.send_action(as_action(q))
        obs = robot.get_observation()
        record_frame(dataset, obs, np.array(list(sent.values())))
        c, _ = hc.green_centroid_rgb(obs["front"])
        if c is not None and np.linalg.norm(np.array(c) - block_start) > SERVO_DISTURB_PX:
            print(f"    [下压 {i}/{n}] ❌ 积木位移 >{SERVO_DISTURB_PX:.0f}px——指尖碰到它，停止下压")
            return None
        last_q = q
        time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))
    return last_q


def detect_block(obs):
    c, n = hc.green_centroid_rgb(obs["front"])
    return c


def block_in_box_done(obs):
    c, _ = hc.green_centroid_rgb(obs["front"])
    return (c is not None and BOX[0] < c[0] < BOX[2] and BOX[1] < c[1] < BOX[3]
            and obs["gripper.pos"] > GRIP_DONE_OPEN)


def depth_servo(robot, dataset, grasp_proj, lo, hi, events, block_start):
    """抓取深度横向微调：用抓取位回归（非悬停回归——深度处它是外推）闭环。

    ≤1.5°/轮 @10Hz、单轮下探 >0.5mm 缩步、累计 >0.8cm 弃集、积木位移 >15px 弃集。
    遮挡（夹爪挡块）时若回归预测仍在位（≤30px）视为已套住，接受。
    """
    MAXIT, MAX_STEP, TOL, PLATEAU = 12, 1.5, SERVO_TOL_PX, SERVO_PLATEAU_PX
    lost, z0, hist = 0, None, []
    err_norm = float("nan")
    for it in range(MAXIT):
        if events["exit_early"] or events["stop_recording"]:
            return None
        t0 = time.perf_counter()
        obs = robot.get_observation()
        q = obs_state6(obs)
        if z0 is None:
            z0 = hc.fk_tip(q[:5])[2]
        block = detect_block(obs)
        if block is None:
            pred_err = float(np.linalg.norm(grasp_proj(q[:5]) - block_start))
            if pred_err <= 30.0:
                print(f"    [微调 {it}] 遮挡但在位（预测偏差 {pred_err:.0f}px）→ 接受")
                return q
            lost += 1
            print(f"    [微调 {it}] 丢失 {lost}/3（预测偏差 {pred_err:.0f}px）")
            if lost >= 3:
                return None
            time.sleep(0.1)
            continue
        lost = 0
        disturb = float(np.linalg.norm(np.array(block) - block_start))
        if disturb > SERVO_DISTURB_PX:
            print(f"    [微调 {it}] ❌ 积木位移 {disturb:.0f}px——碰到它了，弃集")
            return None
        err = grasp_proj(q[:5]) - np.array(block)
        err_norm = float(np.linalg.norm(err))
        if err_norm <= TOL:
            print(f"    [微调 {it}] ✅ 收敛 残差 {err_norm:.0f}px")
            return q
        hist.append(err_norm)
        if len(hist) >= 4 and err_norm < PLATEAU and max(hist[-4:]) - min(hist[-4:]) < 2.0:
            print(f"    [微调 {it}] ✅ 噪声底到达（残差 {err_norm:.0f}px）")
            return q
        J = np.zeros((2, 5))
        for j in range(5):
            qp, qm = q[:5].copy(), q[:5].copy()
            qp[j] += 2.0
            qm[j] -= 2.0
            J[:, j] = (grasp_proj(qp) - grasp_proj(qm)) / 4.0
        lam = (0.15 * err_norm) ** 2 + 1.0
        dq = np.linalg.solve(J.T @ J + lam * np.eye(5), J.T @ (-err))
        dq = np.clip(dq, -MAX_STEP, MAX_STEP)
        q_cmd = clamp6(np.concatenate([q[:5] + dq, [q[5]]]), lo, hi)
        z_cur, z_cmd = hc.fk_tip(q[:5])[2], hc.fk_tip(q_cmd[:5])[2]
        if z_cur - z_cmd > 0.0005:
            dq *= 0.0005 / (z_cur - z_cmd)
            q_cmd = clamp6(np.concatenate([q[:5] + dq, [q[5]]]), lo, hi)
            z_cmd = hc.fk_tip(q_cmd[:5])[2]
        if z0 - z_cmd > 0.008:
            print(f"    [微调 {it}] ❌ 累计下探 {(z0 - z_cmd) * 100:.1f}cm 超限，弃集")
            return None
        sent = robot.send_action(as_action(q_cmd))
        record_frame(dataset, obs, np.array(list(sent.values())))
        print(f"    [微调 {it}] 残差 {err_norm:5.0f}px → 步进 {np.round(dq, 1)}")
        time.sleep(max(0.0, 0.1 - (time.perf_counter() - t0)))
    print(f"    [微调] ❌ 未收敛（残差 {err_norm:.0f}px）")
    return None


def pixel_servo(robot, dataset, hover_proj, lo, hi, events, block_start):
    """精伺服：可见时回归误差 ≤15px 收敛；不可见且回归判定在位 → 遮挡到达。

    悬停遮挡是物理常态（演示数据 6/10 悬停帧前摄丢块）——夹爪正上方挡住积木
    恰恰说明到位了。判定：丢失时用悬停回归反推当前臂对应的积木位，离开局
    实测位置 ≤ ARRIVED_OCC_PX 即认为在位，交 ACT 终段接近。
    """
    ARRIVED_OCC_PX = 45.0
    lost = 0
    err_norm = float("nan")
    z0 = None            # 伺服起点指尖高度（防下探基准）
    hist = []
    for it in range(args.servo_iters):
        if events["exit_early"] or events["stop_recording"]:
            return None
        t0 = time.perf_counter()
        obs = robot.get_observation()
        q = obs_state6(obs)
        if z0 is None:
            z0 = hc.fk_tip(q[:5])[2]
        block = detect_block(obs)
        if block is None:
            pred_err = float(np.linalg.norm(hover_proj(q[:5]) - block_start))
            if pred_err <= ARRIVED_OCC_PX:
                print(f"    [伺服 {it}] ✅ 遮挡到达（回归预测偏差 {pred_err:.0f}px ≤ {ARRIVED_OCC_PX:.0f}）")
                return q
            lost += 1
            print(f"    [伺服 {it}] 积木丢失 {lost}/{SERVO_LOST_LIMIT}（回归预测偏差 {pred_err:.0f}px）")
            if lost >= SERVO_LOST_LIMIT:
                return None
            time.sleep(0.1)
            continue
        lost = 0
        disturb = float(np.linalg.norm(np.array(block) - block_start))
        if disturb > SERVO_DISTURB_PX:
            print(f"    [伺服 {it}] ❌ 积木被扰动（位移 {disturb:.0f}px > {SERVO_DISTURB_PX:.0f}）"
                  f"——夹爪碰到它了，弃集")
            return None
        err = hover_proj(q[:5]) - np.array(block)
        err_norm = float(np.linalg.norm(err))
        if err_norm <= SERVO_TOL_PX:
            print(f"    [伺服 {it}] ✅ 收敛 残差 {err_norm:.0f}px")
            return q
        hist.append(err_norm)
        if len(hist) >= 4 and err_norm < SERVO_PLATEAU_PX \
                and max(hist[-4:]) - min(hist[-4:]) < 2.0:
            print(f"    [伺服 {it}] ✅ 噪声底到达（残差 {err_norm:.0f}px，近4轮无改善）")
            return q
        J = np.zeros((2, 5))
        for j in range(5):
            qp, qm = q[:5].copy(), q[:5].copy()
            qp[j] += 2.0
            qm[j] -= 2.0
            J[:, j] = (hover_proj(qp) - hover_proj(qm)) / 4.0
        lam = (0.15 * err_norm) ** 2 + 1.0
        dq = np.linalg.solve(J.T @ J + lam * np.eye(5), J.T @ (-err))
        dq = np.clip(dq, -SERVO_MAX_STEP_DEG, SERVO_MAX_STEP_DEG)
        q_cmd = clamp6(np.concatenate([q[:5] + dq, [q[5]]]), lo, hi)
        # 下探护栏：伺服只做横向修正，单轮下探超 1mm 缩步；累计超 1.5cm = 悬停塌陷，弃集
        z_cur, z_cmd = hc.fk_tip(q[:5])[2], hc.fk_tip(q_cmd[:5])[2]
        if z_cur - z_cmd > SERVO_MAX_DROP_M:
            dq *= SERVO_MAX_DROP_M / (z_cur - z_cmd)
            q_cmd = clamp6(np.concatenate([q[:5] + dq, [q[5]]]), lo, hi)
            z_cmd = hc.fk_tip(q_cmd[:5])[2]
        if z0 - z_cmd > SERVO_DROP_ABORT_M:
            print(f"    [伺服 {it}] ❌ 指尖累计下探 {(z0 - z_cmd) * 100:.1f}cm——悬停塌陷，弃集")
            return None
        sent = robot.send_action(as_action(q_cmd))
        record_frame(dataset, obs, np.array(list(sent.values())))
        print(f"    [伺服 {it}] 残差 {err_norm:5.0f}px → 步进 {np.round(dq, 1)}")
        time.sleep(max(0.0, 0.1 - (time.perf_counter() - t0)))
    print(f"    [伺服] ❌ 未收敛（残差 {err_norm:.0f}px）")
    return None


def policy_phase(robot, dataset, policy_pkg, lo, hi, events):
    """ACT 接管：30Hz 循环 ≤40s，逐拍限位。"""
    import torch
    from lerobot.policies.utils import prepare_observation_for_inference
    policy, pre, post, device = policy_pkg
    policy.reset()
    t_start = time.perf_counter()
    n_ticks = 0
    while time.perf_counter() - t_start < POLICY_TIME_S:
        if events["stop_recording"]:
            break
        t0 = time.perf_counter()
        obs = robot.get_observation()
        if events["exit_early"]:
            events["exit_early"] = False
            break
        obs_in = {
            "observation.images.front": obs["front"],
            "observation.images.third_person": obs["third_person"],
            "observation.state": obs_state6(obs).astype(np.float32),
        }
        with torch.inference_mode():
            batch = prepare_observation_for_inference(obs_in, device, TASK)
            a = post(policy.select_action(pre(batch))).squeeze(0).cpu().numpy()
        a = clamp6(a, lo, hi)
        sent = robot.send_action(as_action(a))
        record_frame(dataset, obs, np.array(list(sent.values())))
        n_ticks += 1
        if n_ticks % 60 == 0:
            print(f"    [策略 {time.perf_counter() - t_start:4.1f}s] "
                  f"grip={obs['gripper.pos']:.0f} pan={obs['shoulder_pan.pos']:.0f}")
        if n_ticks > 30 and block_in_box_done(obs):
            print("    [策略] ✅ 积木入盒且夹爪张开，提前收工")
            break
        time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))
    print(f"    [策略] 结束（{time.perf_counter() - t_start:.1f}s / {n_ticks} 拍）")


def load_policy(ckpt):
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
    from lerobot.policies.factory import make_pre_post_processors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = ACTPolicy.from_pretrained(ckpt).eval().to(device)
    policy.config.n_action_steps = 1                      # 镜像部署旗子
    policy.config.temporal_ensemble_coeff = 0.01
    if not hasattr(policy, "temporal_ensembler"):         # 集成器只在构造期创建，事后改配置需补建
        policy.temporal_ensembler = ACTTemporalEnsembler(
            policy.config.temporal_ensemble_coeff, policy.config.chunk_size)
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=ckpt,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return policy, pre, post, device


def connect_robot():
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
    from lerobot.robots.so_follower.so_follower import SO101Follower
    cams = {
        "front": OpenCVCameraConfig(index_or_path=0, fps=30, width=640, height=480, fourcc="MJPG"),
        "third_person": OpenCVCameraConfig(index_or_path=2, fps=30, width=640, height=480, fourcc="MJPG"),
    }
    robot = SO101Follower(SO101FollowerConfig(port=PORT, id="zihao_follower_arm", cameras=cams))
    robot.connect()
    return robot


def open_or_refuse_dataset():
    import glob
    import os
    import shutil
    import pyarrow.parquet as pq
    from lerobot.datasets import LeRobotDataset
    if os.path.exists(f"{args.root}/meta/info.json"):
        eps_files = sorted(glob.glob(f"{args.root}/meta/episodes/chunk-*/file-*.parquet"))
        n_eps = sum(pq.read_table(f).num_rows for f in eps_files)
        if n_eps > 0:
            print(f"⚠️ {args.root} 已有 {n_eps} 条，续写模式")
            return LeRobotDataset.resume(args.repo, root=args.root)
        print("⚠️ 零 episode 空壳（上次弃集收尾），删除重建")
        shutil.rmtree(args.root)
    if os.path.isdir(args.root):
        print(f"⚠️ 残骨架 {args.root} 存在但无 meta/，删除重建")
        shutil.rmtree(args.root)
    return LeRobotDataset.create(repo_id=args.repo, fps=FPS, features=make_features(),
                                 root=args.root, use_videos=True)


def verdict(obs):
    c, _ = hc.green_centroid_rgb(obs["front"])
    if c is None:
        return "检测不足"
    if BOX[0] < c[0] < BOX[2] and BOX[1] < c[1] < BOX[3]:
        return "✅ 入盒"
    return f"未入盒 ({c[0]:.0f},{c[1]:.0f})"


def main():
    if args.mine_only:
        hc.mine_pregrasp_table()
        return

    table = hc.load_pregrasp_table()
    hover_proj = hc.make_hover_proj(table)
    grasp_proj = hc.make_grasp_proj(table)
    lo, hi = table["joint_lo"], table["joint_hi"]

    if args.dry_run:
        from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
        from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
        cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=0, fps=30, width=640, height=480, fourcc="MJPG"))
        cam.connect()
        print("═══ 干跑：只连前摄，验证检测与预抓取计划（不连臂）═══")
        try:
            for i in range(6):
                img = cam.read()
                c, n = hc.green_centroid_rgb(img)
                if c is None:
                    print(f"  [{i}] 未检出绿块 (n_px={n})")
                    continue
                tgt = hc.nearest_pregrasp(c, table, k=args.k)[0]
                p = hover_proj(tgt[:5])
                print(f"  [{i}] 积木 ({c[0]:.0f},{c[1]:.0f}) → 目标关节 {np.round(tgt, 1)} "
                      f"回归预计积木位 ({p[0]:.0f},{p[1]:.0f}) 偏差 {np.linalg.norm(p - np.array(c)):.0f}px")
        finally:
            cam.disconnect()
        print("干跑结束。偏差 <40px 即粗移动一次到位；更大也会被精伺服闭环补掉。")
        return

    # ═══ 真机 ═══
    print("═══ 混合抓放（脚本伺服 + ACT 执行 + 录制 v4）═══")
    print(f"  模型: {CKPT}")
    print(f"  数据集: {args.repo} → {args.root}")
    print(f"  关节限位 lo={lo.round(0)} hi={hi.round(0)}")
    print(f"  伺服: 容差{SERVO_TOL_PX}px ≤{args.servo_iters}轮 步幅≤{SERVO_MAX_STEP_DEG}° | 策略段≤{POLICY_TIME_S}s")
    print("  键盘: → 提前结束本集 | ← 作废重录 | Esc 收工")
    input("\n⚠️ 确认机械臂工作区内无人手（策略段会闭合夹爪），回车开始首次运动...")

    robot = connect_robot()
    policy_pkg = load_policy(CKPT)
    dataset = open_or_refuse_dataset()
    from lerobot.utils.keyboard_input import init_keyboard_listener
    listener, events = init_keyboard_listener()
    start_q6 = obs_state6(robot.get_observation())
    results = []
    saved = 0
    failed = 0
    ep_passed = False   # 判卷通过才置 True——finally 兜底存盘以此为准（防 Esc/崩溃旁路存毒数据）
    print(f"\n起点位形: {np.round(start_q6, 1)}（每集结束自动回这里）")
    try:
        from lerobot.datasets import VideoEncodingManager
        with VideoEncodingManager(dataset):
            for ep in range(args.episodes):
                if events["stop_recording"]:
                    break
                print(f"\n── 第 {ep + 1}/{args.episodes} 集（把积木摆好，等检测）──")
                ep_passed = False
                block = None
                for _ in range(5):
                    obs = robot.get_observation()
                    block = detect_block(obs)
                    if block is not None:
                        break
                    time.sleep(0.5)
                if block is None:
                    print("  ❌ 5 次未检出绿块——摆正积木后按 n 重试本集 / q 收工")
                    while True:
                        if events["exit_early"]:
                            events["exit_early"] = False
                            break
                        if events["stop_recording"]:
                            break
                        time.sleep(0.1)
                    continue

                tgt, tgt_grasp = hc.nearest_pregrasp(block, table, k=args.k)
                print(f"  积木 ({block[0]:.0f},{block[1]:.0f}) → 预抓取 {np.round(tgt, 1)}")
                print("  ⚠️ 臂开始运动，手移开！")
                # ① 先开夹爪再动臂（张开着走，到位即可抓）
                cur = obs_state6(robot.get_observation())
                robot.send_action(as_action(np.concatenate([cur[:5], [35.0]])))
                for _ in range(15):
                    time.sleep(0.1)
                    cur = obs_state6(robot.get_observation())
                    if cur[5] >= 30.0:
                        break
                print(f"  夹爪已张开（grip={cur[5]:.0f}）")
                # ② 原地抬升 → 高位平移 → 垂降悬停（任何环节不低空横穿积木柱）
                lift_cur = np.concatenate([hc.raised_hover_variant(cur[:5], lo, hi, RAISE_M),
                                           [35.0]])
                lift_tgt = np.concatenate([hc.raised_hover_variant(tgt[:5], lo, hi, RAISE_M),
                                           [35.0]])
                print(f"  安全路径: 原地抬升 → 高位平移 → 垂降悬停 {np.round(lift_tgt, 1)}")
                smooth_move_recorded(robot, dataset, cur, lift_cur, lo, hi, duration_s=0.6)
                smooth_move_recorded(robot, dataset, lift_cur, lift_tgt, lo, hi, duration_s=1.2)
                smooth_move_recorded(robot, dataset, lift_tgt, tgt, lo, hi, duration_s=0.8)
                q_end = pixel_servo(robot, dataset, hover_proj, lo, hi, events,
                                    np.array(block, float))
                if q_end is None:
                    print("  ❌ 伺服失败，弃集回起点")
                    dataset.clear_episode_buffer()
                    safe_return(robot, obs_state6(robot.get_observation()), start_q6, lo, hi)
                    continue
                # ③ 脚本下压到演示抓取深度的 desc_frac（横向伺服修正一阶迁移到抓取位）
                grasp_q = tgt_grasp.copy()
                grasp_q[:5] += q_end[:5] - tgt[:5]
                grasp_q[5] = q_end[5]
                desc_q = clamp6(q_end + (grasp_q - q_end) * args.desc_frac, lo, hi)
                print(f"  ── 脚本下压至抓取深度 {args.desc_frac:.0%}（ACT 只剩闭合+搬运+入盒）──")
                pd_q = press_down_recorded(robot, dataset, q_end, desc_q, lo, hi,
                                           np.array(block, float))
                if pd_q is None:
                    print("  ❌ 下压途中碰到积木，弃集回起点")
                    dataset.clear_episode_buffer()
                    failed += 1
                    safe_return(robot, obs_state6(robot.get_observation()), start_q6, lo, hi)
                    continue
                # ④ 抓取深度横向微调（深度处系统性偏差在这里修，闭合交给 ACT）
                q_grasp = depth_servo(robot, dataset, grasp_proj, lo, hi, events,
                                      np.array(block, float))
                if q_grasp is None:
                    print("  ❌ 深度微调失败，弃集回起点")
                    dataset.clear_episode_buffer()
                    failed += 1
                    safe_return(robot, obs_state6(robot.get_observation()), start_q6, lo, hi)
                    continue
                print("  ── ACT 接管（闭合+搬运+入盒）──")
                policy_phase(robot, dataset, policy_pkg, lo, hi, events)
                if events["rerecord_episode"]:
                    events["rerecord_episode"] = False
                    print("  ← 作废本集，重录")
                    dataset.clear_episode_buffer()
                    failed += 1
                    safe_return(robot, obs_state6(robot.get_observation()), start_q6, lo, hi)
                    continue
                last_obs = robot.get_observation()
                v = verdict(last_obs)
                if "入盒" not in v:
                    # v4 训练数据质量闸：失败集不存（毒数据）
                    print(f"  ❌ 未成功（{v}），弃集不存（v4 只收成功演示）")
                    failed += 1
                    dataset.clear_episode_buffer()
                    safe_return(robot, obs_state6(last_obs), start_q6, lo, hi)
                    continue
                ep_passed = True
                try:
                    dataset.save_episode()
                    saved += 1
                except ValueError:
                    pass
                results.append((saved, v))
                print(f"  集完成: {v}（已存 {saved} 条 / 弃 {failed} 条）")
                safe_return(robot, obs_state6(last_obs), start_q6, lo, hi)
    except KeyboardInterrupt:
        print("\n⚠️ Ctrl-C：保存在途数据并安全退出")
    finally:
        if ep_passed:
            # 只兜"判卷已通过但 save 未落地"的崩溃窗口；未判卷的在途帧按质量闸丢弃
            with contextlib.suppress(Exception):
                dataset.save_episode()
        else:
            print("  [收尾] 在途帧未经判卷，按 v4 质量闸丢弃（只存成功演示）")
        with contextlib.suppress(Exception):
            dataset.finalize()
        with contextlib.suppress(Exception):
            listener.stop()
        with contextlib.suppress(Exception):
            robot.disconnect()

    print(f"\n═══ 收工：存 {saved} 集 / 弃 {failed} 集（只存成功演示）═══")
    for i, v in results:
        print(f"  集{i}: {v}")


if __name__ == "__main__":
    main()
