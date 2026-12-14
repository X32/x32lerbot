#!/usr/bin/env python
"""混合抓放：脚本视觉伺服到积木上方 → ACT 接管抓取搬运入盒 → 全程录制 v4 数据。

架构（每集）:
  ① 绿块检测（前摄 HSV）
  ② 开爪 → 原地抬升 → 高位平移 → 垂降接近位（30Hz 插值，录制）
  ③ 精伺服：像素级横向闭环（悬停回归 + 阻尼最小二乘，≤3°/轮 @10Hz，下探护栏+扰动熔断，录制）
  ③b 抓取机动：开爪下压（接触感知=电机滞后）→ 漏斗闭合（边降边合爪）→
      提离验证（空抓自动恢复 ≤2 次），录制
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
SERVO_MAX_DROP_M = 0.003     # 伺服单轮允许的最大下探（缩步用；1mm 会把折叠姿态的
                             # 纠偏步长掐死——像素纠偏在该姿态天然耦合垂直分量）
SERVO_DROP_ABORT_M = 0.015   # 伺服累计下探超此值→弃集（悬停塌陷，继续会推积木）
SERVO_DISTURB_PX = 15.0      # 伺服中积木位移超此值→已被夹爪碰到，立即弃集
# ── 抓取机动（接触感知 + 漏斗闭合 + 提离验证）──
CONTACT_LAG_DEG = 5.0        # 下发-实测关节差超此值连续2帧=被挡住（无需力传感器）
GRIP_CMD = 8.0               # 漏斗闭合目标：空爪闭到 8；夹住积木会被卡在 6-22（演示稳态）
PRESS_S = 2.4                # 开爪下压+漏斗闭合总时长
CLOSE_FROM = 0.75            # 行程 75% 处开始合爪。伺服站上移后行程 ~2cm，0.6 会让
                             # 手指在积木顶上方就收窄、偏移时把块推离；人类是最后
                             # 几毫米才收（交叉时 grip 才 ~19，站→抓全程开爪）
POLICY_TIME_S = 40.0
FPS = 30
GRIP_DONE_OPEN = 30.0               # 夹爪 >30 视为张开（入盒完成判据之一）

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=10)
ap.add_argument("--dry-run", action="store_true", help="只连相机验证检测与计划，不连臂")
ap.add_argument("--mine-only", action="store_true", help="离线挖掘预抓取表后退出")
ap.add_argument("--k", type=int, default=1, help="预抓取 k 近邻数（默认1，混合关节会因FK非线性漂移）")
ap.add_argument("--servo-iters", type=int, default=30)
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


def contact_lag(sent, obs_q):
    """下发 vs 实测的前 5 关节最大滞后（度）——被积木挡住时舵机跟不上指令。"""
    return float(np.max(np.abs(np.asarray(list(sent.values())[:5], float) - obs_q[:5])))


def lateral_nudge(robot, dataset, proj, lo, hi, events, block_start,
                  iters=10, max_step=1.2, tol=25.0):
    """抓取深度的横向微调（抓取位回归闭环）。返回 (q6|None, block_start)。

    步幅≤1.2°/轮、接触滞后即停、单轮下探>1.5mm 缩步、累计>0.8cm 弃、
    积木位移>15px 弃；可见时刷新积木位（供接触后使用）。
    容差 25px 与平台接受 45px 定在抓取回归噪声底之上（中位20/P90 107，
    问题5教训：容差低于噪声底=物理上够不着）；6 轮无 ≥3px 改善快速失败。
    """
    block_start = np.array(block_start, float)
    lost, z0, hist = 0, None, []
    best_err, best_it = float("inf"), 0
    err_norm = float("nan")
    for it in range(iters):
        if events["exit_early"] or events["stop_recording"]:
            return None, block_start
        t0 = time.perf_counter()
        obs = robot.get_observation()
        q = obs_state6(obs)
        if z0 is None:
            z0 = hc.fk_tip(q[:5])[2]
        c, _ = hc.green_centroid_rgb(obs["front"])
        if c is None:
            lost += 1
            if lost >= 3:
                print(f"    [微调] ❌ 连续遮挡")
                return None, block_start
            time.sleep(0.15)
            continue
        lost = 0
        if np.linalg.norm(np.array(c) - block_start) > SERVO_DISTURB_PX:
            print(f"    [微调 {it}] ❌ 积木位移 >{SERVO_DISTURB_PX:.0f}px，弃集")
            return None, block_start
        block_start = np.array(c, float)
        err = proj(q[:5]) - block_start
        err_norm = float(np.linalg.norm(err))
        if err_norm <= tol:
            print(f"    [微调 {it}] ✅ 残差 {err_norm:.0f}px")
            return q, block_start
        hist.append(err_norm)
        if len(hist) >= 4 and err_norm < 45 and max(hist[-4:]) - min(hist[-4:]) < 2.0:
            print(f"    [微调 {it}] ✅ 噪声底（残差 {err_norm:.0f}px）")
            return q, block_start
        if err_norm < best_err - 3.0:
            best_err, best_it = err_norm, it
        elif it - best_it >= 6:
            print(f"    [微调 {it}] ❌ 卡墙：残差 {err_norm:.0f}px 已 {it - best_it} 轮无改善")
            return None, block_start
        J = np.zeros((2, 5))
        for j in range(5):
            qp, qm = q[:5].copy(), q[:5].copy()
            qp[j] += 2.0
            qm[j] -= 2.0
            J[:, j] = (proj(qp) - proj(qm)) / 4.0
        lam = 2.0   # 常数阻尼（同 pixel_servo，旧式随误差放大阻尼是反向的）
        dq = np.clip(np.linalg.solve(J.T @ J + lam * np.eye(5), J.T @ (-err)),
                     -max_step, max_step)
        q_cmd = clamp6(np.concatenate([q[:5] + dq, [q[5]]]), lo, hi)
        z_cur, z_cmd = hc.fk_tip(q[:5])[2], hc.fk_tip(q_cmd[:5])[2]
        if z_cur - z_cmd > 0.0015:                    # 单轮下探超 1.5mm 缩步（0.5mm
            dq *= 0.0015 / (z_cur - z_cmd)            # 会掐死深度处的横向耦合步）
            q_cmd = clamp6(np.concatenate([q[:5] + dq, [q[5]]]), lo, hi)
        if z0 - hc.fk_tip(q_cmd[:5])[2] > 0.008:      # 累计下探 >0.8cm 弃
            print(f"    [微调 {it}] ❌ 累计下探超限")
            return None, block_start
        sent = robot.send_action(as_action(q_cmd))
        obs2 = robot.get_observation()
        record_frame(dataset, obs2, np.array(list(sent.values())))
        if contact_lag(sent, obs_state6(obs2)) > CONTACT_LAG_DEG:
            print(f"    [微调 {it}] ⚡ 接触（滞后 >{CONTACT_LAG_DEG:.0f}°），停")
            return None, block_start
        time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))
    print(f"    [微调] ❌ 未收敛（残差 {err_norm:.0f}px）")
    return None, block_start


def grasp_manoeuvre(robot, dataset, q_end, grasp_q, lo, hi, events, block_start,
                    proj, station_q=None, station_proj=None):
    """抓取机动：开爪下压（接触感知）→ 漏斗闭合 → 提离验证。成功返回 True。

    - 漏斗闭合 = 下压最后 25% 行程边降边合爪（人类在最后几毫米才收），
      指尖把积木兜进掌心
    - 接触（前段）→ 回撤 35% → 重测积木 → 横向微调 → 续压（预算 1 次/轮）
    - 空抓（提离后积木还在原地）→ 升回伺服站重伺服（站高位可见、不接触，
      已验证收敛快）→ 修正迁移到抓取位 → 重下压（共 ≤3 轮）。深度处横向
      爬行已证不可靠（(197,357) 微调 10 轮卡 46px），弃用。
    """
    block_start = np.array(block_start, float)
    tgt5 = np.asarray(grasp_q[:5], float)
    base_grasp5 = tgt5.copy()       # 抓取位基准（重伺服后重新迁移修正用）

    def step_record(q_cmd):
        sent = robot.send_action(as_action(q_cmd))
        obs = robot.get_observation()
        record_frame(dataset, obs, np.array(list(sent.values())))
        return obs, obs_state6(obs), sent

    def tripwire_dist(obs):
        """积木相对 block_start 的位移（px）；不可见返回 None。"""
        c, _ = hc.green_centroid_rgb(obs["front"])
        return (None if c is None
                else float(np.linalg.norm(np.array(c) - block_start)))

    def remeasure(seconds=0.8):
        for _ in range(int(seconds * FPS)):
            obs = robot.get_observation()
            c, _ = hc.green_centroid_rgb(obs["front"])
            if c is not None:
                return np.array(c, float)
            time.sleep(1 / FPS)
        return None

    def funnel_descend(budget):
        """开爪下压+漏斗闭合。False = 应弃集。

        两种扰动事件，同一恢复路径（回撤 35% → 重测 → 对准 → 续压），
        预算共用（默认 1 次）：
          - 接触：电机滞后 >5° 连续 2 帧（压到积木，位移还小）
          - 轻擦：积木位移 >15px（碰了一下滑走）——恢复而非弃集；
            位移 >40px 疑似碰倒/推飞，直接弃集
        """
        nonlocal block_start
        contacts = 0
        while True:
            cur = obs_state6(robot.get_observation())
            n = max(int(PRESS_S * FPS), 1)
            streak = 0
            reason, brush_d = None, 0.0
            for i in range(1, n + 1):
                if events["exit_early"] or events["stop_recording"]:
                    return False
                t0 = time.perf_counter()
                t = i / n
                q5 = cur[:5] + (tgt5 - cur[:5]) * t
                grip = (35.0 if t < CLOSE_FROM else
                        35.0 + (GRIP_CMD - 35.0) * (t - CLOSE_FROM) / (1 - CLOSE_FROM))
                q = clamp6(np.concatenate([q5, [grip]]), lo, hi)
                obs, oq, sent = step_record(q)
                d = tripwire_dist(obs)
                if d is not None and d > 40.0:
                    print(f"    [下压] ❌ 积木位移 {d:.0f}px——疑似碰倒/推飞，弃集")
                    return False
                if d is not None and d > SERVO_DISTURB_PX:
                    reason, brush_d = "brush", d
                    break
                if t < CLOSE_FROM:
                    streak = streak + 1 if contact_lag(sent, oq) > CONTACT_LAG_DEG else 0
                    if streak >= 2:
                        reason = "contact"
                        break
                time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))
            if reason is None:
                return True
            contacts += 1
            if contacts > budget:
                print(f"    [下压] ❌ 扰动恢复预算用尽（{contacts - 1} 次恢复后仍扰动），弃集")
                return False
            if reason == "contact":
                print(f"    [下压] ⚡ 接触（滞后 >{CONTACT_LAG_DEG:.0f}°）→ 回撤重测")
            else:
                print(f"    [下压] ⚡ 轻擦积木（位移 {brush_d:.0f}px）→ 回撤重测再对准")
            old_bs = block_start.copy()
            oq = obs_state6(robot.get_observation())
            back = clamp6(oq + (cur - oq) * 0.35, lo, hi)
            smooth_move_recorded(robot, dataset, oq, back, lo, hi, duration_s=0.5)
            time.sleep(0.3)
            nb = remeasure()
            if nb is None:
                print("    [下压] ❌ 回撤后看不见积木，弃集")
                return False
            block_start = nb
            dpx = nb - old_bs
            if float(np.linalg.norm(dpx)) > 2.0:
                # 积木被推动：下压目标随积木平移（抓取回归雅可比一阶迁移），
                # 否则续压仍收敛到旧位 = 对空气下压（预存 bug，接触场景因
                # 积木没动而侥幸无害）
                Jg = np.zeros((2, 5))
                for j in range(5):
                    qp, qm = tgt5.copy(), tgt5.copy()
                    qp[j] += 2.0
                    qm[j] -= 2.0
                    Jg[:, j] = (proj(qp) - proj(qm)) / 4.0
                dq_t = np.linalg.solve(Jg.T @ Jg + 2.0 * np.eye(5), Jg.T @ dpx)
                tgt5[:] = np.clip(tgt5 + dq_t, lo[:5], hi[:5])
                print(f"    [下压]   下压目标随积木平移 {float(np.linalg.norm(dpx)):.0f}px")
            qn, block_start = lateral_nudge(robot, dataset, proj, lo, hi, events,
                                            block_start)
            if qn is None:
                return False

    for attempt in range(3):
        if attempt > 0:
            print(f"    [空抓恢复 {attempt}/2] 升回伺服站 → 重测 → 重伺服 → 重下压")
            cur = obs_state6(robot.get_observation())
            if station_q is None or station_proj is None:
                # 兼容路径：无站位信息时退回深度微调
                ro = clamp6(np.concatenate([cur[:5], [35.0]]), lo, hi)
                smooth_move_recorded(robot, dataset, cur, ro, lo, hi, duration_s=0.5)
                time.sleep(0.3)
                nb = remeasure(1.2)
                if nb is None:
                    print("    [空抓恢复] ❌ 看不见积木，弃集")
                    return False
                block_start = nb
                qn, block_start = lateral_nudge(robot, dataset, proj, lo, hi, events,
                                                block_start)
                if qn is None:
                    return False
            else:
                # 升回伺服站（高位、开爪）→ 侧移让出视线重测（站悬在积木上方
                # 时原地重测测的是自己的影子）→ 站位伺服 → 修正迁移到抓取位
                up = clamp6(np.concatenate([station_q[:5], [35.0]]), lo, hi)
                smooth_move_recorded(robot, dataset, cur, up, lo, hi, duration_s=0.8)
                time.sleep(0.3)
                nb = side_step_measure(robot, dataset, station_proj, lo, hi, events,
                                       block_start)
                if nb is None:
                    print("    [空抓恢复] ❌ 侧移后仍看不见积木，弃集")
                    return False
                block_start = nb
                qn, _ = pixel_servo(robot, dataset, station_proj, lo, hi, events, block_start)
                if qn is None:
                    return False
                grasp_q[:5] = base_grasp5 + (qn[:5] - station_q[:5])
                tgt5[:] = grasp_q[:5]
        if not funnel_descend(budget=1):
            return False
        # 提离验证：升 2.5cm，看积木是否还在原地（原地=空抓）。
        # 遮挡加固：臂悬在积木上方时视线被挡是常态——"看不见"不能直接当
        # 成功（空抓+被挡=假阳性）。看见积木远离原地（在爪里）立即确认；
        # 看不见则等 2s 让瞬时遮挡散去；仍不见才判成功并打警告（判卷闸兜底）。
        cur = obs_state6(robot.get_observation())
        lift_q = np.concatenate([hc.raised_hover_variant(cur[:5], lo, hi, 0.025),
                                 [GRIP_CMD]])
        smooth_move_recorded(robot, dataset, cur, lift_q, lo, hi, duration_s=0.7)
        miss, saw_hold, ever_saw = False, False, False
        for _ in range(int(2.0 * FPS)):
            obs = robot.get_observation()
            c, _ = hc.green_centroid_rgb(obs["front"])
            if c is not None:
                ever_saw = True
                d = float(np.linalg.norm(np.array(c) - block_start))
                if d <= SERVO_DISTURB_PX:
                    miss = True
                    break
                if d > 40.0:          # 积木明显离开原地 = 被提在爪里
                    saw_hold = True
                    break
            time.sleep(1 / FPS)
        if not miss:
            if saw_hold:
                print("    [验证] ✅ 积木已在爪中（提离成功）")
            else:
                warn = "" if ever_saw else "（全程未见积木，可能被挡——判卷闸兜底）"
                print(f"    [验证] ✅ 积木已离位（提离成功）{warn}")
            return True
        print("    [验证] ❌ 积木还在原地 = 空抓")
    return False


def detect_block(obs):
    c, n = hc.green_centroid_rgb(obs["front"])
    return c


def block_in_box_done(obs):
    c, _ = hc.green_centroid_rgb(obs["front"])
    return (c is not None and BOX[0] < c[0] < BOX[2] and BOX[1] < c[1] < BOX[3]
            and obs["gripper.pos"] > GRIP_DONE_OPEN)


def side_step_measure(robot, dataset, station_proj, lo, hi, events, block_start,
                      offset_px=80.0):
    """侧移让出视线后重测积木。返回实测位置或 None。

    前摄从斜上方看桌面，夹爪悬在积木正上方时恰好卡在视线锥里（"看不见"
    =悬在其上，遮挡到达判定的物理成因）——此时在原地重测永远测不到。
    侧移 ~80px 让夹爪离开视线锥，积木可见后重测；两个方向都试。
    """
    block_start = np.array(block_start, float)
    order = (1.0, -1.0) if block_start[0] + offset_px < 600 else (-1.0, 1.0)
    for sgn in order:
        if events["exit_early"] or events["stop_recording"]:
            return None
        tgt_px = block_start + np.array([sgn * offset_px, 0.0])
        if not (20 < tgt_px[0] < 620 and 60 < tgt_px[1] < 460):
            continue
        q = obs_state6(robot.get_observation())[:5].astype(float)
        for _ in range(12):
            err = station_proj(q) - tgt_px
            if float(np.linalg.norm(err)) <= 8.0:
                break
            J = np.zeros((2, 5))
            for j in range(5):
                qp, qm = q.copy(), q.copy()
                qp[j] += 2.0
                qm[j] -= 2.0
                J[:, j] = (station_proj(qp) - station_proj(qm)) / 4.0
            dq = np.clip(np.linalg.solve(J.T @ J + 2.0 * np.eye(5), J.T @ (-err)),
                         -4.0, 4.0)
            q = np.clip(q + dq, lo[:5], hi[:5])
        cur = obs_state6(robot.get_observation())
        side6 = clamp6(np.concatenate([q, [35.0]]), lo, hi)
        smooth_move_recorded(robot, dataset, cur, side6, lo, hi, duration_s=0.5)
        time.sleep(0.3)
        for _ in range(int(1.5 * FPS)):
            obs = robot.get_observation()
            c, _ = hc.green_centroid_rgb(obs["front"])
            if c is not None:
                print(f"    [侧移重测] ✅ 看见积木 ({c[0]:.0f},{c[1]:.0f})")
                return np.array(c, float)
            time.sleep(1 / FPS)
        print("    [侧移重测] 该方向仍被挡，换方向")
    return None


def pixel_servo(robot, dataset, station_proj, lo, hi, events, block_start):
    """精伺服（接近位高度）：可见时回归误差 ≤25px 收敛；不可见且回归判定在位 → 遮挡到达。

    伺服站设在接近位（指尖在积木顶高度、深度上方 ~2cm）：横向修正在不接触
    高度完成——深度处的回归噪声（40px≈2cm）在悬停深度=物理碰撞（(51,311)
    蹭块事故），在接近位只是视觉误差。遮挡到达判定保留（丢失时用站位回归
    反推当前臂对应的积木位，离开局实测位置 ≤ ARRIVED_OCC_PX 即认为在位）。
    """
    ARRIVED_OCC_PX = 45.0
    lost = 0
    saw = False          # 本轮伺服是否真正见过积木（遮挡到达=没见过）
    err_norm = float("nan")
    z0 = None            # 伺服起点指尖高度（防下探基准）
    hist = []
    best_err, best_it = float("inf"), 0   # 卡墙检测：残差持续无改善时快速失败
    for it in range(args.servo_iters):
        if events["exit_early"] or events["stop_recording"]:
            return None, saw
        t0 = time.perf_counter()
        obs = robot.get_observation()
        q = obs_state6(obs)
        if z0 is None:
            z0 = hc.fk_tip(q[:5])[2]
        block = detect_block(obs)
        if block is None:
            pred_err = float(np.linalg.norm(station_proj(q[:5]) - block_start))
            if pred_err <= ARRIVED_OCC_PX:
                print(f"    [伺服 {it}] ✅ 遮挡到达（回归预测偏差 {pred_err:.0f}px ≤ {ARRIVED_OCC_PX:.0f}）")
                return q, saw
            lost += 1
            print(f"    [伺服 {it}] 积木丢失 {lost}/{SERVO_LOST_LIMIT}（回归预测偏差 {pred_err:.0f}px）")
            if lost >= SERVO_LOST_LIMIT:
                return None, saw
            time.sleep(0.1)
            continue
        lost = 0
        saw = True
        disturb = float(np.linalg.norm(np.array(block) - block_start))
        if disturb > SERVO_DISTURB_PX:
            print(f"    [伺服 {it}] ❌ 积木被扰动（位移 {disturb:.0f}px > {SERVO_DISTURB_PX:.0f}）"
                  f"——夹爪碰到它了，弃集")
            return None, saw
        err = station_proj(q[:5]) - np.array(block)
        err_norm = float(np.linalg.norm(err))
        if err_norm <= SERVO_TOL_PX:
            print(f"    [伺服 {it}] ✅ 收敛 残差 {err_norm:.0f}px")
            return q, saw
        hist.append(err_norm)
        if len(hist) >= 4 and err_norm < SERVO_PLATEAU_PX \
                and max(hist[-4:]) - min(hist[-4:]) < 2.0:
            print(f"    [伺服 {it}] ✅ 噪声底到达（残差 {err_norm:.0f}px，近4轮无改善）")
            return q, saw
        if err_norm < best_err - 3.0:
            best_err, best_it = err_norm, it
        elif it - best_it >= 6 and err_norm > SERVO_PLATEAU_PX:
            print(f"    [伺服 {it}] ❌ 卡墙：残差 {err_norm:.0f}px 已 {it - best_it} 轮无改善——弃集")
            return None, saw
        J = np.zeros((2, 5))
        for j in range(5):
            qp, qm = q[:5].copy(), q[:5].copy()
            qp[j] += 2.0
            qm[j] -= 2.0
            J[:, j] = (station_proj(qp) - station_proj(qm)) / 4.0
        lam = 2.0   # 常数阻尼：旧式 (0.15·err)²+1 离得越远步子越小，完全反向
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
            return None, saw
        sent = robot.send_action(as_action(q_cmd))
        record_frame(dataset, obs, np.array(list(sent.values())))
        print(f"    [伺服 {it}] 残差 {err_norm:5.0f}px → 步进 {np.round(dq, 1)}"
              f" 下探 {(z_cur - z_cmd) * 1000:.1f}mm")
        time.sleep(max(0.0, 0.1 - (time.perf_counter() - t0)))
    print(f"    [伺服] ❌ 未收敛（残差 {err_norm:.0f}px）")
    return None, saw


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
    station_proj = hc.make_approach_proj(table)   # 伺服站（接近位高度）反馈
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
                tgt = hc.nearest_pregrasp(c, table, k=args.k, proj=station_proj)[0]
                p = station_proj(tgt[:5])
                print(f"  [{i}] 积木 ({c[0]:.0f},{c[1]:.0f}) → 站位关节 {np.round(tgt, 1)} "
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

                tgt, tgt_grasp = hc.nearest_pregrasp(block, table, k=args.k, proj=station_proj)
                print(f"  积木 ({block[0]:.0f},{block[1]:.0f}) → 站位(接近位) {np.round(tgt, 1)}")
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
                # ② 原地抬升 → 高位平移 → 垂降接近位（任何环节不低空横穿积木柱；
                #    伺服站设在接近位=指尖在积木顶高度，横向修正在不接触区完成）
                lift_cur = np.concatenate([hc.raised_hover_variant(cur[:5], lo, hi, RAISE_M),
                                           [35.0]])
                lift_tgt = np.concatenate([hc.raised_hover_variant(tgt[:5], lo, hi, RAISE_M),
                                           [35.0]])
                print(f"  安全路径: 原地抬升 → 高位平移 → 垂降接近位 {np.round(lift_tgt, 1)}")
                smooth_move_recorded(robot, dataset, cur, lift_cur, lo, hi, duration_s=0.6)
                smooth_move_recorded(robot, dataset, lift_cur, lift_tgt, lo, hi, duration_s=1.2)
                smooth_move_recorded(robot, dataset, lift_tgt, tgt, lo, hi, duration_s=0.8)
                q_end, saw = pixel_servo(robot, dataset, station_proj, lo, hi, events,
                                         np.array(block, float))
                block_arr = np.array(block, float)
                if q_end is not None and not saw:
                    # 遮挡到达 = 臂悬在积木正上方挡住视线（回归说在位≠真在位，
                    # 站位回归噪声 40px 级）。侧移让出视线重测，再伺服一轮。
                    print("  [校准] 站上未见积木（遮挡到达）→ 侧移重测再伺服")
                    nb = side_step_measure(robot, dataset, station_proj, lo, hi,
                                           events, block_arr)
                    if nb is None:
                        print("  ❌ 侧移后仍看不见积木，弃集回起点")
                        q_end = None
                    else:
                        if float(np.linalg.norm(nb - block_arr)) > 20.0:
                            print(f"  [校准] ⚠️ 实测积木位与开局检测差 "
                                  f"{float(np.linalg.norm(nb - block_arr)):.0f}px，以实测为准")
                        block_arr = nb
                        q_end, _ = pixel_servo(robot, dataset, station_proj, lo, hi,
                                               events, block_arr)
                if q_end is None:
                    print("  ❌ 伺服失败，弃集回起点")
                    dataset.clear_episode_buffer()
                    safe_return(robot, obs_state6(robot.get_observation()), start_q6, lo, hi)
                    continue
                # ③ 抓取机动：开爪下压(接触感知)→漏斗闭合→提离验证；空抓自动恢复
                grasp_q = tgt_grasp.copy()
                grasp_q[:5] += q_end[:5] - tgt[:5]   # 伺服横向修正一阶迁移到抓取位
                grasp_q[5] = GRIP_CMD
                print("  ── 抓取机动（下压→漏斗闭合→提离验证）──")
                grasped = grasp_manoeuvre(robot, dataset, q_end, grasp_q, lo, hi,
                                          events, block_arr, grasp_proj,
                                          station_q=tgt, station_proj=station_proj)
                if not grasped:
                    print("  ❌ 抓取机动失败，弃集回起点")
                    dataset.clear_episode_buffer()
                    failed += 1
                    safe_return(robot, obs_state6(robot.get_observation()), start_q6, lo, hi)
                    continue
                print("  ── ACT 接管（搬运+入盒，积木已在爪中）──")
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
