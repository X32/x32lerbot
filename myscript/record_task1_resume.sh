#!/usr/bin/env bash
# 续录 so101_task1（第二批）：目标 +50 条（已有 51，录完 ~101）
# 第二批纪律：①积木在盒左前 5-15cm 随机摆 ②臂起始姿态 2-3 个位形轮换（都保持夹爪悬任务区上方）
# ③每条开录前确认积木在桌面上 ④手法统一：举到盒口上方松爪
# 录不完一次没关系：改 num_episodes 分几次录，resume 会接着编号
# ⚠️⚠️ 相机 index 每次开录前必须核对！USB 重插拔后 video 编号会漂移：
#   11-21 采集时 全景=video0、腕部=video2；11-24 起变成 全景=video2、腕部=video0（本脚本已按新顺序写）。
#   开录前必跑: PYTHONPATH= uv run --no-sync python myscript/check_camera_match.py
#   ——它输出的 --robot.cameras 行与真实物理机位一一对应，若与本文件不一致，以脚本输出为准改这里。
#   录反了 = front 槽位存进腕部画面，新旧数据内容错位，训练集直接作废。
# ⚠️ resume 模式下 num_episodes 是"本次新录几条"，不是总条数——已录条数变了要改这里
# 用法: cd /mnt/nvme01/workplace/lerobot && bash myscript/record_task1_resume.sh
# 键盘: n 或 → = 保存进下一条 | r 或 ← = 重录本条 | q 或 Esc = 收工
set -e
cd /mnt/nvme01/workplace/lerobot
PYTHONPATH= uv run --no-sync lerobot-record \
    --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=zihao_follower_arm \
    --robot.cameras="{ front: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG}, third_person: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, fourcc: MJPG}}" \
    --teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=zihao_leader_arm \
    --dataset.repo_id=zihao/so101_task1 \
    --dataset.single_task="拿起桌上的积木放进盒子" \
    --dataset.num_episodes=50 --dataset.episode_time_s=30 --dataset.reset_time_s=10 \
    --dataset.push_to_hub=false \
    --resume=true \
    --dataset.root=/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1
