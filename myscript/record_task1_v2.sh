#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════
# v2 全量重采：全新数据集 so101_task1_v2，100 条，两台同款白牌相机
# （旧 so101_task1 的 51 条保留归档，不 resume、不混采——旧全景相机已退役）
# ══════════════════════════════════════════════════════════════════
# 【开录前必做 2 步】
#   1. 场景摆好后贴新胶带标记——这套布置是以后所有部署的永久基准，冻结
#      （全景相机朝向要对：画面左右应与你站在机器人后方看到的一致，别镜像）
#   2. 确认两臂在位: ls /dev/serial/by-id/ 应看到两行——
#      5CBC431912=从臂(需 12V 电源)  5CBC430736=主臂(仅 USB 供电)
# 相机身份不用再肉眼验：脚本启动时会自动跑 myscript/preflight_cameras.py，
#   提示你"轻推夹爪"一次，靠扰动大小自动判定哪路是腕部/全景，生成正确映射；
#   判定不了会拒绝开录（绝不猜）。被占用的残留进程先杀掉再跑。
# 【采集纪律】①积木九宫格随机(myscript/batch2_采集计划表.csv 照旧用) + 朝向随手
#   ②臂起始位形 P1/P2/P3 每条轮换（都保持前倾+夹爪悬积木区上方15-25cm）
#   ③每条开录前确认积木在桌面 ④主臂静止后再按 n ⑤手法统一: 盒口正上方5-10cm松爪
#   ⑥夹空/碰倒/弹出/犹豫 >2s → 立即 r/← 重录 ⑦每10条歇5分钟，100条分2-3次采
# 【分次采】resume 模式下 num_episodes = 本次新录几条（不是总数）。
#   12-08 网格补采批：已有 55 条，num_episodes=18 → 本批新录 18 条（补 6 个空格子，见 grid_coverage.py 账本）。
# 用法: cd /mnt/nvme01/workplace/lerobot && bash myscript/record_task1_v2.sh
# 键盘: n 或 → = 保存进下一条 | r 或 ← = 重录本条 | q 或 Esc = 收工
set -e
cd /mnt/nvme01/workplace/lerobot

# ── 相机身份自检（会提示你轻推夹爪一次）→ 自动生成映射 ──
CAMERAS=$(PYTHONPATH= uv run --no-sync python myscript/preflight_cameras.py) || {
    echo "❌ 相机自检未通过，未开始录制。按上面 [自检] 提示处理后重跑。" >&2
    exit 1
}
echo "✓ 相机映射: $CAMERAS"

# ── 清理上次没录成留下的空骨架（无任何 episode 的目录），否则 create 会撞 FileExistsError ──
V2ROOT=/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v2
if [ -d "$V2ROOT" ] && [ ! -d "$V2ROOT/data" ] && [ ! -d "$V2ROOT/videos" ]; then
    echo "发现未录成留下的空骨架（0 条 episode），自动清除: $V2ROOT"
    rm -r "$V2ROOT"
fi
# 已有正式 episode 又想续录：在本命令加 --resume=true 后重跑本脚本

PYTHONPATH= uv run --no-sync lerobot-record \
    --robot.type=so101_follower \
    --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CBC431912-if00 --robot.id=zihao_follower_arm \
    --robot.cameras="$CAMERAS" \
    --teleop.type=so101_leader \
    --teleop.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CBC430736-if00 --teleop.id=zihao_leader_arm \
    --dataset.repo_id=zihao/so101_task1_v2 \
    --dataset.single_task="拿起桌上的积木放进盒子" \
    --dataset.num_episodes=8 --dataset.episode_time_s=30 --dataset.reset_time_s=10 \
    --dataset.push_to_hub=false \
    --resume=true \
    --dataset.root=/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v2

# ── 采完自动验收（槽位身份/演示质量/枚举漂移）——看到"槽位判定 ✅"才算数 ──
PYTHONPATH= uv run --no-sync python myscript/verify_v2_batch.py || \
    echo "⚠️ 自动验收没跑成，手动执行: PYTHONPATH= uv run --no-sync python myscript/verify_v2_batch.py"
