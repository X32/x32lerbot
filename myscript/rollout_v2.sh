#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════
# v2 策略部署 rollout（20 次 A/B，对照批次 1 的 ≈2%）
# 模型: act_task1v3_s67_seed1000/checkpoints/030000（eval 0.2758，过闸 ✅ 12-08）
# 引擎: lerobot-rollout --strategy.type=episodic（policy 专用 CLI，【不需要主臂】）
# 【部署三件套】
#   ① 相机身份自检 —— 开跑自动做（推从臂夹爪）
#   ② ensemble 两面旗 —— 已写在命令里（temporal_ensemble_coeff=0.01 + n_action_steps=1）
#   ③ 启动前手动：从臂摆 P1 前倾位（脚本记住这个姿势，每集结束自动送回）
#      + 积木摆分布中心（盒左前 5-8cm）
# 每集流程: 模型加载完自动开录 60s → 自动回 P1 → 10s 重置期（摆积木，→ 提前开始）
# 键盘: → = 提前结束本集/重置期   ← = 作废本集重录   Esc = 收工（收工后自动判卷）
# 判成功 = 积木入盒 + 夹爪松开 + 60s 内无人工干预
# 中断续跑: 直接重跑本脚本，自动接着录满 20 条（不会重头录）
# 用法: cd /mnt/nvme01/workplace/lerobot && bash myscript/rollout_v2.sh
# ══════════════════════════════════════════════════════════════════
set -e
cd /mnt/nvme01/workplace/lerobot

DS="${DS:-task1v3}"    # 数据集名后缀；重开新验证批: DS=task1v3b TOTAL=10 bash myscript/rollout_v2.sh
ROOT=/mnt/nvme_data/huggingface_cache/lerobot/zihao/rollout_$DS
TOTAL="${TOTAL:-20}"   # 默认20；单条验证: TOTAL=21 bash myscript/rollout_v2.sh（已有20条,再录1条）

CAMERAS=$(PYTHONPATH= uv run --no-sync python myscript/preflight_cameras.py) || {
    echo "❌ 相机自检未通过，未开始。按上面 [自检] 提示处理后重跑。" >&2
    exit 1
}
echo "✓ 相机映射: $CAMERAS"

# 已有部分数据 → 续录剩余条数（episodic 按本次会话计数，必须扣掉已有的）
if [ -d "$ROOT/meta" ]; then
    # os._exit(0) 跳过解释器退出清理 —— pyarrow 26.0.1 线程池偶发退出死锁（12线程futex挂起）
    HAVE=$(PYTHONPATH= uv run --no-sync python -c "
import os
from glob import glob
import pandas as pd
print(len(pd.concat(pd.read_parquet(f, columns=['episode_index']) for f in glob('$ROOT/meta/episodes/chunk-*/file-*.parquet'))), flush=True)
os._exit(0)")
    LEFT=$((TOTAL - HAVE))
    if [ "$LEFT" -le 0 ]; then
        echo "已有 $HAVE 条 ≥ $TOTAL 条，无需再录。直接判卷："
        PYTHONPATH= uv run --no-sync python myscript/track_block_green.py "$ROOT"
        exit 0
    fi
    extra="--resume=true --dataset.num_episodes=$LEFT"
    echo "已有 $HAVE 条，本次续录 $LEFT 条"
else
    extra="--dataset.num_episodes=$TOTAL"
    # 残骨架清理（同采集脚本纪律：目录在但没有 meta/ 才算上次启动失败的残骸）
    if [ -d "$ROOT" ]; then
        echo "⚠️ $ROOT 存在但没有 meta/，疑似上次启动失败的残骸，删除后重建"
        rm -r "$ROOT"
    fi
fi

PYTHONPATH= uv run --no-sync lerobot-rollout \
    --strategy.type=episodic \
    --robot.type=so101_follower \
    --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CBC431912-if00 --robot.id=zihao_follower_arm \
    --robot.cameras="$CAMERAS" \
    --policy.path=outputs/train/act_task1v3_s67_seed1000/checkpoints/030000/pretrained_model \
    --policy.temporal_ensemble_coeff=0.01 --policy.n_action_steps=1 \
    --dataset.repo_id=zihao/rollout_$DS \
    --dataset.single_task="拿起桌上的积木放进盒子" \
    --dataset.episode_time_s=60 --dataset.reset_time_s=10 \
    --dataset.push_to_hub=false --dataset.no_stamp=true \
    --dataset.root=$ROOT \
    --display_data=true $extra

echo ""
echo "═══ rollout 结束，自动判卷（绿块入盒检测） ═══"
PYTHONPATH= uv run --no-sync python myscript/track_block_green.py "$ROOT" || \
    echo "⚠️ 自动判卷没跑成，手动: PYTHONPATH= uv run --no-sync python myscript/track_block_green.py $ROOT"
