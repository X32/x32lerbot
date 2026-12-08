#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════
# v2 数据集训练：51 条参与（55 减 4 条废/疑条 ep0,2,5,23）
# 切分：41 训练 + 10 验证（每 5 抽 1，比例与批次 1 完全一致）
# 配方：ACT 默认配置 + 30k 步 + batch 8（批次 1 验证过的最终配置）
# 断点安全：已有 checkpoint 自动 --resume=true，断电重跑本脚本即续
# 用法: cd /mnt/nvme01/workplace/lerobot && PYTHONPATH= nohup bash myscript/train_v2.sh > outputs/train_v2_launcher.log 2>&1 &
# ⚠️ 训练期间：不要关机；不要跑裸 uv 命令（torch 事故教训，本脚本与 record 脚本均已带 --no-sync）
# ══════════════════════════════════════════════════════════════════
set -u
cd /mnt/nvme01/workplace/lerobot

VAL="8,13,18,24,29,34,39,44,49,54"
TRAIN41="1,3,4,6,7,9,10,11,12,14,15,16,17,19,20,21,22,25,26,27,28,30,31,32,33,35,36,37,38,40,41,42,43,45,46,47,48,50,51,52,53"

dir="outputs/train/act_task1v2_s41_seed1000"
extra=""
[ -d "$dir/checkpoints" ] && extra="--resume=true"
echo "[$(date '+%F %T')] === 启动 v2 训练 (dir=$dir, resume=${extra:-false}) ==="
PYTHONPATH= uv run --no-sync lerobot-train \
    --dataset.repo_id=zihao/so101_task1_v2 \
    --dataset.root=/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v2 \
    --dataset.episodes="[${TRAIN41},${VAL}]" \
    --dataset.eval_split=0.196 \
    --policy.type=act --policy.push_to_hub=false \
    --output_dir=$dir \
    --steps=30000 --batch_size=8 --save_freq=10000 --log_freq=200 \
    --eval_steps=2500 --max_eval_samples=2048 \
    --num_workers=4 --seed=1000 $extra \
    > "outputs/train_act_v2_s41_seed1000.log" 2>&1
echo "[$(date '+%F %T')] === v2 训练退出 rc=$? ==="
