#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════
# v2 塌缩修复重训：唯一改动 kl_weight 10 → 2（数据/切分/步数/seed 与现役完全一致）
# 依据: 12-02 离线诊断——现役模型均值塌缩（预测两两相关 0.947/min 0.859，
#       比常量均值预测器还差 0.804 vs 0.846），kl_weight=10 把 CVAE z 压死，
#       decoder 没学会看"积木在哪"。kl_weight 降到 2 保住 z，恢复视觉条件化。
# 训完自动跑离线验收闸（myscript/diagnose_v2_collapse.py）：
#   过闸（预测最小两两相关<0.80 且条件化系数<-0.30）才值得上真机 A/B。
# 断点安全: 已有 checkpoint 自动 --resume=true，断电重跑本脚本即续。
# 用法: cd /mnt/nvme01/workplace/lerobot && \
#       PYTHONPATH= nohup bash myscript/train_v2_kl2.sh > outputs/train_v2_kl2_launcher.log 2>&1 &
# ⚠️ 训练期间不要关机（11-22 事故教训）；不要跑裸 uv 命令（torch 事故教训）
# 预计 1080 Ti 约 4.5h；收工看 launcher.log 末尾【闸门】结论。
# ══════════════════════════════════════════════════════════════════
set -u
cd /mnt/nvme01/workplace/lerobot

VAL="8,13,18,24,29,34,39,44,49,54"
TRAIN41="1,3,4,6,7,9,10,11,12,14,15,16,17,19,20,21,22,25,26,27,28,30,31,32,33,35,36,37,38,40,41,42,43,45,46,47,48,50,51,52,53"

dir="outputs/train/act_task1v2_s41_kl2_seed1000"
extra=""
[ -d "$dir/checkpoints" ] && extra="--resume=true"
echo "[$(date '+%F %T')] === 启动 kl_weight=2 重训 (dir=$dir, resume=${extra:-false}) ==="
PYTHONPATH= uv run --no-sync lerobot-train \
    --dataset.repo_id=zihao/so101_task1_v2 \
    --dataset.root=/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v2 \
    --dataset.episodes="[${TRAIN41},${VAL}]" \
    --dataset.eval_split=0.196 \
    --policy.type=act --policy.kl_weight=2 --policy.push_to_hub=false \
    --output_dir=$dir \
    --steps=30000 --batch_size=8 --save_freq=10000 --log_freq=200 \
    --eval_steps=2500 --max_eval_samples=2048 \
    --num_workers=4 --seed=1000 $extra \
    > "outputs/train_act_v2_kl2_seed1000.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] === 重训退出 rc=$rc ==="

CKPT=$dir/checkpoints/030000/pretrained_model
if [ $rc -eq 0 ] && [ -d "$CKPT" ]; then
    echo ""
    echo "═══ 离线验收闸：不同积木位置的预测分化度 ═══"
    PYTHONPATH= uv run --no-sync python myscript/diagnose_v2_collapse.py "$CKPT" 2>&1 | grep -v -i warning
    echo ""
    echo "【闸门标准】预测最小两两相关<0.80 且条件化系数<-0.30 → 过闸上真机；否则先补数据/改配方"
else
    echo "⚠️ 训练未成功(rc=$rc)或 checkpoint 缺失，跳过验收闸。查 outputs/train_act_v2_kl2_seed1000.log"
fi
