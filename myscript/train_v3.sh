#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════
# v3 重训：数据升级版（84 条 = v2 的 90 条删 6 废条 ep0/2/5/23/81/89）
# 相比 v2 训练集（41 条）：+26 条网格补采（纵深排/右翼/盒前，覆盖 12/15 格）
#   —— 修的是塌缩成因③（数据多样性撑不起视觉定位）
# 配方：ACT 默认（kl_weight 回 10，kl2 实验已证明该参数不敏感）
#   67 训/17 验（每 5 抽 1，与批次 1/v2 同构），30k 步 batch 8 seed 1000
# 训完自动跑离线验收闸（diagnose_v2_collapse.py）：
#   过闸（预测最小两两相关<0.80 且条件化系数<-0.30）才上真机 A/B
# 断点安全: 已有 checkpoint 自动 --resume=true，断电重跑本脚本即续
# 用法: cd /mnt/nvme01/workplace/lerobot && \
#       PYTHONPATH= nohup bash myscript/train_v3.sh > outputs/train_v3_launcher.log 2>&1 &
# ⚠️ 训练期间不要关机；不要跑裸 uv 命令（都要带 --no-sync）
# 预计 1080 Ti 约 3h；收工看 launcher.log 末尾【闸门】结论。
# ══════════════════════════════════════════════════════════════════
set -u
cd /mnt/nvme01/workplace/lerobot

VAL="0,5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80"
TRAIN67="1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19,21,22,23,24,26,27,28,29,31,32,33,34,36,37,38,39,41,42,43,44,46,47,48,49,51,52,53,54,56,57,58,59,61,62,63,64,66,67,68,69,71,72,73,74,76,77,78,79,81,82,83"

dir="outputs/train/act_task1v3_s67_seed1000"
extra=""
[ -d "$dir/checkpoints" ] && extra="--resume=true"
echo "[$(date '+%F %T')] === 启动 v3 训练 (dir=$dir, resume=${extra:-false}) ==="
PYTHONPATH= uv run --no-sync lerobot-train \
    --dataset.repo_id=zihao/so101_task1_v3 \
    --dataset.root=/mnt/nvme_data/huggingface_cache/lerobot/zihao/so101_task1_v3 \
    --dataset.episodes="[${TRAIN67},${VAL}]" \
    --dataset.eval_split=0.202 \
    --policy.type=act --policy.push_to_hub=false \
    --output_dir=$dir \
    --steps=30000 --batch_size=8 --save_freq=10000 --log_freq=200 \
    --eval_steps=2500 --max_eval_samples=2048 \
    --num_workers=4 --seed=1000 $extra \
    > "outputs/train_act_v3_s67_seed1000.log" 2>&1
rc=$?
echo "[$(date '+%F %T')] === v3 训练退出 rc=$rc ==="

CKPT=$dir/checkpoints/030000/pretrained_model
if [ $rc -eq 0 ] && [ -d "$CKPT" ]; then
    echo ""
    echo "═══ 离线验收闸：不同积木位置的预测分化度 ═══"
    PYTHONPATH= uv run --no-sync python myscript/diagnose_v2_collapse.py "$CKPT" 2>&1 | grep -v -i warning
    echo ""
    echo "【闸门标准】预测最小两两相关<0.80 且条件化系数<-0.30 → 过闸上真机；否则继续补数据/改配方"
else
    echo "⚠️ 训练未成功(rc=$rc)或 checkpoint 缺失，跳过验收闸。查 outputs/train_act_v3_s67_seed1000.log"
fi
