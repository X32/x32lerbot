#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════
# SmolVLA 4090 训练（与 ACT v3 同数据同切分，公平对比）
#   数据: so101_task1_v3, 67 训 / 17 验（每 5 抽 1），30k 步, seed 1000
#   收工自动跑离线验收闸(02) + FK 叠加(03)，两关全过才值得拉回真机
# 首跑注意:
#   ① 第一次启动会经 hf-mirror 下载 SmolVLM2-500M 主干（约 1GB，几分钟）
#   ② 4090 上预计 4-8 小时；断线/断点：直接重跑本命令自动续训
#   ③ OOM 就改 BATCH=8 重跑（断点续训不受影响）
# 用法: cd /root/autodl-tmp/smolvla_4090 && bash 01_train_smolvla.sh
#   （建议放 tmux 里跑: tmux new -s train 然后跑，Ctrl+B D 挂起）
# ══════════════════════════════════════════════════════════════════
set -u
cd "$(dirname "$0")"
source .venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="${HF_HOME:-/root/autodl-tmp/hf_cache}"

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/data/so101_task1_v3}"
OUT="${OUT:-outputs/train/smolvla_task1v3_seed1000}"
BATCH="${BATCH:-16}"
STEPS="${STEPS:-30000}"

[ -d "$DATA_ROOT/meta" ] || { echo "❌ 数据不在 $DATA_ROOT （README 第3步先解压数据包）"; exit 1; }

# 与 ACT v3 完全相同的切分（train_v3.sh 同款，每 5 抽 1）
VAL="0,5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80"
TRAIN67="1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19,21,22,23,24,26,27,28,29,31,32,33,34,36,37,38,39,41,42,43,44,46,47,48,49,51,52,53,54,56,57,58,59,61,62,63,64,66,67,68,69,71,72,73,74,76,77,78,79,81,82,83"

extra=""
[ -d "$OUT/checkpoints" ] && extra="--resume=true"
echo "[$(date '+%F %T')] === SmolVLA 训练启动 (out=$OUT, batch=$BATCH, resume=${extra:-false}) ==="

lerobot-train \
    --dataset.repo_id=zihao/so101_task1_v3 \
    --dataset.root="$DATA_ROOT" \
    --dataset.episodes="[${TRAIN67},${VAL}]" \
    --dataset.eval_split=0.202 \
    --policy.type=smolvla --policy.push_to_hub=false \
    --output_dir="$OUT" \
    --steps="$STEPS" --batch_size="$BATCH" \
    --save_freq=10000 --eval_steps=2500 --max_eval_samples=2048 \
    --num_workers=8 --seed=1000 $extra \
    2>&1 | tee train_smolvla.log
rc=$?
echo "[$(date '+%F %T')] === SmolVLA 训练退出 rc=$rc ==="

CKPT="$OUT/checkpoints/030000/pretrained_model"
if [ $rc -eq 0 ] && [ -d "$CKPT" ]; then
    echo ""
    echo "═══ [验收闸 1/2] 离线视觉条件化检查（对照 ACT 闸门 <0.80 / <-0.30）═══"
    python 02_verify_gate.py "$CKPT" --policy-type smolvla \
        --root "$DATA_ROOT" --out pred_chunks.npz 2>&1 | grep -v -i warning
    echo ""
    echo "═══ [验收闸 2/2] FK 夹爪轨迹叠加（产出 contact_sheet.png）═══"
    python 03_fk_overlay.py --pred pred_chunks.npz \
        --root "$DATA_ROOT" --out outputs/fk_overlay_smolvla \
        2>&1 | grep -v -i warning
    echo ""
    echo "═══ 收工。产物: pred_chunks.npz / outputs/fk_overlay_smolvla/ ═══"
    echo "═══ 两关数字见上；README「第7步 取回」后拉回真机部署 ═══"
else
    echo "⚠️ 训练未成功(rc=$rc)或 checkpoint 缺失。查 train_smolvla.log 末尾报错"
    echo "   OOM → BATCH=8 bash 01_train_smolvla.sh （自动断点续训）"
fi
