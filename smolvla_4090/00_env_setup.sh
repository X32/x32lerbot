#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════
# 租卡环境一键安装（4090 / CUDA 12.x / Python 3.10-3.13）
# 前提（README 第1步的上传布局）:
#   /root/autodl-tmp/lerobot_src/    ← 仓库源码包解压（含 pyproject.toml）
#   /root/autodl-tmp/smolvla_4090/   ← 本工具包
# 用法: cd /root/autodl-tmp/smolvla_4090 && bash 00_env_setup.sh
# 装完自动自检；全部 ✓ 才继续第 4 步训练。
# ══════════════════════════════════════════════════════════════════
set -e
cd "$(dirname "$0")"
PIP="-i https://mirrors.aliyun.com/pypi/simple/"
SRC="${SRC:-/root/autodl-tmp/lerobot_src}"

[ -d "$SRC" ] || { echo "❌ 源码目录不存在: $SRC （README 第1步先上传解压）"; exit 1; }
grep -q "name = \"lerobot\"" "$SRC/pyproject.toml" || { echo "❌ $SRC 不是 lerobot 仓库根（缺 pyproject.toml）"; exit 1; }

# 1) 独立 venv（重装 = 删 .venv 重跑本脚本）
if [ ! -d .venv ]; then
    echo "[1/5] 创建 venv ..."
    python3 -m venv .venv
fi
source .venv/bin/activate
python -m pip install $PIP -U pip wheel -q

# 2) torch 2.8.0（与本地方案同版本；PyPI 默认 CUDA 构建对 4090 无忧）
echo "[2/5] 安装 torch 2.8.0（约 2-5 分钟）..."
python - <<'EOF'
import importlib.util, sys
if importlib.util.find_spec("torch") is None:
    sys.exit(1)  # 未装才装，重跑跳过
import torch
if torch.__version__.startswith("2.8.0"):
    print("torch 已就位，跳过")
    sys.exit(0)
sys.exit(1)
EOF
[ $? -ne 0 ] && python -m pip install $PIP torch==2.8.0 torchvision==0.23.0

# 3) lerobot 本源码 + smolvla extra（与本机 0.7.1 同一份代码，数据格式零漂移）
echo "[3/5] 安装 lerobot[smolvla]（editable，约 3-8 分钟，拉 transformers/accelerate/num2words）..."
python -m pip install $PIP -e "${SRC}[smolvla]"

# 4) 验收工具依赖（视频解码/分割/标注）
echo "[4/5] 安装验收依赖 ..."
python -m pip install $PIP av opencv-python-headless pillow

# 5) 自检
echo "[5/5] 自检 ..."
export HF_ENDPOINT=https://hf-mirror.com
python - <<'EOF'
import torch
assert torch.cuda.is_available(), "❌ CUDA 不可用！查 nvidia-smi / 驱动"
name = torch.cuda.get_device_name(0)
mem = torch.cuda.get_device_properties(0).total_memory / 2**30
assert mem > 20, f"⚠️ 显存只有 {mem:.0f}GB（预期 24G 级别）"
print(f"✓ torch {torch.__version__}  CUDA 可用  GPU: {name} ({mem:.0f}GB)")
import lerobot, transformers
print(f"✓ lerobot {lerobot.__version__}  transformers {transformers.__version__}")
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
print("✓ SmolVLAPolicy 可导入")
import av, cv2, PIL
print("✓ av / opencv / pillow 可导入")
EOF
nvidia-smi | head -3 || true
echo ""
echo "═══ 环境就绪。下一步见 README「第4步 训练」: bash 01_train_smolvla.sh ═══"
