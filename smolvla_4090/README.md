# SmolVLA 4090 租卡训练包

用 4090 24G 在**同一份数据**（so101_task1_v3，67 训/17 验，30k 步，seed 1000）上微调
SmolVLA（450M，SigLIP 视觉先验 + flow matching 动作头 + 语言指令），与 ACT v3 公平对比。
训完自动跑**两道验收闸**（离线分化闸 + FK 轨迹叠加），全过才值得拉回真机。

| 项 | 预估 |
|---|---|
| 训练时长（4090） | 4–8 小时（ACT 同数据 1080 Ti 要 3h，此为 450M 模型） |
| 费用 | 2 元/h × 6h ≈ **10–15 元** + 传数据时间 |
| 产物 | checkpoint（~2GB）+ pred_chunks.npz + FK 拼图 PNG |

---

## 第 0 步：本地打包（在你电脑上，一次性）

```bash
cd /mnt/nvme01/workplace
# ① 仓库源码包（~15MB，租卡端用同一份代码装 lerobot，数据格式零漂移）
tar czf lerobot_src.tgz --exclude='lerobot/.venv' --exclude='lerobot/.git' \
    --exclude='lerobot/outputs' --exclude='lerobot/data' --exclude='lerobot/media' lerobot
# ② 数据包（~400MB，84 条演示）
tar czf so101_task1_v3.tgz -C /mnt/nvme_data/huggingface_cache/lerobot/zihao so101_task1_v3
# ③ 本工具包（脚本+URDF，<1MB）
tar czf smolvla_4090.tgz -C /mnt/nvme01/workplace/lerobot smolvla_4090
```

## 第 1 步：上传到租卡机

AutoDL 两种方式任选：
- **网盘**：把三个 tgz 传到 AutoDL 网盘（阿里云盘/百度网盘中转），实例里 `cp` 到数据盘
- **scp**：实例页查 SSH 命令，`scp -P <端口> lerobot_src.tgz root@connect.xxx.autodl.com:/root/autodl-tmp/`

上传后在实例里解压成这个布局（**路径别改，脚本按这个写死**，要改就 export DATA_ROOT/SRC）：

```
/root/autodl-tmp/
  lerobot_src/      ← tar xzf lerobot_src.tgz 后 mv lerobot lerobot_src
  smolvla_4090/     ← tar xzf smolvla_4090.tgz
  data/
    so101_task1_v3/ ← mkdir -p data && tar xzf so101_task1_v3.tgz -C data/
  hf_cache/         ← mkdir hf_cache （HF 主干缓存放数据盘，防系统盘爆）
```

## 第 2 步：租卡建议

- GPU：**RTX 4090 24G** 按量计费（~2 元/h）
- 镜像：选 `PyTorch ≥ 2.0 / CUDA ≥ 12.1` 官方镜像（脚本自己装 torch 2.8.0，镜像里那个会被 venv 隔离）
- **开机就先把三个 tgz 传了再配环境**，省着按小时计费的空转

## 第 3 步：装环境（5–10 分钟，全自动 + 自检）

```bash
cd /root/autodl-tmp/smolvla_4090
bash 00_env_setup.sh
```

自检全 ✓（torch CUDA、lerobot、SmolVLA、av/opencv）才往下走。
报错 `❌ 源码目录不存在` = 第 1 步布局没对上。

## 第 4 步：训练（4–8 小时，断点安全）

```bash
tmux new -s train          # 断 SSH 不死
bash 01_train_smolvla.sh   # Ctrl+B 再按 D = 挂起；tmux attach -t train = 回来看
```

- **首跑前几分钟**：经 hf-mirror 下载 SmolVLM2-500M 主干（~1GB），日志不动是在下载，不是卡死
- 进度看 `train_smolvla.log`：关注 `eval_loss`（2500 步一评，好信号是持续下降）
- **OOM**（显存爆）：`BATCH=8 bash 01_train_smolvla.sh`（自动断点续训）
- **中断/断线/关机**：重跑同一条命令自动从 checkpoint 续
- 训完**自动跑两道验收闸**，不用手动

## 第 5 步：读验收结果（两道闸，对照 ACT v3 的及格线）

**闸 1 离线分化闸**（`02_verify_gate.py`，阈值与 ACT 同一套）：

| 指标 | 及格线 | ACT v3 参考值 | 塌缩病模型 |
|---|---|---|---|
| 预测 min 两两相关 | **< 0.80** | 0.645 | 0.859 |
| 条件化系数（起点差↔相关） | **< -0.30** | -0.391 / -0.461 | ≈ 0 |

两行都 ✓ = 视觉条件化接通，模型在看积木位置。任何一行 ✗ = 别拉回真机，白跑。

**闸 2 FK 轨迹叠加**（`03_fk_overlay.py`，产出 `outputs/fk_overlay_smolvla/contact_sheet.png`）：
- 蓝线=实际演示、红线=模型预测、绿十字=积木、黄框=盒子
- 判读：**红线是否朝绿十字弯**（前 3.3s 窗口，对照表里"实际同窗"列才公平）
- 噪声底 ~25–50px；**最左列格子（ep10/55/60）不可信**——连实际轨迹都测不准，别用它下结论

## 第 6 步：取回（训完先取再关机，省计费）

```bash
# 在租卡机上打包产物（~2-3GB）
cd /root/autodl-tmp/smolvla_4090
tar czf smolvla_results.tgz \
    outputs/train/smolvla_task1v3_seed1000/checkpoints/030000/pretrained_model \
    pred_chunks.npz outputs/fk_overlay_smolvla train_smolvla.log
# 本地拉回（端口/地址看实例页）
scp -P <端口> root@connect.xxx.autodl.com:/root/autodl-tmp/smolvla_4090/smolvla_results.tgz .
```

拉回后**确认文件完整再关机停止计费**。

## 第 7 步：本地真机部署（1080 Ti）

解压到 `outputs/train/smolvla_task1v3_seed1000/checkpoints/030000/pretrained_model`，然后
改 `myscript/rollout_v2.sh` 两行：

```bash
--policy.path=outputs/train/smolvla_task1v3_seed1000/checkpoints/030000/pretrained_model \
--policy.n_action_steps=4 \        # ← 从 1 改 4！SmolVLA 450M 在 1080 Ti 推理慢，
                                   #   n_action_steps=1 会拖垮控制频率；4 = 7.5Hz 决策
--dataset.repo_id=zihao/rollout_task1smolvla \   # ← 换新数据集名，不与 ACT rollout 混卷
```

⚠️ 部署前先本地测一把推理延迟（决定 n_action_steps 取值）：

```bash
PYTHONPATH= uv run --no-sync python - <<'EOF'
import time, torch, numpy as np
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
p = SmolVLAPolicy.from_pretrained("outputs/train/smolvla_task1v3_seed1000/checkpoints/030000/pretrained_model")
p.eval()
# 延迟实测：假装一个 batch 看单步耗时（粗测，正式以 rollout 实跑为准）
EOF
```

部署前**过一遍本地 02/03 验收**（把 ckpt 路径换成本地解压路径重跑一遍，租卡结果本地复现才算数）。

## 常见坑

| 症状 | 处置 |
|---|---|
| 训练开头卡住不动 | 在下 SmolVLM2 主干（~1GB），等；确认 `echo $HF_ENDPOINT` = hf-mirror.com |
| HF 下载 403/超时 | `export HF_ENDPOINT=https://hf-mirror.com` 后重跑；AutoDL 可先 `source /etc/network_turbo` |
| CUDA out of memory | `BATCH=8 bash 01_train_smolvla.sh` |
| `torch` 报 undefined symbol / driver too old | venv 被动了 → 重跑 `00_env_setup.sh` 第 2 步装回 torch==2.8.0 |
| 数据报 `feature mismatch` | 数据包解压不完整 → 对比本地 `du -sh` ≈ 403M |
| tmux 里跑一半 SSH 断了 | 没事，`tmux attach -t train` 回来 |
| FK 脚本中文字变方块 | 无 CJK 字体自动降级英文标注，不影响判读 |
| 想省钱 | 训完立刻关机（按量计费按秒停）；数据盘保留包月很便宜 |

## 与 ACT 对比的公平性说明

同数据、同切分（TRAIN67/VAL 每 5 抽 1）、同步数（30k）、同 seed(1000)、同 eval 频率。
差别只有：policy 类型（act→smolvla）、batch（8→16，SmolVLA 论文推荐大 batch；嫌不公平就
`BATCH=8` 重跑）。真机判卷时两侧各 20 次 rollout，同一摆位分布（中心/纵深/右翼/极端）。
