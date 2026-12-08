# 实验手册 · E2.5「SmolVLA 在 Jetson Orin Nano Super 8GB 的推理与调度基线」

> 日期：2026-11-23（v2 修订）　｜　状态：待执行（设计稿，所有性能数字留空待实测）
> v1 原始稿保留在 `实验手册jETSON部署vlm.v1备份.md`（本文件未纳入 git，改名不丢内容）
> 关联文档：`阶段4-VLA部署进阶路线与招聘调研_2026-09.md`（E1–E5 / P1 / P1.5 门禁体系）、`TinyVLA_Jetson8GB部署方案调研_2026-09.md`（第 5 节双轨建议、第 8 节测量 SOP）、`阶段3-ROS2机器人集成详细计划.md`（跨机 DDS）、`项目二测量方法学备忘_面试防穿四问_2026-11-19.md`（口径红线）
> 口径约定：全文数字分【官方】【社区实测】【推算】【待实测】四类标注；**引用与实测分开、仿真与真机分开、一次只改一个变量**。本稿不填任何预测值当结论。

---

## 0. 先定边界：这个实验不做什么

| 不做                          | 原因                                                                                                                                                         |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 不在 Jetson 上训练 / 微调     | 官方训练显存 A100 40GB 起步；PC 是 GTX 1080 Ti（无 Tensor Core、不支持 BF16），训练放 PC 走 FP16。本实验**直接用 `lerobot/smolvla_base` 预训练权重** |
| 不追求任务成功率              | 没微调的 base 权重跑真机任务成功率没有意义。**成功率是 S4 之后的事**                                                                                   |
| 不手工 ONNX→TRT 拆图         | 那是 E4 和 P1.5 的活。本实验先用 LeRobot 原生路径把证据拿到                                                                                                  |
| 不依赖 SO-ARM101 真机到位     | **S0–S3 全部不需要机械臂，也不需要相机**（程序化观测），真机只卡 S4                                                                                   |
| **S4 之前不称「闭环」** | 没有真机执行就没有闭环。S0–S3 的正式名称是「推理与调度基线」，简历句只在 S4 完成后写「闭环」                                                                |

这条边界是本稿最重要的设计：把「VLA 在 8GB 上跑多快、怎么消掉冻结」和「机械臂有没有抓成功」彻底解耦。前者今天就能开工，后者等双臂到货。

**另有一条版本边界（v2 新增）**：本实验固定在 LeRobot **0.4.4**，而 PC 主线是 **0.7.1**——两者的异步推理是两套架构（详见 §6 陷阱 4）。E2.5 因此被定义为**版本隔离的一次性实验**：结论可用，代码与 SOP 不迁移回主线。

---

## 1. 结论先行（5 条）

1. **能跑，且不用升级系统。** JetPack 6.2 / Ubuntu 22.04 / Python 3.10 的 LeRobot 上限是 **`0.4.4`**；实抓 `v0.4.4` 源码树确认 `src/lerobot/async_inference/` 下含 `policy_server.py`、`robot_client.py`、`configs.py`、`helpers.py`、`constants.py`，且 `src/lerobot/policies/smolvla/` 存在——**「1 秒冻结」在 0.4.4 上就能用官方异步推理解**，不需要 `>=0.5.1 / Python 3.12`（那是 Trossen 插件自己的要求，不是 LeRobot 本体的）。
2. **8GB 内存不是瓶颈。** 官方 `async.mdx` 写明 SmolVLA 推理约 **2GB**（对照 pi0 是 14GB）【官方】；社区 ONNX 拆图方案常驻 **1871MB**【社区实测】。风险不在权重，在 PyTorch 运行时 + 相机 + ROS2 同驻时的总量。
3. **真正值得测的是「同步 vs 异步」，但 17.5Hz 不是伪影，它就是要研究的现象。** SmolVLA 在同步路径下每次推理都阻塞控制环：50 动作 ≈ 1.67s 执行、1s 推理 → 平均 ≈ **18.7Hz**，也就是每 2.7 秒里有 1 秒机械臂是停的。异步把推理挪到另一个进程，控制环才能回到 30Hz。这组对照产出稳态 Hz、空闲占比、队列深度三张表 + **动作平滑度**一列——比「我部署了一个 VLA」值钱得多。
4. **语言条件消融是这个实验独有的证据**，但判据必须重写：模型是 flow matching，推理噪声随机；**固定种子会把抖动基线压成 0，判据自动成立而失效**（v2 已改为「不同噪声种子 + 配对比较」，见 S3）。
5. **主线 / 支线不动。** `TinyVLA` 调研第 5 节定的双轨仍然有效：**主线 = SmolVLA 在 LeRobot 打底（1–2 周），支线 = TinyVLA TRT 化做差异化（3–4 周）**。本稿补的是一直没落地的**主线**。

---

## 2. 在阶段 4 体系里的位置（编号建议，由你拍板）

```
E1 视觉闭环 ──→ E2 robosuite+ACT(PC) ──→ [E2.5 本实验] ──→ E3 ACT TRT 化 ──→ E4 TinyVLA 上板 ──→ E5 全闭环
                                              │                                      ↑
                                              └── 主线推理证据（LeRobot 原生）        └── 支线优化证据
                     P1 / P1.5 RK3588 平行（不阻塞，独立交付）
```

**建议编号 `E2.5`**（沿用 `P1.5` 的小数新增惯例），定位：E2 之后、E3 之前，与 E4 平行而非替代。若求职时间紧，E2.5 单独立项即可交付，E4 保持加分项。**是否并回阶段 4 总表、编号用 E2.5 还是 E4-S，等你确认后再改旧文档。**

---

## 3. 硬事实表（本轮实抓，带来源）

| 项                              | 值                                                                                                                                                                                                                                                                                                 | 来源                                                   |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| 板子 / 系统                     | Jetson Orin Nano Super 8GB / JP6.2 / L4T R36.x / CUDA 12.6 / Python 3.10                                                                                                                                                                                                                           | 【你的实测环境】                                       |
| LeRobot 上限                    | `0.4.4`（0.5.0+ 要 Python 3.12）                                                                                                                                                                                                                                                                 | 【社区实测 · cookbook 00-install】                    |
| 0.4.4 含异步推理                | `configs.py` / `constants.py` / `helpers.py` / `policy_server.py` / `robot_client.py`                                                                                                                                                                                                    | 【官方 · v0.4.4 源码树 API 实抓 · v2 复核】          |
| 0.4.4 含 SmolVLA                | `src/lerobot/policies/smolvla/` 存在                                                                                                                                                                                                                                                             | 【官方 · v0.4.4 源码树实抓 · v2 新增】               |
| 0.4.4 含 eval 脚本              | `src/lerobot/scripts/lerobot_eval.py`（32KB）存在——**是否支持真机待确认**                                                                                                                                                                                                                | 【官方 · v0.4.4 源码树实抓 · v2 新增】               |
| 安装方式                        | `pip install "lerobot[feetech,async]==0.4.4"`；部署侧入口 `python -m lerobot.async_inference.policy_server` / `robot_client`                                                                                                                                                                 | 【官方 · async.mdx】                                  |
| 推理显存                        | SmolVLA ~2GB；pi0 14GB                                                                                                                                                                                                                                                                             | 【官方 · async.mdx】                                  |
| 默认参数                        | `actions_per_chunk=50`，`chunk_size_threshold` **文档表格写 0.7、dataclass 与示例写 0.5**（见 §6 陷阱 2）                                                                                                                                                                               | 【官方 + 第三方实抓 configs.py】                       |
| SmolVLA 契约（本地 0.7.1 源码） | `chunk_size=50`、`n_action_steps=50`、`resize_imgs_with_padding=(512,512)`、`num_steps=10`、`empty_cameras` 可配                                                                                                                                                                         | 【源码 · smolvla/configuration · 0.4.4 需 S0 复核】  |
| 调参建议                        | `chunk_size_threshold` 0.5–0.6 效果好；队列反复见底则降 fps 或提高阈值；`--debug_visualize_queue_size=True` 看队列深度                                                                                                                                                                        | 【官方 · async.mdx】                                  |
| 同板 ACT / SmolVLA              | 30Hz 平滑 / ~17.5Hz 且 chunk 式突发（约 1s 冻结）                                                                                                                                                                                                                                                  | 【社区实测 · cookbook README + 08-policy-eval】       |
| ONNX 拆图参考                   | 9 张图（LeRobot 0.5.1 trace, opset 17），8GB Orin Nano，FP16，7 图 TRT + 2 图 CPU；p50**189.89ms** / p95 190.93ms / **5.25Hz** / 常驻 **1871MB**；Vision 91.2ms、denoise decode 59.3ms；契约 = 2×512×512 相机、177-token prefix、48-token 语言预算、50-action chunk、10 去噪步 | 【社区实测 · HF `eetmie/smolvla-base-onnx` 模型卡】 |
| 上条的自述边界                  | 作者明确：程序化合成场景、**只作 runtime 对比下限、非现场测量**；合成输入相对真实帧可能低估 FP16 漂移约 3×                                                                                                                                                                                  | 【社区实测 · 同上，原话】                             |
| 精度对账参考                    | 与同板 PyTorch FP32 参考、同观测同注入噪声下，8 个 action chunk / 6 维：cosine min 0.9993415，最大偏差 2.052% 动作量程，中位数 0.103%                                                                                                                                                              | 【社区实测 · 同上】                                   |
| 板级坑                          | 默认 pip 装到**CPU-only torch**（须换 Jetson AI Lab cu126 wheel）；缺 `libcudss.so.0` / `libcusparseLt.so.0`；`nvpmodel -m 2` 才是 MAXN_SUPER（mode 0 是 15W）；Orin Nano **无 NVENC**，只能 `vcodec=h264`；headless 必须 `--play_sounds=false`                              | 【社区实测 · cookbook 00-install / 99-gotchas】       |
| 相机契约                        | `smolvla_base` 把 `camera1/2/3` 写进 config；只给 2 路需 `empty_cameras=1` 补第 3 路；部署时**改数据源的键名**，`rename_map` 只改数据集不改实时观测                                                                                                                                  | 【社区实测 · 08-policy-eval / gotcha 18,21】          |
| 训练侧坑                        | 微调须 `--policy.path=lerobot/smolvla_base`（`--policy.type=smolvla` 是从零初始化）；两端 lerobot patch 版本必须一致，否则 `DecodingError: unknown field`                                                                                                                                    | 【社区实测 · gotcha 10,19】                           |

---

## 4. 实验设计（门禁制 · S0–S5）

> 门禁沿用阶段 4 风格：**可勾选、有实测数字、有回退**；每个阶段结束产出一件能拿出手的东西。所有「待填」项在报告里留 `___`，**不许先写预测数字**。

### S0 · 环境打通与契约确认（0.5–1 天）

**目标**：让 0.4.4 + CUDA 在板上真跑起来，并把模型的输入输出契约抄进本手册。

```bash
# 0) 基础依赖（--no-build-isolation 需要本机 cmake/ninja）
sudo apt update && sudo apt install -y cmake build-essential ninja-build python3-venv

# 1) 串口权限
sudo usermod -aG dialout $USER   # 注销重登生效

# 2) 独立 venv（避免 --user 与系统包互踩）
python3 -m venv ~/lerobot044 && source ~/lerobot044/bin/activate

# 3) egl 探测 ⚠️ CMAKE_POLICY_VERSION_MINIMUM 是环境变量，不是包名（v1 写成包名，pip 会直接报错）
CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install --no-build-isolation hf-egl-probe
#    若后续 import 失败再补：CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install --no-build-isolation egl_probe

# 4) 装 0.4.4（真机只装 feetech，避开 pymunk/robosuite）
pip install "lerobot[feetech,async]==0.4.4"

# 5) 换掉 CPU-only torch（⚠️ 必须带 extra-index，否则 torch 的普通依赖解析不到）
pip uninstall -y torch torchvision
pip install --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 \
            --extra-index-url https://pypi.org/simple \
            "torch>=2.2.1,<2.11" "torchvision>=0.21,<0.26"
sudo apt install -y libcudss0-cuda-12-6 libcusparselt0
echo "/usr/lib/aarch64-linux-gnu/libcudss/12" | sudo tee /etc/ld.so.conf.d/cudss.conf && sudo ldconfig

# 6) 锁频（每次重启都要重做）
sudo nvpmodel -m 2 && sudo jetson_clocks && sudo nvpmodel -q
```

**验收（v2 新增 eval 一项）**：

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
lerobot-record --help | head -5
lerobot-eval --help | head -20                       # ← 确认它支不支持真机（见 S4）
python -m lerobot.async_inference.policy_server --help
```

**契约确认（8 项，写进本手册，别靠记忆）**：加载 `lerobot/smolvla_base`，打印 `n_action_steps` / `chunk_size` / `num_steps`（去噪步）/ 相机键名与路数 / 语言 token 上限 / 各输入 shape / **是否支持 FP16 autocast** / **eval 是否支持真机**。API 名以 0.4.4 实际为准，先 `print(dir(...))` 再写脚本。

- ☐ 门禁：`torch.cuda.is_available()==True`；`nvpmodel -q` 显示 `MAXN_SUPER`；权重加载成功；契约 8 项全部抄录
- ☐ 门禁：`lerobot-eval --help` 的结论写进手册（支持真机 / 仅仿真 / 无此命令，三选一）
- 交付：`E2.5_env.md`（环境版本清单 + 契约表）
- 回退：依赖解 pin 卡住 → 用 jetson-containers 的 pytorch 镜像起容器（gotcha 9 / 阶段 4 E4.0 同款）

### S1 · 无真机推理基线（1 天，核心）

**目标**：拿到「8GB 上 VLA 单次推理」的干净数据。不需要机械臂、不需要相机、不需要训练。

**口径先写死（v2 修正）**：「单次推理」= **一次 action chunk**（50 动作 × 10 步去噪），不是单个 action。报告时同时给出「等效单动作延迟 = chunk 延迟 / 50」，否则无法与任何参考对账（ONNX 的 189.89ms 是 chunk 级）。

**输入**：程序化观测（固定 shape 的合成图像张量 + 固定关节 state + 固定一句指令），shape 参照 §3 契约。**必须走真实 preprocessor**（从 checkpoint 加载的 `make_pre_post_processors`），不要直接喂 `policy.model`——否则测不到预处理段，也测不出真机路径。

**变量矩阵（一次只改一个）**：

| 组 | 唯一变量                                    | 其余固定                 |
| -- | ------------------------------------------- | ------------------------ |
| A  | 精度：FP32 /**FP16（autocast 包裹）** | 同输入、同种子、同去噪步 |
| B  | 去噪步数 N：{10, 5, 3}                      | 精度固定                 |
| C  | 相机路数（3 / 2+empty）/ 采集分辨率         | 精度、N 固定             |

> **A 组的实现路径（v1 缺失）**：`--policy.device=cuda` 不等于 FP16。用 `torch.autocast("cuda", dtype=torch.float16)` 包住 chunk 推理；跑完做 NaN/Inf 检查，再与 FP32 对账。若视觉塔在 FP16 下出 NaN，如实记录并降级为「FP32 + BF16 不可用」。
> **C 组的口径**：模型输入恒为 512×512（`resize_imgs_with_padding`），改采集分辨率只改变采集/缩放成本，不改变模型计算量——报告里要分列「预处理耗时」与「模型耗时」。

**每段计时埋点**：图像预处理 → vision forward → 去噪循环 → 动作后处理。目的不是堆数字，是**找出瓶颈**（ONNX 参考：Vision 91.2ms / denoise 59.3ms）。

- ☐ 门禁：每组同输入重复 **100 次、去掉前 5 次**（含 CUDA init / warmup），报 **P50 / P95**（v1 的 30 次支撑不起 P95：第 28.5 个样本噪声太大）
- ☐ 门禁：内存双口径 —— **主指标 `tegrastats` 的 RAM**（系统级、含 CUDA context 与其它进程），**辅指标 `torch.cuda.max_memory_allocated()`**（仅分配器视角）。必须注明是否含 ROS2 / 相机常驻
- ☐ 门禁：精度对账 —— FP16 vs FP32 的动作 chunk 余弦相似度、端点误差、中位偏差（参考量级见 §3，以自己实测为准）
- ☐ 门禁：结论明确标注「**程序化合成场景 / runtime 对比下限 / 非现场测量**」
- 交付：`E2.5_S1_推理基线.csv` + 三段延迟分项表 + **P95 结论**（它直接决定 S2 的阈值下限，见下）
- 回退：8GB 爆内存 → 关可视化、控 swap、batch=1；仍不行才降级为 ONNX 拆图并**标注口径变化**

### S2 · 同步 vs 异步对照（1 天，**本实验最值钱的一组**）

**目标**：把「1 秒冻结」变成可复算的对照数据。同一权重、同一输入，**唯一变量是推理调度**。

**先做一道算术（v2 新增）**：客户端在第 `t` 比例队列剩余时去请求，下一次 chunk 要等 `T_infer` 才回来。队列能撑的时间是 `t × chunk / f`。所以**不饿死的最低阈值**：

```
t_min = T_infer × f / chunk         例：1.0s × 30Hz / 50 = 0.60
```

- `T_infer = 1.0s` → 阈值 0.5 **会饿死**（缓冲 0.83s < 1.0s），0.7 才稳（1.17s）；
- `T_infer = 190ms`（ONNX 优化后）→ 0.114，任何阈值都安全。

这条公式把 S1 的 P95 直接接到 S2 的参数选择上：**先有 S1 的数字，再决定扫哪几档**，别盲扫。

```bash
# Terminal A · PolicyServer（先起；0.4.4 自带）
python -m lerobot.async_inference.policy_server --host=127.0.0.1 --port=8080

# Terminal B · RobotClient（关键参数全部显式传，别依赖默认值）
python -m lerobot.async_inference.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=<你的 follower 类型> --robot.port=<串口> --robot.id=<calib id> \
  --robot.cameras="{ camera1: {...}, camera2: {...} }" \
  --task="<与训练/预训练一致的指令>" \
  --policy_type=smolvla --pretrained_name_or_path=lerobot/smolvla_base \
  --policy_device=cuda \
  --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=weighted_average --debug_visualize_queue_size=True
```

**对照组设计**：

|          | 同步（单进程 `select_action` 路径）          | 异步（S2）                                        |
| -------- | ---------------------------------------------- | ------------------------------------------------- |
| 唯一变量 | 基线                                           | `chunk_size_threshold` ∈ 按 `t_min` 选的三档 |
| 观测量   | 稳态 Hz、空闲占比、单次冻结时长、tick 间隔双峰 | 同左**+ 队列深度曲线 + 动作平滑度**         |

**口径声明（v2 新增，必须写进报告）**：

- 本组是**同一台机器上的双进程**，server 与 client 共享 6 个 A78AE 核、环回传输；结论只能写「同机双进程」，跨机结论归 S5。
- **聚合函数固定为 `weighted_average` 并在启动日志确认**；否则「异步更快」里会混进「动作被另一种方式拼接」。
- 阈值方向先核实：假设「队列剩余比例低于阈值时发起请求」（官方调参建议支持这一解读）；若源码是反的，整张扫描表要翻过来。

**测稳态 Hz 不要在热路径里打日志**（v2 修正）：Python `logging` 在 30Hz 下的开销不可忽略，会污染被测量。正确做法：循环里用 `time.monotonic_ns()` 记录每个 tick 的时间戳到内存数组，跑完写盘再算间隔分布（P50/P95/最大值 + 直方图）。控制台的 `loop is running slower (17 Hz)` 只是一次长 tick 的瞬时值，不用它做结论（见 §6 陷阱 1）。

- ☐ 门禁：同步组复现「突发式运动 / 冻结」——**报平均 Hz 与 tick 间隔双峰（33ms 主体 + 推理时长尾巴）**，不要写「真稳态 30Hz」
- ☐ 门禁：异步组给出稳态 Hz、**空闲占比**（定义：队列为空、只能重复上一动作的 tick 数 ÷ 窗口总 tick 数）、队列深度曲线
- ☐ 门禁：`chunk_size_threshold` 的实际值在**启动日志里确认**；三档各报「是否见底 + 见底次数」
- ☐ 门禁：**动作质量**一列——异步聚合后的动作 jerk（一阶差分的高频能量）与同步 chunk 的逐点差异；只测快慢不测质量，就只能说「更快」不能说「更好」
- 交付：`E2.5_S2_同步异步对照.csv` + 队列深度图 + 阈值-饿死关系表
- 回退：0.4.4 的 `[async]` extra 若缺 grpcio → 单独补装；仍不通则退回同机两进程手动队列（记录为自制实现，别冒充官方 async）

### S3 · 语言条件消融（0.5 天，回答「为什么不用 ACT」）

**目标**：把「改一句指令就能换任务」从架构推断变成数字，**并预先写死证伪条件**。

**关键机制（v2 修正）**：SmolVLA 是 flow matching，推理时初始噪声随机采样（`select_action` → `_get_action_chunk(noise=None)` → `sample_noise`）。所以：

- **固定种子会让「重复抖动」变成 0**，v1 的判据「L1 差异 > L3」自动成立、等于没有判据；
- 正确的对照是**配对比较**：同一噪声样本下比两条指令（L1），同一指令下比不同噪声（L3）。

| 组          | 固定                                       | 变化                                                | 样本    |
| ----------- | ------------------------------------------ | --------------------------------------------------- | ------- |
| L3 抖动基线 | 同一观测、同一指令、**不同噪声种子** | 只有采样噪声                                        | 30      |
| L1 指令效应 | 同一观测、**同一噪声种子**           | 指令 A / 指令 B                                     | 30 配对 |
| L2 视觉效应 | 同一观测、同一指令、同一噪声               | 真实帧上改物体颜色/形状（**不用色块合成图**） | 30      |

**判据（先写死，跑完不许改）**：

```
中位数 |Δaction|(L1)  >  |Δaction|(L3) 的 95 分位
```

不满足 → 写「**本权重对该指令差异不敏感，语言条件假设未获支持**」，不许事后换指令凑结果。

**指令对预注册（v2 新增）**：先写死 3 对，A/B 的 token 数尽量接近（长度差太多会改变 prefix 计算，混入非语义因素）：

1. `pick up the red block` ↔ `push the red block`
2. `put the block in the box` ↔ `put the block on the plate`
3. `grab the cube` ↔ `grab the cylinder`

- ☐ 门禁：出 L1 / L2 / L3 三组差异表，明确「合成/受控场景、不代表真机任务泛化」
- ☐ 门禁：报告里写明 L2 用的是真实帧还是受控渲染；**色块/噪声图不算视觉条件**
- 交付：`E2.5_S3_语言消融.csv`
- 价值：这是全实验唯一「AI 编不出来」的一手数据——面试可讲「我怎么设计对照、怎么防自己找补」

### S4 · 真机闭环（SO-ARM101 到位后，独立阶段）

**前提修正（v2）**：v1 写「0.4.4 没有纯 eval，一定会写数据集」——实抓源码树显示 `src/lerobot/scripts/lerobot_eval.py` **存在**。先用 `lerobot-eval --help` 确认它是否支持真机：

| 结论       | 做法                                                                                    |
| ---------- | --------------------------------------------------------------------------------------- |
| 支持真机   | 直接 `lerobot-eval`，**不写数据集**（无 NVENC 板子上 h264 编码纯耗 CPU 与磁盘） |
| 仅支持仿真 | 退回 `lerobot-record --policy.path=`，用一次性 `repo_id`，录像单独存                |
| 无此命令   | 同上，并在报告里注明「0.4.4 无真机 eval」的实测依据                                     |

- 必带：`--play_sounds=false`、`--dataset.vcodec=h264`（无 NVENC）、`--dataset.streaming_encoding=true --dataset.encoder_threads=1`（防 RealSense 500ms 超时）、`--policy.device=cuda`、相机键名 `camera1/camera2` + `empty_cameras=1`
- **固定点陷阱**：行为克隆策略只认 in-distribution 起始位姿；每次 reset 必须把 follower 摆回演示的起始姿态，否则「臂不动」不是 bug 是分布外
- ☐ 门禁：成功率必须**写明口径**（几 episode、什么任务、起始位姿如何复位、有无人工干预/营救）。**禁止写「100% 通过」这类没有口径的数**
- 交付：录屏 + episode 日志
- **只有本阶段完成后，简历才允许出现「闭环」二字**

### S5 · 可选扩展（不阻塞，做完任一条都能独立交付）

- **跨机 DDS**：Jetson 作大脑跑 PolicyServer、RK3588 作小脑按队列以 30Hz 执行——复用阶段 3 的跨机 DDS + chrony <10ms 经验，形成「大小脑异构」证据
- **双平台对照**：与 P1.5（ACT RKNN）合并，出「同一策略在 GPU(TRT) / NPU(RKNN) 上」的对照表
- **TRT 化**：接 E3/E4 的 ONNX 算子对齐方法论，把 S1 的瓶颈段单独优化

---

## 5. 测量 SOP（沿用 `TinyVLA` 第 8 节，新增 6 条）

| 项                        | 方法                                                                                                             | 备注                                                                         |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| 内存                      | **主**：`tegrastats --interval 1000` 稳态 10 次均值；**辅**：`torch.cuda.max_memory_allocated()` | 必须注明是否含 ROS2/相机常驻；Jetson 是统一内存，分配器数字不含 CUDA context |
| 延迟                      | 同输入重复**100 次、去掉前 5**，报 P50/P95                                                                 | 推理 ~190ms 时 100 次仅 20 秒，没有理由只跑 30 次                            |
| 功耗                      | 空载 / 常驻 / 推理中 三组各采样**2 分钟**，同时记 `GR3D_FREQ` 与温度                                     | 30 秒到不了热稳态，后测的组会因降频系统性偏低                                |
| 精度                      | 动作向量端点误差 + 余弦相似度；接真机后**任务成功率**才是最终口径                                          | 光看 L2 没有业务含义                                                         |
| 对照                      | 每次只改一个变量                                                                                                 | 一次改多个 = 数据作废                                                        |
| **新增① 稳态 Hz**  | 用 `monotonic_ns()` 记录 tick 间隔数组，事后算分布；**不在热路径打日志**                                 | 见陷阱 1                                                                     |
| **新增② 调度参数** | `chunk_size_threshold` 显式传参 + 启动日志确认 + 先核实阈值方向                                                | 见陷阱 2                                                                     |
| **新增③ 合成输入** | 所有程序化观测结果标注「runtime 对比下限 / 非现场测量」                                                          | 见陷阱 3                                                                     |
| **新增④ 随机性**   | 延迟测量固定种子；S3 的 L3 必须**换种子**测分布；抖动基线单列                                              | 见 S3                                                                        |
| **新增⑤ 稳态窗口** | 丢前 10s、统计后 60s，窗口长度写进报告                                                                           | 否则 Hz 不可比                                                               |
| **新增⑥ 单机口径** | S2 标注「同机双进程」，不与跨机结果混谈                                                                          | 见 S2 口径声明                                                               |

---

## 6. 口径陷阱（这几条就是本实验的质量分）

1. **`loop is running slower (17 Hz)` 是瞬时值，但它指向的停顿是真的。** 这条来自 ACT 的经验：ACT 每个 chunk 100 动作（3.33s）、推理 ~60ms，所以平均仍有 29.5Hz，警告确实只是单个长 tick。**SmolVLA 不一样**：50 动作（1.67s）+ ~1s 推理 → 平均 ≈ 18.7Hz，控制环每 2.7 秒里有 1 秒是真停的。所以：警告不能当稳态值用（要用 tick 间隔分布），但**也不能反过来宣布「真稳态 30Hz」**——那是把现象解释没了。（v1 在此处把 ACT 的结论套到了 SmolVLA 上）
2. **`chunk_size_threshold` 官方文档自相矛盾**：`async.mdx` 参数表写 0.7、同一行的说明和示例命令写 0.5、`RobotClientConfig` dataclass 默认 0.5。别从文档推断你跑的是哪个值——显式传参，并在自己的日志里确认；同时先核实「低于阈值才请求」这个方向。
3. **合成场景会系统性低估 FP16 漂移。** ONNX 模型卡作者自述：程序化场景 out-of-distribution，相对真实帧可能低估 FP16 漂移约 3×。S1–S3 的所有结论都必须带这个标签。
4. **版本分裂（v2 新增）**：PC 主线是 0.7.1，`async_inference/` 已被替换为 `lerobot-policy-server` + remote_inference；Jetson 是 0.4.4，两套架构、两套 API。**E2.5 的知识与脚本不向主线迁移**；将来在 PC 上微调的 SmolVLA 权重能否被 0.4.4 加载，必须单独验证（先试 `SmolVLAPolicy.from_pretrained`，读不到就说明跨版本不通）。
5. **「单次推理」必须带单位（v2 新增）**：chunk 级（50 动作、10 步去噪）与动作级差 50 倍。任何延迟数字后面都写清是哪一个，否则无法与 189.89ms 这类参考对账。

> 这几条与 `项目二测量方法学备忘` 里「4.3ms 是 ext4 日志窗口测量伪影」「27M 是模块树不是 rootfs」是同一类问题：**先怀疑尺子，再读数字**。区别是：怀疑尺子不等于把量到的现象抹掉。

---

## 7. 风险清单与回退

| 风险                                 | 等级         | 触发信号                                        | 回退                                                                             |
| ------------------------------------ | ------------ | ----------------------------------------------- | -------------------------------------------------------------------------------- |
| 装到 CPU-only torch                  | **P0** | `torch.cuda.is_available()` 为 False          | 换 Jetson AI Lab cu126 wheel（S0 第 5 步，带 extra-index）                       |
| 8GB 爆内存                           | **P0** | swap 增长 / OOM                                 | 关可视化、batch=1、控 swap；仍不行则 S1 降级为 ONNX 拆图并**标注口径变化** |
| 缺 CUDA 运行库                       | P1           | `libcudss.so.0` / `libcusparseLt.so.0` 报错 | apt 装 +`ldconfig`                                                             |
| 性能不达标（跑成 15W 模式）          | P1           | `tegrastats` GR3D_FREQ 上不去                 | `nvpmodel -m 2` + `jetson_clocks`，**每次重启重做**                    |
| 相机键名不匹配                       | P1           | `Feature mismatch: camera1/2/3`               | 改**数据源**键名 + `empty_cameras=1`；`rename_map` 在部署时无效        |
| 两端版本漂移                         | P1           | `DecodingError: unknown field`                | 两端 pin 同一 patch 版本；跨 0.4.4/0.7.1 一律先验证加载                          |
| **eval 前提判断错（v2 新增）** | P1           | `lerobot-eval` 实际支持真机                   | 改用它，不写数据集；省下 CPU 编码与磁盘                                          |
| **同机资源争用（v2 新增）**    | P1           | server/client 抢核，Hz 低于预期                 | 绑核（client 钉 2 核、server 钉 4 核）并写进报告；跨机结论归 S5                  |
| 无真机 SO-ARM101                     | —           | 双臂在途                                        | **S0–S3 完全不需要真机**，S4 顺延，不阻塞交付                             |
| 微调侧 BF16 不支持                   | P2           | 1080Ti 训练报错                                 | 改 `--bf16 False` 走 FP16                                                      |
| async extra 缺依赖                   | P1           | ImportError grpcio                              | 单独补装；不通则自制双进程队列并如实标注                                         |

---

## 8. 交付物与简历锚点

**每阶段交付**：S0 环境与契约表 → S1 推理基线 CSV + 三段延迟分项 → S2 同步/异步对照 CSV + 队列深度图 → S3 语言消融 CSV → S4 录屏 + episode 日志。**做完 S2 就有一条能写进简历的实测，不必等全套。**

**简历讲法（骨架，`___` 必须等实测填）**：

> Jetson Orin Nano Super 8GB 上完成 SmolVLA（450M VLA）端侧推理与调度基线：在 LeRobot 0.4.4 / Python 3.10 约束下打通 CUDA 运行时与官方 PolicyServer–RobotClient 异步推理链路；同步路径平均 ___ Hz（tick 间隔双峰 33ms / ___ms，冻结占比 ___%），异步后稳态 ___ Hz、空闲占比 ___%；三段延迟归因显示瓶颈位于 ___；并由 `t_min = T_infer × f / chunk` 推出最小可用队列阈值 ___，实测与预测 ___。以配对噪声对照验证语言条件对动作 chunk 的影响（中位差异 ___ vs 抖动 95 分位 ___）。**所有数字标注程序化合成场景 / runtime 对比下限；真机闭环另计。**

**面试可讲的三件事**：

1. 为什么用 0.4.4 而不是最新版——Python 3.10 与工具链约束下的取舍，且**实抓源码树确认 0.4.4 已自带 async 与 smolvla**，不盲信文档版本号
2. 怎么发现「17Hz 警告」是瞬时值、**但平均频率确实掉了**——算清楚 50 动作/1s 推理的占空比，没有被现成结论带跑
3. 语言消融怎么预先写死证伪条件、并用配对噪声对照防自己事后找补

---

## 9. 置信分级与待核实

- **【官方】**：`v0.4.4` git tree（`async_inference/` 5 文件、`policies/smolvla/`、`scripts/lerobot_eval.py`）、`async.mdx`（安装 / 模块 / ~2GB / 参数 / 调参）、`pyproject.toml` 的 policy extras
- **【社区实测】**：cookbook 的 30Hz / ~17.5Hz / 21 条 gotchas / 安装配方 / eval 命令；HF `eetmie/smolvla-base-onnx` 模型卡的 189.89ms / 1871MB / 契约 / 精度对账（**含作者自述边界**）
- **【源码】**：SmolVLA 默认 `chunk_size=50` / `n_action_steps=50` / `resize 512×512` / `num_steps=10`（本地 0.7.1 树）；`select_action` 在队列空时才推理、噪声由 `sample_noise` 随机采样
- **【推算 / 未采信】**：`avala.ai` 的 roofline 50.8ms / 984Hz（作者明说「Nothing is measured，是算术」）；腾讯云 CSDN 那篇 1.3s / 1.8GB（无测量方法，低置信）——**均不作为预期值**
- **【待核实】**：① `lerobot-eval` 是否支持真机（S0 用 `--help` 定论）；② `chunk_size_threshold` 的精确方向；③ 0.4.4 的 SmolVLA 契约是否与 0.7.1 一致；④ 你的板子实际 L4T 小版本 / 串口号 / 相机序列号 / calibration id
- **【本稿刻意留空】**：所有性能数字。写 `___` 不是遗漏，是防止把别人的实测当成你的结论

---

## 10. 最小启动清单（今天就能做）

1. `sudo nvpmodel -m 2 && sudo jetson_clocks` → 确认 `MAXN_SUPER`
2. 建 venv，按 S0 装 `lerobot[feetech,async]==0.4.4`，换 cu126 torch，`python3 -c "import torch; print(torch.cuda.is_available())"`
3. `lerobot-eval --help` + `python -m lerobot.async_inference.policy_server --help` → 两个前提一次性确认
4. 下载 `lerobot/smolvla_base`，把 8 项契约抄进 `E2.5_env.md`
5. 写 30 行的程序化观测脚本（固定种子 + 固定噪声），跑 S1 的 A 组精度对照，出第一张 CSV
6. **先别碰真机、先别训练、先别 TRT 化**——把 S1/S2 的尺子校准好，后面所有实验才有可比性

> 一句话：**这个实验的产出不是「VLA 跑通了」，是三张经得起追问的表（延迟分项、同步/异步对照、语言消融），以及你为它们定口径的过程。**

---

## 11. v2 修订记录（2026-11-23）

| #  | v1                                                                | v2                                                                                    | 级别            | 依据                                                        |
| -- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------- | --------------- | ----------------------------------------------------------- |
| 1  | 17.5Hz 判为「瞬时值，真稳态 30Hz」                                | 改为「瞬时警告不可信，但平均频率真的掉」：50 动作/1.67s + 1s 推理 = 18.7Hz            | 🔴 结论错       | 源码 `n_action_steps=50` + 占空比算术                     |
| 2  | L3 重复 30 次测抖动，判据「L1 > L3」                              | L3 换噪声种子测分布，L1 同噪声配对，阈值取 L3 的 95 分位                              | 🔴 判据失效     | `sample_noise` 随机 + 固定种子使 L3=0                     |
| 3  | `pip install ... hf-egl-probe CMAKE_POLICY_VERSION_MINIMUM=3.5` | 改为环境变量前缀；torch 安装加 `--extra-index-url`                                  | 🔴 命令直接报错 | pip 把 `KEY=VALUE` 当包名                                 |
| 4  | 「0.4.4 没有纯 eval，必然写数据集」                               | 实抓 `scripts/lerobot_eval.py` 存在，S0 用 `--help` 定论后再选路径                | 🔴 前提错       | v0.4.4 源码树 API                                           |
| 5  | S2「唯一变量是调度」                                              | 固定 `aggregate_fn` 并声明、标注同机双进程、增加动作平滑度列                        | 🟠 污染         | 异步引入进程/聚合两个额外变量                               |
| 6  | S2 扫 {0.3,0.5,0.7} 无依据                                        | 增加 `t_min = T_infer × f / chunk`，由 S1 的 P95 决定档位                          | 🟠 可解释性     | 0.6 的算术                                                  |
| 7  | 稳态 Hz 靠数 DEBUG 行                                             | 改 `monotonic_ns()` 时间戳数组，热路径不打日志                                      | 🟠 污染         | logging 开销                                                |
| 8  | S1「单次推理」未定义                                              | 定义为一次 chunk，并要求同时给等效单动作延迟                                          | 🟠 口径         | chunk=50 vs 单动作差 50×                                   |
| 9  | A 组精度无实现路径                                                | 明确 `autocast` + NaN 检查 + 与 FP32 对账                                           | 🟠 不可复现     | `--policy.device` ≠ FP16                                 |
| 10 | 30 次重复报 P95                                                   | 改 100 次去前 5；功耗采样 30s → 2min 并记频率/温度                                   | 🟠 统计         | n=30 的 P95 只有 1–2 个样本支撑                            |
| 11 | 内存只记 `max_memory_allocated`                                 | 主指标改 `tegrastats` RAM，分配器为辅                                               | 🟠 口径         | 统一内存 + CUDA context 不计入分配器                        |
| 12 | L2 用色块合成图改颜色                                             | 改用真实帧/受控渲染，并预注册 3 对指令、控制 token 长度                               | 🟠 假结论       | 色块图本来就不含视觉语义                                    |
| 13 | 标题「闭环基线」                                                  | 改「推理与调度基线」；「闭环」只在 S4 交付后使用                                      | 🟡 措辞         | S0–S3 无真机                                               |
| 14 | 未提版本分裂                                                      | 新增 §6 陷阱 4 + §0 版本边界：0.4.4 与 0.7.1 异步架构不同、不迁移、跨版本加载先验证 | 🟡 战略         | 0.7.1 无 `async_inference/`，改 `lerobot-policy-server` |
