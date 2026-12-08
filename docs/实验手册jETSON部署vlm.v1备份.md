# 实验手册 · E2.5「SmolVLA 在 Jetson Orin Nano Super 8GB 的闭环基线」

> 日期：2026-11-23　｜　状态：待执行（设计稿，所有性能数字留空待实测）
> 关联文档：`阶段4-VLA部署进阶路线与招聘调研_2026-09.md`（E1–E5 / P1 / P1.5 门禁体系）、`TinyVLA_Jetson8GB部署方案调研_2026-09.md`（第 5 节双轨建议、第 8 节测量 SOP）、`阶段3-ROS2机器人集成详细计划.md`（跨机 DDS）、`项目二测量方法学备忘_面试防穿四问_2026-11-19.md`（口径红线）
> 口径约定：全文数字分【官方】【社区实测】【推算】【待实测】四类标注；**引用与实测分开、仿真与真机分开、一次只改一个变量**。本稿不填任何预测值当结论。

---

## 0. 先定边界：这个实验不做什么

| 不做 | 原因 |
|---|---|
| 不在 Jetson 上训练 / 微调 | 官方训练显存 A100 40GB 起步；你的 PC 是 GTX 1080 Ti（无 Tensor Core、不支持 BF16），训练放 PC 且走 FP16。本实验**直接用 `lerobot/smolvla_base` 预训练权重**，不训练也能拿到全部推理数据 |
| 不追求任务成功率 | 没微调的 base 权重跑真机任务成功率没有意义。**成功率是 S4 之后的事**，不在本次门禁里 |
| 不手工 ONNX→TRT 拆图 | 那是 E4（TinyVLA 支线）和 P1.5 的活。本实验先用 LeRobot 原生路径把闭环证据拿到 |
| 不依赖 SO-ARM101 真机到位 | **S0–S3 全部不需要机械臂，也不需要相机**（程序化观测）。真机只卡 S4 |

这条边界是本稿最重要的设计：把「能不能在 8GB 上把 VLA 跑起来、跑多快、怎么消掉冻结」和「机械臂有没有抓成功」彻底解耦。前者今天就能开工且能出可写进简历的实测数据，后者等双臂到货。

---

## 1. 结论先行（5 条）

1. **能跑，且不用升级系统。** JetPack 6.2 / Ubuntu 22.04 / Python 3.10 的 LeRobot 上限是 **`0.4.4`**；实抓 `v0.4.4` 源码树确认**自带 `src/lerobot/async_inference/{policy_server,robot_client}.py`** —— 所以「1 秒 chunk 冻结」在 0.4.4 上就能用官方异步推理解，不需要 `>=0.5.1 / Python 3.12`（那是 Trossen 插件自己的要求，不是 LeRobot 本体的）。
2. **8GB 内存不是瓶颈。** 官方 `async.mdx` 写明 SmolVLA 推理约 **2GB**（对照 pi0 是 14GB）【官方】；社区 ONNX 拆图方案常驻 **1871MB**【社区实测】。风险不在权重，在 PyTorch 运行时 + 相机 + ROS2 同驻时的总量。
3. **真正值得测的是「同步 vs 异步」，不是「跑通」。** 社区同板实测：ACT 30Hz 平滑、SmolVLA 同步 ~17.5Hz 且「约 1s 推理冻结 → 突发执行」【社区实测】。异步推理把预测与执行解耦，官方明确它就是为 SmolVLA 引入的。这组对照产出稳态控制环 Hz、空闲帧数、队列深度三张表 —— 比「我部署了一个 VLA」值钱得多。
4. **语言条件消融是这个实验独有的证据。** 上一轮的结论「ACT 换任务要重录重训、SmolVLA 改一句指令」目前只是架构推断，本实验用可控输入把它变成可复算的数字（同观测 + 不同指令 → 动作 chunk 差异量化），且**证伪条件预先写死**，避免事后找补。
5. **主线 / 支线不动。** `TinyVLA` 调研第 5 节早定了双轨：**主线 = SmolVLA 在 LeRobot 打底跑闭环（1–2 周），支线 = TinyVLA TRT 化做差异化（3–4 周）**。本稿补的是一直没落地的**主线**，不推翻 E4，也不改 E1–E5 编号。

---

## 2. 在阶段 4 体系里的位置（编号建议，由你拍板）

```
E1 视觉闭环 ──→ E2 robosuite+ACT(PC) ──→ [E2.5 本实验] ──→ E3 ACT TRT 化 ──→ E4 TinyVLA 上板 ──→ E5 全闭环
                                              │                                      ↑
                                              └── 主线闭环证据（LeRobot 原生）        └── 支线优化证据
                     P1 / P1.5 RK3588 平行（不阻塞，独立交付）
```

**建议编号 `E2.5`**（沿用 `P1.5` 的小数新增惯例），定位：E2 之后、E3 之前，与 E4 平行而非替代。理由：E2.5 用现成权重先拿「真 VLA 在 8GB 上闭环」的完整证据链，E3/E4 再做 TRT 化与差异化优化；若求职时间紧，E2.5 单独立项即可交付，E4 保持加分项。**是否并回阶段 4 总表、编号用 E2.5 还是 E4-S，等你确认后再改旧文档，本稿不擅自改动已有编号。**

---

## 3. 硬事实表（本轮实抓，带来源）

| 项 | 值 | 来源 |
|---|---|---|
| 板子 / 系统 | Jetson Orin Nano Super 8GB / JP6.2 / L4T R36.x / CUDA 12.6 / Python 3.10 | 【你的实测环境】 |
| LeRobot 上限 | `0.4.4`（0.5.0+ 要 Python 3.12） | 【社区实测 · cookbook 00-install】 |
| 0.4.4 含异步推理 | `src/lerobot/async_inference/policy_server.py`、`robot_client.py`、`configs.py` + `docs/source/async.mdx` + `examples/tutorial/async-inf/` | 【官方 · v0.4.4 git tree 实抓】 |
| 安装方式 | `pip install -e ".[async]"`；部署侧命令 `python -m lerobot.async_inference.policy_server` / `robot_client` | 【官方 · async.mdx】 |
| 推理显存 | SmolVLA ~2GB；pi0 14GB | 【官方 · async.mdx】 |
| 默认参数 | `actions_per_chunk=50`，`chunk_size_threshold` **文档表格写 0.7、dataclass 与示例写 0.5**（见 §6 陷阱 2） | 【官方 + 第三方实抓 configs.py】 |
| 调参建议 | `chunk_size_threshold` 0.5–0.6 效果好；队列反复见底则降 fps 或提高阈值；`--debug_visualize_queue_size=True` 看队列深度 | 【官方 · async.mdx】 |
| 同板 ACT / SmolVLA | 30Hz 平滑 / ~17.5Hz 且 chunk 式突发（约 1s 冻结） | 【社区实测 · cookbook README + 08-policy-eval】 |
| ONNX 拆图参考 | 9 张图（LeRobot 0.5.1 trace, opset 17），8GB Orin Nano，FP16，7 图 TRT + 2 图 CPU；p50 **189.89ms** / p95 190.93ms / **5.25Hz** / 常驻 **1871MB**；Vision 91.2ms、denoise decode 59.3ms；契约 = 2×512×512 相机、177-token prefix、48-token 语言预算、50-action chunk、10 去噪步 | 【社区实测 · HF `eetmie/smolvla-base-onnx` 模型卡】 |
| 上条的自述边界 | 作者明确：程序化合成场景、**只作 runtime 对比下限、非现场测量**；合成输入相对真实帧可能低估 FP16 漂移约 3×；base 权重用于运行时测量，不代表任务表现 | 【社区实测 · 同上，原话】 |
| 精度对账参考 | 与同板 PyTorch FP32 参考、同观测同注入噪声下，8 个 action chunk / 6 维：cosine min 0.9993415，最大偏差 2.052% 动作量程，中位数 0.103% | 【社区实测 · 同上】 |
| 板级坑 | 默认 pip 装到 **CPU-only torch**（须换 Jetson AI Lab cu126 wheel）；缺 `libcudss.so.0` / `libcusparseLt.so.0`；`nvpmodel -m 2` 才是 MAXN_SUPER（mode 0 是 15W）；Orin Nano **无 NVENC**，只能 `vcodec=h264`；headless 必须 `--play_sounds=false` | 【社区实测 · cookbook 00-install / 99-gotchas】 |
| 相机契约 | `smolvla_base` 把 `camera1/2/3` 写进 config；只给 2 路需 `empty_cameras=1` 补第 3 路；部署时**改数据源的键名**，`rename_map` 只改数据集不改实时观测 | 【社区实测 · 08-policy-eval / gotcha 18,21】 |
| 训练侧坑 | 微调须 `--policy.path=lerobot/smolvla_base`（`--policy.type=smolvla` 是从零初始化）；两端 lerobot patch 版本必须一致，否则 `DecodingError: unknown field` | 【社区实测 · gotcha 10,19】 |

---

## 4. 实验设计（门禁制 · S0–S5）

> 门禁沿用阶段 4 风格：**可勾选、有实测数字、有回退**；每个阶段结束产出一件能拿出手的东西。所有「待填」项在报告里留 `___`，**不许先写预测数字**。

### S0 · 环境打通与契约确认（0.5–1 天）

**目标**：让 0.4.4 + CUDA 在板上真跑起来，并把模型的输入输出契约抄进本手册。

```bash
# 1) 权限（串口）
sudo usermod -aG dialout $USER   # 注销重登生效

# 2) 装 0.4.4（真机用可只装 [feetech]，避开 pymunk/robosuite）
python3 -m pip install --user --upgrade pip
python3 -m pip install --no-build-isolation hf-egl-probe CMAKE_POLICY_VERSION_MINIMUM=3.5
python3 -m pip install --no-build-isolation egl_probe
python3 -m pip install --user "lerobot[feetech,async]==0.4.4"

# 3) 换掉 CPU-only torch（来自 cookbook 00-install，按你板上 CUDA 版本核对）
python3 -m pip uninstall -y torch torchvision
python3 -m pip install --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 \
  "torch>=2.2.1,<2.11" "torchvision>=0.21,<0.26"
sudo apt install -y libcudss0-cuda-12-6 libcusparselt0
echo "/usr/lib/aarch64-linux-gnu/libcudss/12" | sudo tee /etc/ld.so.conf.d/cudss.conf && sudo ldconfig

# 4) 锁频（每次重启都要重做）
sudo nvpmodel -m 2 && sudo jetson_clocks && sudo nvpmodel -q

# 5) 验收
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
lerobot-record --help | head -5
```

**契约确认**（写进本手册，别靠记忆）：加载 `lerobot/smolvla_base`，打印 config 里的 `n_action_steps` / `chunk_size` / `num_steps`(去噪步) / 输入相机键名 / 语言 token 上限 / 各输入 shape。**API 名以 0.4.4 实际为准，先 `print(dir(...))` 确认再写脚本，不要照抄本稿猜的名字。**

- ☐ 门禁：`torch.cuda.is_available()==True`；`nvpmodel -q` 显示 `MAXN_SUPER`；权重加载成功；契约 6 项全部抄录
- 交付：`E2.5_env.md`（环境版本清单 + 契约表）
- 回退：依赖解 pin 卡住 → 用 jetson-containers 的 pytorch 镜像起容器（gotcha 9 / 阶段 4 E4.0 同款）

### S1 · 无真机推理基线（1 天，核心）

**目标**：拿到「8GB 上 VLA 单次推理」的干净数据。不需要机械臂、不需要相机、不需要训练。

**输入**：程序化观测（固定 shape 的合成图像张量 + 固定关节 state + 固定一句指令），shape 参照 §3 的 ONNX 模型卡契约（2×512×512 / 48-token 语言预算 / 50-action chunk / 10 去噪步）。**固定随机种子与注入噪声**，保证重复可比。

**变量矩阵（一次只改一个）**：

| 组 | 唯一变量 | 其余固定 |
|---|---|---|
| A | 精度：FP32 / FP16 | 同输入、同种子、同去噪步 |
| B | 去噪步数 N：{10, 5, 3} | 精度固定 |
| C | 相机路数 / 分辨率 | 精度、N 固定 |

**每段计时埋点**：图像预处理 → VLM/vision forward → 去噪循环 → 动作后处理。目的不是堆数字，是**找出瓶颈在哪一段**（ONNX 方案给的参考是 Vision 91.2ms / denoise 59.3ms，占大头）。

- ☐ 门禁：每组同输入重复 **30 次、去掉首次**（含 CUDA init / warmup），报 **P50 与 P95**；同步记 `torch.cuda.max_memory_allocated()` 与 `tegrastats` 稳态 10 次均值；**明确标注「是否含 ROS2 / 相机常驻」**
- ☐ 门禁：精度对账 —— FP16 vs FP32 动作 chunk 的余弦相似度与端点误差（参考量级见 §3，但**以你自己实测为准**）
- ☐ 门禁：本阶段结论明确标注「**程序化合成场景 / runtime 对比下限 / 非现场测量**」，不许写成真机性能
- 交付：`E2.5_S1_推理基线.csv` + 三段延迟分项表
- 回退：8GB 爆内存 → 关掉所有可视化、控 swap、降 batch=1；仍不行则参考 ONNX 拆 9 图方案（降级为「只测 TRT 版」并如实标注口径变化）

### S2 · 同步 vs 异步对照（1 天，**本实验最值钱的一组**）

**目标**：把「1 秒冻结」变成可复算的对照数据。同一权重、同一输入，**唯一变量是推理调度**。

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

| | 同步（S1 的 chunk 执行） | 异步（S2） |
|---|---|---|
| 唯一变量 | 基线 | `chunk_size_threshold` ∈ {0.3, 0.5, 0.7} 扫一遍 |
| 观测量 | 稳态控制环 Hz、空闲帧数、单次冻结时长 | 同左 **+ 队列深度曲线** |

**测稳态 Hz 必须用 DEBUG 日志计数，不要信控制台那条 `loop is running slower (17 Hz)` 警告 —— 它是单 tick 瞬时值，不是滚动均值**（见 §6 陷阱 1）。方法：开 DEBUG 日志，数每秒 `read state` 行数。

- ☐ 门禁：同步组复现「突发式运动 / 空闲帧 > 0」；异步组给出稳态 Hz 与空闲帧数。**达不到 30Hz 就如实记录，不修饰**（这本身就是可讲的工程判断）
- ☐ 门禁：队列深度曲线附 `chunk_size_threshold` 三档对比，说明「反复见底」出现在哪档
- ☐ 门禁：`chunk_size_threshold` 的实际值在**启动日志里确认**（见陷阱 2）
- 交付：`E2.5_S2_同步异步对照.csv` + 队列深度图
- 回退：0.4.4 的 `[async]` extra 若缺 grpcio → 单独 `pip install grpcio` 后重试；仍不通则退回同机两进程手动队列（记录为自制实现，别冒充官方 async）

### S3 · 语言条件消融（0.5 天，回答「为什么不用 ACT」）

**目标**：把「改一句指令就能换任务」从架构推断变成数字，**并预先写死证伪条件**。

| 组 | 固定 | 变化 |
|---|---|---|
| L1 | 同一观测、同种子、同噪声 | 指令 A / 指令 B（语义不同） |
| L2 | 同一观测、同一指令 | 场景里物体颜色/形状变化（合成图上改） |
| L3 对照 | 全部固定 | 重复 30 次 → 测输出自身抖动基线 |

**判据（先写死，跑完不许改）**：L1 的动作 chunk 差异（余弦 / 端点误差）必须显著大于 L3 的自身抖动基线；否则结论写「**本权重对该指令差异不敏感，语言条件假设未获支持**」，不许事后换指令凑结果。

- ☐ 门禁：出 L1 / L2 / L3 三组差异表，明确「合成场景、不代表真机任务泛化」
- 交付：`E2.5_S3_语言消融.csv`
- 价值：这是全实验唯一「AI 编不出来」的一手数据 —— 面试可讲「我怎么设计对照、怎么防自己找补」

### S4 · 真机闭环（SO-ARM101 到位后，独立阶段）

沿用 cookbook `08-policy-eval.md` 的 `lerobot-record --policy.path=` 流程（0.4.4 没有纯 eval，一定会写数据集，用一次性 repo_id）。

- 必带：`--play_sounds=false`、`--dataset.vcodec=h264`（无 NVENC）、`--dataset.streaming_encoding=true --dataset.encoder_threads=1`（防 RealSense 500ms 超时）、`--policy.device=cuda`、相机键名 `camera1/camera2` + `empty_cameras=1`
- **固定点陷阱**：行为克隆策略只认 in-distribution 起始位姿；每次 reset 必须把 follower 摆回训练演示的起始姿态，否则「臂不动」不是 bug 是分布外
- ☐ 门禁：成功率必须**写明口径**（几 episode、什么任务、起始位姿如何复位、有无人工干预/营救）。**禁止写「100% 通过」这类没有口径的数**
- 交付：录屏 + episode 日志

### S5 · 可选扩展（不阻塞，做完任一条都能独立交付）

- **跨机 DDS**：Jetson 作大脑跑 PolicyServer、RK3588 作小脑按队列以 30Hz 执行 —— 直接复用阶段 3 的跨机 DDS + chrony <10ms 经验，形成「大小脑异构」完整证据
- **双平台对照**：与 P1.5（ACT RKNN）合并，出「同一策略在 GPU(TRT) / NPU(RKNN) 上」的对照表
- **TRT 化**：接 E3/E4 的 ONNX 算子对齐方法论，把 S1 的瓶颈段单独优化

---

## 5. 测量 SOP（沿用 `TinyVLA` 第 8 节，新增 4 条）

| 项 | 方法 | 备注 |
|---|---|---|
| 内存 | `tegrastats --interval 1000` 取推理稳态 10 次均值；同时记 `torch.cuda.max_memory_allocated()` | **必须注明是否含 ROS2/相机常驻**，否则不可比 |
| 延迟 | 同输入重复 **30 次、去掉首次**，报 **P50 与 P95** | 首次含 warmup/CUDA init，常是稳态 2–3 倍 |
| 功耗 | 空载 / 常驻 / 推理中 三组各采样 30s | 沿用阶段 3 三组口径 |
| 精度 | 动作向量端点误差 + 余弦相似度；接仿真后**任务成功率**才是最终口径 | 光看 L2 没有业务含义 |
| 对照 | 每次只改一个变量 | 一次改多个 = 数据作废 |
| **新增① 稳态 Hz** | DEBUG 日志数每秒 `read state` 行数，**不看瞬时警告** | 见陷阱 1 |
| **新增② 调度参数** | `chunk_size_threshold` 显式传参 + 启动日志确认 | 见陷阱 2 |
| **新增③ 合成输入** | 所有程序化观测结果标注「runtime 对比下限 / 非现场测量」 | 见陷阱 3 |
| **新增④ 随机性** | 固定种子、固定注入噪声；L3 抖动基线必须单独测 | 否则语言消融不可判 |

---

## 6. 三个口径陷阱（这三条就是本实验的质量分）

1. **`loop is running slower (17 Hz)` 是瞬时值，不是稳态频率。** 它报的是 `1/dt_s` 的单个超时 tick。ACT 下每 100 个 tick 有 1 个跑完整 transformer（~60ms，被报成 17Hz），其余 99 个只取缓存动作（~5ms）。**真稳态是 30Hz。** 用 DEBUG 日志数 tick 才是尺子。（来源：cookbook gotcha #1）
2. **`chunk_size_threshold` 官方文档自相矛盾**：`async.mdx` 参数表写 0.7、同一行的说明和示例命令写 0.5、`RobotClientConfig` dataclass 默认 0.5。**别从文档推断你跑的是哪个值** —— 显式传参，并在自己的日志里确认。（来源：官方 async.mdx + 第三方实抓 configs.py）
3. **合成场景会系统性低估 FP16 漂移。** ONNX 模型卡作者自述：程序化场景 out-of-distribution，相对真实帧可能低估 FP16 漂移约 3×；那些数字只能作「两个 runtime 同输入对比的下限」，不是现场测量。**S1–S3 的所有结论都必须带这个标签。**

> 这三条与 `项目二测量方法学备忘` 里「4.3ms 是 ext4 日志窗口测量伪影」「27M 是模块树不是 rootfs」是同一类问题：**先怀疑尺子，再读数字**。这也正是端侧部署里 AI 替不掉的那部分。

---

## 7. 风险清单与回退

| 风险 | 等级 | 触发信号 | 回退 |
|---|---|---|---|
| 装到 CPU-only torch | **P0** | `torch.cuda.is_available()` 为 False | 换 Jetson AI Lab cu126 wheel（S0 第 3 步） |
| 8GB 爆内存 | **P0** | swap 增长 / OOM | 关可视化、batch=1、控 swap；仍不行则 S1 降级为 ONNX 拆图并**标注口径变化** |
| 缺 CUDA 运行库 | P1 | `libcudss.so.0` / `libcusparseLt.so.0` 报错 | apt 装 + `ldconfig`（S0 第 3 步） |
| 性能不达标（跑成 15W 模式） | P1 | `tegrastats` GR3D_FREQ 上不去 | `nvpmodel -m 2` + `jetson_clocks`，**每次重启重做** |
| 相机键名不匹配 | P1 | `Feature mismatch: camera1/2/3` | 改**数据源**键名 + `empty_cameras=1`；`rename_map` 在部署时无效 |
| 两端版本漂移 | P1 | `DecodingError: unknown field` | 两端 pin 同一 patch 版本 |
| 无真机 SO-ARM101 | — | 双臂在途 | **S0–S3 完全不需要真机**（程序化观测），S4 顺延，不阻塞交付 |
| 微调侧 BF16 不支持 | P2 | 1080Ti 训练报错 | 改 `--bf16 False` 走 FP16（TinyVLA 调研已记）；本实验可不训练 |
| async extra 缺依赖 | P1 | ImportError grpcio | 单独补装；不通则自制双进程队列并如实标注 |

---

## 8. 交付物与简历锚点

**每阶段交付**：S0 环境与契约表 → S1 推理基线 CSV + 三段延迟分项 → S2 同步/异步对照 CSV + 队列深度图 → S3 语言消融 CSV → S4 录屏 + episode 日志。**做完 S2 就有一条能写进简历的实测，不必等全套。**

**简历讲法（骨架，`___` 必须等实测填，不许预填预测值）**：

> Jetson Orin Nano Super 8GB 上完成 SmolVLA（450M VLA）端侧推理闭环：在 LeRobot 0.4.4 / Python 3.10 约束下打通 CUDA 运行时与官方 PolicyServer–RobotClient 异步推理链路；同步基线 P50 ___ ms / 常驻 ___ GB / 稳态 ___ Hz，异步后稳态 ___ Hz、空闲帧 ___；三段延迟归因显示瓶颈位于 ___；并以固定种子对照验证语言条件对动作 chunk 的影响（余弦 ___ vs 抖动基线 ___）。**所有数字标注程序化合成场景 / runtime 对比下限，真机闭环另计。**

**面试可讲的三件事**（对应「AI 覆盖跑通，人负责口径」）：
1. 为什么用 0.4.4 而不是最新版 —— Python 3.10 与工具链约束下的取舍，且**实抓源码树确认 0.4.4 已自带 async**，不盲信文档版本号
2. 怎么发现「17Hz 警告」是瞬时值、怎么改用 tick 计数 —— 怀疑尺子
3. 语言消融怎么预先写死证伪条件、防自己事后找补

---

## 9. 置信分级与待核实

- **【官方】**：`v0.4.4` git tree、`async.mdx`（安装 / 模块 / ~2GB / 参数 / 调参）、`pyproject.toml` 的 policy extras
- **【社区实测】**：cookbook 的 30Hz / ~17.5Hz / 21 条 gotchas / 安装配方 / eval 命令；HF `eetmie/smolvla-base-onnx` 模型卡的 189.89ms / 1871MB / 契约 / 精度对账（**含作者自述边界**）
- **【推算 / 未采信】**：`avala.ai` 的 roofline 50.8ms / 984Hz（作者明说「Nothing is measured，是算术」）；腾讯云 CSDN 那篇 1.3s / 1.8GB（无测量方法，低置信）—— **两者均不作为本实验的预期值**
- **【待核实】**：① HF ONNX 模型卡写的 JetPack **R39.2.1** 与 Orin Nano 常见 L4T R36.x 对不上，可能是笔误或新平台；② 0.4.4 `[async]` extra 的具体依赖清单本轮网络波动未抓全，S0 用 `pip install -e ".[async]"` 后按需补 `grpcio`；③ 你的板子实际 L4T 小版本 / 串口号 / 相机序列号 / calibration id
- **【本稿刻意留空】**：所有性能数字。写 `___` 不是遗漏，是防止把别人的实测当成你的结论

---

## 10. 最小启动清单（今天就能做）

1. `sudo nvpmodel -m 2 && sudo jetson_clocks` → 确认 `MAXN_SUPER`
2. 按 S0 装 `lerobot[feetech,async]==0.4.4`，换 cu126 torch，`python3 -c "import torch; print(torch.cuda.is_available())"`
3. 下载 `lerobot/smolvla_base`，把 6 项契约抄进 `E2.5_env.md`
4. 写 30 行的程序化观测脚本（固定种子 + 固定噪声），跑 S1 的 A 组精度对照，出第一张 CSV
5. **先别碰真机、先别训练、先别 TRT 化** —— 把 S1/S2 的尺子校准好，后面所有实验才有可比性

> 一句话：**这个实验的产出不是「VLA 跑通了」，是三张经得起追问的表（延迟分项、同步/异步对照、语言消融），以及你为它们定口径的过程。**
