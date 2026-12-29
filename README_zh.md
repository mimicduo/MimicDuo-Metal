# MimicDuo-Metal

**MimicDuo 的原生 Apple Silicon Metal + MLX 实现：面向分钟级通用人形运动跟踪的可微物理与策略学习协同设计**

[English](README.md) | 中文

[![arXiv](https://img.shields.io/badge/arXiv-2612.45358-b31b1b.svg)](https://arxiv.org/abs/2612.45358)
[![Project Page](https://img.shields.io/badge/Project-Page-0D9488.svg)](https://mimicduo.github.io)
[![Metal + MLX](https://img.shields.io/badge/Metal-MLX-1D1D1F.svg)](docs/INSTALL_AND_DATA.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](docs/INSTALL_AND_DATA.md)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[论文 (arXiv)](https://arxiv.org/abs/2612.45358) · [项目主页与交互式结果](https://mimicduo.github.io) · [安装与数据](docs/INSTALL_AND_DATA.md) · [训练指南](docs/TRAINING.md) · [评测指南](docs/EVALUATION.md) · [系统架构](docs/ARCHITECTURE.md)

**多平台实现：** [NVIDIA CUDA（`MimicDuo`）](https://github.com/mimicduo/MimicDuo) · [AMD ROCm（`MimicDuo-ROCm`）](https://github.com/mimicduo/MimicDuo-ROCm) · **Apple Silicon Metal（本仓库）**

![MimicDuo 分钟级收敛、综合指标画像与训练算力](docs/assets/fig1_teaser_zh.png)

---

## 概述

**MimicDuo-Metal** 是 [MimicDuo](https://github.com/mimicduo/MimicDuo) 论文最终冻结训练与评测配方的原生 Apple Silicon **Metal + MLX** 实现（零 PyTorch、零 Triton 运行时依赖），将固定拓扑可微刚体求解器 **MotrixGrad** 与完整的双视界策略学习训练闭环直接运行于 Apple Silicon GPU（已在单机 **Apple M5 Max**，40 核 GPU，128 GB 统一内存上完成全库验证）。

在 129,514 条动作上训练单一全身人形跟踪策略时，短视界姿态修正与长视界偏航或步态相位漂移之间存在时间尺度错配。MimicDuo 无需世界模型，而是让仿真到达的状态——而非梯度——跨越长视界，将全库前向筛查与短窗口最大熵解析物理梯度结合在一起。

![基于 MotrixGrad 的双视界训练闭环](docs/assets/fig2_loop_zh.png)

- **原生 MSL 3.1 MotrixGrad-Metal 求解器。** 将精确离散冲量平衡 341-NNZ 稀疏 Primal Newton–Cholesky 前向仿真、576 B 私有环隐式伴随反向传播、14 刚体任务/`pi_body` 运动学/V5 融合核以及 743 对解析胶囊自碰撞算子完整移植至 Metal Shading Language（`1 世界 = 1 个 32 线程 SIMD-group`，`WPB=1` 线程组 SRAM 占位率特化），在与论文表 1 对齐的 `bones_seed_dyn` 场景（`W=16,384`，`4 × 5 ms`）下达到 **2.56M env steps/s** 前向 / **1.88M env steps/s** 完整 VJP 吞吐，引擎 VJP 峰值显存仅 **0.133 GiB**，并以预编译 `motrixgrad-g1-metal` 二进制 wheel（内置 `.metallib`，位于 `wheels/`）分发，运行时无需 Xcode 或离线编译工具链。
- **零拷贝 Metal ↔ MLX 统一内存执行栈。** 通过定制 `nanobind` `mlx::core::Primitive` 扩展直接共享 MLX 的 `MTLDevice`、`MTLBuffer` 与 `MTLCommandBuffer`（`MTLEvent` GPU 间同步、单编码器 Mega-Fusion 前/反向原语，并通过 `newBufferWithBytesNoCopy` 将 6.26 GiB BONES-SEED `ref.bin` mmap 零拷贝绑定至 GPU）；将 $\mathbb{Z}_2$ 块对角策略与 32 区间 HL-Gauss 双价值网络与定制零原子 `mx.fast.metal_kernel` 对称/归一化/TD($\lambda$) 算子、无重算保存激活分块 Actor 反向、Polar-3 NorMuon + 输入块乔列斯基白化以及全 GPU 常驻筛查/EMA/Oracle 流水线相结合。
- **Apple M5 Max 上 3.83 GiB 统一内存复现全库精度。** 在全部 **129,514** 条 BONES-SEED 动作上训练 4,000 次更新（端到端 `7 分 56 秒`，峰值统一内存仅 `3.83 GiB`，为 CUDA 版的 1/5），检查点在原生 MotrixGrad-Metal（回报 `0.9664`）与独立 MuJoCo-Warp `scOFF`（回报 `0.9656`）上均实现 **0 / 129,514 失败**，`it=3,950` 在独立 MuJoCo-Warp `scON` 上亦达到 **0 / 129,514 失败**（回报 `0.9653`），`it=4,000` `scON` 指标全面对齐论文 RTX 5090 基准（回报 `0.9655`、自接触率 `0.32%`、局部 MPJPE `18.18 mm`、P1 回报 `0.8131`）。

完整基准表格、交互式收敛曲线、消融分析与 Unitree G1 实机连续后空翻演示请访问[项目主页](https://mimicduo.github.io)。

---

## Apple M5 Max 验证结果

### MotrixGrad-Metal 引擎本体微基准（与论文表 1 / 图 3 场景严格对齐）

使用 [scripts/bench_engine.py](scripts/bench_engine.py) 按论文表 1 / 图 3 完全一致的测试协议采集：**`bones_seed_dyn`** 活跃动态状态语料（按高线速度、高角速度、蹲伏/跳跃、高关节速度分层抽样，`seed=0`），`50 Hz` 控制（`4 × 5 ms` 子步，`max_iterations=12`、`floor_friction=1.0`、`use_implicit_stiffness=True`、`warm_start=True`），**3 个独立子进程 ×（10 次热身 + 40 次计时步）**取中位数之中位数（不含神经网络；单个 20 ms 控制周期计一步，反向不额外计步）：

#### 16,384 并行环境（`4 × 5 ms`，与论文表 1 RTX 5090 同场景对照）

| 物理引擎 | 硬件平台 | 前向吞吐 ↑ (`M/s`) | VJP 吞吐 ↑ (`M/s`) | 前向耗时 ↓ (`ms`) | 反向耗时 ↓ (`ms`) | 总 VJP 耗时 ↓ (`ms`) | 前向内存 ↓ (`GiB`) | VJP 内存 ↓ (`GiB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MotrixGrad-Metal**（`4 × 5 ms`） | **Apple M5 Max** | **`2.56`** | **`1.88`** | **`6.408`** | **`2.386`** | **`8.712`** | **`0.019`**（RSS `0.077`） | **`0.133`**（RSS `0.092`） |
| **MotrixGrad-Metal**（`2 × 10 ms`） | **Apple M5 Max** | **`4.66`** | **`3.48`** | **`3.514`** | **`1.323`** | **`4.702`** | **`0.019`**（RSS `0.076`） | **`0.087`**（RSS `0.091`） |
| *MotrixGrad*（`4 × 5 ms`，论文表 1） | *RTX 5090* | *6.67* | *4.42* | *2.458* | *1.227* | *3.706* | *0.656* | *0.742* |
| *MotrixGrad*（`2 × 10 ms`，论文 §5.2） | *RTX 5090* | *12.98* | *8.67* | *1.262* | *0.623* | *1.889* | *0.656* | *0.711* |
| *NablaEngine*（`4 × 5 ms`，论文表 1） | *RTX 5090* | *4.14* | *2.86* | *3.954* | *1.833* | *5.737* | *1.615* | *2.615* |
| *MuJoCo-Warp 4.0.1*（`4 × 5 ms`，论文表 1） | *RTX 5090* | *1.28* | *—* | *12.813* | *—* | *—* | *2.203* | *—* |

*内存口径说明*：Apple M5 Max 统一内存下，`前向内存` / `VJP 内存` 为 MLX 峰值 GPU 分配器占用（`mx.get_peak_memory()`，显式 `576 B`/子步 Tape；私有 Tape Ring 在 `W=16,384` 下为 `0.104 GiB`），括号内 `RSS` 为完整独立子进程峰值常驻内存（`ru_maxrss`）；论文 CUDA 数值为包含 CUDA/PyTorch 上下文开销的进程峰值显存。

#### Apple M5 Max 并行批量扩展曲线（`4 × 5 ms`，`bones_seed_dyn`，全规模 `0` 不收敛 / `0` 失败）

| 并行环境数 (`W`) | 前向 ↓ (`ms`) | 反向 ↓ (`ms`) | 总 VJP ↓ (`ms`) | 前向吞吐 ↑ (`M/s`) | VJP 吞吐 ↑ (`M/s`) | 前向内存 ↓ (`GiB`) | VJP 内存 ↓ (`GiB`) | 平均牛顿迭代 |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `0.767` | `0.273` | `0.889` | `0.67` | `0.58` | `0.001` | `0.005` | `2.62` |
| `1,024` | `0.873` | `0.348` | `1.074` | `1.17` | `0.95` | `0.001` | `0.009` | `2.67` |
| `2,048` *（训练批量）* | `1.257` | `0.491` | `1.618` | `1.63` | `1.27` | `0.002` | `0.018` | `2.67` |
| `4,096` | `2.122` | `0.795` | `2.767` | `1.93` | `1.48` | `0.005` | `0.035` | `2.65` |
| `8,192` | `3.499` | `1.314` | `4.697` | `2.34` | `1.74` | `0.010` | `0.070` | `2.66` |
| **`16,384`** | **`6.408`** | **`2.386`** | **`8.712`** | **`2.56`** | **`1.88`** | **`0.019`** | **`0.133`** | `2.65` |

在 `4 × 5 ms` 下，Apple M5 Max 上的 **MotrixGrad-Metal** 前向吞吐达到 RTX 5090 MuJoCo-Warp 的 **2.00×**（`2.56` vs. `1.28 M env steps/s`），反向/前向耗时比仅 **`0.37×`**（`2.386 ms` vs. `6.408 ms`），且全批量范围内实现 **`0` 不收敛、`0` 失败、`0` 接触溢出**。

### 训练吞吐与硬件画像（`Apple M5 Max`，40 核 GPU，128 GB 统一内存）

实测环境：单机 Apple M5 Max（macOS 27.2.1，MLX 0.33.0，2,048 并行环境，129,514 条 BONES-SEED 动作，标准 `configs/train.sh`）：

| 阶段 / 模块 | 稳态延迟 | 说明 |
| :--- | :---: | :--- |
| **纯 MotrixGrad-Metal（`W=16,384`，`4 × 5 ms`，`bones_seed_dyn`）** | 前向 `6.41 ms` / VJP `8.71 ms` | `2.56M` 前向 / `1.88M` VJP env steps/s（VJP 内存 `0.133 GiB`） |
| **第一阶段（`H=12`，2 次价值更新）** | 实训 `80.6 ms/it` / 画像 `89.6 ms/it` | 较未优化基线（`250.6 ms/it`）提速 `2.80×`，峰值 `2.05 GiB` |
| **第二阶段（`H=24`，3 次价值更新 + EMA 流）** | 实训 `151.3 ms/it` / 画像 `156.9 ms/it` | 较未优化基线（`451.4 ms/it`）提速 `2.88×`，峰值内存降 `-48.4%` |
| **增量 25% 全库筛查（约 `32k–34k` 条，`W=16,384`）** | `9.15 s` / `9.52 s` | 全 GPU 常驻 `BonesFastExam` + `k_exam_step_bf16`（第 2 轮筛查 **`0`** 摔倒） |
| **4,000 次更新端到端训练（`SEED=0`）** | `476.4 s`（`7 分 56 秒`） | 推进 `140.13M` 可微环境步，峰值统一内存仅 **`3.83 GiB`**（`3,922 MB`） |

### 全库 129,514 条动作验收对比（`it=3,950` 与 `it=4,000`，`SEED=0`）

在 Apple M5 Max 上原生训练的检查点（标准 `configs/train.sh --iters 4000`，`SEED=0`，零 PyTorch）分别在原生 MotrixGrad-Metal 及通过 `export_torch_ckpt.py` 导出至独立 MuJoCo-Warp（`scON`/`scOFF`）完成 129,514 条全库评测，与论文 RTX 5090 基准（`it=3,950` / `it=4,000`，三种子均值）逐项对比如下：

| 评测引擎与配置 | 训练平台 | 归一化回报 ↑ | 失败数 ↓ | 严格成功率 ↑ | 局部 MPJPE ↓ | 全局 MPJPE ↓ | 自接触率 ↓ | P1 回报 ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MuJoCo-Warp `scON`**（论文表 2） | RTX 5090（`it=4,000`，`n=3`） | `0.9663` | `0.7`（`1/0/1`） | `99.997%` | `17.99 mm` | `67.63 mm` | `0.32%` | `0.8145` |
| **MuJoCo-Warp `scON`**（本仓库） | **Apple M5 Max**（`it=4,000`，`s0`） | **`0.9655`** | **`2`**（`99.9985%`） | **`99.978%`** | **`18.18 mm`** | **`69.81 mm`** | **`0.32%`** | **`0.8131`** |
| **MuJoCo-Warp `scON`**（论文表 4） | RTX 5090（`it=3,950`，`n=3`） | `0.9662` | `0.0`（`0/0/0`） | — | `18.06 mm` | `67.93 mm` | `0.32%` | — |
| **MuJoCo-Warp `scON`**（本仓库） | **Apple M5 Max**（`it=3,950`，`s0`） | **`0.9653`** | **`0`**（`100.000%`） | **`99.979%`** | **`18.23 mm`** | **`70.44 mm`** | **`0.32%`** | **`0.8128`** |
| **MuJoCo-Warp `scOFF`**（论文表 3） | RTX 5090（`it=4,000`，`n=3`） | `0.9664` | `0.0`（`0/0/0`） | `99.998%` | `17.97 mm` | `67.53 mm` | `0.41%` | `0.8150` |
| **MuJoCo-Warp `scOFF`**（本仓库） | **Apple M5 Max**（`it=4,000`，`s0`） | **`0.9656`** | **`0`**（`100.000%`） | **`99.980%`** | **`18.15 mm`** | **`69.71 mm`** | **`0.40%`** | **`0.8137`** |
| **MotrixGrad-Metal**（M5 Max 原生） | **Apple M5 Max**（`it=4,000`，`s0`） | **`0.9664`** | **`0`**（`100.000%`） | **`99.980%`** | **`18.24 mm`** | **`67.77 mm`** | `2.30%` | **`0.8131`** |
| **MotrixGrad-Metal**（M5 Max 原生） | **Apple M5 Max**（`it=3,950`，`s0`） | **`0.9663`** | **`0`**（`100.000%`） | **`99.980%`** | **`18.31 mm`** | **`68.51 mm`** | `2.28%` | **`0.8126`** |

在全部 **129,514** 条动作上（`it=4,000`，共 `47,205,078` 有效控制步、`582,615,040` 物理子步，`0` 次求解器不收敛/失败/接触溢出）：
- **MotrixGrad-Metal vs. MuJoCo-Warp `scON`**：逐动作皮尔逊相关性 **`r = 0.9817`**（回报）/ **`r = 0.9939`**（MPJPE），平均局部 MPJPE 差值仅 **`-0.060 mm`**，通过/失败一致率 **`99.9985%`**（`129,512 / 129,514` 均通过，`0` 条仅 Metal 失败）。
- **MotrixGrad-Metal vs. MuJoCo-Warp `scOFF`**：逐动作皮尔逊相关性 **`r = 0.9833`**（回报）/ **`r = 0.9944`**（MPJPE），平均局部 MPJPE 差值仅 **`-0.081 mm`**，标准与严格通过/失败一致率均达 **`100.000%`**（`129,514 / 129,514` 零分歧）。

---

## 快速开始

所有依赖管理与脚本执行均在 Apple Silicon（macOS 14+ / 15+，Python 3.11–3.13）上使用 [`uv`](https://docs.astral.sh/uv/) 完成。

### 1. 安装依赖并验证预编译 MotrixGrad-Metal 引擎

```bash
git clone https://github.com/mimicduo/MimicDuo-Metal.git
cd MimicDuo-Metal

# 安装 Apple MLX、预编译 motrixgrad + motrixgrad-g1-metal 二进制包、NumPy、SciPy、MuJoCo 与测试依赖
uv sync --extra dev

# 安装并校验预编译 MotrixGrad Metal 二进制包（自动读取 MOTRIXGRAD_DIST）
make build

# 开启 Metal API 校验运行全套 L1/L2 单元测试（103 项测试）
make test
```

### 2. 构建零拷贝 BONES-SEED 统一内存缓存

直接从 HuggingFace（`bones-studio/seed`）零 PyTorch 构建 `data/bones_mmap_v1/`，或转换已有的紧凑 `.pt` 归档，并配置离线 Tier-1 先验采样表（可从 `v0.1.0` Release 直接下载 `bones_seed_129514_tier1_tables.npz` 或用 `scripts/build_prior_tables.py` 本地构建；详见 [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md)）：

```bash
# 方式 A：直接从 HuggingFace bones-studio/seed 构建（零 PyTorch；需 uv sync --extra data 并配置 HF_TOKEN）
uv run scripts/prepare_bones_seed.py download --data-dir data/raw/bones_seed
uv run scripts/prepare_bones_seed.py pack --data-dir data/raw/bones_seed --out-dir data/bones_mmap_v1
uv run scripts/build_prior_tables.py --mmap-dir data/bones_mmap_v1 --out data/bones_mmap_v1/tier1_tables.npz

# 方式 B：从已有紧凑 .pt 与先验表（.npz 或 .pt）转换
uv run scripts/fetch_and_prepare_data.py \
  --bones-pt /path/to/bones_seed_129514_compact.pt \
  --prior-tables /path/to/bones_seed_129514_tier1_tables.npz \
  --out-dir data/bones_mmap_v1 \
  --seeds 0
```

### 3. 启动训练

在 Apple Silicon 上运行论文最终冻结配方：

```bash
# 标准 35,000 次更新全程训练（自动发现 MMAP_DIR 内的 tier1_tables.npz）
MMAP_DIR=data/bones_mmap_v1 OUT_DIR=runs/mimicduo_metal_s0 SEED=0 \
  bash configs/train.sh

# 运行至 4,000 次更新里程碑（Apple M5 Max 实测约 7 分 56 秒）
MMAP_DIR=data/bones_mmap_v1 OUT_DIR=runs/mimicduo_metal_4k_s0 SEED=0 \
  CKPT_ITERS=3950,4000 bash configs/train.sh --iters 4000
```

查看全部训练参数：

```bash
uv run mimicduo-metal-train --help
```

### 4. 评测与性能剖析

使用原生 MotrixGrad-Metal 在全部 129,514 条动作上运行 MimicDuo 专用确定性评测，并可按需组合原生 CPU MuJoCo（`scON`/`scOFF`）、SplitMix64 推力鲁棒性、LAFAN1 OOD（预留入口）及面向 MuJoCo-Warp 终验的 PyTorch 兼容权重包导出：

```bash
# 原生 Metal MotrixGrad 全库 129,514 条评测
CKPT=runs/mimicduo_metal_4k_s0/ckpt/ckpt_004000 \
OUT_DIR=eval_out/s0_4k \
SAVE_PER_CLIP=1 \
  bash configs/eval.sh

# 组合本机 CPU MuJoCo 跨引擎校验 + Sim2Sim 审计 + PyTorch 兼容导出包
CKPT=runs/mimicduo_metal_4k_s0/ckpt/ckpt_004000 \
OUT_DIR=eval_out/s0_4k \
SAVE_PER_CLIP=1 RUN_MUJOCO_CPU=1 MUJOCO_STRATIFIED=256 EXPORT_TORCH_BUNDLE=1 \
  bash configs/eval.sh
```

在 Apple Silicon 上运行与论文表 1 对齐的独立引擎微基准：

```bash
uv run scripts/bench_engine.py --mmap-dir data/bones_mmap_v1 --runs 3
```

离线跨仿真器逐动作一致性审计（`python -m mimicduo_metal.eval.eval_sim2sim`）详见 [docs/EVALUATION.md](docs/EVALUATION.md)。

---

## 仓库结构

```text
MimicDuo-Metal/
├── mimicduo_metal/
│   ├── engine/         # 转发至预编译 motrixgrad / motrixgrad-g1-metal 二进制包的薄适配层
│   ├── data/           # 零拷贝 mmap BONES-SEED 加载器、LAFAN1 入口、目录指纹与 SplitMix64 推力表
│   ├── nn/             # Z2 块对角策略/HL-Gauss 价值网络、定制 Metal 对称/归一化算子、Polar-3 NorMuon 与白化
│   ├── curriculum/     # 失败课程、全 GPU 常驻 BonesFastExam、OracleBranch、RealPhysicsEMAStream 与先验
│   ├── train/          # 冻结配方配置、双视界 Metal+MLX 训练闭环与命令行入口（mimicduo-metal-train）
│   └── eval/           # MimicDuo 专用 MotrixGrad-Metal 与 CPU MuJoCo 评测、Sim2Sim 审计与 PyTorch 导出包
├── assets/             # 供本机 CPU MuJoCo 跨引擎评测使用的 Unitree G1 MJCF 模型
├── wheels/             # 内置预编译 motrixgrad 二进制 wheel 及 SHA256SUMS.txt
├── configs/            # 标准 Apple Silicon 启动脚本：train.sh 与 eval.sh
├── scripts/            # 零 PyTorch 数据转换与表 1 引擎微基准
├── results/            # 129,514 条 BONES-SEED 标准目录指纹
├── tests/              # 103 项 L1/L2 测试：物理一致、FD 伴随/胶囊/任务梯度、Z2 对称、课程与端到端闭环
└── docs/               # Apple Silicon 开发文档与论文配图
```

## 文档索引

| 文档 | 内容范围 |
| :--- | :--- |
| [docs/INSTALL_AND_DATA.md](docs/INSTALL_AND_DATA.md) | 基于 `uv` 的 Apple Silicon 环境配置、原生 Metal+MLX 编译、零 PyTorch 数据缓存、指纹与 Tier-1 先验表。 |
| [docs/TRAINING.md](docs/TRAINING.md) | 论文最终冻结训练规范：MotrixGrad-Metal 动力学、观测定义、双阶段窗口调度、NorMuon + 白化与调优开关。 |
| [docs/EVALUATION.md](docs/EVALUATION.md) | MimicDuo 专用评测协议：MotrixGrad-Metal 129,514 全库评测、CPU MuJoCo `scON`/`scOFF`、Sim2Sim、推力、LAFAN1 与 PyTorch 兼容包导出。 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 代码映射、MSL 3.1 SIMD-group 求解器、WPB=1 占位率与 Mega-Fusion、零拷贝 `mx::Primitive` 桥接、定制 Metal 算子与 Apple Silicon 优化画像。 |

---

## 引用

如果 MimicDuo 或 MimicDuo-Metal 对你的研究有帮助，请引用：

```bibtex
@misc{jia2026mimicduo,
  title         = {{MimicDuo}: Co-Designed Differentiable Physics and Policy Learning for General Humanoid Motion Tracking in Minutes},
  author        = {Yufei Jia and Zhanxiang Cao and Simiao Wang and Zifan Wang and Meng Li and Heng Zhang and Hanqing Cui and Yue Gao and Mingrui Yu},
  year          = {2026},
  eprint        = {2612.45358},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.45358}
}
```

## 许可协议

本仓库基于 **MIT + NO CLAUDE License (MITNC-1.0)** 发布，完整条款见 [LICENSE](LICENSE)。
